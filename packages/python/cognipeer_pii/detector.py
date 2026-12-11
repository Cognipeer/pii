"""PII detector core. Ported 1:1 from ``packages/js/src/detector.js`` --
keep the two in sync; see that file's docstring for the layer design.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from .categories import PII_CATEGORIES, PII_CATEGORIES_BY_ID, MaskStrategy, filter_categories_by_languages, category_label, validate_luhn, validate_iban, validate_iban_length, iban_registry_shape, iban_claim_shape, IBAN_LENGTHS, TC_UNVERIFIED, TR_IBAN_UNVERIFIED, TR_IBAN_PATTERN, ISO_3166_ALPHA2, SWIFT_CONTEXT_WORDS, CRYPTO_WALLET_PATTERN, CRYPTO_WALLET_STRONG_PATTERN, ascii_pattern
from .context_words import CONTEXT_WORDS
from .confidence import find_context_word, find_bounded_context_word, apply_context_boost, noisy_or
from .dictionary import scan_dictionary
from .regex_safe import exec_rule_bounded, explain_custom_pattern_error, DEFAULT_MAX_INPUT_CHARS, DEFAULT_MAX_MATCHES, DEFAULT_BUDGET_MS, MAX_PATTERN_SOURCE_CHARS
from .spelled_digits import find_spelled_digit_candidates, is_number_words_only

SEVERITY_WEIGHT = {"low": 1, "medium": 2, "high": 3}

# ── 'pattern+ner-verified' -- see `detect_async`'s branch below for the mode
# itself; these are the static tables and knob defaults it uses.

#: Regex/dictionary category id -> the coarse CNN type it corresponds to, for
#: asking `ner.score_spans` "does the model agree this span is a PHONE/EMAIL/
#: ID/FIN/PER/ORG/LOC". Categories with no entry here (url, ipAddress, apiKey,
#: swift, cryptoWallet, birthDate, socialHandle, any custom pattern) are never
#: judged -- they pass through the mode unchanged.
CATEGORY_TO_CNN_TYPE = {
    "phone": "PHONE", "tr_phone": "PHONE", "de_phone": "PHONE",
    "email": "EMAIL",
    "tc_kimlik": "ID", "ssn_us": "ID", "passport_en": "ID", "tr_passport": "ID", "tr_vkn": "ID", "tr_plaka": "ID",
    "iban": "FIN", "tr_iban": "FIN", "creditCard": "FIN",
    "address_tr": "LOC", "address_en": "LOC",
    "person": "PER", "organization": "ORG", "location": "LOC",
    # the CNN's own coarse identifier categories (see ner.py TYPE_TO_CATEGORY)
    "id": "ID", "fin": "FIN",
}

NAME_CATEGORIES = {"person", "organization", "location"}

DEFAULT_VERIFY = {"agreeWeight": 0.5, "floor": 0.25, "checksumFloor": 0.7, "contextFloor": 0.8,
                  "dictionaryFloor": 0.5, "nerOnlyWeight": 0.6, "nerOnlyNumberWeight": 0.35}


def resolve_verify_options(detection: dict) -> dict:
    return {**DEFAULT_VERIFY, **((detection or {}).get("verify") or {})}


# ── SWIFT/BIC gate (see `swift_gate`) ─────────────────────────────────────

_CAPS_RUN_SEPARATORS = " \t"
_CAPS_RUN_WORD_BREAKS = " \t\r\n"
_CAPS_EDGE_RE = re.compile(r"^[^A-Za-z0-9ÇĞİÖŞÜçğıöşü]+|[^A-Za-z0-9ÇĞİÖŞÜçğıöşü]+$")
_CAPS_WORD_RE = re.compile(r"[A-ZÇĞİÖŞÜ0-9]+")
_CAPS_LETTER_RE = re.compile(r"[A-ZÇĞİÖŞÜ]")
#: A candidate inside a run of this many ALL CAPS words (itself included) is a
#: shouted headline word, not a bank code.
CAPS_RUN_LIMIT = 3


def _is_all_caps_word(token: str) -> bool:
    """ALL CAPS word: after trimming edge punctuation only upper-case letters and
    digits remain, and at least two of them are letters."""
    core = _CAPS_EDGE_RE.sub("", token)
    return bool(_CAPS_WORD_RE.fullmatch(core)) and len(_CAPS_LETTER_RE.findall(core)) >= 2


def _caps_run_length(text: str, start: int, end: int) -> int:
    """Number of consecutive ALL CAPS words (separated by spaces or tabs only, a
    line break ends the run) around the word that holds ``[start, end)``,
    counting that word itself. Counting stops at ``CAPS_RUN_LIMIT``."""
    tok_start = start
    while tok_start > 0 and text[tok_start - 1] not in _CAPS_RUN_WORD_BREAKS:
        tok_start -= 1
    tok_end = end
    while tok_end < len(text) and text[tok_end] not in _CAPS_RUN_WORD_BREAKS:
        tok_end += 1
    count = 1
    # Stop at the limit: the gate only asks "are there CAPS_RUN_LIMIT or more", and
    # walking a whole long run for every candidate was quadratic.
    cursor = tok_start
    while count < CAPS_RUN_LIMIT:
        gap = cursor
        while gap > 0 and text[gap - 1] in _CAPS_RUN_SEPARATORS:
            gap -= 1
        if gap == cursor or gap == 0 or text[gap - 1] in _CAPS_RUN_WORD_BREAKS:
            break
        word_start = gap
        while word_start > 0 and text[word_start - 1] not in _CAPS_RUN_WORD_BREAKS:
            word_start -= 1
        if not _is_all_caps_word(text[word_start:gap]):
            break
        count += 1
        cursor = word_start
    cursor = tok_end
    while count < CAPS_RUN_LIMIT:
        gap = cursor
        while gap < len(text) and text[gap] in _CAPS_RUN_SEPARATORS:
            gap += 1
        if gap == cursor or gap == len(text) or text[gap] in _CAPS_RUN_WORD_BREAKS:
            break
        word_end = gap
        while word_end < len(text) and text[word_end] not in _CAPS_RUN_WORD_BREAKS:
            word_end += 1
        if not _is_all_caps_word(text[gap:word_end]):
            break
        count += 1
        cursor = word_end
    return count


def swift_gate(text: str, start: int, end: int):
    """Does the SWIFT/BIC-shaped match ``[start, end)`` stay a finding? Yes when a
    swift/bic/banka context word sits in the bounded window, or when its
    positions 5-6 are an ISO 3166-1 alpha-2 country code and it is not inside an
    ALL CAPS run of ``CAPS_RUN_LIMIT`` or more words. Returns the context word,
    ``True`` for the country-code route, or ``None`` to drop it."""
    word = find_bounded_context_word(text, start, end, SWIFT_CONTEXT_WORDS)
    if word:
        return word
    if text[start + 4:start + 6] in ISO_3166_ALPHA2 and _caps_run_length(text, start, end) < CAPS_RUN_LIMIT:
        return True
    return None


#: Whole-value tests for "this string has a crypto wallet's shape": every shape, and
#: only the unambiguous ones (0x + 40 hex, bech32), see ``CRYPTO_WALLET_PATTERN``.
_CRYPTO_WALLET_SHAPE = re.compile(r"(?:" + ascii_pattern(CRYPTO_WALLET_PATTERN) + r")")
_CRYPTO_WALLET_STRONG_SHAPE = re.compile(r"(?:" + ascii_pattern(CRYPTO_WALLET_STRONG_PATTERN) + r")")

#: Whole-value test for the ``tr_iban`` shape (TR + 24 digits, spaces or dashes between groups).
_TR_IBAN_SHAPE = re.compile(r"(?:" + ascii_pattern(TR_IBAN_PATTERN) + r")")

#: The two IBAN categories. A failed IBAN claims its span from every OTHER category.
_IBAN_CATEGORIES = ("iban", "tr_iban")

_ASCII_ALNUM = frozenset("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")


def _iban_split(value: str):
    """The generic ``iban`` pattern is greedy: it takes the group after an IBAN too
    ("TR33 ... 26 TL", "DE89 ... 00 150"), or letters glued to its end ("... 26TL"), and
    a span that long fails mod-97. For such a match that fails: ("valid", n) when its
    first n characters are a valid IBAN of their own country (the right length for the
    country code AND mod-97; the cut may fall inside a group when something is glued to
    the IBAN), ("shaped", n) when none is valid but the first n, cut at a group
    boundary, are within one character of the length of an IBAN of their country (a
    mistyped IBAN followed by something; the longest such prefix), else None. A match
    that already has the length of an IBAN of its own country is a mistyped IBAN as it
    stands (None)."""
    if iban_registry_shape(value):
        return None
    want = IBAN_LENGTHS.get(value[:2])
    if want is None:
        return None
    # Characters of the prefix that is cut at each place, grouping separators not counted.
    boundary: list[tuple[int, int]] = []  # (cut, compact length) at a group boundary, longest first
    valid_cut = None
    seen = 0
    for i, ch in enumerate(value):
        if ch in " -":
            if i >= 15 and i > 0 and value[i - 1] in _ASCII_ALNUM:
                boundary.append((i, seen))
            continue
        seen += 1
        if seen == want and i + 1 < len(value):
            valid_cut = i + 1
    if valid_cut is not None and validate_iban(value[:valid_cut]):
        return "valid", valid_cut
    for cut, compact in reversed(boundary):
        if abs(compact - want) <= 1:
            return "shaped", cut
    return None


def _ranges_overlap(a: dict, b: dict) -> bool:
    return a["start"] < b["end"] and a["end"] > b["start"]


def _has_checksum_evidence(c: dict) -> bool:
    """Was this candidate's regex/format backed by a validator function? See
    `detect()`'s `push()`: every category with a `validate` -- a real
    checksum (Luhn, TCKN, VKN, IBAN) or a stricter format check (calendar
    date, plate province range) -- already records this evidence string;
    nothing new to track, just read it back."""
    return (c.get("category") in CHECKSUM_CATEGORIES
            and "checksum/format validated" in (c.get("evidence") or []))


#: Only arithmetic the CNN cannot learn earns the soft veto floor. A phone or
#: SSN "validator" is a format check -- measured on a held-out
#: identifier-probe set, letting those keep checksumFloor left 7 English
#: case/policy numbers in the 3-2-4 SSN shape standing. IBAN is here for its
#: fixed country+check-digit structure even though its validator only checks
#: length.
CHECKSUM_CATEGORIES = {"tc_kimlik", "tr_vkn", "creditCard", "iban", "tr_iban"}


def _has_context_evidence(c: dict) -> bool:
    return any(e.startswith('context word "') for e in (c.get("evidence") or []))


def _has_spelled_digits_evidence(c: dict) -> bool:
    """A front-tier candidate reconstructed from spelled-out digit words (see
    ``spelled_digits.py``) rather than found by a regex on digits. The CNN
    was never trained on spelled numbers, so ``'pattern+ner-verified'`` must
    not ask it to judge one -- treat it exactly like a category outside
    ``CATEGORY_TO_CNN_TYPE``: pass through unchanged."""
    return "spelled digits" in (c.get("evidence") or [])


def _default_base_score_for_severity(severity: str) -> float:
    return 0.7 if severity == "high" else 0.55 if severity == "medium" else 0.4


@dataclass
class _Compiled:
    source: str  # 'builtin' | 'custom'
    category_id: str
    severity: str
    regex: re.Pattern
    base_score: float
    label: str
    mask: MaskStrategy
    validate: Optional[Any] = None
    custom: Optional[dict] = None
    # This category's finding is capture group N, not the whole match -- see
    # `categories.py`'s `PiiCategory.value_group` and the push loop below.
    value_group: Optional[int] = None


def _compile_builtin(cat, locale) -> _Compiled:
    return _Compiled(source="builtin", category_id=cat.id, severity=cat.severity, regex=cat.pattern,
                      base_score=cat.base_score, label=category_label(cat, locale), mask=cat.mask,
                      validate=cat.validate, value_group=cat.value_group)


def _compile_custom(p: dict, locale: str) -> Optional[_Compiled]:
    if not p.get("enabled"):
        return None
    pattern = p.get("pattern")
    if not pattern or not isinstance(pattern, str):
        return None
    if len(pattern) > MAX_PATTERN_SOURCE_CHARS:
        return None
    try:
        flags = re.IGNORECASE if "i" in (p.get("flags") or "") else 0
        regex = re.compile(pattern, flags)
    except re.error:
        return None
    severity = p.get("severity", "medium")
    return _Compiled(source="custom", category_id=p["categoryId"], severity=severity, regex=regex,
                      base_score=_default_base_score_for_severity(severity),
                      label=(p.get("labels") or {}).get(locale, p.get("label", p["categoryId"])),
                      mask=MaskStrategy("fixed", replacement=f"[REDACTED_{p['categoryId'].upper()}]"), custom=p)


def _custom_applies_to_languages(p: dict, langs) -> bool:
    p_langs = p.get("languages")
    if not p_langs:
        return True
    if not langs:
        return True
    return bool(set(p_langs).intersection(langs))


def _pick_active_builtins(config: dict):
    lang_filtered = filter_categories_by_languages(config.get("languages"))
    categories = config.get("categories")
    if not categories:
        return [c for c in lang_filtered if c.default_enabled]
    return [c for c in lang_filtered if categories.get(c.id) is True]


def _build_replacement(value: str, mask: MaskStrategy, category_id: str) -> str:
    if mask.kind == "fixed":
        return mask.replacement
    if mask.kind == "keep-edges":
        fill = mask.fill_char or "*"
        if len(value) <= mask.head + mask.tail:
            return fill * len(value)
        head = value[: mask.head]
        tail = value[-mask.tail :] if mask.tail > 0 else ""
        middle = fill * max(0, len(value) - mask.head - mask.tail)
        return f"{head}{middle}{tail}"
    if mask.kind == "keep-last":
        fill = mask.fill_char or "*"
        if len(value) <= mask.tail:
            return fill * len(value)
        tail = value[-mask.tail :]
        middle = fill * (len(value) - mask.tail)
        return f"{middle}{tail}"
    if mask.kind == "keep-domain":
        at = value.find("@")
        if at <= 0:
            return f"[REDACTED_{category_id.upper()}]"
        local = value[:at]
        domain = value[at:]
        masked = "*" if len(local) <= 1 else local[0] + "*" * max(1, len(local) - 1)
        return f"{masked}{domain}"
    return f"[REDACTED_{category_id.upper()}]"


def _redact_replacement(category_id: str) -> str:
    return f"[REDACTED_{category_id.upper()}]"


def _overlap_weight(f: dict) -> int:
    """Severity rank for overlap resolution. A ``tr_vkn`` with no context word is a
    10-digit number that passes a checksum 1 time in 10, whatever it is: it ranks
    below everything else (it still stands alone), so it never takes a phone
    number's span from it."""
    if f.get("category") == "tr_vkn":
        evidence = f.get("evidence") or []
        # a spelled-out VKN is always gated by a vergi/VKN trigger
        if "spelled digits" not in evidence and not any(e.startswith('context word "') for e in evidence):
            return 0
    return SEVERITY_WEIGHT[f["severity"]]


def _resolve_overlaps(findings: list[dict]) -> list[dict]:
    """Drop overlapping findings: higher severity wins; ties by length. A
    context-less ``tr_vkn`` counts below the lowest severity (``_overlap_weight``)."""
    if len(findings) <= 1:
        return findings
    ordered = sorted(findings, key=lambda f: (f["start"], -(f["end"] - f["start"])))
    out: list[dict] = []
    for f in ordered:
        if not out or f["start"] >= out[-1]["end"]:
            out.append(f)
            continue
        score_a = _overlap_weight(out[-1]) * 1000 + (out[-1]["end"] - out[-1]["start"])
        score_b = _overlap_weight(f) * 1000 + (f["end"] - f["start"])
        if score_b > score_a:
            out[-1] = f
    return out


_MESSAGE_TEMPLATES = {
    "en": lambda l: f"{l} detected",
    "tr": lambda l: f"{l} tespit edildi",
}


def _format_message(label: str, locale: str) -> str:
    return _MESSAGE_TEMPLATES.get(locale, _MESSAGE_TEMPLATES["en"])(label)


def detect(text: str, config: Optional[dict] = None, action_mode: str = "detect") -> list[dict]:
    """Detect PII findings in `text`. L1 (pattern) only, synchronous, zero
    dependency on the dictionary pass -- see `detect_async` for that.
    """
    return _detect_core(text, config, action_mode)[0]


def _detect_core(text: str, config: Optional[dict], action_mode: str):
    """``detect()``'s work. Returns ``(findings, rejected_ibans)``: the spans of
    IBAN-shaped values dropped for failing mod-97, which ``detect_async`` needs to
    keep out of the candidates it adds afterwards."""
    config = config or {}
    if not text:
        return [], []

    locale = config.get("locale", "en")
    builtins: list[_Compiled] = []
    customs: list[_Compiled] = []
    skipped: list[dict] = []

    def skip(p, reason):
        skipped.append({"patternId": p.get("id"), "categoryId": p.get("categoryId"), "reason": reason})

    for cat in _pick_active_builtins(config):
        if cat.pattern is None:
            continue
        builtins.append(_compile_builtin(cat, locale))

    for p in config.get("customPatterns") or []:
        if not p.get("enabled"):
            continue
        if not _custom_applies_to_languages(p, config.get("languages")):
            continue
        c = _compile_custom(p, locale)
        if c:
            customs.append(c)
        else:
            skip(p, explain_custom_pattern_error(p.get("pattern"), p.get("flags")) or "pattern does not compile")

    detection = config.get("detection") or {}
    context_boost_enabled = detection.get("contextBoost") is not False

    raw: list[dict] = []

    wallet_active = any(c.category_id == "cryptoWallet" for c in builtins)
    tr_iban_active = any(c.category_id == "tr_iban" for c in builtins)
    iban_active = tr_iban_active or any(c.category_id == "iban" for c in builtins)
    #: Spans of IBAN-shaped values (the length of an IBAN of their country, give or take
    #: one character, and an account part that has digits: ``iban_claim_shape``) dropped
    #: for failing mod-97 without an "iban" word. Nothing else built in is reported from
    #: inside one: no fragment of a rejected IBAN. A code that only begins like an IBAN
    #: ("TR34 ISTANBUL 0532...", "CA94105 415-555-0132") or a name that has the length
    #: of one ("NO12 AHMET YILMAZ") claims nothing.
    rejected_ibans: list[tuple[int, int]] = []

    def push(c: _Compiled, value: str, start: int) -> Optional[int]:
        """Push one match. Returns where the scan should resume when the match was the
        generic ``iban`` pattern's over-long one and only its first part was used."""
        valid = c.validate(value) if c.validate else None
        if valid and c.source == "builtin" and c.category_id == "iban" and value[:2] in IBAN_LENGTHS and not iban_registry_shape(value):
            # Passes mod-97 by chance (one in 97) with the wrong length for its own country: an
            # IBAN and a group or a character after it, or no IBAN. The same rule as for a prefix.
            valid = False
        if c.source == "builtin" and c.category_id == "iban" and c.validate and not valid:
            split = _iban_split(value)
            if split:
                cut = split[1]
                push_one(c, value[:cut], start)
                # Past the separator when the cut is a group boundary; right at the cut when
                # something is glued to the IBAN.
                return start + cut + (1 if value[cut] in " -" else 0)
        push_one(c, value, start, valid)
        return None

    def push_one(c: _Compiled, value: str, start: int, valid: Optional[bool] = None) -> None:
        """``valid`` is ``c.validate(value)`` when the caller already has it."""
        end = start + len(value)
        evidence = []
        if c.source == "builtin" and c.category_id == "swift" and not swift_gate(text, start, end):
            return
        # `apiKey` leaves a string with a crypto wallet's shape to `cryptoWallet`. With
        # that category off, only the unambiguous shapes (0x + 40 hex, bech32) are
        # left out: the legacy base58 shape is 26-35 characters of a common
        # alphabet, and a real 32-character secret that starts with 1 or 3 would
        # otherwise be reported by neither category.
        if c.source == "builtin" and c.category_id == "apiKey" and (
                _CRYPTO_WALLET_SHAPE if wallet_active else _CRYPTO_WALLET_STRONG_SHAPE).fullmatch(value):
            return
        # A dashed Turkish IBAN is 32 characters, an `apiKey`'s length, and `apiKey` outranks
        # the unverified `tr_iban` tier (0.7 against 0.6), so it must not claim one. Like the wallet
        # rule, by shape and only while an IBAN category is there to take the value.
        if c.source == "builtin" and c.category_id == "apiKey" and iban_active and _TR_IBAN_SHAPE.fullmatch(value):
            return
        if c.validate and not (c.validate(value) if valid is None else valid):
            # See `TC_UNVERIFIED` / `TR_IBAN_UNVERIFIED`: the validator failures that can still be a finding.
            if c.category_id == "tc_kimlik" and TC_UNVERIFIED["shape"].fullmatch(value):
                unverified = TC_UNVERIFIED
            elif c.category_id == "tr_iban":
                unverified = TR_IBAN_UNVERIFIED
            elif c.category_id == "iban" and validate_iban_length(value) and value[:2] in ISO_3166_ALPHA2:
                # A plausible length and a real country code with a failing mod-97: the same tier as
                # `tr_iban`. (Any two letters match the generic pattern; "JF26FGG19XXCX0PR4", a chassis
                # number, is not an IBAN next to the word "iban".) A value of the `tr_iban` shape is
                # `tr_iban`'s while that category is on (one finding, not two).
                if tr_iban_active and _TR_IBAN_SHAPE.fullmatch(value):
                    return
                unverified = TR_IBAN_UNVERIFIED
            else:
                return
            word = find_bounded_context_word(text, start, end, unverified["contextWords"], unverified.get("suffix", 0))
            if not word:
                if c.category_id in _IBAN_CATEGORIES and iban_claim_shape(value):
                    rejected_ibans.append((start, end))
                return
            confidence = unverified["score"]
            evidence += ["checksum failed", f'context word "{word}"']
        else:
            context_word = find_context_word(text, start, end, CONTEXT_WORDS.get(c.category_id)) if context_boost_enabled else None
            confidence = apply_context_boost(c.base_score, bool(context_word))
            if c.validate:
                evidence.append("checksum/format validated")
            if context_word:
                evidence.append(f'context word "{context_word}"')
        replacement = _redact_replacement(c.category_id) if action_mode == "redact" else _build_replacement(value, c.mask, c.category_id)
        raw.append({
            "category": c.category_id, "source": c.source, "severity": c.severity, "value": value,
            "start": start, "end": end, "label": c.label, "message": _format_message(c.label, locale),
            "action": action_mode, "block": action_mode == "block", "replacement": replacement,
            "confidence": confidence, "detector": "pattern", "evidence": evidence,
        })

    for c in builtins:
        pos = 0
        while pos is not None:
            resume = None
            for m in c.regex.finditer(text, pos):
                if c.value_group:
                    start, end = m.start(c.value_group), m.end(c.value_group)
                    if start == -1 or start == end:
                        continue
                    resume = push(c, m.group(c.value_group), start)
                else:
                    if m.start() == m.end():
                        continue
                    resume = push(c, m.group(0), m.start())
                if resume is not None:
                    break  # scan again from there: a second IBAN may follow the first
            pos = resume

    # Spelled-out digits ("tc sıfır sekiz iki beş üç dört beş dokuz yedi altı
    # dokuz") -- see spelled_digits.py's module docstring for why this is
    # front-tier only and what it fixes. `builtins_by_category` reuses the
    # SAME compiled category metadata (label/mask/base_score/severity) every
    # regex match above already used, so a spelled candidate looks identical
    # to a digit one except for its evidence.
    builtins_by_category = {c.category_id: c for c in builtins}
    active_category_ids = {c.category_id for c in builtins}
    for cand in find_spelled_digit_candidates(text, active_category_ids):
        c = builtins_by_category[cand["categoryId"]]
        replacement = (_redact_replacement(c.category_id) if action_mode == "redact"
                       else _build_replacement(cand["value"], c.mask, c.category_id))
        raw.append({
            "category": c.category_id, "source": c.source, "severity": c.severity, "value": cand["value"],
            "start": cand["start"], "end": cand["end"], "label": c.label, "message": _format_message(c.label, locale),
            "action": action_mode, "block": action_mode == "block", "replacement": replacement,
            # Tier A (validator passed): the category's own score and exactly
            # ['spelled digits']. Tiers B-D carry their own confidence and
            # evidence (see spelled_digits.py).
            "confidence": cand["confidence"] if "confidence" in cand
            else (apply_context_boost(c.base_score, True) if cand.get("contextBoost") else c.base_score),
            "detector": "pattern", "evidence": list(cand.get("evidence") or ["spelled digits"]),
        })

    if customs:
        max_input_chars = detection.get("maxCustomPatternInputChars", DEFAULT_MAX_INPUT_CHARS)
        if len(text) > max_input_chars:
            for c in customs:
                if c.custom:
                    skip(c.custom, f"input of {len(text)} characters is over the {max_input_chars} scan limit")
        else:
            budget_ms = detection.get("customPatternBudgetMs", DEFAULT_BUDGET_MS)
            deadline = time.monotonic() + budget_ms / 1000.0
            for c in customs:
                remaining_ms = (deadline - time.monotonic()) * 1000
                if remaining_ms <= 0:
                    if c.custom:
                        skip(c.custom, f"not run: the {budget_ms}ms scan budget was spent by earlier patterns")
                    continue
                matches, hit_cap, timed_out = exec_rule_bounded(c.regex, text, DEFAULT_MAX_MATCHES, remaining_ms)
                if timed_out:
                    if c.custom:
                        skip(c.custom, f"pattern did not finish within the {budget_ms}ms scan budget on {len(text)} characters -- it likely backtracks catastrophically")
                    continue
                for index, whole in matches:
                    push(c, whole, index)
                if hit_cap and c.custom:
                    skip(c.custom, f"stopped after {DEFAULT_MAX_MATCHES} matches")

    if rejected_ibans:
        raw = [f for f in raw if not (
            f["source"] == "builtin" and f["category"] not in _IBAN_CATEGORIES
            and any(s <= f["start"] and f["end"] <= e for s, e in rejected_ibans))]

    resolved = _resolve_overlaps(raw)
    min_confidence = detection.get("minConfidence")
    if not min_confidence or min_confidence <= 0:
        return resolved, rejected_ibans
    return [f for f in resolved if (f.get("confidence") if f.get("confidence") is not None else 1) >= min_confidence], rejected_ibans


def _in_rejected_iban(c: dict, rejected: list) -> bool:
    """Is this candidate (not an IBAN itself) wholly inside a rejected IBAN's span?"""
    return c["category"] not in _IBAN_CATEGORIES and any(s <= c["start"] and c["end"] <= e for s, e in rejected)


# ── Fusion (L1 + L2 + L3) ─────────────────────────────────────────────────

def _finding_to_candidate(f: dict) -> dict:
    return {"category": f["category"], "start": f["start"], "end": f["end"], "value": f["value"],
            "baseScore": f["confidence"] if f.get("confidence") is not None else 0.5, "detector": "pattern",
            "severity": f["severity"], "label": f["label"], "evidence": list(f.get("evidence") or [])}


def _candidate_to_finding(c: dict, locale: str, action_mode: str) -> dict:
    cat_def = PII_CATEGORIES_BY_ID.get(c["category"])
    mask = cat_def.mask if cat_def else MaskStrategy("fixed", replacement=f"[REDACTED_{c['category'].upper()}]")
    replacement = _redact_replacement(c["category"]) if action_mode == "redact" else _build_replacement(c["value"], mask, c["category"])
    return {
        "category": c["category"], "source": "builtin", "severity": c["severity"], "value": c["value"],
        "start": c["start"], "end": c["end"], "label": c["label"], "message": _format_message(c["label"], locale),
        "action": action_mode, "block": action_mode == "block", "replacement": replacement,
        "confidence": round(c["baseScore"], 3), "detector": c["detector"], "evidence": c["evidence"],
    }


def fuse_candidates(text: str, candidates: list[dict], min_confidence: float) -> list[dict]:
    """See `detector.js`'s `fuseCandidates` for the full design note (noisy-OR
    for same-category overlaps; containment-aware cross-category resolution
    so a short, very-confident dictionary hit doesn't silently replace a
    longer structural match it overlaps)."""
    if not candidates:
        return []

    by_category: dict[str, list[dict]] = {}
    for c in candidates:
        by_category.setdefault(c["category"], []).append(c)

    merged: list[dict] = []
    for lst in by_category.values():
        ordered = sorted(lst, key=lambda c: (c["start"], -(c["end"] - c["start"])))
        for c in ordered:
            last = merged[-1] if merged else None
            if last and last["category"] == c["category"] and c["start"] < last["end"]:
                last["baseScore"] = noisy_or([last["baseScore"], c["baseScore"]])
                last["start"] = min(last["start"], c["start"])
                last["end"] = max(last["end"], c["end"])
                last["value"] = text[last["start"] : last["end"]]
                last["evidence"] = last["evidence"] + c["evidence"]
                continue
            merged.append(dict(c))
    merged.sort(key=lambda c: c["start"])

    resolved: list[dict] = []
    for c in merged:
        last = resolved[-1] if resolved else None
        if last and c["start"] < last["end"]:
            last_contains_c = last["start"] <= c["start"] and last["end"] >= c["end"]
            c_contains_last = c["start"] <= last["start"] and c["end"] >= last["end"]
            if last_contains_c and (last["end"] - last["start"]) > (c["end"] - c["start"]):
                if c["baseScore"] > last["baseScore"] * 1.3:
                    resolved[-1] = c
                continue
            if c_contains_last and (c["end"] - c["start"]) > (last["end"] - last["start"]):
                if last["baseScore"] <= c["baseScore"] * 1.3:
                    resolved[-1] = c
                continue
            score_last = last["baseScore"] * 1000 + SEVERITY_WEIGHT[last["severity"]] * 10
            score_c = c["baseScore"] * 1000 + SEVERITY_WEIGHT[c["severity"]] * 10
            if score_c > score_last:
                resolved[-1] = c
            continue
        resolved.append(c)

    return [c for c in resolved if c["baseScore"] >= min_confidence]


def _drop_number_word_names(candidates: list[dict]) -> list[dict]:
    """A gazetteer or CNN PERSON/ORG/LOC span made only of number words
    ("Elli", "Yüz Yirmi") that overlaps a spelled-number finding is dropped
    before fusion, so it can neither beat nor split that finding."""
    spelled = [c for c in candidates if _has_spelled_digits_evidence(c)]
    if not spelled:
        return candidates
    return [c for c in candidates
            if not (c["category"] in NAME_CATEGORIES and not _has_spelled_digits_evidence(c)
                    and any(_ranges_overlap(c, s) for s in spelled)
                    and is_number_words_only(c["value"]))]


def _find_unvalidated_card_candidates(text: str, locale: str) -> list[dict]:
    """'pattern+ner-verified'-ONLY: a 13-19 digit, card-shaped number (issuer
    prefix 3/4/5/6/9792) that FAILS Luhn still becomes a ``creditCard``
    candidate, at a low base score, evidenced ``'luhn failed'`` rather than
    ``'checksum/format validated'`` -- so ``_has_checksum_evidence`` is false
    for it and it never gets ``checksumFloor``. Only a nearby context word
    (``boost()``, applied by the caller) or CNN agreement can carry it over
    ``minConfidence``.

    Why this exists only here, never in ``detect()`` itself or any other
    mode: card numbers in the CC0 benchmark are mostly SYNTHETIC and fail
    Luhn ("kart no 4960778169641853", "kart 5813779347234343") -- measured as
    0.043 (4/94) KART recall, because ``detect()``'s ``push()`` throws a
    Luhn-failing number away outright (``creditCard``'s ``validate`` IS
    ``validate_luhn``). Every other mode's output must stay byte-identical,
    so this candidate is generated inside ``detect_async``'s own
    ``'pattern+ner-verified'`` branch, never inside ``detect()``.

    Reuses the ``creditCard`` category's own regex SHAPE (grouped-or-plain
    13-19 digits) rather than a separate pattern, so a card-shaped run is
    recognised exactly the same way whether or not it happens to pass Luhn.
    """
    shape = PII_CATEGORIES_BY_ID["creditCard"].pattern
    label = category_label(PII_CATEGORIES_BY_ID["creditCard"], locale)
    out: list[dict] = []
    for m in shape.finditer(text):
        if m.start() == m.end():
            continue
        digits = re.sub(r"[^0-9]", "", m.group(0))
        if not re.match(r"(?:[3-6]|9792)", digits):
            continue
        if validate_luhn(m.group(0)):
            continue  # a real card -- detect() already reported it
        # Without Luhn the only evidence left is a card keyword; with none, a
        # barcode or serial number is all this shape is. Measured without the
        # guard: identifier-probe false positives 7.0 -> 12.1 per 100 negative
        # texts, 10 of the 11 new ones card-shaped serials/order numbers.
        if not find_context_word(text, m.start(), m.end(), CONTEXT_WORDS.get("creditCard")):
            continue
        out.append({
            "category": "creditCard", "start": m.start(), "end": m.end(), "value": m.group(0),
            "baseScore": 0.3, "detector": "pattern", "severity": "high", "label": label,
            "evidence": ["luhn failed"],
        })
    return out


async def detect_async(text: str, config: Optional[dict] = None, action_mode: str = "detect") -> dict:
    """The opt-in async pipeline. `mode: 'pattern'` (the default) is EXACTLY
    `detect()`'s own output -- see `detector.js`'s docstring for why that's
    the point.

    `mode: 'pattern+ner-verified'` flips L3's role from "another vote added
    to the noisy-OR" to "a judge asked whether L1/L2 already agree with it":
    every pattern/dictionary candidate whose category maps to a CNN type (see
    `CATEGORY_TO_CNN_TYPE`) gets its score pulled up or down by the CNN's
    agreement with that exact span, rather than only ever being reinforced.
    See `resolve_verify_options` for the knobs and README.md for the math.
    """
    config = config or {}
    detection = config.get("detection") or {}
    mode = detection.get("mode", "pattern")
    if mode == "pattern" or not text:
        return {"findings": detect(text, config, action_mode), "degraded": []}

    locale = config.get("locale", "en")
    min_confidence_set = detection.get("minConfidence") is not None
    min_confidence = detection["minConfidence"] if min_confidence_set else (0.4 if mode == "pattern+ner-verified" else 0)
    context_boost_enabled = detection.get("contextBoost") is not False
    degraded: list[str] = []

    pattern_config = dict(config)
    pattern_config["detection"] = {**detection, "minConfidence": 0}
    pattern_findings, rejected_ibans = _detect_core(text, pattern_config, action_mode)
    candidates = [_finding_to_candidate(f) for f in pattern_findings]

    def add(c: dict) -> None:
        # What `detect()` does for the regex front: nothing is reported from inside a
        # rejected IBAN's span, whichever tier found it (dictionary, NER, an
        # unvalidated card candidate).
        if not _in_rejected_iban(c, rejected_ibans):
            candidates.append(c)

    def boost(c: dict) -> dict:
        if not context_boost_enabled:
            return c
        context_word = find_context_word(text, c["start"], c["end"], CONTEXT_WORDS.get(c["category"]))
        if not context_word:
            return c
        c = dict(c)
        c["baseScore"] = apply_context_boost(c["baseScore"], True)
        c["evidence"] = c["evidence"] + [f'context word "{context_word}"']
        return c

    if mode in ("pattern+dictionary", "pattern+dictionary+ner", "pattern+ner-verified"):
        for c in scan_dictionary(text, config.get("languages")):
            add(boost(c))

    if mode == "pattern+dictionary+ner":
        from . import ner  # lazy: onnxruntime is an optional dependency

        ner_result = await ner.run_ner(text, detection.get("ner") or {})
        # This mode's contract is "NER adds names". A model that also tags
        # identifiers must not let a coarse `id`/`fin` span displace the regex's
        # checksum-validated `tc_kimlik`/`iban` finding here: measured, it cut ID
        # recall on a held-out identifier-probe set from 0.79 to 0.15.
        for c in ner_result["candidates"]:
            if c["category"] in NAME_CATEGORIES:
                add(boost(c))
        for note in ner_result["degraded"]:
            degraded.append(f"ner: {note['reason']}")

    if mode == "pattern+ner-verified":
        from . import ner  # lazy: onnxruntime is an optional dependency

        verify = resolve_verify_options(detection)

        # Unvalidated card candidates -- ONLY here, never in another mode
        # (see `_find_unvalidated_card_candidates`'s own docstring for why).
        # Added before `to_judge_idx` is built so they participate in CNN
        # judging like any other `creditCard` candidate.
        if any(c.id == "creditCard" for c in _pick_active_builtins(config)):
            for cand in _find_unvalidated_card_candidates(text, locale):
                add(boost(cand))

        to_judge_idx: list[int] = []
        spans_for_judge: list[dict] = []
        for idx, c in enumerate(candidates):
            typ = CATEGORY_TO_CNN_TYPE.get(c["category"])
            # A spelled-digit candidate (see spelled_digits.py) never goes to
            # the CNN judge: the model was never trained on spelled-out
            # numbers, so it has no basis to agree or disagree with one --
            # pass through unchanged, exactly like a category outside
            # CATEGORY_TO_CNN_TYPE.
            if typ and not _has_spelled_digits_evidence(c):
                to_judge_idx.append(idx)
                spans_for_judge.append({"start": c["start"], "end": c["end"], "type": typ})

        judged = await ner.score_spans(text, spans_for_judge, detection.get("ner") or {})
        for note in judged["degraded"]:
            degraded.append(f"ner-verify: {note['reason']}")

        if judged["modelsAvailable"]:
            # Pull each already-found candidate's score toward the CNN's
            # opinion of that exact span -- up when it agrees, down (never to
            # zero) when it doesn't. `agreement is None` means this model has
            # no B-/I- label for the type at all (today's 7-label model, for
            # every identifier type) -- passthrough unchanged rather than
            # penalise a candidate the model was never trained to judge.
            for i, idx in enumerate(to_judge_idx):
                agreement = judged["scores"][i]["agreement"]
                if agreement is None:
                    continue
                c = candidates[idx]
                floor_val = (verify["dictionaryFloor"] if c["detector"] == "dictionary"
                             else (verify["checksumFloor"] if _has_checksum_evidence(c) else verify["floor"]))
                # A category keyword right next to the match ("tel", "pasaport",
                # "plaka") is evidence the CNN cannot overrule on its own: in
                # comma-separated record dumps it read "Konak/İstanbul tel
                # 05064390859" as part of the address and vetoed a real phone
                # (CC0 benchmark TEL 0.93 -> 0.76, PASAPORT 1.00 -> 0.44).
                if c["detector"] != "dictionary" and _has_context_evidence(c):
                    floor_val = max(floor_val, verify["contextFloor"])
                if agreement >= 0.5:
                    new_score = noisy_or([c["baseScore"], verify["agreeWeight"] * agreement])
                else:
                    new_score = c["baseScore"] * (floor_val + (1 - floor_val) * (agreement / 0.5))
                c = dict(c)
                c["baseScore"] = new_score
                c["evidence"] = c["evidence"] + [f"ner-verify a={agreement:.2f}"]
                candidates[idx] = c

            # CNN spans from that SAME inference: PER/ORG/LOC are added
            # exactly as 'pattern+dictionary+ner' already does (fusion
            # resolves any overlap with a dictionary hit). An identifier type
            # (PHONE/EMAIL/ID/FIN) -- only possible once a 15-label model
            # ships -- is added, at a discount, ONLY where no pattern
            # candidate of that same coarse type already covers it: where one
            # does, that candidate was already pulled toward the CNN's
            # opinion above, and adding the raw span too would double-count
            # the same evidence.
            for s in judged["candidates"]:
                typ = CATEGORY_TO_CNN_TYPE.get(s["category"])
                is_identifier = typ in ("PHONE", "EMAIL", "ID", "FIN")
                if not is_identifier:
                    add(s)
                    continue
                # The regex front owns identifier existence and type wherever it
                # fired (it has the checksums); the CNN adds an identifier only
                # where no identifier candidate of ANY type overlaps.
                already_covered = any(
                    CATEGORY_TO_CNN_TYPE.get(c["category"]) in ("PHONE", "EMAIL", "ID", "FIN")
                    and _ranges_overlap(c, s) for c in candidates)
                if already_covered:
                    continue
                s = dict(s)
                # A number the regex front did not report has already failed
                # every format and checksum rule; the CNN alone read
                # checksum-invalid 11-digit TCKN shapes as phones at 0.96.
                # Emails have no checksum to fail, so they keep the lighter
                # discount (CC0 EMAIL 1.00 vs 0.96).
                w = verify["nerOnlyWeight"] if typ == "EMAIL" else verify["nerOnlyNumberWeight"]
                s["baseScore"] = s["baseScore"] * w
                s["evidence"] = s["evidence"] + [f"ner-only weight={w:.2f}"]
                add(s)

    candidates = _drop_number_word_names(candidates)
    fused = fuse_candidates(text, candidates, min_confidence)
    findings = sorted((_candidate_to_finding(c, locale, action_mode) for c in fused), key=lambda f: f["start"])
    return {"findings": findings, "degraded": degraded}


# ── Redaction / tokenization ──────────────────────────────────────────────

def apply_replacements(text: str, findings: list[dict]) -> str:
    if not findings:
        return text
    ordered = sorted(findings, key=lambda f: f["start"])
    out = []
    cursor = 0
    for f in ordered:
        if f["start"] < cursor:
            continue
        out.append(text[cursor : f["start"]])
        out.append(f["replacement"])
        cursor = f["end"]
    out.append(text[cursor:])
    return "".join(out)


def _token_prefix(category_id: str) -> str:
    cleaned = re.sub(r"[^A-Z0-9]+", "_", category_id.upper()).strip("_")
    return cleaned or "PII"


def tokenize(text: str, findings: list[dict]):
    """Replace each finding with a unique, reversible token (e.g. [EMAIL_1])
    and return a vault mapping token -> original value."""
    ordered = sorted(findings, key=lambda f: f["start"])
    token_by_key: dict[str, str] = {}
    counters: dict[str, int] = {}
    vault: dict[str, dict] = {}
    tokenized = []
    for f in ordered:
        key = f'{f["category"]}\u241f{f["value"]}'
        token = token_by_key.get(key)
        if not token:
            prefix = _token_prefix(f["category"])
            n = counters.get(prefix, 0) + 1
            counters[prefix] = n
            token = f"[{prefix}_{n}]"
            token_by_key[key] = token
            vault[token] = {"value": f["value"], "category": f["category"]}
        tf = dict(f)
        tf["action"] = "tokenize"
        tf["block"] = False
        tf["replacement"] = token
        tokenized.append(tf)
    return apply_replacements(text, tokenized), vault, tokenized


def detokenize(text: str, vault: Optional[dict]) -> str:
    """Restore original values from a vault. Tokens are replaced longest-first."""
    if not text or not vault:
        return text
    out = text
    for token in sorted(vault.keys(), key=len, reverse=True):
        if not token:
            continue
        out = out.replace(token, vault[token]["value"])
    return out


def builtin_category_ids() -> list[str]:
    return [c.id for c in PII_CATEGORIES]
