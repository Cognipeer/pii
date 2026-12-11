"""Spelled-number scanner for the front (regex) tier. Ported 1:1 from
``packages/js/src/spelledDigits.js`` -- keep the two in sync. The words, the
gate table, the guards and the tier constants are one shared file,
``data/spelled_numbers.json``, which both ports load.

Measured on the CC0 Turkish PII masking benchmark: call-centre / speech-to-
text style records spell numbers out as words --
"tc sıfır sekiz iki beş üç dört beş dokuz yedi altı dokuz",
"kimlik numaram altmış yedi elli dört ...", "IBAN TR sekiz bir bir ... ...",
even ALL-CAPS "KART NO ÜÇ BİR DOKUZ SIFIR" -- and no regex can see any of it.

The scanner finds a run of number tokens (units, tens words, ``yüz`` groups,
English words, literal numerals), reconstructs the digit string it spells, and
decides in tiers, with the trigger phrase to its left (the GATE) naming the
type:

* A  the validator passes (TCKN checksum, Luhn, IBAN mod-97, VKN checksum,
     Turkish phone shape). Gated or not; today's confidence.
* B  gated, canonical length, the validator fails: confidence 0.6, evidence
     ``spelled digits`` + ``unverified``.
* C  gated, wrong length, at least 8 digits: the gate's category, confidence
     0.45, evidence ``spelled digits`` + ``length mismatch``.
* D  ``TR`` marker, at least 10 digits and a truncation marker (``...``):
     ``iban``, confidence 0.5, evidence ``spelled digits`` + ``truncated``.
An ungated run is never accepted without a validator pass.

Deliberately front-tier (L1) only -- see ``detector.py``. Every candidate's
evidence STARTS with ``'spelled digits'``, which ``detect_async``'s
``'pattern+ner-verified'`` branch uses to skip the CNN judge: the model was
never trained on spelled-out numbers.

Folding is one explicit 1:1 ASCII fold (see ``_FOLD``); ``.lower()`` is never
called on content. Tokens use the same explicit character class in both
ports, never ``\\w`` / ``\\p{L}``, so Python and JS agree.
"""

from __future__ import annotations

import json
import re

from .categories import (
    validate_tc_kimlik, validate_luhn, validate_phone, validate_vkn, validate_iban, validate_iban_mod97,
)
from .confidence import find_context_word
from .context_words import CONTEXT_WORDS, _DATA_DIR

with open(_DATA_DIR / "spelled_numbers.json", encoding="utf-8") as _fh:
    _TABLE = json.load(_fh)

_LIMITS = _TABLE["limits"]
_TIERS = _TABLE["tiers"]
_RUN_SEPS = frozenset(_TABLE["separators"]["run"])
_GATE_SEPS = frozenset(_TABLE["separators"]["gate"])
_WS = " \t\n\r\f\u000b "
_W = _TABLE["words"]
_TR_UNIT = _W["tr_unit"]
_TR_TENS = _W["tr_tens"]
_TR_HUNDRED = frozenset(_W["tr_hundred"])
_THOUSAND = frozenset(_W["thousand"])
_EN_UNIT = _W["en_unit"]
_EN_TEEN = _W["en_teen"]
_EN_TENS = _W["en_tens"]
_EN_REPEAT = _W["en_repeat"]
_WEAK_ANCHORS = frozenset(_TABLE["weak_anchors"])
_RAW_COLLISIONS = _TABLE["raw_collisions"]
_GUARD_WORDS = frozenset(_TABLE["guards"]["words"])
_GUARD_SYMBOLS = frozenset(_TABLE["guards"]["symbols"])

_GATE_WINDOW = _LIMITS["gate_window"]
_MAX_FILLERS = _LIMITS["gate_max_filler_words"]
_SUFFIX_MIN_WORD = _LIMITS["gate_suffix_min_word_letters"]
_SUFFIX_MAX = _LIMITS["gate_suffix_max_letters"]

# Gate table: (type, trigger words) for every trigger; the words of a trigger
# are joined by one run of whitespace in the text.
_GATES = [(gtype, trig.split(" ")) for gtype, trigs in _TABLE["gates"].items() for trig in trigs]

# Token class: Turkish and ASCII letters plus U+0307 (a decomposed dotted
# capital I), or a run of ASCII digits. Identical in the JS port.
_TOKEN_LETTERS = "A-Za-zÇĞİÖŞÜçğıöşü̇"
_TOKEN_RE = re.compile("[" + _TOKEN_LETTERS + "]+|[0-9]+")
_ALNUM_EXTRA = "ÇĞİÖŞÜçğıöşü̇"

# The one explicit 1:1 fold, the table of ``categories._TR_ASCII_FOLD_MAP``;
# A-Z lower-case by ASCII arithmetic, everything else is unchanged.
_FOLD = {
    "İ": "i", "I": "i", "ı": "i", "i": "i", "Ş": "s", "ş": "s", "Ğ": "g", "ğ": "g",
    "Ü": "u", "ü": "u", "Ö": "o", "ö": "o", "Ç": "c", "ç": "c",
}
_COMBINING_DOT = "̇"


_FOLD_TABLE = {ord(k): v for k, v in _FOLD.items()}
_FOLD_TABLE.update({c: chr(c + 32) for c in range(ord("A"), ord("Z") + 1) if chr(c) not in _FOLD})
_FOLD_TABLE[ord(_COMBINING_DOT)] = None


def _fold(s: str) -> str:
    """ASCII fold of text. U+0307 (a combining dot from a decomposed İ) is
    dropped, so the decomposed and the precomposed capital fold alike."""
    return s.translate(_FOLD_TABLE)


def _is_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def _is_letter(ch: str) -> bool:
    """A letter of the token class (ASCII + Turkish + U+0307)."""
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ch in _ALNUM_EXTRA


def _is_alnum(ch: str) -> bool:
    return _is_digit(ch) or _is_letter(ch)


def _is_fold_letter(ch: str) -> bool:
    return "a" <= ch <= "z"


# ── tokens ──────────────────────────────────────────────────────────────

class _Token:
    __slots__ = ("start", "end", "raw", "folded", "kind", "value", "lang")

    def __init__(self, start, end, raw, folded, kind, value, lang):
        self.start = start
        self.end = end
        self.raw = raw
        self.folded = folded
        self.kind = kind    # 'D' numeral, 'U' unit, 'T' tens, 'N' English teen, 'H' yuz, 'K' bin, 'R' double/triple, None other word
        self.value = value  # D: the digit string; others: an int
        self.lang = lang    # 'tr' / 'en' / None


def _classify(raw: str, folded: str):
    """(kind, value, lang) of a number word, or None. Table keys are ASCII."""
    collisions = _RAW_COLLISIONS.get(folded)
    if collisions and any(c in raw for c in collisions):
        return None  # Turkish "ön" (front) is not the tens word "on"
    if folded in _TR_UNIT:
        return "U", _TR_UNIT[folded], "tr"
    if folded in _TR_TENS:
        return "T", _TR_TENS[folded], "tr"
    if folded in _TR_HUNDRED:
        return "H", 100, "tr"
    if folded in _THOUSAND:
        return "K", 1000, "tr"
    if folded in _EN_UNIT:
        return "U", _EN_UNIT[folded], "en"
    if folded in _EN_TEEN:
        return "N", _EN_TEEN[folded], "en"
    if folded in _EN_TENS:
        return "T", _EN_TENS[folded], "en"
    if folded in _EN_REPEAT:
        return "R", _EN_REPEAT[folded], "en"
    return None


def _tokenize(text: str) -> list[_Token]:
    tokens = []
    for m in _TOKEN_RE.finditer(text):
        raw = m.group(0)
        if _is_digit(raw[0]):
            tokens.append(_Token(m.start(), m.end(), raw, raw, "D", raw, None))
            continue
        folded = _fold(raw)
        hit = _classify(raw, folded)
        if hit:
            tokens.append(_Token(m.start(), m.end(), raw, folded, hit[0], hit[1], hit[2]))
        else:
            tokens.append(_Token(m.start(), m.end(), raw, folded, None, None, None))
    return tokens


def _gap_is(text: str, a: int, b: int, seps) -> bool:
    for i in range(a, b):
        if text[i] not in seps:
            return False
    return True


def _find_runs(text: str, tokens: list[_Token]) -> list[tuple[int, int]]:
    """Maximal runs of number tokens (token index ranges, inclusive) joined by
    whitespace, commas or hyphens only: a full stop or any other punctuation
    ends one."""
    runs = []
    i = 0
    n = len(tokens)
    while i < n:
        if tokens[i].kind is None:
            i += 1
            continue
        j = i
        while j + 1 < n and tokens[j + 1].kind is not None and _gap_is(text, tokens[j].end, tokens[j + 1].start, _RUN_SEPS):
            j += 1
        runs.append((i, j))
        i = j + 1
    return runs


# ── digit groups ────────────────────────────────────────────────────────

def _parse_groups(run: list[_Token]):
    """The digit groups a run spells, or ``None`` when it cannot be read.

    A unit is one digit (``sıfır`` is always ``0``); a tens word followed by a
    unit 1-9 is one 2-digit group (``yirmi beş`` = 25), alone it is T0
    (``kırk`` = 40); an English teen is its two digits; ``double``/``triple``
    repeat the next unit; ``[1-9] yüz [tens] [unit]`` is a 3-digit group;
    a numeral token is itself. The result is the concatenation of the groups,
    with no cardinal arithmetic across them.
    """
    out = []
    n = len(run)
    i = 0

    def unit_nonzero(k):
        return k < n and run[k].kind == "U" and run[k].value > 0

    while i < n:
        t = run[i]
        k = t.kind
        if k == "D":
            out.append(t.value)
            i += 1
        elif k == "U" and t.value > 0 and i + 1 < n and run[i + 1].kind == "H":
            val = t.value * 100
            i += 2
            if i < n and run[i].kind == "T":
                val += run[i].value
                i += 1
            if unit_nonzero(i):
                val += run[i].value
                i += 1
            out.append(str(val))
        elif k == "H":
            val = 100
            i += 1
            if i < n and run[i].kind == "T":
                val += run[i].value
                i += 1
            if unit_nonzero(i):
                val += run[i].value
                i += 1
            out.append(str(val))
        elif k == "R":
            if i + 1 < n and run[i + 1].kind == "U":
                out.append(str(run[i + 1].value) * t.value)
                i += 2
            else:
                return None
        elif k == "T":
            if unit_nonzero(i + 1):
                out.append(str(t.value + run[i + 1].value))
                i += 2
            else:
                out.append(str(t.value))
                i += 1
        elif k == "K":
            return None
        else:  # U, N
            out.append(str(t.value))
            i += 1
    return out


def _is_progression(groups: list[str]) -> bool:
    """Counting out loud or a placeholder: at least four groups that are all
    equal or all step by +1 or all by -1 ("bir iki üç dört ..."). A run of single
    digits may wrap around ("... sekiz dokuz sıfır"): the step is then taken
    modulo 10."""
    if len(groups) < _LIMITS["progression_min_groups"]:
        return False
    nums = []
    for g in groups:
        if len(g) > 9:
            return False
        nums.append(int(g))
    if all(x == nums[0] for x in nums):
        return True
    if all(len(g) == 1 for g in groups):
        asc = all((nums[i + 1] - nums[i]) % 10 == 1 for i in range(len(nums) - 1))
        desc = all((nums[i] - nums[i + 1]) % 10 == 1 for i in range(len(nums) - 1))
    else:
        asc = all(nums[i + 1] - nums[i] == 1 for i in range(len(nums) - 1))
        desc = all(nums[i] - nums[i + 1] == 1 for i in range(len(nums) - 1))
    return asc or desc


def _is_clock_or_year(groups: list[str]) -> bool:
    """Times and years read out as two-digit groups: at least four groups, an even
    number of them, every one of two digits, and each pair either two values up to
    59 (hour and minute: "on dört otuz" = 14:30, "twelve thirty fifteen forty
    five"; or minutes and seconds) or a year ("twenty twenty six" = 20 26,
    "nineteen eighty five" = 19 85). Nobody spells an identifier like that, and a
    validator that passes on such a run is chance."""
    if len(groups) < _LIMITS["progression_min_groups"] or len(groups) % 2 or any(len(g) != 2 for g in groups):
        return False
    nums = [int(g) for g in groups]
    top, years = _LIMITS["clock_max_group"], _LIMITS["year_first_groups"]
    return all((nums[i] <= top and nums[i + 1] <= top) or nums[i] in years
               for i in range(0, len(nums), 2))


# ── gate ────────────────────────────────────────────────────────────────

def _rest_is_fillers(w: str, q: int) -> bool:
    """After a trigger: only separators and at most two filler words made of
    letters. Anything else (a digit, ``.``, ``;``, ``!``, ``?``) breaks it."""
    n = len(w)
    fillers = 0
    i = q
    while i < n:
        c = w[i]
        if c in _GATE_SEPS:
            i += 1
        elif _is_fold_letter(c):
            while i < n and _is_fold_letter(w[i]):
                i += 1
            fillers += 1
            if fillers > _MAX_FILLERS:
                return False
        else:
            return False
    return True


def _find_gate(text: str, pos: int):
    """The trigger phrase left of ``pos`` that names the identifier type, or
    ``None``: a trigger, then at most two filler words and separators only, in
    a 44-character window. The trigger nearest the run wins (a longer one on a
    tie), so "vergi kimlik no" is a VKN gate, not a TCKN one. A word of four or
    more letters may take a suffix of up to four letters (kartım, ibanım)."""
    lo = max(0, pos - _GATE_WINDOW)
    w = _fold(text[lo:pos])
    n = len(w)
    best = None  # (end, start, type, trigger)
    for gtype, words in _GATES:
        first = words[0]
        p = w.find(first)
        while p != -1:
            if p > 0:
                left_ok = not _is_alnum(w[p - 1])
            else:
                left_ok = lo == 0 or not _is_alnum(text[lo - 1])
            if left_ok:
                q = p
                ok = True
                for wi, word in enumerate(words):
                    if wi > 0:
                        s = q
                        while q < n and w[q] in _WS:
                            q += 1
                        if q == s:
                            ok = False
                            break
                    if not w.startswith(word, q):
                        ok = False
                        break
                    q += len(word)
                if ok:
                    letters = sum(1 for c in words[-1] if _is_fold_letter(c))
                    if letters >= _SUFFIX_MIN_WORD:
                        k = 0
                        while k < _SUFFIX_MAX and q < n and _is_fold_letter(w[q]):
                            q += 1
                            k += 1
                    if (q >= n or not _is_alnum(w[q])) and _rest_is_fillers(w, q):
                        cand = (q, p, gtype, " ".join(words))
                        if best is None or cand[0] > best[0] or (cand[0] == best[0] and cand[1] < best[1]):
                            best = cand
            p = w.find(first, p + 1)
    if best is None:
        return None
    return {"type": best[2], "trigger": best[3]}


# ── guards ──────────────────────────────────────────────────────────────

def _neighbor_blocked(text: str, start: int, end: int, check_prev: bool, check_next: bool) -> bool:
    """A run directly followed or preceded by an age, money, time, year, floor
    or flat word (or a currency symbol), or by a product name, is a quantity."""
    n = len(text)
    if check_next:
        i = end
        while i < n and text[i] in _GATE_SEPS:
            i += 1
        if i < n:
            if text[i] in _GUARD_SYMBOLS:
                return True
            if _is_letter(text[i]):
                j = i
                while j < n and _is_letter(text[j]):
                    j += 1
                if _fold(text[i:j]) in _GUARD_WORDS:
                    return True
    if check_prev:
        i = start
        while i > 0 and text[i - 1] in _GATE_SEPS:
            i -= 1
        if i > 0:
            if text[i - 1] in _GUARD_SYMBOLS:
                return True
            if _is_letter(text[i - 1]):
                j = i
                while j > 0 and _is_letter(text[j - 1]):
                    j -= 1
                if _fold(text[j:i]) in _GUARD_WORDS:
                    return True
    return False


def _truncation_follows(text: str, end: int) -> bool:
    """``...`` (two or more dots), ``…``, ``**`` or ``xx`` within the six
    characters after the run, after at most one whitespace character."""
    n = len(text)
    limit = min(n, end + _LIMITS["truncation_lookahead"])
    i = end
    if i < limit and text[i] in _WS:
        i += 1
    if i >= limit:
        return False
    c = text[i]
    if c == "…":
        return True
    if i + 1 >= limit:
        return False
    d = text[i + 1]
    if c == "." and d == ".":
        return True
    if c == "*" and d == "*":
        return True
    return c in "xX" and d in "xX"


# ── phone ───────────────────────────────────────────────────────────────

_PHONE_SHAPE_RE = re.compile(r"(?:0|90|0090)[2-5][0-9]{9}")
_PHONE_WORDS = list(dict.fromkeys((CONTEXT_WORDS.get("tr_phone") or []) + (CONTEXT_WORDS.get("phone") or [])))


def _plausible_ungated_phone(text: str, start: int, end: int, digits: str) -> bool:
    """A phone has no checksum, and Turkish prose counts out loud. Without a
    gate a spelled run is a phone only in a Turkish national shape WITH its
    prefix (0, 90 or 0090, then a 2-5 area or mobile code and nine digits) or
    next to a phone keyword."""
    if _PHONE_SHAPE_RE.fullmatch(digits):
        return True
    return bool(find_context_word(text, start, end, _PHONE_WORDS))


# ── pre-check ───────────────────────────────────────────────────────────
#
# The scanner runs on every text, and almost no text holds a spelled number.
# ``_may_hold_run`` answers "could this text hold a run the scanner can turn into
# a finding?" without tokenizing. It may say yes for a text that yields nothing;
# it must never say no for one that does (a differential test checks that).
#
# A run the scanner looks at has at least ``min_number_words`` (2) number
# words (non-numeral tokens), and its tokens are consecutive: between two
# neighbouring words there are only run separators and numeral tokens. So the
# text must hold a number word, then only separators and digits, then another
# number word. That is all this tests (the weak anchors, ``bin`` and the other
# run rules are left to the scanner: dropping them keeps it simple and only
# costs a scan, never a finding).
#
# Why it never says no wrongly: after the fold (every token letter becomes
# ``a-z``, U+0307 is dropped, nothing else becomes ``a-z``) a whole token is a
# maximal ``[a-z]`` run, so the pair of real tokens matches the pattern: the
# first word is followed by a non-letter (``(?![a-z])``), the second is started
# by the separator / digit / non-letter before it and ended the same way. The
# first word has no left bound on purpose (a left-bound lookbehind would stop the
# regex engine from skipping to a possible first letter, about 2x slower): a word that
# ends another word ("telefon bir") is a false yes, which costs one scan. A
# text with fewer than two words cannot match. The word lists and the
# separators are the shared table's; with ``min_number_words`` below 2 the
# check is off.

def _trie_regex(words) -> str:
    """One regex alternation for ``words`` as a prefix tree (fast to run)."""
    root: dict = {}
    for word in words:
        node = root
        for ch in word:
            node = node.setdefault(ch, {})
        node[""] = {}

    def emit(node) -> str:
        branches = [re.escape(ch) + emit(sub) for ch, sub in sorted(node.items()) if ch != ""]
        body = branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")"
        if "" in node:
            return "(?:" + body + ")?" if branches else ""
        return body

    return "(?:" + emit(root) + ")"


def _build_precheck():
    all_words = sorted(set(_TR_UNIT) | set(_TR_TENS) | _TR_HUNDRED | _THOUSAND
                       | set(_EN_UNIT) | set(_EN_TEEN) | set(_EN_TENS) | set(_EN_REPEAT))
    assert all(re.fullmatch("[a-z]+", w) for w in all_words)
    # the ASCII separators; a non-ASCII one (U+00A0) is turned into a space by ``_fold_text``
    gap = "[" + "".join(re.escape(c) for c in sorted(_RUN_SEPS) if c.isascii()) + "0-9]*"
    word = _trie_regex(all_words) + "(?![a-z])"
    return re.compile((word + gap + word).encode("ascii"))


_PRECHECK_RE = _build_precheck()
# The fold of ``_fold`` for a whole text, in C-speed steps: ``str.replace`` for
# the non-ASCII letters (and U+0307, dropped) and for the non-ASCII separators
# (a space), then ASCII only: any other non-ASCII character becomes ``?`` (it is
# no letter, digit or separator either way) and ``A-Z`` becomes ``a-z`` through
# a byte table. No ``lower()``: it is not exact outside ASCII.
_FOLD_REPLACE = ([(k, v) for k, v in _FOLD.items() if ord(k) > 127] + [(_COMBINING_DOT, "")]
                 + [(c, " ") for c in sorted(_RUN_SEPS) if not c.isascii()])
_ASCII_LOWER = bytes.maketrans(bytes(range(ord("A"), ord("Z") + 1)), bytes(range(ord("a"), ord("z") + 1)))
_PAIR_RULE = _LIMITS["min_number_words"] >= 2


def _fold_text(text: str) -> bytes:
    """``_fold`` of a whole text as ASCII bytes (non-ASCII characters that fold
    to nothing become ``?``)."""
    if not text.isascii():
        for old, new in _FOLD_REPLACE:
            text = text.replace(old, new)
    return text.encode("ascii", "replace").translate(_ASCII_LOWER)


def _may_hold_run(text: str) -> bool:
    """False only when ``text`` cannot hold a run the scanner would look at (see
    the block comment above)."""
    if not _PAIR_RULE:
        return True
    return _PRECHECK_RE.search(_fold_text(text)) is not None


# ── the scanner ─────────────────────────────────────────────────────────

_RELEVANT = ("tc_kimlik", "creditCard", "tr_phone", "phone", "tr_iban", "iban", "tr_vkn")


def _is_tr_marker(tok: _Token, iban_gated: bool) -> bool:
    """The standalone token ``TR`` (or ``Tr``); a lower-case ``tr`` only
    after an ``iban`` trigger, since "tr" alone is also a word."""
    return tok.raw in ("TR", "Tr") or (iban_gated and tok.folded == "tr")


def find_spelled_digit_candidates(text: str, active_category_ids) -> list[dict]:
    """``active_category_ids`` is the set of category ids enabled for this scan
    (``detector.py`` derives it from the same ``_pick_active_builtins(config)``
    result it already computed) -- a category disabled in config, or filtered
    out by ``languages``, must not get a spelled-digit finding either.

    Returns candidates ``{"categoryId", "value", "start", "end"}`` plus, for
    tiers B-D, ``"confidence"`` and ``"evidence"``; a tier A candidate has
    neither and the caller uses the category's own score and
    ``['spelled digits']``. VKN tier A carries ``"contextBoost": True`` (the
    category's base score is only meaningful next to a context word, and the
    gate is one). Sorted by ``(start, end, categoryId)``, duplicates removed.
    """
    if not text:
        return []
    if not any(cid in active_category_ids for cid in _RELEVANT):
        return []
    if not _may_hold_run(text):
        return []
    return _scan(text, active_category_ids)


def _scan(text: str, active_category_ids) -> list[dict]:
    """The scan itself, without the pre-check. The differential test calls it
    directly; ``find_spelled_digit_candidates`` is its only other caller."""
    tokens = _tokenize(text)
    out: list[dict] = []
    seen = set()

    def emit(category_id, start, end, confidence=None, evidence=None, boost=False):
        if category_id not in active_category_ids:
            return
        key = (start, end, category_id)
        if key in seen:
            return
        seen.add(key)
        cand = {"categoryId": category_id, "value": text[start:end], "start": start, "end": end}
        if confidence is not None:
            cand["confidence"] = confidence
            cand["evidence"] = list(evidence)
        if boost:
            cand["contextBoost"] = True
        out.append(cand)

    unverified = _TIERS["unverified"]
    mismatch = _TIERS["length_mismatch"]
    truncated = _TIERS["truncated"]
    tier_c_min = _LIMITS["min_digits_gated_tier_c"]
    tier_c_max = _LIMITS["max_digits_gated_tier_c"]

    for a, b in _find_runs(text, tokens):
        run = tokens[a:b + 1]
        words = [t for t in run if t.kind != "D"]
        if len(words) < _LIMITS["min_number_words"] or len(run) > _LIMITS["max_run_tokens"]:
            continue
        if any(t.kind == "K" for t in words):
            continue  # bin: a cardinal number (money, year, quantity), not an identifier
        langs = {t.lang for t in words}
        if len(langs) > 1:
            continue  # Turkish and English words never form one number
        lang = next(iter(langs))
        if all(t.folded in _WEAK_ANCHORS for t in words):
            continue  # on / oh / one cannot anchor a run
        groups = _parse_groups(run)
        if groups is None:
            continue
        digits = "".join(groups)
        n_digits = len(digits)
        n_groups = len(groups)
        run_start = run[0].start
        run_end = run[-1].end
        has_hundred = any(t.kind == "H" for t in run)
        clock = _is_clock_or_year(groups)
        counting = _is_progression(groups)
        progression = counting or clock

        gate = _find_gate(text, run_start)

        # ── a TR marker: the IBAN tiers ──
        if a > 0 and not progression:
            prev = tokens[a - 1]
            if prev.kind is None and _gap_is(text, prev.end, run_start, _RUN_SEPS):
                gate_tr = _find_gate(text, prev.start)
                iban_gated = bool(gate_tr and gate_tr["type"] == "IBAN")
                if _is_tr_marker(prev, iban_gated):
                    span_start = prev.start
                    if validate_iban("TR" + digits):
                        if gate_tr or not _neighbor_blocked(text, span_start, run_end, True, True):
                            emit("tr_iban" if n_digits == 24 else "iban", span_start, run_end)
                            continue
                    elif n_digits == 24 and iban_gated:
                        if not _neighbor_blocked(text, span_start, run_end, False, True):
                            emit("tr_iban", span_start, run_end, unverified["confidence"], unverified["evidence"])
                            continue
                    elif n_digits >= _LIMITS["min_digits_truncated_iban"] and n_digits != 24 and _truncation_follows(text, run_end):
                        if not _neighbor_blocked(text, span_start, run_end, not gate_tr, True):
                            emit("iban", span_start, run_end, truncated["confidence"], truncated["evidence"])
                            continue
                    elif iban_gated and tier_c_min <= n_digits <= tier_c_max and n_digits != 24:
                        if not _neighbor_blocked(text, span_start, run_end, False, True):
                            emit("iban", span_start, run_end, mismatch["confidence"], mismatch["evidence"])
                            continue

        # ── gated: the trigger names the type ──
        if gate:
            gtype = gate["type"]
            if gtype == "PHONE":
                # a phone is validated by its digit count; a counted-out number
                # after "tel" stays a finding, as it always was. A list of times
                # or years is not a number.
                if not clock and validate_phone(digits):
                    emit("tr_phone" if lang == "tr" else "phone", run_start, run_end)
                continue
            if counting:
                continue
            if gtype == "TCKN":
                if lang != "tr":
                    continue
                category = "tc_kimlik"
                canonical = n_digits == 11
                tier_a = canonical and validate_tc_kimlik(digits)
            elif gtype == "CARD":
                category = "creditCard"
                canonical = 13 <= n_digits <= 19
                tier_a = canonical and validate_luhn(digits)
            elif gtype == "VKN":
                category = "tr_vkn"
                canonical = n_digits == 10
                tier_a = canonical and validate_vkn(digits)
            else:  # IBAN with no TR marker, or one that did not qualify
                canonical = n_digits == 24
                category = "tr_iban" if canonical else "iban"
                tier_a = canonical and validate_iban_mod97("TR" + digits)
            if tier_a:
                emit(category, run_start, run_end, boost=(category == "tr_vkn"))
            elif clock:
                continue  # times or years: no unverified tier for them
            elif _neighbor_blocked(text, run_start, run_end, False, True):
                continue
            elif canonical:
                emit(category, run_start, run_end, unverified["confidence"], unverified["evidence"])
            elif tier_c_min <= n_digits <= tier_c_max:
                emit(category, run_start, run_end, mismatch["confidence"], mismatch["evidence"])
            continue

        # ── ungated: a validator must pass ──
        if progression or has_hundred:
            continue
        if _neighbor_blocked(text, run_start, run_end, True, True):
            continue
        if lang == "tr" and n_digits == 11 and n_groups >= _LIMITS["min_groups_ungated_tckn"] and validate_tc_kimlik(digits):
            emit("tc_kimlik", run_start, run_end)
        if 13 <= n_digits <= 19 and n_groups >= _LIMITS["min_groups_ungated_card"] and validate_luhn(digits):
            emit("creditCard", run_start, run_end)
        if (7 <= n_digits <= 15 and n_groups >= _LIMITS["min_groups_ungated_phone"] and validate_phone(digits)
                and _plausible_ungated_phone(text, run_start, run_end, digits)):
            emit("tr_phone" if lang == "tr" else "phone", run_start, run_end)

    out.sort(key=lambda c: (c["start"], c["end"], c["categoryId"]))
    return out


# ── fusion helper (B5) ──────────────────────────────────────────────────

def is_number_words_only(text: str) -> bool:
    """True when ``text`` is made only of number words (no numeral, no other
    word). A CNN or gazetteer PERSON/ORG/LOC span like that ("Elli", "Yüz
    Bin") must never beat or split a spelled-number finding."""
    seen = False
    for tok in _tokenize(text):
        if tok.kind is None or tok.kind == "D":
            return False
        seen = True
    return seen
