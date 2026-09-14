"""Spelled-out digit normalisation for the front (regex) tier. Ported 1:1
from ``packages/js/src/spelledDigits.js`` -- keep the two in sync.

Measured on the CC0 Turkish PII masking benchmark: call-centre / speech-to-
text style records spell digits out as words --
"tc sıfır sekiz iki beş üç dört beş dokuz yedi altı dokuz",
"kart no dört iki yedi dokuz yedi bir dört iki sıfır altı sıfır",
"IBAN TR sekiz bir bir ...", even ALL-CAPS "KART NO ÜÇ BİR DOKUZ SIFIR" --
and no regex can see any of it. This cost TCKN 0.628 (81/129) and IBAN 0.612
(41/67) recall on that benchmark.

This module finds runs of consecutive digit-word tokens, reconstructs the
plain digit string they spell, and hands that string to the EXACT SAME
validators the digit-shaped categories already use (tc_kimlik's checksum,
Luhn, IBAN length, phone digit-count) -- a spelled-out number becomes a
candidate only when it would have been a real finding written as digits.

Deliberately front-tier (L1) only -- see ``detector.py``'s ``detect()``,
which is where this is called from. Every candidate's evidence is exactly
``'spelled digits'``, which ``detect_async``'s ``'pattern+ner-verified'``
branch uses to skip sending it to the CNN judge: the model was never trained
on spelled-out numbers and has no basis to agree or disagree with one, so it
passes through unchanged like any other category outside
``CATEGORY_TO_CNN_TYPE``.
"""

from __future__ import annotations

import re

from .categories import validate_tc_kimlik, validate_luhn, validate_phone, validate_iban_length
from .confidence import fold_general, find_context_word
from .context_words import CONTEXT_WORDS

# Turkish digit words, case-folded via `fold_general` (NOT a Turkish-locale
# fold -- see that function's docstring). That fold lower-cases 'İ' correctly
# but leaves a dotless 'ı' alone and turns ASCII 'I' into ASCII 'i': typed
# lowercase "sıfır"/"altı" fold to themselves (matched below with the actual
# diacritics), while ALL-CAPS "SIFIR"/"ALTI" fold to the ASCII "sifir"/
# "alti" -- which is also exactly how speech-to-text engines that drop
# Turkish diacritics entirely spell these five words. Both forms are listed
# so either case style is recognised; "bir/iki/yedi/sekiz/dokuz" have no
# diacritics and need no ASCII counterpart.
TR_DIGIT_WORDS = {
    "sıfır": "0", "sifir": "0",
    "bir": "1",
    "iki": "2",
    "üç": "3", "uc": "3",
    "dört": "4", "dort": "4",
    "beş": "5", "bes": "5",
    "altı": "6", "alti": "6",
    "yedi": "7",
    "sekiz": "8",
    "dokuz": "9",
}

# English spelled digits ride along on the same run scanner -- Turkish
# first (it is what the benchmark data actually looks like), English too.
EN_DIGIT_WORDS = {
    "zero": "0", "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

# The shortest identifier this front tier validates (phone: 7-15 digits)
# sets the floor; the longest (a spelled Turkish IBAN: "TR" + 24 digit
# words) sets the ceiling. Outside this range no category can possibly
# validate, so there is nothing to gain reconstructing the run at all.
MIN_RUN_WORDS = 7
MAX_RUN_WORDS = 32

# `[^\W\d_]+` is Python stdlib re's way of spelling "a run of Unicode
# letters" (word chars, minus digits, minus underscore) -- there is no
# `\p{L}` without the third-party `regex` package. Equivalent to the JS
# port's `\p{L}+`.
_WORD_LETTERS_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
# A run only continues across whitespace, commas or hyphens -- exactly what
# the task asks for. A full stop or any other punctuation ends it, so
# "... dokuz. Yeni cümle bir kere ..." never joins two unrelated sentences
# into one spelled number.
_SEPARATOR_RE = re.compile(r"^[\s,-]*$")


def _digit_for_token(folded: str):
    if folded in TR_DIGIT_WORDS:
        return TR_DIGIT_WORDS[folded], "tr"
    if folded in EN_DIGIT_WORDS:
        return EN_DIGIT_WORDS[folded], "en"
    return None, None


class _Token:
    __slots__ = ("start", "end", "folded", "digit", "lang")

    def __init__(self, start, end, folded, digit, lang):
        self.start = start
        self.end = end
        self.folded = folded
        self.digit = digit
        self.lang = lang


def _tokenize(text: str) -> list[_Token]:
    tokens = []
    for m in _WORD_LETTERS_RE.finditer(text):
        folded = fold_general(m.group(0))
        digit, lang = _digit_for_token(folded)
        tokens.append(_Token(m.start(), m.end(), folded, digit, lang))
    return tokens


def _is_run_separator(text: str, a_end: int, b_start: int) -> bool:
    return bool(_SEPARATOR_RE.match(text[a_end:b_start]))


class _Run:
    __slots__ = ("tokens", "tr_token")

    def __init__(self, tokens, tr_token):
        self.tokens = tokens
        self.tr_token = tr_token


def _find_runs(text: str, tokens: list[_Token]) -> list[_Run]:
    """Maximal runs of consecutive digit-word tokens, each optionally
    preceded by a standalone "TR" marker token (the spelled-out form of an
    IBAN's country code -- the literal two letters, not spelled digit by
    digit)."""
    runs = []
    i = 0
    n = len(tokens)
    while i < n:
        if tokens[i].digit is None:
            i += 1
            continue
        j = i
        while (j + 1 < n and tokens[j + 1].digit is not None
               and _is_run_separator(text, tokens[j].end, tokens[j + 1].start)):
            j += 1
        run_tokens = tokens[i:j + 1]
        if MIN_RUN_WORDS <= len(run_tokens) <= MAX_RUN_WORDS:
            prev = tokens[i - 1] if i > 0 else None
            has_tr_prefix = bool(prev) and prev.folded == "tr" and _is_run_separator(text, prev.end, run_tokens[0].start)
            runs.append(_Run(run_tokens, prev if has_tr_prefix else None))
        i = j + 1
    return runs


_PHONE_SHAPE_RE = re.compile(r"(?:0|90|0090)?[2-5]\d{9}")
_PHONE_WORDS = list(dict.fromkeys((CONTEXT_WORDS.get("tr_phone") or []) + (CONTEXT_WORDS.get("phone") or [])))


def _plausible_spelled_phone(text: str, start: int, end: int, digits: str) -> bool:
    """A phone has no checksum, and Turkish prose counts out loud: "bir iki üç
    dört beş altı yedi sekiz dokuz" came out as a tr_phone at 0.55 in every
    mode. A spelled run counts as a phone only in a Turkish national shape
    (optional 0/90/0090, then a 2-5 area or mobile code and nine digits) or
    next to a phone keyword."""
    if _PHONE_SHAPE_RE.fullmatch(digits):
        return True
    return bool(find_context_word(text, start, end, _PHONE_WORDS))


def find_spelled_digit_candidates(text: str, active_category_ids) -> list[dict]:
    """``active_category_ids`` is a set of category ids currently enabled for
    this scan (``detector.py`` derives it from the same
    ``_pick_active_builtins(config)`` result it already computed) -- a
    category disabled in config, or filtered out by ``languages``, must not
    get a spelled-digit finding either.

    Returns candidates shaped ``{"categoryId", "value", "start", "end"}``,
    already validated; the caller attaches label/mask/severity/confidence/
    evidence the same way it does for a regular pattern match.
    """
    if not text:
        return []
    relevant = ("tc_kimlik", "creditCard", "tr_phone", "phone", "tr_iban", "iban")
    if not any(cid in active_category_ids for cid in relevant):
        return []

    tokens = _tokenize(text)
    runs = _find_runs(text, tokens)
    out: list[dict] = []

    for run in runs:
        digits = "".join(t.digit for t in run.tokens)
        lang = run.tokens[0].lang
        run_start = run.tokens[0].start
        run_end = run.tokens[-1].end

        def emit(category_id, start, end):
            if category_id not in active_category_ids:
                return
            out.append({"categoryId": category_id, "value": text[start:end], "start": start, "end": end})

        if run.tr_token:
            # Exactly the Turkish IBAN's own shape (24 digits after "TR")
            # gets the specific category; tr_iban has no separate validator
            # (same as its digit-pattern form), so the length check IS the
            # validation. Any other length within the generic IBAN's 15-34
            # total-length window still counts as an (untyped) IBAN.
            start = run.tr_token.start
            if len(digits) == 24:
                emit("tr_iban", start, run_end)
            elif validate_iban_length(f"TR{digits}"):
                emit("iban", start, run_end)
            continue

        # tc_kimlik is a Turkish-only concept -- only consider it for a run
        # spelled in Turkish words.
        if lang == "tr" and len(digits) == 11 and validate_tc_kimlik(digits):
            emit("tc_kimlik", run_start, run_end)
        if 13 <= len(digits) <= 19 and validate_luhn(digits):
            emit("creditCard", run_start, run_end)
        if 7 <= len(digits) <= 15 and validate_phone(digits) and _plausible_spelled_phone(text, run_start, run_end, digits):
            emit("tr_phone" if lang == "tr" else "phone", run_start, run_end)

    return out
