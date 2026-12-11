"""Built-in PII categories: pattern (regex), checksum validator, base
confidence, mask strategy, i18n labels.

Ported 1:1 from ``packages/js/src/categories.js`` -- keep the two in sync;
``tests/parity/`` checks they produce identical findings on the same
fixtures. See that file's docstring for what ``baseScore`` means.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Optional


# ── One regex dialect for both ports ────────────────────────────────────

#: Letters the built-in patterns treat as part of a word, next to ``[A-Za-z0-9_]``.
#: A Turkish letter beside a digit or an ASCII letter does not open a word boundary
#: ("ÇALIŞMAKTADIR" is one word, "ğ4111111111111111" is not a card number).
#: Identical in ``categories.js``.
WORD_CLASS_BODY = "A-Za-z0-9_ÇĞİÖŞÜçğıöşü"

#: The white space of JavaScript's ``\s`` (ECMAScript WhiteSpace + LineTerminator),
#: spelled out, because Python's ``\s`` is a different set: it also matches
#: U+001C-U+001F and U+0085 and misses U+FEFF. Identical in ``categories.js``,
#: where it is also what ``\s`` and ``String.prototype.trim`` match.
WS_CHARS = ("\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
            "\u2028\u2029\u202f\u205f\u3000\ufeff")
_WS_CLASS_BODY = r"\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
_WB = (r"(?:(?<=[" + WORD_CLASS_BODY + r"])(?![" + WORD_CLASS_BODY + r"])"
       r"|(?<![" + WORD_CLASS_BODY + r"])(?=[" + WORD_CLASS_BODY + r"]))")


_WORD_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_ÇĞİÖŞÜçğıöşü")
#: What a character class is probed against to decide it holds word characters only.
_NON_WORD_PROBE = [chr(c) for c in range(0x3100) if chr(c) not in _WORD_CHARS]
_START_WORD = "(?<![" + WORD_CLASS_BODY + "])"


def _class_end(src: str, j: int) -> int:
    """Index of the ``]`` that closes the character class opened at ``src[j]``."""
    k = j + 1
    while k < len(src):
        if src[k] == "\\":
            k += 2
            continue
        if src[k] == "]":
            return k
        k += 1
    return -1


def _is_required(src: str, k: int) -> bool:
    """Does the token that ends at ``k`` have to match at least once?"""
    if k >= len(src):
        return True
    ch = src[k]
    if ch in "?*":
        return False
    if ch == "{":
        m = re.match(r"\{(\d+)", src[k:])
        return bool(m) and int(m.group(1)) > 0
    return True


def _first_is_word(src: str, j: int) -> bool:
    """True when every way the pattern text from ``src[j]`` can start consumes a
    word character first (a digit, a letter, ``_`` or a Turkish letter). Conservative:
    anything it cannot read says False. It lets ``ascii_pattern`` write a leading
    ``\\b`` as the single look-behind ``(?<![word])``, which is the same test and
    much cheaper at every start position."""
    n = len(src)
    if j >= n:
        return False
    c = src[j]
    if src.startswith("(?:", j):
        depth = 1
        k = j + 3
        starts = [k]
        in_class = False
        while k < n and depth > 0:
            ch = src[k]
            if ch == "\\":
                k += 2
                continue
            if in_class:
                in_class = ch != "]"
            elif ch == "[":
                in_class = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            elif ch == "|" and depth == 1:
                starts.append(k + 1)
            k += 1
        if depth != 0 or not _is_required(src, k + 1):
            return False
        return all(_first_is_word(src, st) for st in starts)
    if c == "\\":
        if j + 1 >= n or src[j + 1] not in "dw":
            return False
        return _is_required(src, j + 2)
    if c == "[":
        end = _class_end(src, j)
        if end == -1 or src[j + 1:j + 2] == "^":
            return False
        try:
            rx = re.compile(ascii_pattern(src[j:end + 1], _fast=False))
        except (re.error, ValueError):
            return False
        if any(rx.fullmatch(ch) for ch in _NON_WORD_PROBE):
            return False
        return _is_required(src, end + 1)
    if c in "()|?*+{}.^$":
        return False
    return c in _WORD_CHARS and _is_required(src, j + 1)


def _top_level_alternatives(src: str) -> list:
    """``src`` split at its top-level ``|`` (not inside a class or a group, not escaped)."""
    parts, depth, in_class, start, i = [], 0, False, 0, 0
    while i < len(src):
        ch = src[i]
        if ch == "\\":
            i += 2
            continue
        if in_class:
            in_class = ch != "]"
        elif ch == "[":
            in_class = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "|" and depth == 0:
            parts.append(src[start:i])
            start = i + 1
        i += 1
    parts.append(src[start:])
    return parts


def _hoist_boundaries(src: str) -> str:
    """When every top-level alternative of ``src`` starts with ``\\b`` and a word character,
    write the one boundary in front of the group: ``\\b(?:A|B|C)``. The same matches (the
    alternatives keep their order), and the boundary is tested once at a position, not once
    per alternative."""
    alts = _top_level_alternatives(src)
    if len(alts) > 1 and all(a.startswith("\\b") and _first_is_word(a, 2) for a in alts):
        return "\\b(?:" + "|".join(a[2:] for a in alts) + ")"
    return src


_NON_WORD_STRING = "".join(_NON_WORD_PROBE)
#: ``\b`` that follows a word character is the look-ahead alone: see ``_boundaries_after_word``.
_END_WORD = "(?![" + WORD_CLASS_BODY + "])"
_ESCAPES_THAT_CONSUME = frozenset("dwsDWS")


def _boundaries_after_word(src: str, flags: int = 0) -> frozenset:
    """Indexes of the ``\\b`` in ``src`` that certainly follow a word character, whichever
    way the pattern text before them matched: the last thing consumed is a word character
    (a digit or word class, a literal letter, a group of them, a required repeat of
    those). There the boundary only has to look ahead: ``(?![word])``, the same test as
    the full boundary and one assertion instead of three or four, which matters when the
    engine backtracks into it (the generic IBAN pattern, over a long run of letters and
    digits). Conservative: anything it cannot read (a look-around, a back-reference, an
    unknown escape, an unbalanced bracket) says "none" for the whole pattern. ``flags`` are
    the ones the pattern is compiled with: under ``IGNORECASE`` a class of letters also
    holds the Kelvin sign and the long s, which are not word characters here."""
    n = len(src)
    found: set = set()
    class_cache: dict = {}

    def class_is_word(cls: str) -> bool:
        if cls not in class_cache:
            if cls[1:2] == "^":
                class_cache[cls] = False
            else:
                try:
                    rx = re.compile(ascii_pattern(cls, _fast=False), flags)
                    class_cache[cls] = rx.search(_NON_WORD_STRING) is None
                except (re.error, ValueError):
                    class_cache[cls] = False
        return class_cache[cls]

    def literal_is_word(ch: str) -> bool:
        return ch in _WORD_CHARS and re.compile(re.escape(ch), flags).search(_NON_WORD_STRING) is None

    class Unreadable(Exception):
        pass

    def parse(i: int, before: bool):
        """Alternatives from ``i`` up to a ``)`` or the end, for a group that follows text
        whose last character is certainly a word character (``before``) or not:
        (index, every alternative ends in a word character). An alternative that
        consumes nothing leaves what was before it."""
        results = []
        guar = before  # the last thing consumed on this path is certainly a word character
        while i < n:
            ch = src[i]
            if ch == ")":
                break
            if ch == "|":
                results.append(guar)
                guar = before
                i += 1
                continue
            if ch == "\\":
                if i + 1 >= n:
                    raise Unreadable
                nxt = src[i + 1]
                i += 2
                if nxt == "b":
                    if guar:
                        found.add(i - 2)
                    continue
                if nxt in _ESCAPES_THAT_CONSUME:
                    atom = nxt in "dw"
                elif nxt.isalnum():
                    raise Unreadable
                else:
                    atom = False
            elif ch == "[":
                end = _class_end(src, i)
                if end == -1:
                    raise Unreadable
                atom = class_is_word(src[i:end + 1])
                i = end + 1
            elif ch == "(":
                if not src.startswith("(?:", i):
                    raise Unreadable
                i, atom = parse(i + 3, guar)
                if i >= n or src[i] != ")":
                    raise Unreadable
                i += 1
            elif ch in "?*+{}^$":
                raise Unreadable
            elif ch == ".":
                atom = False
                i += 1
            else:
                atom = literal_is_word(ch)
                i += 1
            optional = False
            if i < n and src[i] in "?*+{":
                q = src[i]
                if q == "{":
                    m = re.match(r"\{(\d+)(?:,\d*)?\}", src[i:])
                    if not m:
                        raise Unreadable
                    optional = int(m.group(1)) == 0
                    i += m.end()
                else:
                    optional = q in "?*"
                    i += 1
                if i < n and src[i] in "?+":  # lazy / possessive
                    i += 1
            guar = (guar and atom) if optional else atom
        results.append(guar)
        return i, all(results)

    try:
        end, _ = parse(0, False)
        if end != n:
            raise Unreadable
    except Unreadable:
        return frozenset()
    return frozenset(found)


def ascii_pattern(src: str, _fast: bool = True, _flags: int = 0) -> str:
    """Make a built-in regex source mean the same in Python as in JavaScript.

    ``\\d``, ``\\D``, ``\\w`` and ``\\W`` are ASCII only (in Python they are Unicode-
    aware: fullwidth and Arabic-Indic digits match ``\\d``). ``\\s`` and ``\\S`` are
    the explicit white space set of JavaScript (``WS_CHARS``). ``\\b`` becomes an
    explicit boundary between a word character (``WORD_CLASS_BODY``) and anything
    else, so a Turkish letter is a letter in both ports. The built-in patterns are
    written once, JS-style, and run through this (``categories.js`` has the same
    rewrite for ``\\b``; its ``\\d``, ``\\w`` and ``\\s`` already are these sets).

    A ``\\b`` that starts the pattern (or a top-level alternative) and is followed
    by a word character is written as the look-behind alone: same meaning, and it
    runs at every start position of every scan, so it is the one place where the
    full boundary costs measurable time. A pattern whose every top-level alternative
    starts that way gets the boundary once, in front of the group of alternatives
    (``_hoist_boundaries``). ``_fast=False`` always writes the full form, one boundary
    per alternative (the tests compare the two).

    Custom (user) patterns are NOT rewritten: they follow each engine's own regex
    semantics. Raises on a negated shorthand inside a character class, which has
    no explicit spelling.
    """
    after_word: frozenset = frozenset()
    if _fast:
        src = _hoist_boundaries(src)
        after_word = _boundaries_after_word(src, _flags)
    out: list[str] = []
    in_class = False
    depth = 0
    i = 0
    while i < len(src):
        ch = src[i]
        if ch == "\\" and i + 1 < len(src):
            nxt = src[i + 1]
            if nxt == "d":
                out.append("0-9" if in_class else "[0-9]")
            elif nxt == "w":
                out.append("A-Za-z0-9_" if in_class else "[A-Za-z0-9_]")
            elif nxt == "s":
                out.append(_WS_CLASS_BODY if in_class else "[" + _WS_CLASS_BODY + "]")
            elif nxt in "DWS":
                if in_class:
                    raise ValueError(f"cannot make \\{nxt} inside a character class explicit: {src!r}")
                out.append({"D": "[^0-9]", "W": "[^A-Za-z0-9_]", "S": "[^" + _WS_CLASS_BODY + "]"}[nxt])
            elif nxt == "b" and not in_class:
                leading = i == 0 or (depth == 0 and src[i - 1] == "|" and not src[:i - 1].endswith("\\"))
                if _fast and leading and _first_is_word(src, i + 2):
                    out.append(_START_WORD)
                elif i in after_word:
                    out.append(_END_WORD)
                else:
                    out.append(_WB)
            else:
                out.append(ch + nxt)
            i += 2
            continue
        if in_class:
            if ch == "]":
                in_class = False
        elif ch == "[":
            in_class = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        out.append(ch)
        i += 1
    return "".join(out)


def strip_ws(value: str) -> str:
    """``str.strip`` with the JavaScript white space set (``String.prototype.trim``)."""
    return value.strip(WS_CHARS)


_PHONE_DATE_DMY = re.compile(ascii_pattern(r"\s*\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\s*"))
_PHONE_DATE_ISO = re.compile(ascii_pattern(r"\s*\d{4}[./-]\d{1,2}[./-]\d{1,2}\s*"))
_IBAN_GROUP_SEP = re.compile(ascii_pattern(r"[\s-]"))


# ── Validators ──────────────────────────────────────────────────────────

def validate_phone(value: str) -> bool:
    digits = re.sub(r"[^0-9]", "", value)
    if not 7 <= len(digits) <= 15:
        return False
    # A phone number never has three dots. Without this, the deliberately loose
    # phone pattern swallows every IPv4 address ("10.35.239.107"), and because
    # `phone` outranks `ipAddress` on severity the IP finding is then discarded
    # -- measured as 0/69 IP recall on the external Turkish PII benchmark
    # before this guard existed.
    # Only IP-SHAPED dotted values though: "0552.832.01.90" is a Turkish mobile
    # written with dots, and the blanket three-dots rule was dropping it.
    # A bare 11-digit run starting 2-9 is deliberately NOT rejected here. An
    # earlier guard did reject it as "the shape of a checksum-invalid TCKN",
    # but it also dropped real PII of the same shape. Measured on nym-pii, it
    # missed 68.8% of 11-digit phone numbers written without a trunk 0 and
    # 83.1% of 11-digit government IDs, and a mistyped TCKN went through a
    # guardrail with no finding at all. Such a run is a `phone` finding again,
    # unless `tc_kimlik` claims it first (see `TC_UNVERIFIED`).
    groups = strip_ws(value).split(".")
    if (len(groups) >= 4 and all(re.fullmatch(r"[0-9]{1,3}", g) for g in groups)
            and (len(groups) > 4 or all(int(g) <= 255 for g in groups))):
        return False
    # ...nor is a date a phone number. "26.05.1953" satisfies the loose digit
    # pattern, and because `phone` outranks `birthDate` on severity the date
    # finding was being discarded -- measured on the external Turkish PII
    # benchmark, where dotted birth dates were reported as phone numbers.
    if _PHONE_DATE_DMY.fullmatch(value):
        return False
    # ISO order too: "INV-2024-11-08" left "2024-11-08" as a phone, measured on
    # a held-out identifier-probe set (6 of the date false positives).
    return not _PHONE_DATE_ISO.fullmatch(value)


def validate_iban_length(value: str) -> bool:
    """An IBAN is 15-34 characters once its grouping spaces/dashes are removed."""
    compact = _IBAN_GROUP_SEP.sub("", value)
    return 15 <= len(compact) <= 34


def validate_iban_mod97(value: str) -> bool:
    """ISO 13616 check: move the first four characters to the end, read letters
    as numbers (A=10 .. Z=35), and the integer must be 1 modulo 97. Grouping
    spaces and dashes are ignored; anything but ASCII letters and digits fails.
    """
    compact = _IBAN_GROUP_SEP.sub("", value)
    if len(compact) < 5 or not re.fullmatch(r"[0-9A-Za-z]+", compact):
        return False
    remainder = 0
    for ch in compact[4:] + compact[:4]:
        n = ord(ch) - 48 if ch <= "9" else ord(ch.upper()) - 55
        remainder = (remainder * (10 if n < 10 else 100) + n) % 97
    return remainder == 1


def validate_iban(value: str) -> bool:
    """The generic ``iban`` category: a plausible length AND the mod-97 check."""
    return validate_iban_length(value) and validate_iban_mod97(value)


#: The length an IBAN has in each country that issues them (the SWIFT IBAN
#: registry), grouping spaces and dashes not counted. Identical table in
#: ``categories.js``; the shared fixture ``tests/parity/tr_id_fixtures.json`` pins
#: both. Used only to tell a mistyped IBAN (right country, right length, failing
#: check digits) from a code that merely begins like one: see ``iban_registry_shape``.
IBAN_LENGTHS = {
    "AD": 24, "AE": 23, "AL": 28, "AT": 20, "AZ": 28, "BA": 20, "BE": 16, "BG": 22, "BH": 22, "BI": 27,
    "BR": 29, "BY": 28, "CH": 21, "CR": 22, "CY": 28, "CZ": 24, "DE": 22, "DJ": 27, "DK": 18, "DO": 28,
    "EE": 20, "EG": 29, "ES": 24, "FI": 18, "FK": 18, "FO": 18, "FR": 27, "GB": 22, "GE": 22, "GI": 23,
    "GL": 18, "GR": 27, "GT": 28, "HN": 28, "HR": 21, "HU": 28, "IE": 22, "IL": 23, "IQ": 23, "IS": 26,
    "IT": 27, "JO": 30, "KW": 30, "KZ": 20, "LB": 28, "LC": 32, "LI": 21, "LT": 20, "LU": 20, "LV": 21,
    "LY": 25, "MC": 27, "MD": 24, "ME": 22, "MK": 19, "MN": 20, "MR": 27, "MT": 31, "MU": 30, "NI": 28,
    "NL": 18, "NO": 15, "OM": 23, "PK": 24, "PL": 28, "PS": 29, "PT": 25, "QA": 29, "RO": 24, "RS": 22,
    "RU": 33, "SA": 24, "SC": 31, "SD": 18, "SE": 24, "SI": 19, "SK": 24, "SM": 27, "SO": 23, "ST": 25,
    "SV": 28, "TL": 23, "TN": 24, "TR": 26, "UA": 29, "VA": 22, "VG": 24, "XK": 20, "YE": 30,
}


def iban_registry_shape(value: str) -> bool:
    """Is this the length an IBAN of its own country has? Case-sensitive on the
    country code, like the ISO check beside it. Says nothing about the check digits."""
    compact = _IBAN_GROUP_SEP.sub("", value)
    return IBAN_LENGTHS.get(compact[:2]) == len(compact)


def iban_near_registry_shape(value: str) -> bool:
    """The length of an IBAN of its own country, give or take one character: the
    commonest typo of an IBAN is a character lost or doubled, and such a value is
    still an IBAN that someone mistyped. Same country-code rule as ``iban_registry_shape``."""
    compact = _IBAN_GROUP_SEP.sub("", value)
    want = IBAN_LENGTHS.get(compact[:2])
    return want is not None and abs(len(compact) - want) <= 1


def iban_claim_shape(value: str) -> bool:
    """May a failed IBAN-shaped value claim its span from every other category? It
    must be near the registry length (``iban_near_registry_shape``) AND look like an
    IBAN's account part: after the four-character header, every space/dash-separated
    group holds a digit, except for at most one all-letter group of exactly four letters
    (a bank code: "NWBK", "RABO"); a value with no separator needs more digits than
    letters. "NO12 AHMET YILMAZ" or "SE12 JOHN SMITH 0532 123 45 67" have the length of
    a Norwegian or a Swedish IBAN and are a name, not an account: they claim nothing."""
    if not iban_near_registry_shape(value):
        return False
    groups = [g for g in _IBAN_GROUP_SEP.split(value[4:]) if g]
    if not groups:
        return False
    if len(groups) == 1:
        digits = sum(1 for ch in groups[0] if "0" <= ch <= "9")
        return digits * 2 > len(groups[0])
    bank_codes = 0
    for g in groups:
        if any("0" <= ch <= "9" for ch in g):
            continue
        if len(g) == 4 and all(("A" <= ch <= "Z") or ("a" <= ch <= "z") for ch in g):
            bank_codes += 1
            if bank_codes > 1:
                return False
            continue
        return False
    return True


# `tr_iban` has the exact shape (TR + 24 digits) but its mod-97 check fails: a
# mistyped or synthetic IBAN. It is still reported, at a low confidence, but only
# next to the word "iban" -- otherwise any 26-character TR-prefixed number would be
# a finding. Mirrors `TC_UNVERIFIED`. The generic `iban` category still drops a
# value whose LENGTH is wrong outright (a 17-character chassis number has the
# generic shape).
#
# The word "iban" takes a Turkish suffix of up to four letters ("ibanım", "ibanımız",
# "ibanı"): see the ``suffix`` argument of ``find_bounded_context_word``.
#
# The generic ``iban`` category uses the same tier (see ``detector.py``): a value of a
# plausible length whose mod-97 check fails is kept at this score next to the word
# "iban", and dropped, together with what lies inside its span, without it. A value
# of the ``tr_iban`` shape is left to ``tr_iban``.
TR_IBAN_UNVERIFIED = {
    "score": 0.6,
    "contextWords": ["iban"],
    "suffix": 4,
}

#: The ``tr_iban`` shape: TR + 24 digits, a space or dash allowed between groups.
#: ``detector.py`` also uses it as a whole-value test: ``apiKey`` does not claim a
#: dashed Turkish IBAN (32 characters, the length of an ``apiKey``), and the
#: generic ``iban`` leaves such a value to ``tr_iban``.
TR_IBAN_PATTERN = r"\bTR\d{2}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{2}\b"


def validate_ipv4(value: str) -> bool:
    """Reject 999.999.999.999 and friends: every octet must be 0-255."""
    parts = value.split(".")
    if len(parts) != 4:
        return False
    for p in parts:
        # `str.isdigit()` is also True for fullwidth and Arabic-Indic digits: ASCII only.
        if not re.fullmatch(r"[0-9]{1,3}", p) or int(p) > 255:
            return False
    return True


def validate_luhn(value: str) -> bool:
    digits = re.sub(r"[^0-9]", "", value)
    if not (13 <= len(digits) <= 19):
        return False
    total = 0
    alternate = False
    for ch in reversed(digits):
        n = int(ch)
        if alternate:
            n *= 2
            if n > 9:
                n -= 9
        total += n
        alternate = not alternate
    return total % 10 == 0


def validate_tc_kimlik(value: str) -> bool:
    """Turkish national ID (TC Kimlik No).

    1) 11 digits, first digit != 0
    2) (sum of digits 1,3,5,7,9 x 7) - (sum of digits 2,4,6,8) == digit10 (mod 10)
    3) sum of digits 1..10 == digit11 (mod 10)
    """
    d = re.sub(r"[^0-9]", "", value)
    if len(d) != 11 or d[0] == "0":
        return False
    n = [int(c) for c in d]
    odd_sum = n[0] + n[2] + n[4] + n[6] + n[8]
    even_sum = n[1] + n[3] + n[5] + n[7]
    c10 = (odd_sum * 7 - even_sum) % 10
    if (c10 + 10) % 10 != n[9]:
        return False
    return sum(n[0:10]) % 10 == n[10]


# A bare 11-digit run that FAILS `validate_tc_kimlik` is still reported as
# `tc_kimlik` when a TC context word sits within `CONTEXT_WINDOW` of it ("TC
# numaram 22345678901"). It gets a medium score and the evidence 'checksum
# failed', so it never earns `checksumFloor`. A mistyped or test TCKN is still
# a TCKN to the person who wrote it. Without a context word nothing is claimed
# here, and `phone` picks the run up instead.
#
# Only the bare form: grouped 11-digit runs that fail the checksum are IPv4
# addresses and account-number fragments on the external Turkish PII
# benchmark ("115.93.253.254", "9478-5727128-953").
#
# The words are matched on a word boundary, unlike `find_context_word`'s
# substring match, because "tc" alone is a substring of "etc" and "tcp".
TC_UNVERIFIED = {
    "shape": re.compile(r"[1-9][0-9]{10}"),
    "score": 0.6,
    "contextWords": ["tc", "t.c.", "tckn", "tc kimlik", "tc no", "kimlik no", "kimlik numara",
                     "vatandaşlık no", "vatandaslik no", "nüfus cüzdanı", "nufus cuzdani"],
}


def validate_vkn(value: str) -> bool:
    """Turkish VKN (Vergi Kimlik Numarasi) checksum, the GIB algorithm: for the
    first nine digits ``tmp = (d[i] + 9 - i) % 10``; a zero ``tmp`` adds 0, any
    other ``tmp`` adds ``(tmp * 2**(9-i)) % 9`` with 0 read as 9; the tenth
    digit is ``(10 - sum % 10) % 10``. Checked against python-stdnum's
    ``tr/vkn.py`` doctest vector (4540536920) and an independent reference in
    the test suites.
    """
    d = re.sub(r"[^0-9]", "", value)
    if len(d) != 10:
        return False
    digits = [int(c) for c in d]
    total = 0
    for i in range(9):
        tmp = (digits[i] + (9 - i)) % 10
        if tmp != 0:
            v = (tmp * (2 ** (9 - i))) % 9
            total += 9 if v == 0 else v
    check = (10 - (total % 10)) % 10
    return check == digits[9]


# ── SWIFT/BIC gate and crypto wallet shape ──────────────────────────────

#: ISO 3166-1 alpha-2 codes (249 officially assigned). Positions 5-6 of a BIC are
#: the bank's country code. Identical list in ``categories.js``; the shared test
#: fixture ``tests/parity/tr_id_fixtures.json`` pins both to one list.
ISO_3166_ALPHA2 = frozenset((
    "AD AE AF AG AI AL AM AO AQ AR AS AT AU AW AX AZ "
    "BA BB BD BE BF BG BH BI BJ BL BM BN BO BQ BR BS BT BV BW BY BZ "
    "CA CC CD CF CG CH CI CK CL CM CN CO CR CU CV CW CX CY CZ "
    "DE DJ DK DM DO DZ EC EE EG EH ER ES ET FI FJ FK FM FO FR "
    "GA GB GD GE GF GG GH GI GL GM GN GP GQ GR GS GT GU GW GY "
    "HK HM HN HR HT HU ID IE IL IM IN IO IQ IR IS IT JE JM JO JP "
    "KE KG KH KI KM KN KP KR KW KY KZ LA LB LC LI LK LR LS LT LU LV LY "
    "MA MC MD ME MF MG MH MK ML MM MN MO MP MQ MR MS MT MU MV MW MX MY MZ "
    "NA NC NE NF NG NI NL NO NP NR NU NZ OM "
    "PA PE PF PG PH PK PL PM PN PR PS PT PW PY QA RE RO RS RU RW "
    "SA SB SC SD SE SG SH SI SJ SK SL SM SN SO SR SS ST SV SX SY SZ "
    "TC TD TF TG TH TJ TK TL TM TN TO TR TT TV TW TZ UA UG UM US UY UZ "
    "VA VC VE VG VI VN VU WF WS YE YT ZA ZM ZW"
).split())

#: A SWIFT/BIC-shaped word is a finding only next to one of these words (bounded
#: match, see ``find_bounded_context_word``) or when it passes the country-code
#: and ALL CAPS run check in ``detector.py``'s ``swift_gate``.
SWIFT_CONTEXT_WORDS = ["swift", "bic", "banka"]

#: The ``cryptoWallet`` shapes: 0x + 40 hex, bech32 ``bc1`` (all lower or all
#: upper case), legacy base58 starting 1 or 3. ``apiKey`` must not claim a value
#: that matches this (see ``detector.py``) when ``cryptoWallet`` is enabled, and
#: must not claim one that matches the unambiguous ``CRYPTO_WALLET_STRONG_PATTERN``
#: shapes (0x + 40 hex, bech32) even when it is not. The legacy base58 shape is
#: only 26-35 characters of a common alphabet: an API token can fit it, so with
#: ``cryptoWallet`` off such a token stays an ``apiKey``.
_CRYPTO_STRONG = r"0x[a-fA-F0-9]{40}|bc1[ac-hj-np-z02-9]{11,71}|BC1[AC-HJ-NP-Z02-9]{11,71}"
CRYPTO_WALLET_STRONG_PATTERN = r"\b(?:" + _CRYPTO_STRONG + r")\b"
CRYPTO_WALLET_PATTERN = r"\b(?:" + _CRYPTO_STRONG + r"|[13][a-km-zA-HJ-NP-Z1-9]{25,34})\b"


def validate_calendar_date(value: str) -> bool:
    """Rejects "31.02.2024"-style dates a bare regex accepts. Not a
    future-date or age-plausibility check -- just "could this date exist"."""
    parts = re.split(r"[./-]", value)
    if len(parts) != 3:
        return validate_month_name_date(value)
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return validate_month_name_date(value)
    a, b, c = nums
    is_iso = len(parts[0]) == 4 or a > 31
    year = a if is_iso else c
    month = b
    day = c if is_iso else a
    return _days_in_month_ok(day, month, year)


def _days_in_month_ok(day: int, month: int, year: int) -> bool:
    if not (1 <= month <= 12) or day < 1:
        return False
    is_leap = (year % 4 == 0 and year % 100 != 0) or year % 400 == 0
    days_in_month = [31, 29 if is_leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return day <= days_in_month[month - 1]


TR_MONTH_NAMES = ["ocak", "subat", "mart", "nisan", "mayis", "haziran",
                   "temmuz", "agustos", "eylul", "ekim", "kasim", "aralik"]
EN_MONTH_NAMES = ["january", "february", "march", "april", "may", "june",
                   "july", "august", "september", "october", "november", "december"]

# A manual, explicit character map -- NOT Python's default `str.lower()`
# (which does not fold Turkish "İ"/"I" the Turkish-locale way) and not
# `.lower()` under a locale switch either -- because this exact fold must
# produce byte-identical output to `packages/js/src/categories.js`'s
# `foldTrAscii`, and a fixed table sidesteps the "whose Unicode casing
# tables agree with which locale" question for both languages at once.
_TR_ASCII_FOLD_MAP = {
    "İ": "i", "I": "i", "ı": "i", "i": "i", "Ş": "s", "ş": "s", "Ğ": "g", "ğ": "g",
    "Ü": "u", "ü": "u", "Ö": "o", "ö": "o", "Ç": "c", "ç": "c",
}


def _fold_tr_ascii(word: str) -> str:
    return "".join(_TR_ASCII_FOLD_MAP.get(ch, ch.lower()) for ch in word)


def _month_number_from_word(word: str) -> int:
    """Turkish or English month NAME to its 1-12 number (0 if not recognised)."""
    folded = _fold_tr_ascii(word)
    if folded in TR_MONTH_NAMES:
        return TR_MONTH_NAMES.index(folded) + 1
    if folded in EN_MONTH_NAMES:
        return EN_MONTH_NAMES.index(folded) + 1
    return 0


_MONTH_NAME_DAY_FIRST = re.compile(ascii_pattern(r"([0-9]{1,2})\s+([A-Za-zÇĞİÖŞÜçğıöşü]+)\s+([0-9]{4})"))
_MONTH_NAME_MONTH_FIRST = re.compile(ascii_pattern(r"([A-Za-zÇĞİÖŞÜçğıöşü]+)\s+([0-9]{1,2}),\s*([0-9]{4})"))
_GEO_SPLIT = re.compile(ascii_pattern(r"\s*,\s*|\s+"))


def validate_month_name_date(value: str) -> bool:
    """"4 Haziran 1987" / "4 June 1987" (day MonthName year) and
    "June 4, 1987" (MonthName day, year). Reached only once the plain
    numeric dd/mm/yyyy or yyyy/mm/dd parse above has already failed --
    ``validate_calendar_date`` is this function's only caller."""
    v = strip_ws(value)
    m = _MONTH_NAME_DAY_FIRST.fullmatch(v)
    if m:
        month = _month_number_from_word(m.group(2))
        return month != 0 and _days_in_month_ok(int(m.group(1)), month, int(m.group(3)))
    m = _MONTH_NAME_MONTH_FIRST.fullmatch(v)
    if m:
        month = _month_number_from_word(m.group(1))
        return month != 0 and _days_in_month_ok(int(m.group(2)), month, int(m.group(3)))
    return False


def validate_geo_coordinates(value: str) -> bool:
    """A decimal "lat, lon" (or "lat lon") pair. Re-splits the matched string
    rather than reading capture groups (the pattern has none), then checks
    both halves are within real-world range (latitude +/-90, longitude
    +/-180)."""
    parts = _GEO_SPLIT.split(strip_ws(value))
    if len(parts) != 2:
        return False
    try:
        lat = float(parts[0])
        lon = float(parts[1])
    except ValueError:
        return False
    return -90 <= lat <= 90 and -180 <= lon <= 180


def validate_mac_address(value: str) -> bool:
    """Six hex octet pairs, one consistent separator (enforced by the
    pattern's own backreference). Rejects the all-zero and broadcast
    addresses."""
    hex_only = re.sub(r"[:-]", "", value).lower()
    if len(hex_only) != 12:
        return False
    if hex_only == "0" * 12:
        return False
    if hex_only == "f" * 12:
        return False
    return True


@dataclass
class MaskStrategy:
    kind: str  # 'fixed' | 'keep-edges' | 'keep-domain' | 'keep-last'
    replacement: Optional[str] = None
    head: int = 0
    tail: int = 0
    fill_char: str = "*"


@dataclass
class PiiCategory:
    id: str
    label: str
    description: str
    languages: list
    severity: str  # 'low' | 'medium' | 'high'
    base_score: float
    mask: MaskStrategy
    default_enabled: bool
    pattern: Optional[re.Pattern] = None
    validate: Optional[Callable[[str], bool]] = None
    labels: dict = field(default_factory=dict)
    # This category's finding is capture group N of `pattern`, not the whole
    # match -- e.g. `username`/`password`, where the introducing keyword is
    # context, not part of the value. See `detector.py`'s `detect()`.
    value_group: Optional[int] = None
    # The pattern as written (before ``ascii_pattern``); the tests compare the rewrite's fast and full forms.
    source: Optional[str] = None
    flags: int = 0


# Case-insensitive, but only for ASCII letters, as in JavaScript's `/i`: Python's
# Unicode folding would also match "İ", "ı", "ſ" and the Kelvin sign against the
# ASCII letters i, k and s. The patterns spell the Turkish letters out as classes
# ("[İIıi]", "[Şş]"), so "ŞİFRE: abc123" and "PİN: 1234" match in both ports.
_IGNORECASE_ASCII = re.IGNORECASE | re.ASCII


def _phone_sources() -> dict:
    """``tr_phone`` and ``de_phone`` written for Python's regex engine: the same matches as
    ``ascii_pattern`` of their JS-style source (a test compares the two over a boundary
    corpus), faster to scan. Every alternative starts with a literal, so the engine skips
    the positions that cannot start a number, and the boundary before it is a look-behind
    of two characters after that literal (``\\b`` before ``+`` needs a word character in
    front, before a digit a non-word one), where the generic rewrite spends three or four
    assertions at every position. The boundary after the last digit is the look-ahead alone."""
    w, ws = WORD_CLASS_BODY, _WS_CLASS_BODY
    s = "[" + ws + ".-]?"
    area = "(?:5[0-9]{2}|4[0-6][0-9]|3[0-9]{2}|2[0-9]{2}|850)"
    tail = s + "[0-9]{3}" + s + "[0-9]{2}" + s + "[0-9]{2}" + _END_WORD
    tr = ("\\+(?<=[" + w + "]\\+)90" + s + area + tail
          + "|0(?<![" + w + "]0)" + area + tail
          + "|5(?<![" + w + "]5)[0-9]{2}" + tail
          + "|4(?<![" + w + "]4)[0-6][0-9]" + tail
          + "|3(?<![" + w + "]3)[0-9]{2}" + tail
          + "|2(?<![" + w + "]2)[0-9]{2}" + tail
          + "|8(?<![" + w + "]8)50" + tail
          + "|444(?<![" + w + "]444)" + s + "[0-9]" + s + "[0-9]{3}" + _END_WORD)
    s2 = "[" + ws + "-]?"
    dtail = "[0-9]{2,4}" + s2 + "[0-9]{3,4}" + s2 + "[0-9]{2,6}" + _END_WORD
    de = "\\+(?<=[" + w + "]\\+)49" + s2 + dtail + "|0(?<![" + w + "]0)" + dtail
    return {"tr_phone": tr, "de_phone": de}


_PHONE_SOURCES = _phone_sources()


def _cat(id_, label, description, languages, severity, base_score, mask, default_enabled,
         pattern=None, validate=None, labels=None, flags=0, value_group=None):
    return PiiCategory(
        id=id_, label=label, description=description, languages=languages, severity=severity,
        base_score=base_score, mask=mask, default_enabled=default_enabled,
        pattern=re.compile(_PHONE_SOURCES.get(id_) or ascii_pattern(pattern, _flags=flags), flags) if pattern else None,
        validate=validate, labels=labels or {},
        value_group=value_group, source=pattern, flags=flags,
    )


PII_CATEGORIES: list[PiiCategory] = [
    _cat("email", "Email address", "RFC-style email addresses (user@domain.tld).",
         ["global"], "high", 0.9, MaskStrategy("keep-domain"), True,
         pattern=r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+",
         labels={"tr": "E-posta adresi"}),
    _cat("phone", "Phone number", "International or local phone numbers (7-15 digits).",
         ["global"], "medium", 0.5, MaskStrategy("keep-last", tail=4), True,
         pattern=r"(?:\+?\d[\d\s().-]{7,}\d)", validate=validate_phone,
         labels={"tr": "Telefon numarası"}),
    _cat("creditCard", "Credit card number", "13-19 digit credit card numbers (Luhn-validated).",
         ["global"], "high", 0.9, MaskStrategy("keep-last", tail=4), True,
         pattern=r"\b(?:\d[ -]*?){13,19}\b", validate=validate_luhn,
         labels={"tr": "Kredi kartı numarası"}),
    _cat("iban", "IBAN", "International Bank Account Number.",
         ["global"], "high", 0.85, MaskStrategy("keep-edges", head=4, tail=4), True,
         # Whitespace-tolerant, like `tr_iban` already was: the normal way a
         # human writes an IBAN is in four-character groups, and requiring one
         # unbroken run silently missed every correctly-formatted non-Turkish
         # IBAN. Dashes too ("TR78-3084-7760-7414-9124-9631-34" is a real
         # grouping style, measured on the external Turkish PII benchmark).
         # The optional last group of ONE character: an IBAN whose length is 1 mod 4
         # ("CH93 0076 2011 6238 5295 7", Swiss, Portuguese, Croatian, Latvian...)
         # prints with a 1-character final group, which the 2-6 groups cannot take.
         # The boundary comes BEFORE that group (it holds wherever the group can start,
         # a separator is not a word character) and the group has its own: the same
         # matches as `(?:[ -][0-9A-Z])?\b`, and a failed attempt stops at the first
         # boundary instead of trying the group at every way of cutting a long token.
         pattern=r"\b[A-Z]{2}[0-9]{2}(?:[ -]?[0-9A-Z]{2,6}){2,8}\b(?:[ -][0-9A-Z]\b)?",
         validate=validate_iban, labels={"tr": "IBAN"}),
    _cat("swift", "SWIFT/BIC code", "SWIFT (BIC) bank identifier code.",
         ["global"], "medium", 0.5, MaskStrategy("keep-edges", head=4, tail=0), False,
         pattern=r"\b[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?\b", labels={"tr": "SWIFT/BIC kodu"}),
    _cat("ipAddress", "IP address", "IPv4 addresses.",
         ["global"], "low", 0.5, MaskStrategy("fixed", replacement="[IP]"), False,
         pattern=r"\b(?:\d{1,3}\.){3}\d{1,3}\b", validate=validate_ipv4, labels={"tr": "IP adresi"}),
    _cat("url", "URL", "Web URLs (http/https/www).",
         ["global"], "low", 0.6, MaskStrategy("fixed", replacement="[URL]"), False,
         pattern=r"\b(?:https?://|www\.)\S+\b", labels={"tr": "URL"}),
    _cat("socialHandle", "Social handle", "@handle-style social media usernames.",
         ["global"], "low", 0.4, MaskStrategy("fixed", replacement="[@handle]"), False,
         pattern=r"@[a-zA-Z0-9_]{3,30}\b", labels={"tr": "Sosyal medya kullanıcı adı"}),
    _cat("apiKey", "API token or secret", "Long opaque tokens (32+ characters of [A-Za-z0-9_-]).",
         ["global"], "high", 0.7, MaskStrategy("keep-edges", head=4, tail=4), False,
         pattern=r"\b[A-Za-z0-9_-]{32,}\b", labels={"tr": "API anahtarı veya gizli anahtar"}),
    _cat("cryptoWallet", "Crypto wallet address", "Bitcoin (legacy and bech32 bc1) or Ethereum wallet addresses.",
         ["global"], "medium", 0.6, MaskStrategy("keep-edges", head=6, tail=4), False,
         pattern=CRYPTO_WALLET_PATTERN, labels={"tr": "Kripto cüzdan adresi"}),
    _cat("birthDate", "Date of birth",
         "Common date formats (dd/mm/yyyy, dd.mm.yyyy, yyyy-mm-dd) plus Turkish/English "
         'month-name dates ("4 Haziran 1987", "June 4, 1987"), calendar-validated.',
         ["global"], "medium", 0.4, MaskStrategy("fixed", replacement="[DOB]"), False,
         # Turkish month names (all 12, ALL-CAPS and ASCII-folded via the
         # classes below) and English "Month day, year" / "day Month year" --
         # see categories.js's birthDate entry for the full rationale; ported
         # 1:1 (same alternatives, same order).
         pattern=(r"\b\d{2}[./-]\d{2}[./-]\d{4}\b|\b\d{4}[./-]\d{2}[./-]\d{2}\b"
                  r"|\b\d{1,2}\s+(?:Ocak|[ŞS]ubat|Mart|N[İIıi]san|May[İIıi]s|Haz[İIıi]ran|"
                  r"Temmuz|A[ĞG]ustos|Eyl[ÜU]l|Ek[İIıi]m|Kas[İIıi]m|Aral[İIıi]k)\s+\d{4}\b"
                  r"|\b(?:January|February|March|April|May|June|July|August|September|"
                  r"October|November|December)\s+\d{1,2},\s*\d{4}\b"
                  r"|\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|"
                  r"September|October|November|December)\s+\d{4}\b"),
         validate=validate_calendar_date, flags=re.IGNORECASE, labels={"tr": "Doğum tarihi"}),
    _cat("address_en", "Street address", "English-language street addresses (Street, Ave, Blvd, ...).",
         ["en"], "medium", 0.5, MaskStrategy("fixed", replacement="[ADDRESS]"), False,
         pattern=r"\d+\s[A-Za-z]+\s(?:Street|St|Avenue|Ave|Boulevard|Blvd|Road|Rd|Lane|Ln|Drive|Dr|Court|Ct|Square|Sq|Place|Pl|Terrace|Ter|Parkway|Pkwy|Commons|Cmns)\b", labels={"tr": "Sokak adresi (İngilizce)"}),
    _cat("ssn_us", "US Social Security Number", "US SSN in 123-45-6789 format.",
         ["en"], "high", 0.55, MaskStrategy("keep-last", tail=4), False,
         pattern=r"\b\d{3}[-.\s]\d{2}[-.\s]\d{4}\b", labels={"tr": "ABD Sosyal Güvenlik Numarası"}),
    _cat("passport_en", "Passport number", "Common passport number patterns (e.g. A1234567, AB123456).",
         ["en"], "high", 0.4, MaskStrategy("keep-edges", head=2, tail=2), False,
         pattern=r"\b(?:[A-Z]{1}\d{6,8}|[A-Z]{2}\d{6,7})\b", labels={"tr": "Pasaport numarası"}),
    _cat("tc_kimlik", "Turkish National ID (TC Kimlik No)",
         "11-digit Turkish national identification number (with checksum). "
         "Tolerates the space- and hyphen-grouped forms people actually type.",
         ["tr"], "high", 0.95, MaskStrategy("keep-last", tail=4), True,
         # Grouped forms ("645-175-336-66") are common in real records and every
         # one of them in the external Turkish PII benchmark is checksum-valid;
         # requiring one fixed 3-3-3-2 grouping missed differently-grouped ones
         # ("3782 5513 262", a 4-4-3 grouping, is also checksum-valid and
         # real). So: any grouping of the 11 digits, with a single
         # space/dash/dot between any two of them -- one optional separator
         # per digit boundary, never two in a row. The checksum runs on the
         # digits alone and rejects a leading zero, so ordinary Turkish phone
         # numbers written with spaces do not slip through.
         pattern=r"\b[1-9](?:[-\s.]?\d){10}\b",
         validate=validate_tc_kimlik, labels={"tr": "TC Kimlik No"}),
    _cat("tr_phone", "Turkish phone number",
         "Turkish mobile (5xx), landline (2xx/3xx/4xx area code), 444 short-code and 0850 numbers (BTK numbering plan).",
         ["tr"], "medium", 0.55, MaskStrategy("keep-last", tail=4), True,
         pattern=r"\b(?:\+90[\s.-]?|0)?(?:5\d{2}|4[0-6]\d|3\d{2}|2\d{2}|850)[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2}\b|\b444[\s.-]?\d[\s.-]?\d{3}\b",
         validate=validate_phone, labels={"tr": "Türkiye telefon numarası"}),
    _cat("tr_iban", "Turkish IBAN", "Turkish IBAN starting with TR followed by 24 digits.",
         ["tr"], "high", 0.9, MaskStrategy("keep-edges", head=4, tail=4), True,
         # Dashes as well as spaces between groups ("TR78-3084-7760-7414-9124-
         # 9631-34" is a real grouping style, measured on the external
         # Turkish PII benchmark).
         pattern=TR_IBAN_PATTERN,
         # mod-97 is a confidence tier here, not a rejection: see TR_IBAN_UNVERIFIED.
         validate=validate_iban_mod97, labels={"tr": "Türkiye IBAN"}),
    _cat("tr_vkn", "Turkish Tax ID (VKN)",
         "10-digit Turkish tax identification number, checksum-validated. Low base confidence -- "
         'needs a nearby context word ("vergi no", "VKN") to become a real finding.',
         ["tr"], "high", 0.25, MaskStrategy("keep-last", tail=4), False,
         pattern=r"\b\d{10}\b", validate=validate_vkn, labels={"tr": "Vergi Kimlik Numarası (VKN)"}),
    _cat("tr_plaka", "Turkish license plate",
         "Turkish vehicle plate: 2-digit province code (01-81) + 1-3 letters + 2-5 digits.",
         ["tr"], "medium", 0.5, MaskStrategy("keep-edges", head=2, tail=0), False,
         pattern=r"\b(?:0[1-9]|[1-7]\d|8[01])\s?[A-PR-VYZ]{1,3}\s?\d{2,5}\b", labels={"tr": "Türkiye araç plakası"}),
    _cat("tr_passport", "Turkish passport number", "Current-format Turkish passport number (U + 8 digits).",
         ["tr"], "high", 0.35, MaskStrategy("keep-edges", head=1, tail=2), False,
         pattern=r"\bU\d{8}\b", labels={"tr": "Türkiye pasaport numarası"}),
    _cat("address_tr", "Turkish street address",
         'Neighbourhood (Mahalle/Mah.) + a following "No:" building number, optionally with Daire/Kat.',
         ["tr"], "medium", 0.55, MaskStrategy("fixed", replacement="[ADRES]"), False,
         pattern=r"(?:[A-ZÇĞİÖŞÜ][\wçğıöşüÇĞİÖŞÜ.]*\s+){1,3}(?:Mahallesi|Mah\.)[^.;\n]{0,80}?No\s*:?\s*\d+(?:[^.;\n]{0,20}?(?:Daire|D\.?|Kat)\s*:?\s*\d+)?", labels={"tr": "Türkiye adresi"}),
    _cat("de_phone", "German phone number", "German phone numbers (+49 / 0 prefix).",
         ["de"], "medium", 0.5, MaskStrategy("keep-last", tail=4), False,
         pattern=r"\b(?:\+49[\s-]?|0)\d{2,4}[\s-]?\d{3,4}[\s-]?\d{2,6}\b", labels={"tr": "Almanya telefon numarası"}),
    _cat("geoCoordinates", "GPS coordinates",
         "A decimal latitude,longitude pair (comma- or space-separated, at least 4 decimal "
         'places each), range-validated so it cannot be a Turkish amount ("1.250,00 TL") or an IP.',
         # default_enabled: measured 3/3000 findings on a random 3,000-row
         # sample of realistic text (all genuine-looking coordinate
         # mentions) and 0/157 on a held-out identifier-probe set's
         # negatives -- precise enough to be on.
         ["global"], "high", 0.55, MaskStrategy("fixed", replacement="[GEO]"), True,
         # 4+ decimal digits is the load-bearing guard: a Turkish thousands/
         # decimal amount ("66.500", "1.250,00") never has more than 2-3
         # digits after its last dot, and an IPv4 octet run has none at all.
         pattern=r"[+-]?\d{1,2}\.\d{4,}(?:\s*,\s*|\s+)[+-]?\d{1,3}\.\d{4,}",
         validate=validate_geo_coordinates, labels={"tr": "GPS koordinatları"}),
    _cat("username", "Username",
         'The token right after a username-introducing keyword ("kullanıcı adı", '
         '"username", "login", ...) -- only the value itself is the finding, not the keyword.',
         # default_enabled stays false: measured on a random 3,000-row
         # sample of realistic text, roughly half of all findings were false
         # positives -- the bare "kullanıcı"/"login" keywords (no "adı"
         # suffix) fire on ordinary following words ("kullanıcı profili",
         # "kullanıcı tarafından", "login alert", "username is X") as often
         # as on a real value.
         ["global"], "medium", 0.75, MaskStrategy("fixed", replacement="[USERNAME]"), False,
         # Group 1 (the value) is the only capturing group -- see detector.py's
         # `value_group` handling. [İIıi] covers Turkish "ı" and its ASCII
         # fold "i" plus both capitals in one class; IGNORECASE folds the
         # plain-ASCII letters around it. The separator before the value must
         # be NON-EMPTY (see categories.js's username entry) -- otherwise the
         # bare "kullanıcı" branch glues onto a Turkish suffix with no space
         # at all ("Kullanıcının" -> value "nın"), measured on a random
         # 3,000-row sample of realistic text.
         pattern=(r"(?:kullan[İIıi]c[İIıi]\s+ad(?:[İIıi]n[İIıi]z|[İIıi]m|[İIıi])"
                  r"|kullan[İIıi]c[İIıi]|user\s*name|log[İIıi]n)(?:\s+[:=]?|[:=])\s*"
                  r"([A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*)"),
         flags=_IGNORECASE_ASCII, value_group=1, labels={"tr": "Kullanıcı adı"}),
    _cat("password", "Password",
         'The token right after a password-introducing keyword ("şifre(m/mi/si)", '
         '"parola(m)", "password", "pwd") -- only the value is the finding.',
         # default_enabled stays false: measured on a random 3,000-row
         # sample of realistic text, roughly half of all findings were false
         # positives -- bare "şifre" (no suffix) fires on ordinary following
         # words ("şifre kilitlenme", "şifre sıfırlama"), "parola" collides
         # with ordinary Italian vocabulary in the multilingual corpus, and a
         # linking word between keyword and value ("password temporanea
         # <value>") captures the wrong token.
         ["global"], "high", 0.85, MaskStrategy("fixed", replacement="[PASSWORD]"), False,
         # See categories.js's password entry for the comma/semicolon
         # exclusion, trailing-dot, non-empty-separator, suffix-ordering and
         # "şifre pin" lookahead rationale -- ported 1:1.
         pattern=r"(?:[Şş][İIıi]fre(?:m[İIıi]|s[İIıi]|m)?(?!\s*p[İIıi]n\b)|parola(?:m)?|password|pwd)(?:\s+[:=]?|[:=])\s*([^\s,;.]+(?:\.[^\s,;.]+)*)",
         flags=_IGNORECASE_ASCII, value_group=1, labels={"tr": "Şifre/Parola"}),
    _cat("cardCvv", "Card CVV/CVC code",
         'A 3-4 digit card security code right after "cvv"/"cvc"/"güvenlik kodu", including '
         'the Turkish possessive-suffix form ("cvv si 369" = "cvv\'si").',
         # default_enabled: measured 10/3000 findings on a random 3,000-row
         # sample of realistic text, every one a genuine "CVV"/"güvenlik
         # kodu" mention with a real digit value next to it (spot-checked
         # against full, untruncated text) -- precise enough to be on.
         ["global"], "high", 0.85, MaskStrategy("fixed", replacement="[CVV]"), True,
         pattern=r"(?:g[ÜüUu]venl[İIıi]k\s*kodu|cvv|cvc)(?:\s*'?\s*s[İIıi])?(?:\s+[:=]?|[:=])\s*(\d{3,4})(?!\d)",
         flags=_IGNORECASE_ASCII, value_group=1, labels={"tr": "Kart güvenlik kodu (CVV/CVC)"}),
    _cat("pin", "PIN code",
         'A 4-6 digit PIN right after "pin"/"pin kodu"/"şifre pin", including the Turkish '
         'possessive-suffix form ("pin i 7951" = "pin\'i").',
         # default_enabled: measured 1/3000 findings on a random 3,000-row
         # sample of realistic text (a genuine "PIN"-context match) and
         # 0/157 on a held-out identifier-probe set's negatives -- precise
         # enough to be on.
         ["global"], "high", 0.85, MaskStrategy("fixed", replacement="[PIN]"), True,
         pattern=r"(?:[Şş][İIıi]fre\s*p[İIıi]n|p[İIıi]n\s*kodu|p[İIıi]n)(?:\s*'?\s*[İIıi])?(?:\s+[:=]?|[:=])\s*(\d{4,6})(?!\d)",
         flags=_IGNORECASE_ASCII, value_group=1, labels={"tr": "PIN kodu"}),
    _cat("macAddress", "MAC address",
         "Six hex octet pairs, one consistent ':' or '-' separator throughout; rejects the "
         "all-zero and broadcast (FF:FF:FF:FF:FF:FF) addresses.",
         # default_enabled: measured 14/3000 findings on a random 3,000-row
         # sample of realistic text, every one a well-formed, genuine-
         # looking MAC address, and 0/157 on a held-out identifier-probe
         # set's negatives -- precise enough to be on.
         ["global"], "high", 0.75, MaskStrategy("fixed", replacement="[MAC]"), True,
         pattern=r"\b[0-9A-Fa-f]{2}([:-])(?:[0-9A-Fa-f]{2}\1){4}[0-9A-Fa-f]{2}\b",
         validate=validate_mac_address, labels={"tr": "MAC adresi"}),
    # Dictionary-only -- no pattern. base_score 0 is never read on this path.
    _cat("person", "Person name",
         "A person's name, found by the gazetteer (dictionary) pass -- not a regex category.",
         ["global"], "high", 0.0, MaskStrategy("fixed", replacement="[PERSON]"), False,
         labels={"tr": "Kişi adı"}),
    _cat("organization", "Organization name",
         "A company/organization name, found by the gazetteer pass.",
         ["global"], "medium", 0.0, MaskStrategy("fixed", replacement="[ORG]"), False,
         labels={"tr": "Kurum/şirket adı"}),
    _cat("location", "Location",
         "A province/district or other place name, found by the gazetteer pass.",
         ["global"], "low", 0.0, MaskStrategy("fixed", replacement="[LOCATION]"), False,
         labels={"tr": "Konum"}),
]

PII_CATEGORIES_BY_ID: dict[str, PiiCategory] = {c.id: c for c in PII_CATEGORIES}


def filter_categories_by_languages(requested, categories=None):
    categories = categories or PII_CATEGORIES
    if not requested:
        return categories
    requested_set = set(requested)
    return [c for c in categories if "global" in c.languages or requested_set.intersection(c.languages)]


def category_label(category: PiiCategory, locale: str = "en") -> str:
    return category.labels.get(locale, category.label)
