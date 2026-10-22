"""Confidence primitives shared by every detection layer (pattern,
dictionary). Pure functions -- no I/O. Ported 1:1 from
``packages/js/src/confidence.js``; keep the two in sync.
"""

from __future__ import annotations

import re

_TRIM_EDGE_CHARS = " \t'\u2019`\u00b4,;:!?\"()[]"
_APOSTROPHE_CHARS = ("'", "\u2019", "\u00b4", "`")


def trim_entity_span(text: str, start: int, end: int):
    """Trim characters an entity span can never legitimately begin or end
    with, and cut a Turkish case suffix off the end.

    Turkish attaches case suffixes to proper nouns after an apostrophe
    ("Ahmet'in", "İstanbul'dan", "EDA KURT'UN"), and the entity is the part
    before it. Cut there when the tail is short AND its case matches the
    suffix pattern: lowercase after a normally-cased name, or uppercase after
    an all-uppercase one, because ALL-CAPS Turkish capitalises the suffix too.
    An apostrophe genuinely inside a name never looks like that -- "O'Brien"
    continues with a capital after a non-capital, "O'BRIEN" has a 5-character
    tail. No suffix list needed, and the rule is inert in English.

    Shared by the dictionary and NER tiers: before this existed the dictionary
    tier reported "Turan'a" and "Sayın Ahmet Yılmaz'ın", and on the Turkish
    homonym set 48% of everything it found had the wrong edges.

    Ported 1:1 from ``confidence.js``'s ``trimEntitySpan``; keep in sync.
    """
    while end > start and text[end - 1] in _TRIM_EDGE_CHARS:
        end -= 1
    while start < end and text[start] in _TRIM_EDGE_CHARS:
        start += 1
    apos = max((text.rfind(a, start, end) for a in _APOSTROPHE_CHARS), default=-1)
    if start < apos < end - 1:
        tail = text[apos + 1:end]
        head = text[start:apos]
        head_upper = bool(head) and head == head.replace("i", "İ").upper() \
            and any(c.isalpha() for c in head)
        tail_lower = bool(tail) and all(c.islower() for c in tail if c.isalpha()) \
            and all(c.isalpha() for c in tail)
        tail_upper = bool(tail) and all(c.isupper() for c in tail if c.isalpha()) \
            and all(c.isalpha() for c in tail)
        if len(tail) <= 4 and (tail_lower or (tail_upper and head_upper)):
            end = apos
    return start, end


CONTEXT_WINDOW = 60


def fold_general(s: str) -> str:
    """Case-fold for content whose LANGUAGE IS NOT KNOWN.

    Deliberately NOT a Turkish-locale fold. The two halves of the "Turkish I
    problem" pull in opposite directions and there is no single fold that
    gets both right without knowing the text's language:
      - Python's plain ``.lower()`` on "İSTANBUL" ("İ" = U+0130) gives
        "i̇stanbul" -- Python DOES apply Unicode full case folding by
        default, which correctly maps U+0130 to a single "i" PLUS a
        combining dot above (U+0307), same pitfall as JS's locale-
        independent ``toLowerCase()``. It never produces the WRONG "ı"
        that a Turkish-locale fold would for ASCII content ("NINE" stays
        "nine" under plain ``.lower()`` -- Python has no locale-sensitive
        casing surprise here the way JS's ``toLocaleLowerCase('tr')`` does),
        but the extra combining-mark codepoint still breaks a plain
        substring match against "istanbul".
    Fix, matching the JS port exactly: replace 'İ' with plain 'i' BEFORE
    lowercasing, so a dotted capital folds to one codepoint. `dictionary.py`
    uses a separate, Turkish-aware fold for matching against the built-in
    gazetteer, where the opposite choice is correct -- see that module.
    """
    return s.replace("İ", "i").lower()


def find_context_word(text: str, start: int, end: int, words):
    if not words:
        return None
    frm = max(0, start - CONTEXT_WINDOW)
    to = min(len(text), end + CONTEXT_WINDOW)
    window = fold_general(text[frm:to])
    for word in words:
        if fold_general(word) in window:
            return word
    return None


def find_bounded_context_word(text: str, start: int, end: int, words):
    """`find_context_word` on word boundaries. A word must not start inside a
    longer token. A word of four characters or fewer must not end inside one
    either ("tc" in "etc" or "tcp"); a longer word may, so that "kimlik numara"
    still matches the suffixed "kimlik numaram" and "kimlik numarası".
    """
    if not words:
        return None
    frm = max(0, start - CONTEXT_WINDOW)
    to = min(len(text), end + CONTEXT_WINDOW)
    window = fold_general(text[frm:start] + " " + text[end:to])
    for word in words:
        tail = r"(?![^\W_])" if len(word) <= 4 else ""
        if re.search(r"(?<![^\W_])" + re.escape(fold_general(word)) + tail, window):
            return word
    return None


def apply_context_boost(base: float, matched: bool) -> float:
    if not matched:
        return base
    return min(0.99, base + 0.35)


def noisy_or(scores) -> float:
    if not scores:
        return 0.0
    survival = 1.0
    for raw in scores:
        s = min(0.999, max(0.0, raw))
        survival *= 1 - s
    return 1 - survival
