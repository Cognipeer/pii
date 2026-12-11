"""L2 -- the dictionary / gazetteer pass. Produces `person` / `organization`
/ `location` candidates for text a regex cannot see at all.

Ported 1:1 from ``packages/js/src/dictionary.js`` -- see that file's
docstring for the full design rationale (why a custom tokenizer instead of
platform Unicode segmentation, why Aho-Corasick is used for custom phrases
but NOT the built-in gazetteer, why org suffixes are matched by raw-text
regex lookahead instead of a word-segment Set lookup). This file mirrors it
line-for-line where the language allows; only cross-language SYNTAX differs.
"""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from .aho_corasick import AhoCorasick, is_word_boundary_match, resolve_ac_overlaps
from .confidence import fold_exact, trim_entity_span

def _data_dir() -> Path:
    """Prefer the copy vendored inside the installed package; fall back to the
    repository's shared `data/` when running from a source checkout.

    Without the first branch an installed package raises FileNotFoundError on
    import -- there is no repo root next to site-packages. The packaged copy
    is vendored from the shared source as a build step; keep both in sync if
    you edit the source data.
    """
    packaged = Path(__file__).resolve().parent / "data"
    if packaged.is_dir():
        return packaged
    return Path(__file__).resolve().parent.parent.parent.parent / "data"

_DATA_DIR = _data_dir()
with open(_DATA_DIR / "gazetteer" / "tr.json", encoding="utf-8") as fh:
    _GAZETTEER = json.load(fh)


def tr_fold(s: str) -> str:
    """Turkish-locale-aware casefold: 'İ' (dotted capital) -> 'i', 'I' (plain
    capital) -> 'ı' (dotless) -- the opposite of what plain `.lower()` does
    for ASCII 'I', which is exactly why this exists as a SEPARATE function
    from `confidence.fold_general` (used for the gazetteer only; general
    cross-language text uses the other fold -- see that module's docstring
    for why picking wrong in either direction breaks the other language).
    """
    return s.replace("İ", "i").replace("I", "ı").lower()


def _to_set(items):
    return {tr_fold(x) for x in items}


FIRST_NAMES = _to_set(_GAZETTEER["firstNames"])
SURNAMES = _to_set(_GAZETTEER["surnames"])
PROVINCES = _to_set(_GAZETTEER["provinces"])
DISTRICTS = _to_set(_GAZETTEER["districtsSeed"])


def normalize_multi_word(s: str) -> str:
    s = tr_fold(s)
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"\.+$", "", s)


TITLES = {normalize_multi_word(x) for x in _GAZETTEER["titles"]}
SUFFIX_TITLES = _to_set(_GAZETTEER["nameSuffixTitles"])

SORTED_SUFFIXES = sorted(_GAZETTEER["nameSuffixes"], key=len, reverse=True)


@lru_cache(maxsize=20000)
def strip_suffix(word: str) -> str:
    """Strip a trailing Turkish possessive/case suffix, apostrophe form only.

    Pure function of `word`, memoised: a batch of short Turkish sentences
    reuses the same words heavily (measured: ~10k calls on 800 profiling
    sentences, this was the single hottest dictionary-tier function), so
    most calls hit the cache after a word's first occurrence. Bounded
    (`lru_cache`), not an ever-growing dict.
    """
    for suf in SORTED_SUFFIXES:
        if not suf.startswith("'"):
            continue
        if len(word) > len(suf) and word.endswith(suf):
            return word[: -len(suf)]
    return word


_REGEX_METACHARS = re.compile(r"[.*+?^${}()|\[\]\\]")


def _escape_regex(s: str) -> str:
    """`re.escape` is NOT used here: since Python 3.7 it also escapes the
    space character (as `\\ `), which then collides with the whitespace ->
    `\\s*` flexibilization step below (a literal backslash ends up glued
    directly in front of the inserted `\\s*`, producing a doubled-backslash,
    non-matching pattern -- found by the parity test against the JS port,
    whose hand-written `escapeRegExp` only escapes actual regex
    metacharacters and leaves spaces alone). Matching that exactly is what
    keeps this function portable.
    """
    return _REGEX_METACHARS.sub(lambda m: "\\" + m.group(0), s)


def _to_flexible_pattern(suffix: str) -> str:
    escaped = _escape_regex(suffix)
    escaped = escaped.replace(r"\.", r"\.?")
    escaped = re.sub(r"\s+", lambda _m: r"\s*", escaped)
    return escaped


_ORG_SUFFIX_ALTERNATION = "|".join(
    sorted((_to_flexible_pattern(tr_fold(s)) for s in _GAZETTEER["orgSuffixes"]), key=len, reverse=True)
)
_ORG_SUFFIX_RE = re.compile(rf"^(?:{_ORG_SUFFIX_ALTERNATION})")


def match_org_suffix_at(text: str, pos: int):
    """Does a known org suffix start at raw-text offset `pos` (after
    skipping whitespace)? Matched against a Turkish-folded copy of the
    tail -- `tr_fold` is char-length-preserving for every letter this data
    uses, so the match length in the folded string is exactly the span
    length in the original text. See the module docstring for why this is
    a raw-text regex rather than a word-segment Set lookup."""
    p = pos
    while p < len(text) and text[p].isspace():
        p += 1
    m = _ORG_SUFFIX_RE.match(tr_fold(text[p:]))
    if not m:
        return None
    return p + len(m.group(0))


def _is_capitalized(s: str) -> bool:
    return bool(s) and unicodedata.category(s[0]) == "Lu"


# A run of letters/digits, optionally + apostrophe + letters. See module docstring.
_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)


class _Word:
    __slots__ = ("text", "start", "end", "key", "capitalized")

    def __init__(self, text, start, end):
        self.text = text
        self.start = start
        self.end = end
        self.key = strip_suffix(tr_fold(text))
        self.capitalized = _is_capitalized(text)


def segment_words(text: str) -> list[_Word]:
    out = []
    for m in _WORD_RE.finditer(text):
        segment = m.group(0)
        if segment.isdigit():
            continue  # digit-only "words" (dates, amounts) can never be a name/place/org
        out.append(_Word(segment, m.start(), m.end()))
    return out


def _adjacent(text: str, a: _Word, b: _Word) -> bool:
    """Only whitespace between two segments -- a comma or newline means two different mentions."""
    return text[a.end : b.start].strip() == ""


def _ev(s: str):
    return [s]


def _scan_persons_and_orgs(text: str, words: list[_Word]):
    # In ALL-CAPS text every token is capitalised, so "is capitalised" carries
    # no information and the half-known-name rule below degenerates into
    # swallowing whatever word sits next to a known one -- measured as
    # "İMAR BAŞVURUSUNDA TOPRAK" for the name TOPRAK.
    all_caps_text = not any(c.islower() for c in text)
    out = []
    i = 0
    n = len(words)
    while i < n:
        w = words[i]
        is_title = w.key in TITLES or normalize_multi_word(w.text) in TITLES
        is_first = w.key in FIRST_NAMES
        is_surname = w.key in SURNAMES

        if is_title:
            n1 = words[i + 1] if i + 1 < n else None
            if n1 and _adjacent(text, w, n1) and n1.key in FIRST_NAMES:
                n2 = words[i + 2] if i + 2 < n else None
                if n2 and _adjacent(text, n1, n2) and n2.key in SURNAMES:
                    out.append({"category": "person", "start": w.start, "end": n2.end, "value": text[w.start:n2.end],
                                "baseScore": 0.92, "detector": "dictionary", "severity": "high", "label": "Person name",
                                "evidence": _ev(f'title "{w.text}" + first name + surname')})
                    i += 3
                    continue
                out.append({"category": "person", "start": w.start, "end": n1.end, "value": text[w.start:n1.end],
                            "baseScore": 0.85, "detector": "dictionary", "severity": "high", "label": "Person name",
                            "evidence": _ev(f'title "{w.text}" + first name')})
                i += 2
                continue

        if is_first:
            n1 = words[i + 1] if i + 1 < n else None
            if n1 and _adjacent(text, w, n1) and n1.key in SURNAMES:
                n2 = words[i + 2] if i + 2 < n else None
                if n2 and _adjacent(text, n1, n2) and n2.key in SUFFIX_TITLES:
                    out.append({"category": "person", "start": w.start, "end": n2.end, "value": text[w.start:n2.end],
                                "baseScore": 0.9, "detector": "dictionary", "severity": "high", "label": "Person name",
                                "evidence": _ev(f'first name + surname + "{n2.text}"')})
                    i += 3
                    continue
                out.append({"category": "person", "start": w.start, "end": n1.end, "value": text[w.start:n1.end],
                            "baseScore": 0.78, "detector": "dictionary", "severity": "high", "label": "Person name",
                            "evidence": _ev("first name + surname")})
                i += 2
                continue
            if n1 and _adjacent(text, w, n1) and n1.key in SUFFIX_TITLES:
                out.append({"category": "person", "start": w.start, "end": n1.end, "value": text[w.start:n1.end],
                            "baseScore": 0.8, "detector": "dictionary", "severity": "high", "label": "Person name",
                            "evidence": _ev(f'first name + "{n1.text}"')})
                i += 2
                continue

        if w.capitalized:
            j = i
            run = [w]
            while len(run) < 3 and j + 1 < n and words[j + 1].capitalized and _adjacent(text, words[j], words[j + 1]):
                if match_org_suffix_at(text, words[j].end) is not None:
                    break
                j += 1
                run.append(words[j])
            suffix_end = match_org_suffix_at(text, words[j].end)
            if suffix_end is not None:
                out.append({"category": "organization", "start": w.start, "end": suffix_end,
                            "value": text[w.start:suffix_end], "baseScore": 0.85, "detector": "dictionary",
                            "severity": "medium", "label": "Organization name", "evidence": _ev("capitalized run + org suffix")})
                next_i = j + 1
                while next_i < n and words[next_i].start < suffix_end:
                    next_i += 1
                i = max(next_i, j + 1)
                continue

            # A gazetteer is always missing half of some names. "Eda Kaya" has
            # Kaya on the surname list and Eda on nothing, "Selin Seven" the
            # other way round, and reporting only the known half is a WRONG
            # span rather than a partial one -- it redacts the surname and
            # leaves the given name in the clear. So a capitalised run whose
            # first or last token is known counts as a person, at a confidence
            # between the both-known case (0.78) and a bare hit (0.3).
            if 2 <= len(run) <= 3 and not all_caps_text:
                # Extend by exactly ONE token past the known half, never
                # across the whole capitalised run: a Turkish name is given
                # name + surname, so one unknown neighbour is the most that
                # can belong to it. Spanning the run turned "Dosyayı Eda Kaya"
                # into a single three-word name.
                last_known = run[-1].key in SURNAMES
                first_known = run[0].key in FIRST_NAMES
                first = run[-2] if last_known else run[0]
                last = run[-1] if last_known else run[1]
                if (first is not None and last is not None
                        and ((last_known and first.key not in FIRST_NAMES
                              and first.key not in SURNAMES)
                             or (first_known and last.key not in SURNAMES
                                 and last.key not in FIRST_NAMES))):
                    out.append({
                        "category": "person", "start": first.start, "end": last.end,
                        "value": text[first.start:last.end],
                        # Sentence-initial capitalisation is not evidence of a
                        # name -- every sentence starts with a capital.
                        # "Tutanağı Şahin'e ilettim" opens with an ordinary
                        # noun. Still reported, because the alternative is
                        # redacting half a name, but at a confidence a
                        # caller's minConfidence can filter.
                        "baseScore": 0.45 if (first is run[0] and i == 0) else 0.6,
                        "detector": "dictionary", "severity": "high",
                        "label": "Person name",
                        "evidence": _ev("known surname + preceding capitalized word"
                                        if last_known else
                                        "known first name + following capitalized word")})
                    i = words.index(last) + 1
                    continue

        if is_first:
            out.append({"category": "person", "start": w.start, "end": w.end, "value": w.text,
                        "baseScore": 0.35 if w.capitalized else 0.0, "detector": "dictionary", "severity": "high",
                        "label": "Person name", "evidence": _ev("bare first-name dictionary hit")})
        elif is_surname:
            out.append({"category": "person", "start": w.start, "end": w.end, "value": w.text,
                        "baseScore": 0.3 if w.capitalized else 0.0, "detector": "dictionary", "severity": "high",
                        "label": "Person name", "evidence": _ev("bare surname dictionary hit")})
        i += 1

    return [c for c in out if c["baseScore"] > 0]


def _scan_locations(text: str, words: list[_Word]):
    out = []
    n = len(words)
    i = 0
    while i < n:
        w = words[i]
        if not w.capitalized:
            i += 1
            continue
        folded = tr_fold(w.text)
        is_province = folded in PROVINCES
        is_district = folded in DISTRICTS
        if not is_province and not is_district:
            i += 1
            continue
        n1 = words[i + 1] if i + 1 < n else None
        sep = text[w.end:n1.start] if n1 else ""
        paired_sep = bool(re.match(r"^\s*[/,]\s*$", sep))
        if n1 and paired_sep and n1.capitalized and (tr_fold(n1.text) in PROVINCES or tr_fold(n1.text) in DISTRICTS):
            out.append({"category": "location", "start": w.start, "end": n1.end, "value": text[w.start:n1.end],
                        "baseScore": 0.75, "detector": "dictionary", "severity": "low", "label": "Location",
                        "evidence": _ev("district/province pair")})
            i += 2
            continue
        out.append({"category": "location", "start": w.start, "end": w.end, "value": w.text,
                    "baseScore": 0.55 if is_province else 0.5, "detector": "dictionary", "severity": "low",
                    "label": "Location", "evidence": _ev("province gazetteer hit" if is_province else "district gazetteer hit")})
        i += 1
    return out


def scan_dictionary(text: str, languages=None):
    """The built-in gazetteer pass. `languages` gates it -- the seed lists
    are Turkish-only, so this is a no-op unless 'tr' (or no restriction) is
    requested."""
    if not text:
        return []
    langs = languages if languages else ["tr"]
    if "tr" not in langs and "global" not in langs:
        return []
    words = segment_words(text)
    raw = _scan_persons_and_orgs(text, words) + _scan_locations(text, words)
    # Applied once here rather than at each emit site: the gazetteer matches a
    # Turkish case suffix in order to FIND a name ("Turan'a" proves the token
    # before it is a name) but must not report it as part of the entity.
    # Measured before this: 48% of dictionary spans on the Turkish homonym set
    # had the wrong edges.
    out = []
    for c in raw:
        start, end = trim_entity_span(text, c["start"], c["end"])
        if (start, end) != (c["start"], c["end"]):
            c = {**c, "start": start, "end": end, "value": text[start:end]}
        if c["value"].strip():
            out.append(c)
    return out


def scan_custom_phrases(text: str, phrases: list[dict]):
    """Caller-supplied custom phrase list. One Aho-Corasick pass over the
    casefolded text; every match must land on a word boundary in the
    ORIGINAL text. `phrases`: list of {"value": str, "categoryId": str, "severity"?: str}."""
    if not text or not phrases:
        return []
    # `fold_exact`, not `fold_general`: a caller's phrase keeps "ı" and "i" apart.
    folded = fold_exact(text)
    ac = AhoCorasick([fold_exact(p["value"]) for p in phrases])
    boundary_matches = [m for m in ac.search(folded) if is_word_boundary_match(text, m.start, m.end)]
    resolved = resolve_ac_overlaps(boundary_matches)
    out = []
    for m in resolved:
        phrase = phrases[m.pattern_index]
        out.append({
            "category": phrase["categoryId"], "start": m.start, "end": m.end, "value": text[m.start:m.end],
            "baseScore": 0.8, "detector": "dictionary", "severity": phrase.get("severity", "medium"),
            "label": phrase["categoryId"], "evidence": [f'custom phrase list match: "{phrase["value"]}"'],
        })
    return out
