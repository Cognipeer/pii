"""A small, self-contained Aho-Corasick automaton for multi-pattern
substring search in a single pass over the text.

Ported 1:1 from ``packages/js/src/ahoCorasick.js``. Used by ``dictionary.py``
for caller-supplied CUSTOM PHRASE lists -- see that module's docstring for
why the built-in gazetteer does NOT use this (a segment+set lookup instead).
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field


class _Node:
    __slots__ = ("children", "fail", "output")

    def __init__(self):
        self.children: dict[str, "_Node"] = {}
        self.fail: "_Node | None" = None
        self.output: list[int] = []


@dataclass
class AcMatch:
    start: int
    end: int
    pattern_index: int


class AhoCorasick:
    def __init__(self, patterns: list[str]):
        self.patterns = patterns
        self.root = _Node()
        self._built = False
        for i, p in enumerate(patterns):
            self._insert(p, i)

    def _insert(self, pattern: str, index: int) -> None:
        node = self.root
        for ch in pattern:
            node = node.children.setdefault(ch, _Node())
        node.output.append(index)

    def _build(self) -> None:
        if self._built:
            return
        queue: list[_Node] = []
        for child in self.root.children.values():
            child.fail = self.root
            queue.append(child)
        head = 0
        while head < len(queue):
            node = queue[head]
            head += 1
            for ch, child in node.children.items():
                queue.append(child)
                f = node.fail
                while f is not None and ch not in f.children:
                    f = f.fail
                child.fail = f.children[ch] if f and ch in f.children else self.root
                if child.fail.output:
                    child.output = child.output + child.fail.output
        self._built = True

    def search(self, text: str) -> list[AcMatch]:
        """Every occurrence of every pattern in `text`, one pass. Overlapping
        matches are all returned -- callers pick among them."""
        self._build()
        results: list[AcMatch] = []
        node = self.root
        for i, ch in enumerate(text):
            while node is not self.root and ch not in node.children:
                node = node.fail or self.root
            node = node.children.get(ch, self.root)
            if node.output:
                for pattern_index in node.output:
                    length = len(self.patterns[pattern_index])
                    results.append(AcMatch(start=i - length + 1, end=i + 1, pattern_index=pattern_index))
        return results


def _is_letter(ch: str | None) -> bool:
    return bool(ch) and unicodedata.category(ch).startswith("L")


def is_word_boundary_match(text: str, start: int, end: int) -> bool:
    """True if [start, end) in `text` is not glued to a letter on either side."""
    before = text[start - 1] if start > 0 else None
    after = text[end] if end < len(text) else None
    return not _is_letter(before) and not _is_letter(after)


def resolve_ac_overlaps(matches: list[AcMatch]) -> list[AcMatch]:
    """Longest-match-wins de-overlap: sort by start then descending length,
    keep a match only if it doesn't overlap one already kept."""
    ordered = sorted(matches, key=lambda m: (m.start, -(m.end - m.start)))
    out: list[AcMatch] = []
    for m in ordered:
        if not out or m.start >= out[-1].end:
            out.append(m)
    return out
