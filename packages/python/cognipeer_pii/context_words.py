"""Per-category context keyword lists (`../../../data/context_words.json`).
See `packages/js/src/contextWords.js` for the full rationale (same file,
loaded from the same shared JSON so both ports read one source of truth)."""

from __future__ import annotations

import json
from pathlib import Path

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
with open(_DATA_DIR / "context_words.json", encoding="utf-8") as fh:
    CONTEXT_WORDS: dict[str, list[str]] = json.load(fh)
