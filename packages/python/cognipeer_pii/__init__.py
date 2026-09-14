"""cognipeer-pii -- offline PII detection for Turkish and English (and
beyond), CPU-only, no network calls.

    import cognipeer_pii as pii
    pii.detect("e-postam ahmet@example.com", categories={"email": True})

Two tiers, opt-in via `detection={"mode": ...}`:
  'pattern'                (default) regex + checksum. Zero dependencies.
  'pattern+dictionary'     + person/organization/location via a small
                           built-in Turkish name/place gazetteer. Zero
                           dependencies (a bundled data file).
                           `detect_async`/`redact_async`/... only.
"""

from __future__ import annotations

from typing import Optional

from .categories import PII_CATEGORIES, PII_CATEGORIES_BY_ID, category_label, filter_categories_by_languages
from . import detector as _core

__version__ = "0.1.1"


def build_default_categories() -> dict:
    return {c.id: c.default_enabled for c in PII_CATEGORIES}


def _normalize_options(categories=None, custom_patterns=None, languages=None, locale="en", detection=None):
    return {
        "categories": categories if categories is not None else build_default_categories(),
        "customPatterns": custom_patterns,
        "languages": languages,
        "locale": locale,
        "detection": detection,
    }


def _to_scan_result(findings, text, action, languages, degraded=None):
    result = {
        "inputLength": len(text),
        "findings": findings,
        "outputText": text if action in ("detect", "block") else _core.apply_replacements(text, findings),
        "hasBlocking": any(f["block"] for f in findings),
        "action": action,
        "languages": languages or ["global"],
    }
    if degraded:
        result["degraded"] = degraded
    return result


# ── Synchronous, pattern-only (L1) ───────────────────────────────────────

def detect(text: str, categories: Optional[dict] = None, custom_patterns=None, languages=None, locale="en", detection=None) -> dict:
    opts = _normalize_options(categories, custom_patterns, languages, locale, detection)
    findings = _core.detect(text, opts, "detect")
    return _to_scan_result(findings, text, "detect", opts["languages"])


def redact(text: str, categories: Optional[dict] = None, custom_patterns=None, languages=None, locale="en", detection=None) -> dict:
    opts = _normalize_options(categories, custom_patterns, languages, locale, detection)
    findings = _core.detect(text, opts, "redact")
    return _to_scan_result(findings, text, "redact", opts["languages"])


def mask(text: str, categories: Optional[dict] = None, custom_patterns=None, languages=None, locale="en", detection=None) -> dict:
    opts = _normalize_options(categories, custom_patterns, languages, locale, detection)
    findings = _core.detect(text, opts, "mask")
    return _to_scan_result(findings, text, "mask", opts["languages"])


def tokenize_text(text: str, categories: Optional[dict] = None, custom_patterns=None, languages=None, locale="en", detection=None) -> dict:
    opts = _normalize_options(categories, custom_patterns, languages, locale, detection)
    findings = _core.detect(text, opts, "tokenize")
    output_text, vault, tokenized = _core.tokenize(text, findings)
    return {"inputLength": len(text), "findings": tokenized, "outputText": output_text, "hasBlocking": False,
            "action": "tokenize", "languages": opts["languages"] or ["global"], "vault": vault}


def detokenize_text(text: str, vault: dict) -> dict:
    return {"outputText": _core.detokenize(text, vault)}


# ── Async, opt-in dictionary (L2) ─────────────────────────────────────────

async def detect_async(text: str, categories: Optional[dict] = None, custom_patterns=None, languages=None, locale="en", detection=None) -> dict:
    opts = _normalize_options(categories, custom_patterns, languages, locale, detection)
    result = await _core.detect_async(text, opts, "detect")
    return _to_scan_result(result["findings"], text, "detect", opts["languages"], result["degraded"])


async def redact_async(text: str, categories: Optional[dict] = None, custom_patterns=None, languages=None, locale="en", detection=None) -> dict:
    opts = _normalize_options(categories, custom_patterns, languages, locale, detection)
    result = await _core.detect_async(text, opts, "redact")
    return _to_scan_result(result["findings"], text, "redact", opts["languages"], result["degraded"])


async def mask_async(text: str, categories: Optional[dict] = None, custom_patterns=None, languages=None, locale="en", detection=None) -> dict:
    opts = _normalize_options(categories, custom_patterns, languages, locale, detection)
    result = await _core.detect_async(text, opts, "mask")
    return _to_scan_result(result["findings"], text, "mask", opts["languages"], result["degraded"])


async def tokenize_async(text: str, categories: Optional[dict] = None, custom_patterns=None, languages=None, locale="en", detection=None) -> dict:
    opts = _normalize_options(categories, custom_patterns, languages, locale, detection)
    result = await _core.detect_async(text, opts, "tokenize")
    output_text, vault, tokenized = _core.tokenize(text, result["findings"])
    out = {"inputLength": len(text), "findings": tokenized, "outputText": output_text, "hasBlocking": False,
           "action": "tokenize", "languages": opts["languages"] or ["global"], "vault": vault}
    if result["degraded"]:
        out["degraded"] = result["degraded"]
    return out


__all__ = [
    "detect", "redact", "mask", "tokenize_text", "detokenize_text",
    "detect_async", "redact_async", "mask_async", "tokenize_async",
    "PII_CATEGORIES", "PII_CATEGORIES_BY_ID", "category_label", "filter_categories_by_languages",
    "build_default_categories",
]
