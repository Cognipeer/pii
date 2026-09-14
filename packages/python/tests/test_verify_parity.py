"""Assert the Python `pattern+ner-verified` output matches the JS one.

Fixtures are recorded from the JS engine (the `VERIFY_PROBES` section) and
checked here -- same shape as
`test_ner_parity.py`, one layer down: this compares the FUSED findings a
caller actually sees (category, value, offsets, confidence), not raw model
output, so it also exercises `fuse_candidates` and the verify arithmetic in
`detector.py`, not just `ner.py`.

Confidence is compared with a tolerance (the two onnxruntime builds can
differ in the last bits of a float, and that difference is visible after
`agreeWeight`/floor arithmetic and rounding); category, value and (for
BMP-only probes) offsets are compared exactly, because a span one character
off is a wrong redaction. See `test_ner_parity.py`'s module docstring for why
offsets are only compared exactly on BMP-only text.
"""
from __future__ import annotations

import asyncio
import json
import os

import pytest

# This package ships a packaged copy of this fixture inside
# packages/js/test/. A development checkout that also has the monorepo's
# generator script keeps the canonical, generator-written copy at the
# repository root instead. Try the packaged location first so this file
# runs unmodified either way.
_PACKAGES_DIR = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
ROOT = os.path.dirname(_PACKAGES_DIR)
_LOCAL_FIXTURES = os.path.join(_PACKAGES_DIR, "js", "test", "verify_parity_fixture.json")
_DEV_FIXTURES = os.path.join(ROOT, "tests", "parity", "verify_fixtures.json")
FIXTURES = _LOCAL_FIXTURES if os.path.isfile(_LOCAL_FIXTURES) else _DEV_FIXTURES

pytestmark = pytest.mark.skipif(
    not os.path.isfile(FIXTURES),
    reason="verify parity fixture not found; regenerate it from the JS engine")

try:
    import onnxruntime  # noqa: F401
    HAVE_ORT = True
except ImportError:
    HAVE_ORT = False


def _cases():
    with open(FIXTURES, encoding="utf-8") as fh:
        return json.load(fh)


@pytest.mark.skipif(not HAVE_ORT, reason="onnxruntime not installed")
@pytest.mark.parametrize("case", _cases() if os.path.isfile(FIXTURES) else [],
                         ids=lambda c: c["text"][:40])
def test_verify_mode_findings_match(case):
    import cognipeer_pii as pii
    from cognipeer_pii import build_default_categories

    categories = build_default_categories()
    for k in categories:
        categories[k] = True

    async def run():
        return await pii.detect_async(
            case["text"], categories=categories, languages=["tr", "global"],
            detection={"mode": "pattern+ner-verified"})

    got = asyncio.run(run())
    findings = got["findings"]
    want = case["findings"]
    assert len(findings) == len(want), (
        f"finding count differs for {case['text']!r}: "
        f"python {[(f['category'], f['value']) for f in findings]} vs "
        f"js {[(f['category'], f['value']) for f in want]}")

    bmp_only = all(ord(c) < 0x10000 for c in case["text"])
    for g, w in zip(findings, want):
        assert g["category"] == w["category"]
        assert g["value"] == w["value"]
        assert abs(g["confidence"] - w["confidence"]) < 0.02
        if bmp_only:
            assert (g["start"], g["end"]) == (w["start"], w["end"])
        else:
            assert case["text"][g["start"]:g["end"]] == g["value"]
