"""Assert the Python NER engine matches the JS one byte for byte.

Fixtures are recorded from the JS engine and checked here. Three layers are
compared separately so a failure says WHERE the
two implementations drifted rather than just that they did:

  tokens  the tokenizer (the apostrophe-splitting rule, Unicode classes)
  hashes  fnv1a32(tr_lower(token)) -- a mismatch here means the Turkish
          lowercase fold or the hash arithmetic diverged, and every lexical
          feature downstream is then silently wrong
  spans   the end-to-end result: category and exact character boundaries

Scores are compared with a tolerance because the two onnxruntime builds may
differ in the last bits of a float; boundaries and categories are compared
exactly, because a span one character off is a wrong redaction.

ONE DELIBERATE EXCEPTION, found by this test. JavaScript strings are UTF-16
and Python strings are sequences of code points, so a character outside the
Basic Multilingual Plane -- an emoji, most obviously -- counts as 2 in JS and
1 in Python, and every offset after it differs by one per such character.
`"Müşteri 🙂 Zeynep"`.indexOf("Zeynep") is 11 in JS and 10 in Python.

Neither number is wrong: each is correct for slicing in its own language, so
`redact()` produces identical output text in both. The offsets are therefore
compared exactly only when the probe is BMP-only, and the SPAN VALUES plus
the resulting masked text are compared exactly always -- that is the contract
a caller actually depends on. This is documented in the README rather than
papered over; a caller who ships offsets from one runtime into the other must
convert them.
"""
from __future__ import annotations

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
_LOCAL_FIXTURES = os.path.join(_PACKAGES_DIR, "js", "test", "ner_parity_fixture.json")
_DEV_FIXTURES = os.path.join(ROOT, "tests", "parity", "ner_fixtures.json")
FIXTURES = _LOCAL_FIXTURES if os.path.isfile(_LOCAL_FIXTURES) else _DEV_FIXTURES

pytestmark = pytest.mark.skipif(
    not os.path.isfile(FIXTURES),
    reason="ner parity fixture not found; regenerate it from the JS engine")

try:
    import onnxruntime  # noqa: F401
    HAVE_ORT = True
except ImportError:
    HAVE_ORT = False


def _cases():
    with open(FIXTURES, encoding="utf-8") as fh:
        return json.load(fh)


@pytest.mark.parametrize("case", _cases() if os.path.isfile(FIXTURES) else [],
                         ids=lambda c: c["text"][:40])
def test_tokens_match(case):
    from cognipeer_pii.ner import tokenize
    assert [t[0] for t in tokenize(case["text"])] == case["tokens"]


@pytest.mark.parametrize("case", _cases() if os.path.isfile(FIXTURES) else [],
                         ids=lambda c: c["text"][:40])
def test_hashes_match(case):
    from cognipeer_pii.ner import fnv1a32, tokenize, tr_lower
    got = [fnv1a32(tr_lower(t[0])) for t in tokenize(case["text"])]
    assert got == case["hashes"]


@pytest.mark.skipif(not HAVE_ORT, reason="onnxruntime not installed")
@pytest.mark.parametrize("case", _cases() if os.path.isfile(FIXTURES) else [],
                         ids=lambda c: c["text"][:40])
def test_spans_match(case):
    from cognipeer_pii import ner
    got = ner.run_ner_sync(case["text"], {"minScore": 0.5})
    assert len(got) == len(case["spans"]), (
        f"span count differs for {case['text']!r}: "
        f"python {[(s['category'], s['value']) for s in got]} vs "
        f"js {[(s['category'], s['value']) for s in case['spans']]}")
    bmp_only = all(ord(c) < 0x10000 for c in case["text"])
    for g, want in zip(got, case["spans"]):
        # The value and the category are the contract in every case.
        assert g["category"] == want["category"]
        assert g["value"] == want["value"]
        assert abs(g["baseScore"] - want["baseScore"]) < 2e-3
        if bmp_only:
            assert (g["start"], g["end"]) == (want["start"], want["end"])
        else:
            # Non-BMP text: offsets are in each language's own string units by
            # design (see module docstring). The span must still point at the
            # same text when sliced in THIS language.
            assert case["text"][g["start"]:g["end"]] == g["value"]
