"""Fusion-math tests for detection={"mode": "pattern+ner-verified"}.

Mirrors packages/js/test/verify.js case-for-case -- see that file's module
docstring for why `ner.score_spans` is mocked (injected agreements) rather
than run for real: the arithmetic in detector.py must hold with ANY model,
including the 7-label one shipped today which cannot produce a real
PHONE/EMAIL/ID/FIN agreement.

Mocking works because detector.py does ``from . import ner`` and then calls
``ner.score_spans(...)`` at call time, so monkeypatching the `score_spans`
attribute on the imported `cognipeer_pii.ner` module is visible to
detector.py too.
"""
from __future__ import annotations

import asyncio

import pytest

import cognipeer_pii as pii
from cognipeer_pii import detector as core
from cognipeer_pii import ner as ner_module


def cats(*ids):
    return {i: True for i in ids}


def agreement_mock(*agreements):
    """A fake score_spans that returns a fixed agreement (by call order,
    repeating the last value) and no CNN-only candidates."""
    call = {"n": 0}

    async def mock(text, spans, opts=None):
        i = call["n"] if call["n"] < len(agreements) else len(agreements) - 1
        a = agreements[i]
        call["n"] += 1
        return {
            "scores": [{**s, "agreement": a, "dominant": (s["type"] if a is not None else None)} for s in spans],
            "candidates": [],
            "degraded": [],
            "modelsAvailable": True,
        }

    return mock


@pytest.fixture
def mock_score_spans(monkeypatch):
    def _install(mock):
        monkeypatch.setattr(ner_module, "score_spans", mock)
    return _install


def test_default_verify_matches_the_documented_knob_defaults():
    assert core.DEFAULT_VERIFY == {
        "agreeWeight": 0.5, "floor": 0.25, "checksumFloor": 0.7, "contextFloor": 0.8, "dictionaryFloor": 0.5, "nerOnlyWeight": 0.6, "nerOnlyNumberWeight": 0.35,
    }


def test_resolve_verify_options_overrides_only_the_knobs_the_caller_sets():
    v = core.resolve_verify_options({"verify": {"agreeWeight": 0.9}})
    assert v["agreeWeight"] == 0.9
    assert v["floor"] == 0.25


def test_high_agreement_on_a_checksum_backed_candidate_noisy_ors_it_up(mock_score_spans):
    text = "10000000146"  # valid TCKN (checksum-validated)
    mock_score_spans(agreement_mock(0.9))

    async def run():
        return await pii.detect_async(text, categories=cats("tc_kimlik"), languages=["tr"],
                                       detection={"mode": "pattern+ner-verified"})
    r = asyncio.run(run())
    assert len(r["findings"]) == 1
    f = r["findings"][0]
    assert "checksum/format validated" in f["evidence"]
    assert "ner-verify a=0.90" in f["evidence"]
    baseline = pii.detect(text, categories=cats("tc_kimlik"), languages=["tr"])
    assert f["confidence"] >= baseline["findings"][0]["confidence"]


def test_low_agreement_on_a_checksum_backed_candidate_pulled_toward_checksum_floor(mock_score_spans):
    text = "10000000146"
    mock_score_spans(agreement_mock(0.2))

    async def run():
        return await pii.detect_async(text, categories=cats("tc_kimlik"), languages=["tr"],
                                       detection={"mode": "pattern+ner-verified", "minConfidence": 0})
    r = asyncio.run(run())
    baseline = pii.detect(text, categories=cats("tc_kimlik"), languages=["tr"])
    base = baseline["findings"][0]["confidence"]
    expected = base * (0.7 + (1 - 0.7) * (0.2 / 0.5))  # checksumFloor = 0.7
    assert len(r["findings"]) >= 1
    assert abs(r["findings"][0]["confidence"] - round(expected, 3)) < 0.01
    assert r["findings"][0]["confidence"] > 0, "must never floor to exactly zero"


def test_low_agreement_with_no_checksum_uses_the_generic_floor(mock_score_spans):
    text = "contact me at a@b.com"
    mock_score_spans(agreement_mock(0.0))

    async def run():
        return await pii.detect_async(text, categories=cats("email"),
                                       detection={"mode": "pattern+ner-verified", "minConfidence": 0})
    r = asyncio.run(run())
    baseline = pii.detect(text, categories=cats("email"))
    base = baseline["findings"][0]["confidence"]
    expected = base * 0.25  # floor = 0.25, agreement 0
    assert abs(r["findings"][0]["confidence"] - round(expected, 3)) < 0.01


def test_dictionary_candidate_uses_dictionary_floor(mock_score_spans):
    text = "Bugün Can çok mutluydu."
    mock_score_spans(agreement_mock(0.1))

    async def run_verified():
        return await pii.detect_async(text, categories=cats("person"), languages=["tr"],
                                       detection={"mode": "pattern+ner-verified", "minConfidence": 0})

    async def run_dict():
        return await pii.detect_async(text, categories=cats("person"), languages=["tr"],
                                       detection={"mode": "pattern+dictionary", "minConfidence": 0})
    r = asyncio.run(run_verified())
    baseline = asyncio.run(run_dict())
    base = baseline["findings"][0]["confidence"]
    expected = base * (0.5 + 0.5 * (0.1 / 0.5))  # dictionaryFloor = 0.5
    assert abs(r["findings"][0]["confidence"] - round(expected, 3)) < 0.01


def test_agreement_none_passes_the_candidate_through_unchanged(mock_score_spans):
    text = "Sipariş 4111 2222 3333 numarasıyla oluşturuldu."
    mock_score_spans(agreement_mock(None))

    async def run():
        return await pii.detect_async(text, categories=cats("creditCard", "phone"),
                                       detection={"mode": "pattern+ner-verified", "minConfidence": 0})
    r = asyncio.run(run())
    baseline = pii.detect(text, categories=cats("creditCard", "phone"))
    assert len(r["findings"]) == len(baseline["findings"])
    for a, b in zip(r["findings"], baseline["findings"]):
        assert a["confidence"] == b["confidence"]
        assert not any(e.startswith("ner-verify") for e in a["evidence"])


def test_every_non_name_category_outside_the_map_passes_through_untouched():
    for cat_id in ["url", "ipAddress", "apiKey", "swift", "cryptoWallet", "birthDate", "socialHandle"]:
        assert core.CATEGORY_TO_CNN_TYPE.get(cat_id) is None, f"{cat_id} must not be judged"


def test_cnn_only_identifier_span_with_no_overlap_enters_at_score_times_ner_only_weight(mock_score_spans):
    text = "irrelevant text with no phone-shaped substring"

    async def mock(t, spans, opts=None):
        return {
            "scores": [{**s, "agreement": None, "dominant": None} for s in spans],
            "candidates": [{
                "category": "phone", "start": 5, "end": 15, "value": text[5:15], "baseScore": 0.8,
                "detector": "ner", "severity": "high", "label": "phone", "evidence": ["cnn-ner:phone score=0.80"],
            }],
            "degraded": [], "modelsAvailable": True,
        }
    mock_score_spans(mock)

    async def run():
        return await pii.detect_async(text, categories={}, detection={"mode": "pattern+ner-verified", "minConfidence": 0})
    r = asyncio.run(run())
    f = next((x for x in r["findings"] if x["category"] == "phone"), None)
    assert f is not None, "the CNN-only phone span must appear"
    assert abs(f["confidence"] - 0.8 * 0.35) < 0.01  # nerOnlyNumberWeight = 0.35
    assert any(e.startswith("ner-only weight=") for e in f["evidence"])


def test_cnn_only_identifier_span_suppressed_when_a_pattern_candidate_already_overlaps(mock_score_spans):
    text = "call 0532 123 45 67 now"
    phone_start = text.index("0532")
    phone_end = phone_start + len("0532 123 45 67")

    async def mock(t, spans, opts=None):
        return {
            "scores": [{"start": phone_start, "end": phone_end, "type": "PHONE", "agreement": 0.6, "dominant": "PHONE"}],
            "candidates": [{
                "category": "phone", "start": phone_start, "end": phone_end, "value": text[phone_start:phone_end],
                "baseScore": 0.8, "detector": "ner", "severity": "high", "label": "phone",
                "evidence": ["cnn-ner:phone score=0.80"],
            }],
            "degraded": [], "modelsAvailable": True,
        }
    mock_score_spans(mock)

    async def run():
        return await pii.detect_async(text, categories=cats("phone"), detection={"mode": "pattern+ner-verified", "minConfidence": 0})
    r = asyncio.run(run())
    phone_findings = [f for f in r["findings"] if f["category"] == "phone"]
    assert len(phone_findings) == 1, "must not double-count the same span"


def test_cnn_per_org_loc_spans_still_enter_unconditionally(mock_score_spans):
    text = "irrelevant text"

    async def mock(t, spans, opts=None):
        return {
            "scores": [{**s, "agreement": None, "dominant": None} for s in spans],
            "candidates": [{
                "category": "person", "start": 0, "end": 5, "value": text[0:5], "baseScore": 0.77,
                "detector": "ner", "severity": "high", "label": "person", "evidence": ["cnn-ner:person score=0.77"],
            }],
            "degraded": [], "modelsAvailable": True,
        }
    mock_score_spans(mock)

    async def run():
        return await pii.detect_async(text, categories=cats("person"), detection={"mode": "pattern+ner-verified", "minConfidence": 0})
    r = asyncio.run(run())
    assert any(f["category"] == "person" and f["value"] == text[0:5] for f in r["findings"])


def test_default_min_confidence_is_0_4_but_explicit_0_is_respected(mock_score_spans):
    text = "Bugün Can çok mutluydu."
    mock_score_spans(agreement_mock(0.0))

    async def run(min_confidence=None):
        detection = {"mode": "pattern+ner-verified"}
        if min_confidence is not None:
            detection["minConfidence"] = min_confidence
        return await pii.detect_async(text, categories=cats("person"), languages=["tr"], detection=detection)

    without_override = asyncio.run(run())
    assert len(without_override["findings"]) == 0, "a low-confidence, low-agreement hit must be filtered by the 0.4 default"
    with_zero = asyncio.run(run(0))
    assert len(with_zero["findings"]) == 1, "an explicit minConfidence: 0 must be respected, not treated as unset"


# ── Unvalidated card candidates ('pattern+ner-verified' only) ──────────────

def test_luhn_failing_card_near_a_keyword_survives_min_confidence(mock_score_spans):
    text = "kart no 4960778169641853 ile odeme basarisiz oldu"  # fails Luhn
    mock_score_spans(agreement_mock(None))

    async def run():
        return await pii.detect_async(text, categories=cats("creditCard"), languages=["tr"],
                                       detection={"mode": "pattern+ner-verified"})
    r = asyncio.run(run())
    f = next((x for x in r["findings"] if x["category"] == "creditCard"), None)
    assert f is not None, "the unvalidated card candidate must survive the 0.4 default minConfidence"
    assert f["value"] == "4960778169641853"
    assert "luhn failed" in f["evidence"]
    assert "checksum/format validated" not in f["evidence"]
    assert any(e.startswith('context word "') for e in f["evidence"])


def test_luhn_failing_card_with_no_keyword_and_disagreeing_judge_does_not_survive(mock_score_spans):
    text = "rastgele 4960778169641853 numara burada"  # same digits, no card keyword
    mock_score_spans(agreement_mock(0))

    async def run():
        return await pii.detect_async(text, categories=cats("creditCard"),
                                       detection={"mode": "pattern+ner-verified"})
    r = asyncio.run(run())
    assert not any(f["category"] == "creditCard" for f in r["findings"])


def test_unvalidated_card_candidate_never_appears_outside_pattern_ner_verified():
    text = "kart no 4960778169641853 ile odeme basarisiz oldu"
    plain = pii.detect(text, categories=cats("creditCard"), languages=["tr"])
    assert len(plain["findings"]) == 0

    async def run_dict_ner():
        return await pii.detect_async(text, categories=cats("creditCard"), languages=["tr"],
                                       detection={"mode": "pattern+dictionary+ner"})
    dict_ner = asyncio.run(run_dict_ner())
    assert len([f for f in dict_ner["findings"] if f["category"] == "creditCard"]) == 0


def test_disabled_credit_card_category_gets_no_unvalidated_card_candidate(mock_score_spans):
    text = "kart no 4960778169641853 ile odeme basarisiz oldu"
    mock_score_spans(agreement_mock(None))

    async def run():
        return await pii.detect_async(text, categories=cats("phone"), languages=["tr"],
                                       detection={"mode": "pattern+ner-verified"})
    r = asyncio.run(run())
    assert not any(f["category"] == "creditCard" for f in r["findings"])


# ── Spelled digits are never judged by the CNN ──────────────────────────────

def test_spelled_digit_candidate_passes_through_unchanged_never_judged(mock_score_spans):
    text = "bir sıfır sıfır sıfır sıfır sıfır sıfır sıfır bir dört altı"  # spelled TCKN
    saw_spelled_span = {"v": False}

    async def mock(t, spans, opts=None):
        for s in spans:
            if s["start"] == 0 and s["end"] == len(text):
                saw_spelled_span["v"] = True
        return {
            "scores": [{**s, "agreement": 0.0, "dominant": None} for s in spans],
            "candidates": [], "degraded": [], "modelsAvailable": True,
        }
    mock_score_spans(mock)

    async def run():
        return await pii.detect_async(text, categories=cats("tc_kimlik"), languages=["tr"],
                                       detection={"mode": "pattern+ner-verified", "minConfidence": 0})
    r = asyncio.run(run())
    assert not saw_spelled_span["v"], "the spelled-digit span must never be sent to ner.score_spans"
    f = next((x for x in r["findings"] if x["category"] == "tc_kimlik"), None)
    assert f is not None, "the spelled TCKN must still be reported"
    assert f["confidence"] == 0.95
    assert not any(e.startswith("ner-verify") for e in f["evidence"])


def test_model_unavailable_behaves_like_pattern_dictionary_plus_a_degraded_note(mock_score_spans):
    async def mock(t, spans, opts=None):
        return {"scores": [], "candidates": [], "degraded": [{"reason": "NER model unavailable: boom"}], "modelsAvailable": False}
    mock_score_spans(mock)

    text = "Sayın Ahmet Yılmaz, talebiniz alındı."

    async def run_verified():
        return await pii.detect_async(text, categories=cats("person"), languages=["tr"],
                                       detection={"mode": "pattern+ner-verified", "minConfidence": 0})

    async def run_dict():
        return await pii.detect_async(text, categories=cats("person"), languages=["tr"],
                                       detection={"mode": "pattern+dictionary", "minConfidence": 0})
    verified = asyncio.run(run_verified())
    dictionary_only = asyncio.run(run_dict())
    assert [(f["category"], f["value"], f["confidence"]) for f in verified["findings"]] == \
        [(f["category"], f["value"], f["confidence"]) for f in dictionary_only["findings"]]
    assert any(d.startswith("ner-verify:") for d in verified["degraded"])
