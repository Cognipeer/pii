"""The spelled-number scanner (spec B1-B6): number words, the shared gate table,
tiers A-D, the fusion rule and the false-positive guards. Mirrors
packages/js/test/spelled.js; both read ``spelled_fixtures.json`` (scout positives
and negatives, edge cases, a seeded random group), so a pass on both sides is
the parity proof. The explicit tier tests below do not use the fixture: their
expectations are written by hand from the spec.
"""

import asyncio
import json
import re
from pathlib import Path

import pytest

import cognipeer_pii as pii
from cognipeer_pii import ner as ner_module
from cognipeer_pii.spelled_digits import is_number_words_only

# Same lookup as test_parity.py: the packaged copy next to the JS tests first,
# the repository's tests/parity/ otherwise.
_PACKAGES_DIR = Path(__file__).resolve().parent.parent.parent
_LOCAL = _PACKAGES_DIR / "js" / "test" / "spelled_parity_fixture.json"
_DEV = _PACKAGES_DIR.parent / "tests" / "parity" / "spelled_fixtures.json"
FIXTURE = json.loads((_LOCAL if _LOCAL.is_file() else _DEV).read_text(encoding="utf-8"))

SPELLED = ["tc_kimlik", "creditCard", "tr_phone", "phone", "tr_iban", "iban", "tr_vkn"]

TRU = ["sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]


def words(digits: str) -> str:
    return " ".join(TRU[int(c)] for c in digits)


def spelled(text, *cats):
    r = pii.detect(text, categories={c: True for c in (cats or SPELLED)})
    return [(f["category"], f["value"], f["confidence"], f["evidence"]) for f in r["findings"]]


TCKN = "88778932822"      # checksum-valid
TCKN_BAD = "88778932821"
CARD = "4746814538401915"  # Luhn-valid
VKN = "1108436469"        # checksum-valid
VKN_BAD = "1108436460"
IBAN_D = "580006231797405429382577"  # TR + 24 digits, mod-97 valid
IBAN_BAD = IBAN_D[:-1] + "9"


# ── fixture cases ─────────────────────────────────────────────────────────

def _make_case_test(case):
    def _test():
        kw = {"categories": {c: True for c in case["categories"]}}
        if case.get("languages"):
            kw["languages"] = case["languages"]
        r = pii.detect(case["text"], **kw)
        actual = [(f["category"], f["value"], f["start"], f["end"], round(f["confidence"], 3), f["evidence"])
                  for f in r["findings"]]
        expected = [(e["category"], e["value"], e["start"], e["end"], e["confidence"], e["evidence"])
                    for e in case["expected"]]
        assert actual == expected, case["id"]
        for f in r["findings"]:
            assert f["evidence"][0] == "spelled digits" or "checksum" in " ".join(f["evidence"]), case["id"]
    _test.__name__ = "test_spelled_" + re.sub(r"[^0-9A-Za-z_]", "_", case["id"])
    return _test


for _case in FIXTURE["detect"]:
    if _case["group"] == "random":
        continue
    _t = _make_case_test(_case)
    globals()[_t.__name__] = _t


def test_fixture_random_group_matches():
    cases = [c for c in FIXTURE["detect"] if c["group"] == "random"]
    assert len(cases) >= 300
    for case in cases:
        _make_case_test(case)()


def test_fixture_has_the_scout_cases():
    groups = {}
    for c in FIXTURE["detect"]:
        groups.setdefault(c["group"], []).append(c["id"])
    assert len(groups["scout-positive"]) == 40
    assert len(groups["scout-negative"]) == 40
    assert len(groups["edge"]) >= 60


def test_every_negative_scout_case_stays_silent():
    for c in FIXTURE["detect"]:
        if c["group"] == "scout-negative":
            assert c["expected"] == [], c["id"]


# ── B1: the fold and the number words ─────────────────────────────────────

def test_every_table_word_is_a_number_word_in_every_case_style():
    for w in FIXTURE["numberWords"]["yes"] + FIXTURE["numberWords"]["yesPhrases"]:
        assert is_number_words_only(w), w


def test_other_words_are_not_number_words():
    for w in FIXTURE["numberWords"]["no"]:
        assert not is_number_words_only(w), w


def test_front_o_umlaut_never_becomes_the_tens_word_on():
    # "ön" / "ÖN" would fold to "on"; the raw token is checked
    assert not is_number_words_only("ön")
    assert not is_number_words_only("ÖN")
    assert is_number_words_only("on")
    assert spelled("tc ön " + words(TCKN), "tc_kimlik") == [("tc_kimlik", words(TCKN), 0.95, ["spelled digits"])]


def test_content_is_never_lower_cased_with_the_locale_dependent_call():
    import ast
    import inspect
    from cognipeer_pii import spelled_digits
    tree = ast.parse(inspect.getsource(spelled_digits))
    called = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert not called & {"lower", "upper", "casefold", "title"}


# ── the shared table ──────────────────────────────────────────────────────

_PY_TABLE = _PACKAGES_DIR / "python" / "cognipeer_pii" / "data" / "spelled_numbers.json"
_JS_TABLE = _PACKAGES_DIR / "js" / "data" / "spelled_numbers.json"


def test_both_ports_ship_the_same_table_file():
    assert _PY_TABLE.read_bytes() == _JS_TABLE.read_bytes()


def test_table_is_written_in_the_ascii_fold():
    table = json.loads(_PY_TABLE.read_text(encoding="utf-8"))
    assert set(table["gates"]) == {"TCKN", "CARD", "IBAN", "VKN", "PHONE"}
    for gtype, triggers in table["gates"].items():
        assert triggers, gtype
        for t in triggers:
            assert re.fullmatch(r"[a-z.]+(?: [a-z.]+)*", t), t
    for key, group in table["words"].items():
        for w in (group if isinstance(group, list) else group.keys()):
            assert re.fullmatch(r"[a-z]+", w), (key, w)
    for w in table["weak_anchors"]:
        assert w in table["words"]["tr_tens"] or w in table["words"]["en_unit"] or w in table["words"]["thousand"]
    assert table["limits"]["gate_window"] == 44
    assert table["limits"]["gate_max_filler_words"] == 2


# ── B3 / B4: the tiers, written by hand ───────────────────────────────────

def test_tier_a_validated_and_gated_keeps_todays_confidence_and_evidence():
    assert spelled("tc kimlik no " + words(TCKN)) == [("tc_kimlik", words(TCKN), 0.95, ["spelled digits"])]
    assert spelled("kart no " + words(CARD))[0][2:] == (0.9, ["spelled digits"])
    assert spelled("iban TR " + words(IBAN_D))[0][0] == "tr_iban"
    assert spelled("iban TR " + words(IBAN_D))[0][2:] == (0.9, ["spelled digits"])
    # the validator passing is enough without a trigger, as today
    assert spelled(words(TCKN))[0][2:] == (0.95, ["spelled digits"])


def test_tier_b_gated_canonical_length_validator_fails():
    for text, cat in [
        ("tc " + words(TCKN_BAD), "tc_kimlik"),
        ("kart no " + words(CARD[:-1] + "6"), "creditCard"),
        ("vergi no " + words(VKN_BAD), "tr_vkn"),
        ("iban TR " + words(IBAN_BAD), "tr_iban"),
    ]:
        out = spelled(text)
        assert len(out) == 1, text
        assert out[0][0] == cat
        assert out[0][2] == 0.6
        assert out[0][3] == ["spelled digits", "unverified"]


def test_tier_c_gated_wrong_length_takes_the_gates_category():
    out = spelled("tc " + words(TCKN[:8]))
    assert out == [("tc_kimlik", words(TCKN[:8]), 0.45, ["spelled digits", "length mismatch"])]
    out = spelled("kredi kartı " + words(CARD[:10]))
    assert out == [("creditCard", words(CARD[:10]), 0.45, ["spelled digits", "length mismatch"])]
    assert spelled("tc " + words(TCKN[:7])) == []  # fewer than 8 digits


def test_tier_d_truncated_iban_excludes_the_marker_from_the_span():
    text = "paylaşıyorum TR " + words(IBAN_D[:12]) + " ... isim Ali"
    out = spelled(text)
    assert out == [("iban", "TR " + words(IBAN_D[:12]), 0.5, ["spelled digits", "truncated"])]
    assert "..." not in out[0][1]
    for marker in ("…", " **", " xx"):
        assert len(spelled("TR " + words(IBAN_D[:12]) + marker)) == 1, marker
    assert spelled("TR " + words(IBAN_D[:9]) + " ...") == []  # fewer than 10 digits
    assert spelled("TR " + words(IBAN_D[:12])) == []  # no truncation marker, no trigger


def test_an_ungated_run_never_passes_without_a_validator():
    assert spelled(words(TCKN_BAD)) == []
    assert spelled(words(CARD[:-1] + "6")) == []
    assert spelled("TR " + words(IBAN_BAD)) == []
    assert spelled(words(VKN)) == []  # a VKN checksum alone is too weak


def test_the_gate_is_44_characters_two_fillers_and_no_sentence_punctuation():
    ok = "tc kimlik no " + words(TCKN_BAD)
    assert len(spelled(ok)) == 1
    assert spelled("tc kimlik no. " + words(TCKN_BAD)) == []
    assert spelled("tc kimlik no; " + words(TCKN_BAD)) == []
    assert spelled("tc kimlik no! " + words(TCKN_BAD)) == []
    assert spelled("tc kimlik no sorgusu için bunu " + words(TCKN_BAD)) == []
    assert spelled("tc " + "x" * 60 + " " + words(TCKN_BAD)) == []
    assert spelled(words(TCKN_BAD) + " tc kimlik no") == []  # right side does not gate
    assert len(spelled("tc: = \"(/# " + words(TCKN_BAD))) == 1


def test_the_nearest_trigger_wins_and_a_longer_one_wins_a_tie():
    out = spelled("tc kimlik no kart no " + words(CARD))
    assert [o[0] for o in out] == ["creditCard"]  # "tc kimlik no" is a gate too, but farther away
    out = spelled("tc kimlik no " + words(TCKN) + ", kart no " + words(CARD))
    assert [o[0] for o in out] == ["tc_kimlik", "creditCard"]
    out = spelled("vergi kimlik no " + words(VKN))
    assert [o[0] for o in out] == ["tr_vkn"]


def test_trigger_suffix_is_up_to_four_letters_on_words_of_four_or_more():
    bad = words(CARD[:-1] + "6")
    assert len(spelled("kartımın " + bad)) == 1
    assert spelled("kartlarımız " + bad) == []
    assert spelled("tcx " + words(TCKN_BAD)) == []
    assert spelled("etc " + words(TCKN_BAD)) == []


# ── B6: guards ────────────────────────────────────────────────────────────

def test_bin_poisons_the_whole_run():
    assert spelled("tc kimlik no " + words(TCKN[:5]) + " bin " + words(TCKN[5:])) == []
    assert spelled("tc kimlik no " + words(TCKN) + " bin") == []


def test_counting_progressions_are_rejected_behind_a_trigger():
    assert spelled("tc kimlik no bir iki üç dört beş altı yedi sekiz dokuz on") == []
    assert spelled("kart no dokuz sekiz yedi altı beş dört üç iki bir sıfır") == []
    assert spelled("kart no " + " ".join(["sıfır"] * 13)) == []
    # a phone trigger keeps a counted-out number a phone, as before
    assert spelled("tel bir iki üç dört beş altı yedi")[0][0] == "tr_phone"


def test_neighbour_words_mark_a_quantity():
    bad = words(CARD[:-1] + "6")
    assert spelled("kart no " + bad + " lira") == []
    assert len(spelled("kart no " + words(CARD) + " lira")) == 1  # a passing validator still wins
    assert spelled(words(TCKN) + " yaşında") == []
    assert spelled("saat " + words(TCKN)) == []
    assert spelled("₺ " + words(TCKN)) == []
    assert spelled("iPhone " + words(TCKN)) == []


def test_english_homographs_cannot_anchor_a_run():
    assert spelled("The invoice was paid on 2023-09-15 and on 12 October") == []
    assert spelled("Oh my god, one two three, this is not a number") == []
    assert spelled("on on on on on on on on on on on") == []


def test_hundreds_groups_need_a_trigger():
    text = "sıfır beş yüz otuz iki yüz kırk beş elli altı yetmiş sekiz"
    assert spelled(text) == []
    assert spelled("cep " + text)[0][:2] == ("tr_phone", text)


def test_ungated_phone_needs_its_prefix_or_a_phone_word():
    assert spelled("beş üç iki bir iki üç dört beş altı yedi") == []
    assert spelled("sıfır beş üç iki bir iki üç dört beş altı yedi")[0][0] == "tr_phone"


def test_a_disabled_category_gets_no_finding_even_when_the_gate_names_it():
    assert spelled("kart no " + words(CARD), "tc_kimlik") == []


# ── B5: fusion ────────────────────────────────────────────────────────────

@pytest.fixture
def mock_score_spans(monkeypatch):
    def _install(mock):
        monkeypatch.setattr(ner_module, "score_spans", mock)
    return _install


def _run_verified(text, person_span, mock_score_spans):
    start, end = person_span

    async def mock(t, spans, opts=None):
        return {
            "scores": [{**s, "agreement": None, "dominant": None} for s in spans],
            "candidates": [{
                "category": "person", "start": start, "end": end, "value": text[start:end], "baseScore": 0.9,
                "detector": "ner", "severity": "high", "label": "person", "evidence": ["cnn-ner:person score=0.90"],
            }],
            "degraded": [], "modelsAvailable": True,
        }
    mock_score_spans(mock)
    return asyncio.run(pii.detect_async(
        text, categories={"tc_kimlik": True, "person": True}, languages=["tr"],
        detection={"mode": "pattern+ner-verified"}))["findings"]


def test_a_person_span_of_number_words_never_beats_a_spelled_finding(mock_score_spans):
    text = "tc " + words(TCKN[:8])          # tier C, 0.45
    first_three = (3, 3 + len(words(TCKN[:3])))
    out = _run_verified(text, first_three, mock_score_spans)
    assert [f["category"] for f in out] == ["tc_kimlik"]
    assert (out[0]["start"], out[0]["end"]) == (3, len(text))


def test_a_person_span_with_a_real_word_still_competes(mock_score_spans):
    text = "tc " + words(TCKN[:8])
    out = _run_verified(text, (0, 3 + len("sekiz sekiz")), mock_score_spans)
    assert [f["category"] for f in out] == ["person"]


# ── the pre-check ─────────────────────────────────────────────────────────
# ``_may_hold_run`` skips the scan of a text that cannot hold a run. It must never
# change an output: the public function and the scan without the pre-check agree.

from cognipeer_pii.spelled_digits import (  # noqa: E402
    _fold, _fold_text, _may_hold_run, _scan, find_spelled_digit_candidates,
)

_ALL = set(SPELLED)
_TO_ASCII = str.maketrans("ıİşŞğĞüÜöÖçÇ", "iIsSgGuUoOcC")
_COMBINING_DOT = chr(0x307)
_NBSP = chr(0xA0)
_KELVIN = chr(0x212A)
_ASCII_LOWER = bytes.maketrans(bytes(range(65, 91)), bytes(range(97, 123)))


def _variants(text):
    upper = text.replace("i", "İ").replace("ı", "I").upper()
    return [text, upper, upper.replace("İ", "I" + _COMBINING_DOT), text.translate(_TO_ASCII), text.replace(" ", _NBSP)]


def test_precheck_fixture_cases():
    for case in FIXTURE["precheck"]["cases"]:
        assert _may_hold_run(case["text"]) is case["mayHold"], case["text"]
        if not case["mayHold"]:
            assert _scan(case["text"], _ALL) == [], case["text"]


def test_precheck_never_skips_a_text_with_a_finding_and_never_changes_an_output():
    seen_findings = 0
    texts = [c["text"] for c in FIXTURE["detect"]] + [c["text"] for c in FIXTURE["precheck"]["cases"]]
    for text in texts:
        for variant in _variants(text):
            full = _scan(variant, _ALL)
            assert find_spelled_digit_candidates(variant, _ALL) == full, variant
            if full:
                seen_findings += 1
                assert _may_hold_run(variant), variant
    assert seen_findings > 500


def test_precheck_fold_is_the_scanners_fold():
    # the letters of ``_fold`` up to the case of ASCII letters; a character that
    # folds to nothing is dropped, one that is not ASCII becomes "?"
    for text in ["BİR İKİ", "bır ıkı", "I" + _COMBINING_DOT + "KI", "üç dört", "ÖĞRETMEN", "bir" + _NBSP + "iki",
                 "bir" + _KELVIN, "bir’ iki", "\U0001F642"]:
        expected = _fold(text).replace(_NBSP, " ").encode("ascii", "replace")
        assert _fold_text(text) == expected.translate(_ASCII_LOWER), text
