"""BIO-constrained Viterbi decoding and the `score_spans` judge.

Mirrors the additions in packages/js/test/ner.js -- see that file for why
these are hand-made probability matrices rather than real model output: the
decoder's correctness must hold for ANY label set (7 today, 15 once the new
model ships), not just whatever the currently-shipped model happens to
predict.
"""
from __future__ import annotations

import os

import pytest

from cognipeer_pii.ner import (
    MODEL_DIR,
    WINDOW_OVERLAP,
    _argmax_decode,
    _build_label_index,
    _build_window_arrays,
    _compute_windows,
    _load,
    _run_window_group,
    _run_windows,
    _stitch_windows,
    _transition_allowed,
    _viterbi_decode,
    tokenize,
)

HAVE_MODEL = os.path.isfile(os.path.join(MODEL_DIR, "tagger.onnx"))
try:
    import onnxruntime  # noqa: F401
    HAVE_ORT = True
except ImportError:
    HAVE_ORT = False

LABELS7 = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]


# ── transitionAllowed ────────────────────────────────────────────────────

def test_transition_allowed_the_four_documented_illegal_transitions_and_their_legal_neighbours():
    O = ("O", None)
    b_per = ("B", "PER")
    i_per = ("I", "PER")
    b_org = ("B", "ORG")
    i_org = ("I", "ORG")

    # Illegal.
    assert _transition_allowed(None, i_per) is False, "start -> I-X"
    assert _transition_allowed(O, i_per) is False, "O -> I-X"
    assert _transition_allowed(b_per, i_org) is False, "B-X -> I-Y, X != Y"
    assert _transition_allowed(i_per, i_org) is False, "I-X -> I-Y, X != Y"

    # Legal.
    assert _transition_allowed(None, O) is True, "start -> O"
    assert _transition_allowed(None, b_per) is True, "start -> B-X"
    assert _transition_allowed(b_per, i_per) is True, "B-X -> I-X"
    assert _transition_allowed(i_per, i_per) is True, "I-X -> I-X"
    assert _transition_allowed(i_per, b_org) is True, "I-X -> B-Y (a new entity may always start)"
    assert _transition_allowed(b_per, O) is True, "B-X -> O"
    assert _transition_allowed(i_per, O) is True, "I-X -> O"


# ── viterbiDecode ────────────────────────────────────────────────────────

def test_viterbi_decode_forces_o_when_the_argmax_path_is_bio_illegal_at_the_very_start():
    probs = [
        [0.30, 0.05, 0.60, 0.02, 0.01, 0.01, 0.01],
        [0.10, 0.05, 0.05, 0.05, 0.05, 0.05, 0.65],
        [0.90, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01],
    ]
    assert [LABELS7[i] for i in _argmax_decode(probs)] == ["I-PER", "I-LOC", "O"]
    assert [LABELS7[i] for i in _viterbi_decode(probs, LABELS7)] == ["O", "O", "O"]


def test_viterbi_decode_keeps_a_clean_already_legal_sequence_unchanged():
    probs = [
        [0.05, 0.85, 0.02, 0.02, 0.02, 0.02, 0.02],
        [0.05, 0.02, 0.85, 0.02, 0.02, 0.02, 0.02],
        [0.90, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02],
    ]
    assert [LABELS7[i] for i in _viterbi_decode(probs, LABELS7)] == ["B-PER", "I-PER", "O"]


def test_viterbi_and_argmax_break_an_exact_tie_toward_the_lowest_label_index():
    probs = [[0.5, 0.5, 0, 0, 0, 0, 0]]
    assert _viterbi_decode(probs, LABELS7)[0] == 0
    assert _argmax_decode(probs)[0] == 0


def test_viterbi_decode_works_over_a_15_label_set_disallowing_a_cross_type_hop():
    labels15 = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC",
                "B-PHONE", "I-PHONE", "B-EMAIL", "I-EMAIL", "B-ID", "I-ID", "B-FIN", "I-FIN"]
    n = len(labels15)

    def row(hot):
        return [0.9 if k == hot else 0.1 / (n - 1) for k in range(n)]

    probs = [row(7), row(labels15.index("I-FIN"))]
    path = [labels15[i] for i in _viterbi_decode(probs, labels15)]
    assert path[0] == "B-PHONE"
    assert path[1] != "I-FIN"


def test_build_label_index_maps_each_type_and_omits_types_with_no_i_label():
    idx = _build_label_index(LABELS7)
    assert idx["PER"] == {"b": 1, "i": 2}
    assert idx["ORG"] == {"b": 3, "i": 4}
    assert "PHONE" not in idx, "this 7-label model has no PHONE label at all"


# ── score_spans / score_spans_sync (the judge) ──────────────────────────

@pytest.mark.skipif(not (HAVE_MODEL and HAVE_ORT), reason="needs the bundled model + onnxruntime")
def test_score_spans_null_agreement_for_absent_type_real_agreement_for_present_type():
    from cognipeer_pii.ner import score_spans_sync

    text = "Ahmet Yılmaz ile görüştüm, 0532 123 45 67 numarasından ulaşabilirsiniz."
    per_start = text.index("Ahmet")
    per_end = text.index("Yılmaz") + len("Yılmaz")
    phone_start = text.index("0532")
    spans = [
        {"start": per_start, "end": per_end, "type": "PER"},
        {"start": phone_start, "end": phone_start + 14, "type": "CRYPTO"},
        {"start": phone_start, "end": phone_start + 14, "type": "PHONE"},
    ]
    r = score_spans_sync(text, spans, {})
    assert r["scores"][1]["agreement"] is None, "no model has a CRYPTO label"
    assert r["scores"][1]["dominant"] is None
    import json, os
    import cognipeer_pii
    meta_path = os.path.join(os.path.dirname(cognipeer_pii.__file__), "model", "tagger.json")
    if "B-PHONE" in json.load(open(meta_path, encoding="utf-8"))["labels"]:
        assert r["scores"][2]["agreement"] > 0.5
    else:
        assert r["scores"][2]["agreement"] is None
    assert r["scores"][0]["agreement"] > 0.5, f"expected the CNN to agree PER is a person, got {r['scores'][0]['agreement']}"
    assert r["scores"][0]["dominant"] == "PER"
    # Same inference must also yield ordinary candidates -- no second model call.
    assert any(c["category"] == "person" and "Ahmet" in c["value"] for c in r["candidates"])


def test_score_spans_degrades_on_empty_text():
    import asyncio
    from cognipeer_pii.ner import score_spans

    r = asyncio.run(score_spans("", [{"start": 0, "end": 1, "type": "PER"}], {}))
    assert r["modelsAvailable"] is False
    assert r["scores"] == [{"start": 0, "end": 1, "type": "PER", "agreement": None, "dominant": None}]


# ── Overlapping windows: _compute_windows / _stitch_windows / batched _run_windows ──

def test_compute_windows_returns_a_single_window_covering_the_whole_text_when_it_fits():
    assert _compute_windows(56, 160, 32) == [(0, 56)]
    assert _compute_windows(160, 160, 32) == [(0, 160)], "exactly max_tokens still fits in one window"


def test_compute_windows_non_final_windows_are_full_length_and_overlap_by_exactly_window_overlap():
    assert WINDOW_OVERLAP == 32
    for num_tokens in (161, 200, 288, 289, 300, 320, 321, 1451, 4000):
        windows = _compute_windows(num_tokens, 160, 32)
        assert len(windows) >= 2, f"{num_tokens} tokens must need more than one window"
        for i in range(len(windows) - 1):
            assert windows[i][1] - windows[i][0] == 160, f"window {i} of {num_tokens} tokens must be full-length"
        for i in range(len(windows) - 1):
            overlap = windows[i][1] - windows[i + 1][0]
            assert overlap == 32, f"windows {i}/{i + 1} of {num_tokens} tokens must overlap by exactly WINDOW_OVERLAP"
        assert windows[0][0] == 0
        assert windows[-1][1] == num_tokens


def test_compute_windows_never_produces_a_runt_window_a_token_could_fall_entirely_outside_of():
    for num_tokens in range(161, 501, 7):
        windows = _compute_windows(num_tokens, 160, 32)
        for t in range(num_tokens):
            assert any(s <= t < e for s, e in windows), f"token {t} of {num_tokens} uncovered"


def test_stitch_windows_picks_the_window_farthest_from_an_edge_ties_favour_the_earlier_window():
    windows = [(0, 10), (6, 16)]  # tokens 6-9 are covered by both
    # Use (windowLabel, localIndex) markers instead of real probabilities --
    # _stitch_windows only ever indexes into these, it never inspects them.
    window_probs = [
        [("w0", i) for i in range(10)],
        [("w1", i) for i in range(10)],
    ]
    stitched = _stitch_windows(16, windows, window_probs)
    # Token 7: dist in w0 = min(7-0, 9-7) = 2; dist in w1 = min(7-6, 15-7) = 1 -> w0 wins.
    assert stitched[7] == ("w0", 7)
    # Token 8: dist in w0 = min(8-0, 9-8) = 1; dist in w1 = min(8-6, 15-8) = 2 -> w1 wins.
    assert stitched[8] == ("w1", 2)
    assert stitched[0] == ("w0", 0)
    assert stitched[15] == ("w1", 9)

    # Exact tie -> earlier (lower-start) window wins.
    tie_windows = [(0, 11), (2, 13)]
    tie_probs = [
        [("t0", i) for i in range(11)],
        [("t1", i) for i in range(11)],
    ]
    tie_stitched = _stitch_windows(13, tie_windows, tie_probs)
    assert tie_stitched[6] == ("t0", 6), "a tie must resolve to the earlier window"


@pytest.mark.skipif(not (HAVE_MODEL and HAVE_ORT), reason="needs the bundled model + onnxruntime")
def test_run_windows_batches_equal_length_windows_and_matches_running_each_alone():
    session, meta, char_to_id = _load()
    filler = "toplantı uzun sürdü ve herkes çok yorgun düştü ancak yine de görevini tamamladı . " * 20
    tokens = tokenize(filler)
    assert len(tokens) >= 150, "need enough filler tokens for three 50-token windows"
    windows = [(0, 50), (50, 100), (100, 150)]

    grouped = _run_windows(session, meta, char_to_id, tokens, windows)
    assert len(grouped) == 3

    sequential = []
    for w in windows:
        arrays = _build_window_arrays(tokens, w, meta, char_to_id)
        r = _run_window_group(session, [arrays])
        sequential.append(r[0])
    assert grouped == sequential, (
        "a batched call over same-length windows must be identical to running each window alone"
    )


@pytest.mark.skipif(not (HAVE_MODEL and HAVE_ORT), reason="needs the bundled model + onnxruntime")
def test_entity_placed_exactly_across_the_old_160_token_window_boundary_is_found_whole():
    from cognipeer_pii.ner import run_ner_sync

    # Build filler up to EXACTLY 159 tokens, then place a two-token PER
    # entity at token indices 159 and 160 -- the last token of the OLD
    # scheme's first window [0,160) and the first token of its second
    # window [160,320). Under the old non-overlapping scheme these were
    # decoded in separate session.run calls with no shared context, so the
    # name could come out split into two spans (or lose one half's tag
    # entirely). Under the new overlapping windows, token 160 falls in a
    # window that also fully covers token 159 with real context on both
    # sides, so the pair should stitch into ONE span.
    filler_sentence = "toplantı uzun sürdü ve herkes çok yorgun düştü ancak yine de görevini tamamladı . "
    filler = ""
    while len(tokenize(filler)) < 159:
        filler += filler_sentence
    filler_tokens = tokenize(filler)
    filler = filler[:filler_tokens[158][2]]  # keep exactly the first 159 tokens
    assert len(tokenize(filler)) == 159

    text = f"{filler} Ahmet Yılmaz sonrasında toplantı bitti ."
    toks = tokenize(text)
    ahmet_idx = next(i for i, t in enumerate(toks) if t[0] == "Ahmet")
    assert ahmet_idx == 159, 'the probe text must place "Ahmet" exactly at token index 159'
    assert toks[160][0] == "Yılmaz", 'and "Yılmaz" exactly at token index 160 -- the old boundary'

    spans = run_ner_sync(text, {})
    name_start = text.index("Ahmet")
    name_end = name_start + len("Ahmet Yılmaz")
    whole = next((s for s in spans if s["category"] == "person"
                  and s["start"] == name_start and s["end"] == name_end), None)
    assert whole is not None, f'expected one PER span covering "Ahmet Yılmaz" whole, got {spans}'
    partial = next((s for s in spans if s["category"] == "person"
                     and (s["start"] == name_start or s["end"] == name_end)
                     and not (s["start"] == name_start and s["end"] == name_end)), None)
    assert partial is None, f"expected no split PER span, got {partial}"
