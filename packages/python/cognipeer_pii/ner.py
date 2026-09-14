"""L3 -- the bundled char-CNN NER tagger. CPU-only, ~0.7 MB, no download.

This replaces the BERT-based L3 an earlier iteration of this package shipped.
That one needed a 421 MB model the user had to fetch themselves, cost
750 MB-1.5 GB resident, and topped out around 20-45 requests/second. This one
is a 0.73 MB int8 ONNX graph bundled inside the package.

`onnxruntime` and `numpy` are an optional extra (`pip install pii[ner]`).
Without them, or with `mode` left at its default, nothing here is imported and
the pattern/dictionary tiers keep working with zero dependencies.

Everything below the model -- tokenisation, character ids, the FNV-1a word
hash, the shape features, BIO span merging -- is duplicated almost line for
line in `packages/js/src/ner.js`, and `tests/parity/` asserts the two return
identical spans. Change one, change the other.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import re
import unicodedata
from functools import lru_cache
from typing import List, Optional, Tuple

from .confidence import trim_entity_span

_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(_HERE, "model")

TOKEN_RE = re.compile(r"[^\W_]+|[^\s\w]|_", re.UNICODE)
_TRIM_CHARS = " \t'\u2019`\u00b4,;:!?\"()[]"
_APOSTROPHES = ("'", "\u2019", "\u00b4", "`")
_LOWER_TAIL_RE = re.compile(r"^[^\W\dA-ZÇĞİÖŞÜ_]+$", re.UNICODE)

# Only PER/ORG/LOC exist in the model shipped today (see model/tagger.json's
# "labels"); PHONE/EMAIL/ID/FIN are here so this file needs no changes the day
# a 15-label model (adding those four types) is dropped in -- `_decode_spans`
# and `score_spans` both key off of `meta["labels"]`, never off a hardcoded
# count.
SEVERITY_BY_CATEGORY = {
    "person": "high", "organization": "medium", "location": "low",
    "phone": "high", "email": "high", "id": "high", "fin": "high",
}
TYPE_TO_CATEGORY = {
    "PER": "person", "ORG": "organization", "LOC": "location",
    "PHONE": "phone", "EMAIL": "email", "ID": "id", "FIN": "fin",
}

DEFAULT_MAX_CHARS = 20000
DEFAULT_TIMEOUT_S = 1.5

# A single window only covers `max_tokens` (160) tokens, and the model's
# receptive field (~15-31 tokens, depending on the dilation stack) means a
# token near a window edge is decoded with little or no context on the
# missing side. WINDOW_OVERLAP is how many tokens two consecutive windows
# share, so every token gets a "clean" copy of itself with real context on
# BOTH sides in at least one window, as long as the text is long enough to
# offer it. Kept in sync with ner.js's WINDOW_OVERLAP -- the stitching in
# `_stitch_windows` depends on both languages picking the exact same
# boundaries.
WINDOW_OVERLAP = 32

_session = None
_meta: Optional[dict] = None
_char_to_id: Optional[dict] = None
_semaphores: dict = {}


def _load():
    global _session, _meta, _char_to_id
    if _session is not None:
        return _session, _meta, _char_to_id
    import onnxruntime as ort  # optional dependency -- see module docstring

    with open(os.path.join(MODEL_DIR, "tagger.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    opts = ort.SessionOptions()
    # One thread beats many for a graph this small: the per-op fan-out costs
    # more than the work it parallelises, and it keeps an embedding
    # application's CPU accounting predictable.
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(os.path.join(MODEL_DIR, "tagger.onnx"), opts,
                                   providers=["CPUExecutionProvider"])
    char_to_id = {c: i + 2 for i, c in enumerate(meta["char_vocab"])}
    _session, _meta, _char_to_id = session, meta, char_to_id
    return session, meta, char_to_id


def fnv1a32(s: str) -> int:
    h = 0x811C9DC5
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def tr_lower(s: str) -> str:
    """'I' -> 'ı' and 'İ' -> 'i' before lowercasing, so an ALL-CAPS Turkish
    mention hashes to the same bucket as its normal-case form."""
    return s.replace("I", "ı").replace("İ", "i").lower()


def tokenize(text: str) -> List[Tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def _shape_intrinsic(token: str) -> tuple:
    """Every `_shape` feature EXCEPT the two position-dependent ones
    (index==0, index==n-1) -- a pure function of the token string alone.
    Split out of `_shape` so it can be memoised: a batch of short Turkish
    sentences reuses the same function words, punctuation and names heavily,
    so most tokens hit this cache after their first occurrence (measured:
    `_shape` was ~14.6k calls on 800 profiling sentences against far fewer
    distinct tokens). Bounded by `_SHAPE_INTRINSIC_CACHED`'s `lru_cache`.
    """
    letters = [c for c in token if c.isalpha()]
    ln = len(token)
    first_upper = bool(letters) and token[0].isupper()
    all_upper = bool(letters) and all(c.isupper() for c in letters)
    all_lower = bool(letters) and all(c.islower() for c in letters)
    has_digit = any(c.isdigit() for c in token)
    all_digit = bool(token) and all(c.isdigit() for c in token)
    is_punct = bool(token) and not any(c.isalnum() for c in token)
    is_apos = token in ("'", "’", "´", "`")
    return (
        1.0 if first_upper and not all_upper else 0.0,
        1.0 if all_upper and ln > 1 else 0.0,
        1.0 if all_lower else 0.0,
        1.0 if has_digit else 0.0,
        1.0 if all_digit else 0.0,
        1.0 if is_punct else 0.0,
        1.0 if is_apos else 0.0,
        1.0 if ln <= 2 else 0.0,
        1.0 if 3 <= ln <= 6 else 0.0,
        1.0 if ln >= 12 else 0.0,
        # 13-16 (models with n_shape >= 16): identifier shape
        1.0 if 7 <= ln <= 11 else 0.0,
        1.0 if all_digit and token[0] == "0" else 0.0,
        1.0 if all_digit and ln in (10, 11) else 0.0,
        1.0 if has_digit and letters else 0.0,
    )


# Bounded: distinct token strings across a process's lifetime are effectively
# an open set (names, ids, ...), so this is an LRU, not an ever-growing dict.
_SHAPE_INTRINSIC_CACHED = lru_cache(maxsize=20000)(_shape_intrinsic)


def _shape(token: str, index: int, n: int) -> List[float]:
    ip = _SHAPE_INTRINSIC_CACHED(token)
    return [
        ip[0], ip[1], ip[2], ip[3], ip[4], ip[5], ip[6],
        1.0 if index == 0 else 0.0,
        1.0 if index == n - 1 else 0.0,
        ip[7], ip[8], ip[9], ip[10], ip[11], ip[12], ip[13],
    ]


def _decode_spans(text: str, tokens, tag_ids, scores, labels):
    out, cur = [], None
    for i, tid in enumerate(tag_ids):
        label = labels[tid] if 0 <= tid < len(labels) else "O"
        _, ts, te = tokens[i]
        if label == "O":
            if cur:
                out.append(cur)
                cur = None
            continue
        prefix, typ = label.split("-", 1)
        sc = scores[i]
        if cur and cur["type"] == typ and prefix == "I" and ts - cur["end"] <= 1:
            cur["end"] = te
            cur["scores"].append(sc)
        else:
            if cur:
                out.append(cur)
            cur = {"type": typ, "start": ts, "end": te, "scores": [sc]}
    if cur:
        out.append(cur)
    spans = []
    for s in out:
        # Trim edge characters an entity can never legitimately start or end
        # with. The tagger occasionally pulls a Turkish suffix apostrophe into
        # the span ("Ahmet Yılmaz'"), and a span that is one character wrong is
        # a wrong redaction. A trailing '.' is deliberately NOT trimmed --
        # "Cognipeer Teknoloji A.Ş." needs it.
        # Shared with the dictionary tier so both report the same boundaries --
        # see confidence.trim_entity_span for the Turkish suffix rule.
        s["start"], s["end"] = trim_entity_span(text, s["start"], s["end"])
        value = text[s["start"]:s["end"]]
        if not value.strip():
            continue
        score = sum(s["scores"]) / len(s["scores"])
        category = TYPE_TO_CATEGORY[s["type"]]
        spans.append({
            "category": category, "start": s["start"], "end": s["end"], "value": value,
            "baseScore": score, "detector": "ner",
            "severity": SEVERITY_BY_CATEGORY[category], "label": category,
            "evidence": [f"cnn-ner:{category} score={score:.2f}"],
        })
    return spans


_NEG_INF = float("-inf")


def _argmax_decode(probs_list):
    """Per-token independent argmax, vectorised. Ties -> lowest label index
    (first strict `>` wins): NumPy's `argmax` returns the FIRST occurrence of
    the maximum value along an axis, which is exactly that tie-break -- this
    keeps the refactor byte-identical to the pre-Viterbi code path, and to
    the pure-Python loop this replaced (verified independently on 20,000
    random probability matrices, ties included, plus every stitched matrix
    produced by a 1,000-row frozen held-out split)."""
    if not probs_list:
        return []
    import numpy as np

    arr = np.asarray(probs_list, dtype=np.float64)
    return np.argmax(arr, axis=1).tolist()


def _parse_labels(labels):
    """[(prefix, type)] per label, in label-index order. type is None for O."""
    out = []
    for l in labels:
        if l == "O":
            out.append(("O", None))
        else:
            prefix, typ = l.split("-", 1)
            out.append((prefix, typ))
    return out


def _transition_allowed(prev_meta, cur_meta):
    """BIO legality of a transition. prev_meta is None for "sequence start".
    Disallowed: start->I-X, O->I-X, and I-X preceded by anything but B-X/I-X
    of the SAME X (this one rule also covers B-X->I-Y and I-X->I-Y, X != Y).
    O and B-X are legal from every predecessor, start included.

    Ported 1:1 from ner.js's transitionAllowed; keep in sync.
    """
    cur_prefix, cur_type = cur_meta
    if cur_prefix != "I":
        return True
    if prev_meta is None:
        return False
    prev_prefix, prev_type = prev_meta
    if prev_type != cur_type:
        return False
    return prev_prefix in ("B", "I")


# `labels` is a fixed model property -- the exact same list object every
# call, for the one model `_load()` ever populates in a process -- so the
# per-label metadata Viterbi needs (parsed prefix/type, which labels are
# legal at sequence start, which labels may precede each I-x label) is
# computed once and cached here rather than rebuilt on every
# `_viterbi_decode` call. Keyed by `id(labels)` and bounded (cleared if it
# somehow grows past a handful of entries; in practice exactly one model, one
# entry, for the lifetime of the process).
_label_structure_cache: dict = {}


def _get_label_structure(labels):
    key = id(labels)
    cached = _label_structure_cache.get(key)
    if cached is not None and cached[0] is labels:
        return cached[1]
    meta = _parse_labels(labels)
    n_labels = len(labels)
    start_allowed = [_transition_allowed(None, meta[k]) for k in range(n_labels)]
    # For each I-x label, its legal predecessors (B-x/I-x of the SAME type --
    # at most two, out of n_labels total). Precomputing this turns the O(n_labels)
    # predecessor scan the pure-Python version did at every token into an O(1)-2)
    # one, which matters more as n_labels grows (7 -> 15 with PHONE/EMAIL/ID/FIN).
    pred_idx_for = [None] * n_labels
    for k in range(n_labels):
        prefix, typ = meta[k]
        if prefix == "I":
            pred_idx_for[k] = [kp for kp in range(n_labels)
                                if meta[kp][1] == typ and meta[kp][0] in ("B", "I")]
    structure = {"n_labels": n_labels, "start_allowed": start_allowed, "pred_idx_for": pred_idx_for}
    if len(_label_structure_cache) > 8:
        _label_structure_cache.clear()
    _label_structure_cache[key] = (labels, structure)
    return structure


def _viterbi_decode(probs_list, labels):
    """BIO-constrained Viterbi over log-softmax scores (no learned transition
    weights -- transitions are hard-allowed/disallowed per
    `_transition_allowed`). Tie-breaking is the lowest label index, via a
    strict `>` comparison scanned in ascending index order -- reproduced
    identically in ner.js's `viterbiDecode` so the two runtimes decode the
    same probability matrix into the same label path.

    The log-softmax matrix is built with one vectorised NumPy call rather
    than a Python-level `math.log` per (token, label) cell -- measured as the
    majority of this function's cost (226k `math.log` calls across an
    800-sentence profiling run, n_labels=15). Verified bit-identical to
    `math.log` on 400k+ float64 samples on this platform, and the full
    decoded path verified identical to the pre-vectorisation pure-Python
    version on 20,000 random probability matrices (ties included) plus every
    stitched matrix from a 1,000-row frozen held-out split. The DP recurrence
    itself stays plain Python
    (over per-token label-count-sized lists): at n_labels=15 and typical
    Turkish-sentence lengths, per-step NumPy call overhead outweighs the
    arithmetic it would save.
    """
    import numpy as np

    n = len(probs_list)
    struct = _get_label_structure(labels)
    n_labels = struct["n_labels"]
    start_allowed = struct["start_allowed"]
    pred_idx_for = struct["pred_idx_for"]

    probs_arr = np.asarray(probs_list, dtype=np.float64)
    log_probs = np.log(np.maximum(probs_arr, 1e-300)).tolist()

    dp = [[_NEG_INF] * n_labels for _ in range(n)]
    back = [[-1] * n_labels for _ in range(n)]

    for k in range(n_labels):
        if start_allowed[k]:
            dp[0][k] = log_probs[0][k]

    for i in range(1, n):
        prev = dp[i - 1]
        row_max_val = max(prev)
        row_max_idx = prev.index(row_max_val) if row_max_val > _NEG_INF else -1
        lp = log_probs[i]
        cur = dp[i]
        cur_back = back[i]
        for k in range(n_labels):
            idxs = pred_idx_for[k]
            if idxs is None:
                cur[k] = _NEG_INF if row_max_val == _NEG_INF else row_max_val + lp[k]
                cur_back[k] = row_max_idx
            else:
                best_val = _NEG_INF
                best_idx = -1
                for kp in idxs:
                    v = prev[kp]
                    if v > best_val:
                        best_val = v
                        best_idx = kp
                cur[k] = _NEG_INF if best_val == _NEG_INF else best_val + lp[k]
                cur_back[k] = best_idx

    best_val = _NEG_INF
    best_idx = 0
    last = dp[n - 1]
    for k in range(n_labels):
        if last[k] > best_val:
            best_val = last[k]
            best_idx = k
    path = [0] * n
    path[n - 1] = best_idx
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i][path[i]]
    return path


def _build_label_index(labels):
    """type ('PER', 'PHONE', ...) -> {"b": labelIndex, "i": labelIndex}, only
    for types this model has both a B- and I- label for."""
    idx = {}
    for k, l in enumerate(labels):
        if l == "O":
            continue
        prefix, typ = l.split("-", 1)
        entry = idx.setdefault(typ, {"b": -1, "i": -1})
        if prefix == "B":
            entry["b"] = k
        elif prefix == "I":
            entry["i"] = k
    return idx


def _compute_windows(num_tokens: int, max_tokens: int, overlap: int) -> List[Tuple[int, int]]:
    """Token-index windows (start, end) covering [0, num_tokens). A single
    window when the whole text fits; otherwise `max_tokens`-sized windows
    advancing by `max_tokens - overlap` so consecutive windows share
    `overlap` tokens. Non-final windows are always exactly `max_tokens` long
    (only the last one may be shorter) -- `_run_windows` relies on that to
    batch windows of equal length without ever padding one.

    Ported 1:1 from ner.js's computeWindows; keep in sync.
    """
    if num_tokens <= max_tokens:
        return [(0, num_tokens)]
    stride = max(max_tokens - overlap, 1)
    windows = []
    start = 0
    while True:
        end = min(start + max_tokens, num_tokens)
        windows.append((start, end))
        if end >= num_tokens:
            break
        start += stride
    return windows


def _char_id_row_for(token: str) -> tuple:
    """Char-id row for `token`, zero-padded to the model's `max_word_len`
    (id 0 for "no char here", id 1 for "char not in vocab", matching the
    original `np.zeros(...)` + `.get(c, 1)` fill exactly). Depends only on
    the loaded model's `char_to_id`/`max_word_len`, fixed for the process
    once `_load()` has run -- cached per distinct token string.
    """
    length = _meta["max_word_len"]
    row = [0] * length
    for j, c in enumerate(token[:length]):
        row[j] = _char_to_id.get(c, 1)
    return tuple(row)


# Bounded LRUs, not unbounded dicts: distinct token strings over a process's
# lifetime are effectively an open set (names, ids, ...).
_char_id_row_cached = lru_cache(maxsize=20000)(_char_id_row_for)


def _word_hash_for(token: str) -> int:
    return fnv1a32(tr_lower(token)) % _meta["hash_buckets"]


_word_hash_cached = lru_cache(maxsize=20000)(_word_hash_for)


def _build_window_arrays(tokens, window: Tuple[int, int], meta: dict, char_to_id: dict):
    """Per-window model inputs, built once and reused by whichever group ends
    up running it. Returns (char_ids[n,L], word_hash[n], shape[n,S], n).

    Char-id rows, word hashes and token-intrinsic shape features are cached
    per DISTINCT token string (`_char_id_row_cached`/`_word_hash_cached`/
    `_SHAPE_INTRINSIC_CACHED`, all bounded `lru_cache`s) -- Turkish sentences
    reuse the same function words, names and punctuation heavily, so most
    tokens in a batch hit the cache after their first occurrence. Arrays are
    assembled with one bulk `np.array(...)` call per field instead of being
    filled element-by-element.
    """
    import numpy as np

    start, end = window
    n = end - start
    S = meta["n_shape"]
    char_rows = [None] * n
    hashes = [None] * n
    shapes = [None] * n
    for i in range(n):
        tok = tokens[start + i][0]
        char_rows[i] = _char_id_row_cached(tok)
        hashes[i] = _word_hash_cached(tok)
        shapes[i] = _shape(tok, i, n)[:S]
    ch = np.array(char_rows, dtype=np.int64)
    hs = np.array(hashes, dtype=np.int64)
    sh = np.array(shapes, dtype=np.float32)
    return ch, hs, sh, n


def _run_window_group(session, arrays: list) -> list:
    """Runs a group of SAME-LENGTH windows as one batched `session.run` call
    (batch dimension = group size) and returns one probability list-of-lists
    per window, in the same order as `arrays`.

    Batching is only ever done across windows that already share the exact
    same token count, so `mask` is 1 everywhere and no window is padded.
    That is deliberate, not an oversight: this model applies `mask` INSIDE
    the graph only AFTER each dilated-conv block (the same masking-before-
    projection convention used when this model was trained), never before
    the first one, so a padded
    position's own (non-zero -- word_hash bucket 0 has a real learned
    embedding, not a zero one) representation still leaks into a real
    token's convolution in block 1, before it is ever masked away. Measured
    on the shipped model: padding a window from 34 to 74 tokens moved real
    tokens' logits within ~9 tokens of the boundary by up to ~1.8 (softmax
    space, not noise), propagating exactly as deep as the dilated-conv
    receptive field -- many orders of magnitude past the 1e-4 tolerance this
    change is required to hold to. So: no padding, ever; only equal-length
    windows are batched together, which IS provably safe (verified
    separately: batching N copies of the same window is bit-for-bit
    identical, max abs diff 0.0, to running each alone), and a window with a
    one-off length -- normally just the final, shorter window -- gets its
    own single-row call instead of being padded into a batch.
    """
    import numpy as np

    B = len(arrays)
    n = arrays[0][3]
    ch = np.stack([a[0] for a in arrays])
    hs = np.stack([a[1] for a in arrays])
    sh = np.stack([a[2] for a in arrays])
    mk = np.ones((B, n), dtype=np.float32)
    logits = session.run(["logits"], {"char_ids": ch, "word_hash": hs, "shape": sh, "mask": mk})[0]
    e = np.exp(logits - logits.max(-1, keepdims=True))
    probs = e / e.sum(-1, keepdims=True)
    return [probs[b].tolist() for b in range(B)]


def _run_windows(session, meta: dict, char_to_id: dict, tokens, windows: list) -> list:
    """Runs every window, grouping same-length windows into one batched
    `session.run` call each (see `_run_window_group` for why length is the
    grouping key). For `_compute_windows`' output that means at most two
    model calls for any input, however many windows it produced: one
    batched call for the (however many) full `max_tokens` windows, one
    single-row call for the final, usually-shorter window.
    """
    arrays = [_build_window_arrays(tokens, w, meta, char_to_id) for w in windows]
    groups: dict = {}
    for idx, a in enumerate(arrays):
        groups.setdefault(a[3], []).append(idx)
    results: list = [None] * len(windows)
    for idxs in groups.values():
        group_arrays = [arrays[i] for i in idxs]
        group_probs = _run_window_group(session, group_arrays)
        for gi, win_idx in enumerate(idxs):
            results[win_idx] = group_probs[gi]
    return results


def _stitch_windows(num_tokens: int, windows: list, window_probs: list) -> list:
    """For every token, picks which window's probability row to use: the
    window where the token sits farthest from either edge (ties -> the
    earlier window, i.e. the smaller start), so every token that CAN have
    context on both sides gets it. A token is covered by at most two windows
    given `_compute_windows`' fixed stride, but this scans all of them for
    simplicity -- windows per call is small enough that this is not worth
    the extra bookkeeping a two-window-only shortcut would need.

    Ported 1:1 from ner.js's stitchWindows; keep in sync.
    """
    stitched = [None] * num_tokens
    for t in range(num_tokens):
        best_win = 0
        best_dist = -1
        for w, (s, e) in enumerate(windows):
            if t < s or t >= e:
                continue
            dist = min(t - s, e - 1 - t)
            if dist > best_dist:
                best_dist = dist
                best_win = w
        s0 = windows[best_win][0]
        stitched[t] = window_probs[best_win][t - s0]
    return stitched


def _run_inference(text: str, opts: dict):
    """Runs the model over the whole text -- via one or more overlapping
    windows, stitched into a single per-token probability matrix -- and
    decodes it ONCE, per opts["decode"] ('argmax', the default, or
    'viterbi'). Returns {"chunks": [...], "labels": [...]} with 0 or 1
    "chunk" (never one per window any more, now that decoding spans the
    whole stitched sequence) so both `_infer` (plain NER candidates) and
    `_score_spans_core` (the judge) can be built on exactly one inference
    pass over `text`, and a span can cross what used to be a hard
    160-token boundary.
    """
    session, meta, char_to_id = _load()

    decode = opts.get("decode", "argmax")
    min_score = float(opts.get("minScore", 0.5))
    tokens = tokenize(text)
    labels = meta["labels"]
    if not tokens:
        return {"chunks": [], "labels": labels}
    max_tokens = meta.get("max_tokens", 160)
    overlap = min(WINDOW_OVERLAP, max_tokens - 1)
    n = len(tokens)

    windows = _compute_windows(n, max_tokens, overlap)
    window_probs = _run_windows(session, meta, char_to_id, tokens, windows)
    stitched = _stitch_windows(n, windows, window_probs)

    # Decode FIRST (argmax: independent per token; viterbi: BIO-constrained),
    # now over the WHOLE stitched sequence rather than per window, THEN
    # apply min_score as a confidence floor on the decoded label -- same
    # order and effect argmax always had.
    raw_tag_ids = _viterbi_decode(stitched, labels) if decode == "viterbi" else _argmax_decode(stitched)
    confs = [0.0] * n
    tag_ids = [0] * n
    for i in range(n):
        p = stitched[i][raw_tag_ids[i]]
        confs[i] = p
        tag_ids[i] = raw_tag_ids[i] if p >= min_score else 0
    chunks = [{"tokens": tokens, "tagIds": tag_ids, "confs": confs, "probs": stitched}]
    return {"chunks": chunks, "labels": labels}


def _infer(text: str, min_score: float, decode: str = "argmax"):
    result = _run_inference(text, {"minScore": min_score, "decode": decode})
    spans_all = []
    for c in result["chunks"]:
        spans_all.extend(_decode_spans(text, c["tokens"], c["tagIds"], c["confs"], result["labels"]))
    return spans_all


def _score_spans_core(text: str, spans: list, opts: dict):
    """The judge: one inference pass, reused for both outputs. See
    ner.js's `scoreSpansCore` docstring for the full contract -- ported 1:1.
    """
    result = _run_inference(text, opts)
    chunks, labels = result["chunks"], result["labels"]
    label_index = _build_label_index(labels)
    flat = []
    for c in chunks:
        for i, (_, s, e) in enumerate(c["tokens"]):
            flat.append({"start": s, "end": e, "probs": c["probs"][i], "tagId": c["tagIds"][i]})

    scores = []
    for span in spans:
        start, end, typ = span["start"], span["end"], span["type"]
        entry = label_index.get(typ)
        if not entry or entry["b"] < 0 or entry["i"] < 0:
            scores.append({"start": start, "end": end, "type": typ, "agreement": None, "dominant": None})
            continue
        overlap = [t for t in flat if t["start"] < end and t["end"] > start]
        if not overlap:
            scores.append({"start": start, "end": end, "type": typ, "agreement": 0.0, "dominant": None})
            continue
        total = 0.0
        counts: dict = {}
        for t in overlap:
            total += t["probs"][entry["b"]] + t["probs"][entry["i"]]
            lbl = labels[t["tagId"]]
            if lbl != "O":
                _, ttyp = lbl.split("-", 1)
                counts[ttyp] = counts.get(ttyp, 0) + 1
        dominant = None
        best_count = 0
        for ttyp in sorted(counts.keys()):
            cnt = counts[ttyp]
            if cnt > best_count:
                best_count = cnt
                dominant = ttyp
        scores.append({"start": start, "end": end, "type": typ, "agreement": total / len(overlap), "dominant": dominant})

    candidates = []
    for c in chunks:
        candidates.extend(_decode_spans(text, c["tokens"], c["tagIds"], c["confs"], labels))
    return {"scores": scores, "candidates": candidates}


def _ensure_ready(text: str, opts: dict, degraded: list) -> str:
    """Shared setup for `run_ner`/`score_spans`: clip to the scan limit and
    make sure the model is loaded. Raises (never populates `degraded` itself
    on failure) so both callers can share one try/except shape."""
    max_chars = int(opts.get("maxChars", DEFAULT_MAX_CHARS))
    clipped = text[:max_chars]
    if len(text) > max_chars:
        degraded.append({"reason": f"input clipped to the {max_chars}-char NER scan limit"})
    _load()
    return clipped


_EXECUTOR: Optional[concurrent.futures.ThreadPoolExecutor] = None


def _get_executor() -> concurrent.futures.ThreadPoolExecutor:
    """A persistent, module-level thread pool for the (CPU-bound) inference
    call `run_ner`/`score_spans` hand off via `loop.run_in_executor` --
    passed explicitly instead of `None` (the RUNNING loop's own default
    executor). That matters because a fresh `asyncio.run()` per call -- a
    common "one request, one event loop" server shape -- creates a NEW event
    loop, and hence a brand-new default executor, every single time
    (`asyncio.run()` shuts its loop's default executor down before closing
    the loop, and Python only ever creates a default executor's worker
    threads lazily, on first submission) -- so the very first inference call
    on each such loop pays to spin up a new OS thread. A module-level
    executor is created once, lazily, on first use, and outlives any single
    event loop, so worker threads are created once per PROCESS rather than
    once per CALL. Bounded (a small fixed pool, not one thread per call), and
    kept as a real executor -- rather than "run inference inline, on the
    event loop's own thread" -- specifically so `asyncio.wait_for`'s timeout
    keeps working exactly as documented: the await can still time out while
    inference keeps running on its own thread, `failMode` included. Measured
    against running inline: on typical short (sub-maxChars) texts inline
    was NOT reliably faster once thread hand-off is this cheap, and it would
    have silently dropped timeout enforcement -- not a trade worth making.
    """
    global _EXECUTOR
    if _EXECUTOR is None:
        _EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=8, thread_name_prefix="cognipeer-pii-ner")
    return _EXECUTOR


def _get_semaphore(max_concurrent: int) -> asyncio.Semaphore:
    # Keyed by the RUNNING loop, not by the session. On Python 3.9 an
    # asyncio.Semaphore binds to the loop that existed when it was constructed,
    # so a module-level one shared across several `asyncio.run()` calls -- which
    # each create a fresh loop -- raises "attached to a different loop". Callers
    # do exactly that (one `asyncio.run` per request is a common shape), so the
    # limiter is per-loop and the dictionary is cleaned up as loops close.
    loop = asyncio.get_event_loop()
    key = (id(loop), max_concurrent)
    sem = _semaphores.get(key)
    if sem is None:
        sem = asyncio.Semaphore(max_concurrent)
        if len(_semaphores) > 64:        # bound it: loops are created freely
            _semaphores.clear()
        _semaphores[key] = sem
    return sem


async def run_ner(text: str, opts: dict) -> dict:
    """opts: {"minScore"?: float, "maxChars"?: int, "timeoutS"?: float,
    "maxConcurrent"?: int, "failMode"?: "open"|"closed", "decode"?:
    "argmax"|"viterbi"}. `decode` defaults to "argmax" -- every existing
    mode's output depends on that default never changing."""
    candidates: List[dict] = []
    degraded: List[dict] = []
    if not text:
        return {"candidates": candidates, "degraded": degraded, "modelsAvailable": False}

    min_score = float(opts.get("minScore", 0.5))
    timeout_s = float(opts.get("timeoutS", DEFAULT_TIMEOUT_S))
    max_concurrent = int(opts.get("maxConcurrent", 2))
    fail_mode = opts.get("failMode", "open")
    decode = opts.get("decode", "argmax")

    try:
        clipped = _ensure_ready(text, opts, degraded)
    except Exception as error:  # noqa: BLE001 -- a missing optional dep degrades, never crashes
        degraded.append({"reason": f"NER model unavailable: {error}"})
        if fail_mode == "closed":
            raise
        return {"candidates": candidates, "degraded": degraded, "modelsAvailable": False}

    loop = asyncio.get_event_loop()
    sem = _get_semaphore(max_concurrent)
    try:
        async with sem:
            candidates = await asyncio.wait_for(
                loop.run_in_executor(_get_executor(), _infer, clipped, min_score, decode), timeout=timeout_s)
    except asyncio.TimeoutError:
        degraded.append({"reason": f"NER did not finish within the {timeout_s}s soft timeout"})
        if fail_mode == "closed":
            raise
        return {"candidates": [], "degraded": degraded, "modelsAvailable": True}

    return {"candidates": candidates, "degraded": degraded, "modelsAvailable": True}


def run_ner_sync(text: str, opts: Optional[dict] = None) -> List[dict]:
    """Synchronous convenience wrapper -- the model is fast enough that the
    async path exists for API symmetry, not because inference needs it."""
    opts = opts or {}
    _load()
    return _infer(text[:int(opts.get("maxChars", DEFAULT_MAX_CHARS))],
                  float(opts.get("minScore", 0.5)),
                  opts.get("decode", "argmax"))


def _empty_scores(spans: list) -> List[dict]:
    return [{"start": s["start"], "end": s["end"], "type": s["type"], "agreement": None, "dominant": None}
            for s in spans]


async def score_spans(text: str, spans: list, opts: Optional[dict] = None) -> dict:
    """The judge: one inference pass, reused for both outputs -- see
    `_score_spans_core`'s docstring for the score/candidate contract.
    `decode` defaults to "viterbi" here (not "argmax") -- the judge is new,
    so there is no existing-behaviour default to protect, and
    'pattern+ner-verified' wants BIO-valid CNN spans.

    opts: same keys as `run_ner`. Returns {"scores": [...], "candidates":
    [...], "degraded": [...], "modelsAvailable": bool}; `scores` is aligned
    by index to `spans`, `candidates` the ordinary NER spans from the SAME
    inference call.
    """
    opts = opts or {}
    spans = spans or []
    degraded: List[dict] = []
    if not text:
        return {"scores": _empty_scores(spans), "candidates": [], "degraded": degraded, "modelsAvailable": False}

    min_score = float(opts.get("minScore", 0.5))
    timeout_s = float(opts.get("timeoutS", DEFAULT_TIMEOUT_S))
    max_concurrent = int(opts.get("maxConcurrent", 2))
    fail_mode = opts.get("failMode", "open")
    decode = opts.get("decode", "viterbi")

    try:
        clipped = _ensure_ready(text, opts, degraded)
    except Exception as error:  # noqa: BLE001 -- a missing optional dep degrades, never crashes
        degraded.append({"reason": f"NER model unavailable: {error}"})
        if fail_mode == "closed":
            raise
        return {"scores": _empty_scores(spans), "candidates": [], "degraded": degraded, "modelsAvailable": False}

    loop = asyncio.get_event_loop()
    sem = _get_semaphore(max_concurrent)
    try:
        async with sem:
            result = await asyncio.wait_for(
                loop.run_in_executor(_get_executor(), _score_spans_core, clipped, spans,
                                      {"minScore": min_score, "decode": decode}),
                timeout=timeout_s)
    except asyncio.TimeoutError:
        degraded.append({"reason": f"NER did not finish within the {timeout_s}s soft timeout"})
        if fail_mode == "closed":
            raise
        return {"scores": _empty_scores(spans), "candidates": [], "degraded": degraded, "modelsAvailable": True}

    return {"scores": result["scores"], "candidates": result["candidates"], "degraded": degraded, "modelsAvailable": True}


def score_spans_sync(text: str, spans: list, opts: Optional[dict] = None) -> dict:
    """Synchronous convenience wrapper matching `run_ner_sync`'s shape.
    Returns {"scores": [...], "candidates": [...]} (no `degraded`/
    `modelsAvailable` -- same asymmetry `run_ner_sync` already has: a missing
    optional dependency raises here rather than degrading)."""
    opts = opts or {}
    spans = spans or []
    if not text:
        return {"scores": _empty_scores(spans), "candidates": []}
    _load()
    max_chars = int(opts.get("maxChars", DEFAULT_MAX_CHARS))
    clipped = text[:max_chars]
    return _score_spans_core(clipped, spans,
                              {"minScore": float(opts.get("minScore", 0.5)),
                               "decode": opts.get("decode", "viterbi")})
