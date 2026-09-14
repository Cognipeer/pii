/**
 * L3 -- the bundled char-CNN NER tagger. CPU-only, ~0.7 MB, no download.
 *
 * This replaces the BERT-based L3 an earlier iteration of this package
 * shipped. That one needed a 421 MB model the caller had to fetch, cost
 * 750 MB-1.5 GB resident, and topped out around 20-45 requests/second. This
 * one is a 0.73 MB int8 ONNX graph that lives inside the package.
 *
 * `onnxruntime-node` is an optionalDependency. Without it, or with
 * `detection.mode` left at its default, nothing here loads and the
 * pattern/dictionary tiers keep working with zero dependencies.
 *
 * Everything below the model -- tokenisation, character ids, the FNV-1a word
 * hash, the shape features, BIO span merging, span edge trimming -- is
 * duplicated almost line for line in
 * `packages/python/cognipeer_pii/ner.py`, and `tests/parity/` asserts the two
 * return identical spans. Change one, change the other.
 *
 * Two Turkish-specific details that look odd but are load-bearing:
 *   - `trLower` maps 'I'->'ı' and 'İ'->'i' BEFORE toLowerCase(), so an
 *     ALL-CAPS Turkish mention hashes to the same bucket as its normal-case
 *     form. JS's own toLowerCase() gets this wrong for Turkish.
 *   - The tokenizer splits on the apostrophe, because Turkish attaches case
 *     suffixes to proper nouns with one ("Ahmet'in") and the entity is the
 *     part before it.
 */

'use strict';

const fs = require('fs');
const path = require('path');

const { trimEntitySpan } = require('./confidence');

const MODEL_DIR = path.join(__dirname, '..', 'model');
const TOKEN_RE = /[\p{L}\p{N}]+|[^\s\p{L}\p{N}]/gu;

// Only PER/ORG/LOC exist in the model shipped today (see `model/tagger.json`'s
// `labels`); PHONE/EMAIL/ID/FIN are here so this file needs no changes the day
// a 15-label model (adding those four types) is dropped in -- `decodeSpans`
// and `scoreSpans` both key off of `meta.labels`, never off a hardcoded count.
const SEVERITY_BY_CATEGORY = {
  person: 'high', organization: 'medium', location: 'low',
  phone: 'high', email: 'high', id: 'high', fin: 'high',
};
const TYPE_TO_CATEGORY = {
  PER: 'person', ORG: 'organization', LOC: 'location',
  PHONE: 'phone', EMAIL: 'email', ID: 'id', FIN: 'fin',
};
const TRIM_CHARS = " \t'’`´,;:!?\"()[]";
const APOSTROPHES = ["'", '’', '´', '`'];
const LOWER_TAIL_RE = /^\p{Ll}+$/u;

const DEFAULT_MAX_CHARS = 20000;
const DEFAULT_TIMEOUT_MS = 1500;

let state = null;          // { session, meta, charToId }
let loadPromise = null;
let inFlight = 0;
const waiters = [];

async function load() {
  if (state) return state;
  if (loadPromise) return loadPromise;
  loadPromise = (async () => {
    const ort = require('onnxruntime-node'); // optional dep -- see file docstring
    const meta = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, 'tagger.json'), 'utf8'));
    const session = await ort.InferenceSession.create(
      path.join(MODEL_DIR, 'tagger.onnx'),
      // One thread beats many for a graph this small: the per-op fan-out costs
      // more than the work it parallelises.
      { executionProviders: ['cpu'], intraOpNumThreads: 1, interOpNumThreads: 1 },
    );
    const charToId = new Map();
    for (let i = 0; i < meta.char_vocab.length; i += 1) charToId.set(meta.char_vocab[i], i + 2);
    state = { session, meta, charToId, ort };
    return state;
  })();
  return loadPromise;
}

function fnv1a32(str) {
  const bytes = Buffer.from(str, 'utf8');
  let h = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i += 1) {
    h ^= bytes[i];
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

function trLower(s) {
  return s.replace(/I/g, 'ı').replace(/İ/g, 'i').toLowerCase();
}

function tokenize(text) {
  TOKEN_RE.lastIndex = 0;
  const out = [];
  let m;
  while ((m = TOKEN_RE.exec(text)) !== null) {
    out.push([m[0], m.index, m.index + m[0].length]);
  }
  return out;
}

const UPPER_RE = /\p{Lu}/u;
const LOWER_RE = /\p{Ll}/u;
const LETTER_RE = /\p{L}/u;
const DIGIT_RE = /\p{Nd}/u;
const ALNUM_RE = /[\p{L}\p{N}]/u;

/**
 * A small bounded memoization cache (Map-backed). Not a strict LRU -- on
 * overflow it just clears and starts over -- but that is enough to keep
 * memory bounded for the pure, per-token-string functions below (shape
 * features, char-id rows, word hashes): a batch of short Turkish sentences
 * reuses the same function words, names and punctuation heavily, so most
 * lookups hit the cache after a token's first occurrence, and an occasional
 * full-cache reset just means a few extra recomputes, never unbounded
 * growth.
 */
function makeBoundedCache(maxSize) {
  const map = new Map();
  return {
    get(key) { return map.get(key); },
    set(key, value) {
      if (map.size >= maxSize) map.clear();
      map.set(key, value);
      return value;
    },
  };
}

const SHAPE_INTRINSIC_CACHE = makeBoundedCache(20000);

/** Every `shapeFeatures` feature EXCEPT the two position-dependent ones
 * (index===0, index===n-1) -- a pure function of the token string alone,
 * so it is cached across repeated tokens. */
function shapeIntrinsic(token) {
  const cached = SHAPE_INTRINSIC_CACHE.get(token);
  if (cached !== undefined) return cached;
  const chars = Array.from(token);
  const letters = chars.filter((c) => LETTER_RE.test(c));
  const len = chars.length;
  const firstUpper = letters.length > 0 && UPPER_RE.test(chars[0]);
  const allUpper = letters.length > 0 && letters.every((c) => UPPER_RE.test(c));
  const allLower = letters.length > 0 && letters.every((c) => LOWER_RE.test(c));
  const hasDigit = chars.some((c) => DIGIT_RE.test(c));
  const allDigit = len > 0 && chars.every((c) => DIGIT_RE.test(c));
  const isPunct = len > 0 && !chars.some((c) => ALNUM_RE.test(c));
  const isApos = token === "'" || token === '’' || token === '´' || token === '`';
  return SHAPE_INTRINSIC_CACHE.set(token, [
    firstUpper && !allUpper ? 1 : 0,
    allUpper && len > 1 ? 1 : 0,
    allLower ? 1 : 0,
    hasDigit ? 1 : 0,
    allDigit ? 1 : 0,
    isPunct ? 1 : 0,
    isApos ? 1 : 0,
    len <= 2 ? 1 : 0,
    len >= 3 && len <= 6 ? 1 : 0,
    len >= 12 ? 1 : 0,
    // 11-14 (models with n_shape >= 16): identifier shape
    len >= 7 && len <= 11 ? 1 : 0,
    allDigit && chars[0] === '0' ? 1 : 0,
    allDigit && (len === 10 || len === 11) ? 1 : 0,
    hasDigit && letters.length > 0 ? 1 : 0,
  ]);
}

function shapeFeatures(token, index, n) {
  const ip = shapeIntrinsic(token);
  return [
    ip[0], ip[1], ip[2], ip[3], ip[4], ip[5], ip[6],
    index === 0 ? 1 : 0,
    index === n - 1 ? 1 : 0,
    ip[7], ip[8], ip[9], ip[10], ip[11], ip[12], ip[13],
  ];
}

function decodeSpans(text, tokens, tagIds, scores, labels) {
  const out = [];
  let cur = null;
  for (let i = 0; i < tagIds.length; i += 1) {
    const label = labels[tagIds[i]] || 'O';
    const [, ts, te] = tokens[i];
    if (label === 'O') {
      if (cur) { out.push(cur); cur = null; }
      continue;
    }
    const dash = label.indexOf('-');
    const prefix = label.slice(0, dash);
    const type = label.slice(dash + 1);
    if (cur && cur.type === type && prefix === 'I' && ts - cur.end <= 1) {
      cur.end = te;
      cur.scores.push(scores[i]);
    } else {
      if (cur) out.push(cur);
      cur = { type, start: ts, end: te, scores: [scores[i]] };
    }
  }
  if (cur) out.push(cur);

  const spans = [];
  for (const s of out) {
    // Trim edge characters an entity can never legitimately start or end with.
    // The tagger occasionally pulls a Turkish suffix apostrophe into the span
    // ("Ahmet Yılmaz'"), and a span one character wrong is a wrong redaction.
    // A trailing '.' is deliberately NOT trimmed -- "Cognipeer Teknoloji A.Ş."
    // needs it.
    // Shared with the dictionary tier so both report the same boundaries --
    // see `confidence.js`'s trimEntitySpan for the Turkish suffix rule.
    const [ts, te] = trimEntitySpan(text, s.start, s.end);
    s.start = ts; s.end = te;
    const value = text.slice(s.start, s.end);
    if (!value.trim()) continue;
    const score = s.scores.reduce((a, b) => a + b, 0) / s.scores.length;
    const category = TYPE_TO_CATEGORY[s.type];
    spans.push({
      category, start: s.start, end: s.end, value,
      baseScore: score, detector: 'ner',
      severity: SEVERITY_BY_CATEGORY[category], label: category,
      evidence: [`cnn-ner:${category} score=${score.toFixed(2)}`],
    });
  }
  return spans;
}

function softmaxRow(data, offset, n) {
  let max = -Infinity;
  for (let i = 0; i < n; i += 1) if (data[offset + i] > max) max = data[offset + i];
  let sum = 0;
  const out = new Array(n);
  for (let i = 0; i < n; i += 1) { out[i] = Math.exp(data[offset + i] - max); sum += out[i]; }
  for (let i = 0; i < n; i += 1) out[i] /= sum;
  return out;
}

// ── BIO decoding: argmax (unconstrained, today's default) and a
// BIO-constrained Viterbi (structurally valid, used by 'pattern+ner-verified').
// Both are pure functions of a labels list and a per-token probability
// matrix, so neither cares whether the model has 7 labels or 15.

/** Per-token independent argmax. Ties -> lowest label index (first `>` wins). */
function argmaxDecode(probsMatrix) {
  const out = new Array(probsMatrix.length);
  for (let i = 0; i < probsMatrix.length; i += 1) {
    const probs = probsMatrix[i];
    let best = 0;
    for (let k = 1; k < probs.length; k += 1) if (probs[k] > probs[best]) best = k;
    out[i] = best;
  }
  return out;
}

/** { prefix: 'O'|'B'|'I', type: string|null } per label, in label-index order. */
function parseLabels(labels) {
  return labels.map((l) => {
    if (l === 'O') return { prefix: 'O', type: null };
    const dash = l.indexOf('-');
    return { prefix: l.slice(0, dash), type: l.slice(dash + 1) };
  });
}

/**
 * BIO legality of a transition. `prevMeta === null` means "sequence start".
 * Disallowed: start->I-X, O->I-X, and I-X preceded by anything but B-X/I-X of
 * the SAME X (this one rule also covers B-X->I-Y and I-X->I-Y for X!=Y).
 * O and B-X are legal from every predecessor, start included -- a new entity
 * may always begin.
 */
function transitionAllowed(prevMeta, curMeta) {
  if (curMeta.prefix !== 'I') return true;
  if (!prevMeta) return false;
  if (prevMeta.type !== curMeta.type) return false;
  return prevMeta.prefix === 'B' || prevMeta.prefix === 'I';
}

// `labels` is a fixed model property -- the exact same array every call, for
// the one model `load()` ever populates in a process -- so the per-label
// metadata Viterbi needs (which labels are legal at sequence start, which
// labels may precede each I-x label) is computed once and cached here
// rather than rebuilt on every `viterbiDecode` call. A WeakMap keyed by the
// `labels` array itself, so it never needs manual bounding or clearing --
// it disappears if `labels` ever does.
const labelStructureCache = new WeakMap();

function getLabelStructure(labels) {
  const cached = labelStructureCache.get(labels);
  if (cached) return cached;
  const meta = parseLabels(labels);
  const nLabels = labels.length;
  const startAllowed = new Array(nLabels);
  for (let k = 0; k < nLabels; k += 1) startAllowed[k] = transitionAllowed(null, meta[k]);
  // For each I-x label, its legal predecessors (B-x/I-x of the SAME type --
  // at most two, out of nLabels total). Precomputing this turns the
  // O(nLabels) predecessor scan the original version did at every token
  // into an O(1-2) one, which matters more as nLabels grows (7 ->
  // 15 with PHONE/EMAIL/ID/FIN).
  const predIdxFor = new Array(nLabels).fill(null);
  for (let k = 0; k < nLabels; k += 1) {
    if (meta[k].prefix === 'I') {
      const idxs = [];
      for (let kp = 0; kp < nLabels; kp += 1) {
        if (meta[kp].type === meta[k].type && (meta[kp].prefix === 'B' || meta[kp].prefix === 'I')) idxs.push(kp);
      }
      predIdxFor[k] = idxs;
    }
  }
  const structure = { nLabels, startAllowed, predIdxFor };
  labelStructureCache.set(labels, structure);
  return structure;
}

/**
 * BIO-constrained Viterbi over log-softmax scores (no learned transition
 * weights -- transitions are hard-allowed/disallowed per `transitionAllowed`).
 * Tie-breaking is the lowest label index, via a strict `>` comparison scanned
 * in ascending index order -- reproduced identically in
 * `cognipeer_pii/ner.py`'s `_viterbi_decode` so the two runtimes decode the
 * same probability matrix into the same label path.
 */
function viterbiDecode(probsMatrix, labels) {
  const n = probsMatrix.length;
  const struct = getLabelStructure(labels);
  const nLabels = struct.nLabels;
  const startAllowed = struct.startAllowed;
  const predIdxFor = struct.predIdxFor;
  const logProbs = probsMatrix.map((probs) => probs.map((p) => Math.log(Math.max(p, 1e-300))));

  const dp = new Array(n);
  const back = new Array(n);
  for (let i = 0; i < n; i += 1) { dp[i] = new Float64Array(nLabels).fill(-Infinity); back[i] = new Int32Array(nLabels).fill(-1); }

  for (let k = 0; k < nLabels; k += 1) {
    if (startAllowed[k]) dp[0][k] = logProbs[0][k];
  }

  for (let i = 1; i < n; i += 1) {
    const prev = dp[i - 1];
    let rowMaxVal = -Infinity;
    let rowMaxIdx = -1;
    for (let kp = 0; kp < nLabels; kp += 1) {
      if (prev[kp] > rowMaxVal) { rowMaxVal = prev[kp]; rowMaxIdx = kp; }
    }
    const lp = logProbs[i];
    const cur = dp[i];
    const curBack = back[i];
    for (let k = 0; k < nLabels; k += 1) {
      const idxs = predIdxFor[k];
      if (idxs === null) {
        cur[k] = rowMaxVal === -Infinity ? -Infinity : rowMaxVal + lp[k];
        curBack[k] = rowMaxIdx;
      } else {
        let bestVal = -Infinity;
        let bestIdx = -1;
        for (let ii = 0; ii < idxs.length; ii += 1) {
          const kp = idxs[ii];
          const v = prev[kp];
          if (v > bestVal) { bestVal = v; bestIdx = kp; }
        }
        cur[k] = bestVal === -Infinity ? -Infinity : bestVal + lp[k];
        curBack[k] = bestIdx;
      }
    }
  }

  let bestVal = -Infinity;
  let bestIdx = 0;
  for (let k = 0; k < nLabels; k += 1) if (dp[n - 1][k] > bestVal) { bestVal = dp[n - 1][k]; bestIdx = k; }
  const path = new Array(n);
  path[n - 1] = bestIdx;
  for (let i = n - 1; i > 0; i -= 1) path[i - 1] = back[i][path[i]];
  return path;
}

/** type ('PER', 'PHONE', ...) -> { b: labelIndex, i: labelIndex }, only for types this model has both a B- and I- label for. */
function buildLabelIndex(labels) {
  const idx = new Map();
  labels.forEach((l, k) => {
    if (l === 'O') return;
    const dash = l.indexOf('-');
    const prefix = l.slice(0, dash);
    const type = l.slice(dash + 1);
    const entry = idx.get(type) || { b: -1, i: -1 };
    if (prefix === 'B') entry.b = k; else if (prefix === 'I') entry.i = k;
    idx.set(type, entry);
  });
  return idx;
}

async function acquireSlot(maxConcurrent) {
  if (inFlight < maxConcurrent) { inFlight += 1; return; }
  await new Promise((resolve) => waiters.push(resolve));
  inFlight += 1;
}

function releaseSlot() {
  inFlight -= 1;
  const next = waiters.shift();
  if (next) next();
}

// ── Overlapping windows ──────────────────────────────────────────────────
//
// A single window only covers `max_tokens` (160) tokens, and the model's
// receptive field (~15-31 tokens, depending on the dilation stack) means a
// token near a window edge is decoded with little or no context on the
// missing side. WINDOW_OVERLAP is how many tokens two consecutive windows
// share, so every token gets a "clean" copy of itself with real context on
// BOTH sides in at least one window, as long as the text is long enough to
// offer it. Kept in sync with `cognipeer_pii/ner.py`'s WINDOW_OVERLAP -- the
// stitching in `_stitchWindows` depends on both languages picking the exact
// same boundaries.
const WINDOW_OVERLAP = 32;

/**
 * Token-index windows [start, end) covering [0, numTokens). A single window
 * when the whole text fits; otherwise `maxTokens`-sized windows advancing by
 * `maxTokens - overlap` so consecutive windows share `overlap` tokens.
 * Non-final windows are always exactly `maxTokens` long (only the last one
 * may be shorter) -- `runWindows` relies on that to batch windows of equal
 * length without ever padding one.
 */
function computeWindows(numTokens, maxTokens, overlap) {
  if (numTokens <= maxTokens) return [[0, numTokens]];
  const stride = Math.max(maxTokens - overlap, 1);
  const windows = [];
  let start = 0;
  for (;;) {
    const end = Math.min(start + maxTokens, numTokens);
    windows.push([start, end]);
    if (end >= numTokens) break;
    start += stride;
  }
  return windows;
}

/** Per-window model inputs, built once and reused by whichever group ends up running it. */
const TOKEN_FEATURE_CACHE = makeBoundedCache(20000);

/** { charRow: BigInt64Array(L), wordHash: BigInt } for `token`, cached --
 * depends only on the loaded model's charToId/max_word_len/hash_buckets,
 * fixed for the process once `load()` has resolved, so it is safe to key
 * purely on the token string. */
function tokenFeaturesFor(token, meta, charToId) {
  const cached = TOKEN_FEATURE_CACHE.get(token);
  if (cached !== undefined) return cached;
  const L = meta.max_word_len;
  const chars = Array.from(token).slice(0, L);
  const charRow = new BigInt64Array(L);
  for (let j = 0; j < chars.length; j += 1) {
    charRow[j] = BigInt(charToId.get(chars[j]) || 1);
  }
  const wordHash = BigInt(fnv1a32(trLower(token)) % meta.hash_buckets);
  return TOKEN_FEATURE_CACHE.set(token, { charRow, wordHash });
}

function buildWindowTensors(tokens, window, meta, charToId) {
  const [start, end] = window;
  const n = end - start;
  const L = meta.max_word_len;
  const S = meta.n_shape;
  const charIds = new BigInt64Array(n * L);
  const wordHash = new BigInt64Array(n);
  const shape = new Float32Array(n * S);
  for (let i = 0; i < n; i += 1) {
    const tok = tokens[start + i][0];
    const feat = tokenFeaturesFor(tok, meta, charToId);
    charIds.set(feat.charRow, i * L);
    wordHash[i] = feat.wordHash;
    const sh = shapeFeatures(tok, i, n);
    for (let j = 0; j < S; j += 1) shape[i * S + j] = sh[j];
  }
  return { n, charIds, wordHash, shape };
}

/**
 * Runs a group of SAME-LENGTH windows as one batched `session.run` call
 * (batch dimension = group size) and returns one probability matrix per
 * window, in the same order as `tensorsList`.
 *
 * Batching is only ever done across windows that already share the exact
 * same token count, so `mask` is 1 everywhere and no window is padded.
 * That is deliberate, not an oversight: this model applies `mask` INSIDE
 * the graph only AFTER each dilated-conv block (the same masking-before-
 * projection convention used when this model was trained), never before
 * the first one, so a padded
 * position's own (non-zero -- word_hash bucket 0 has a real learned
 * embedding, not a zero one) representation still leaks into a real
 * token's convolution in block 1, before it is ever masked away. Measured
 * on the shipped model: padding a window from 34 to 74 tokens moved real
 * tokens' logits within ~9 tokens of the boundary by up to ~1.8 (softmax
 * space, not noise), propagating exactly as deep as the dilated-conv
 * receptive field -- many orders of magnitude past the 1e-4 tolerance this
 * change is required to hold to. So: no padding, ever; only equal-length
 * windows are batched together, which IS provably safe (verified
 * separately: batching N copies of the same window is bit-for-bit
 * identical, max abs diff 0.0, to running each alone), and a window with a
 * one-off length -- normally just the final, shorter window -- gets its
 * own single-row call instead of being padded into a batch.
 */
async function runWindowGroup(session, ort, meta, tensorsList, nLabels) {
  const B = tensorsList.length;
  const n = tensorsList[0].n;
  const L = meta.max_word_len;
  const S = meta.n_shape;
  const charIds = new BigInt64Array(B * n * L);
  const wordHash = new BigInt64Array(B * n);
  const shape = new Float32Array(B * n * S);
  const mask = new Float32Array(B * n).fill(1);
  for (let b = 0; b < B; b += 1) {
    charIds.set(tensorsList[b].charIds, b * n * L);
    wordHash.set(tensorsList[b].wordHash, b * n);
    shape.set(tensorsList[b].shape, b * n * S);
  }
  const feeds = {
    char_ids: new ort.Tensor('int64', charIds, [B, n, L]),
    word_hash: new ort.Tensor('int64', wordHash, [B, n]),
    shape: new ort.Tensor('float32', shape, [B, n, S]),
    mask: new ort.Tensor('float32', mask, [B, n]),
  };
  const out = await session.run(feeds);
  const logits = out.logits.data;
  const results = new Array(B);
  for (let b = 0; b < B; b += 1) {
    const probsMatrix = new Array(n);
    for (let i = 0; i < n; i += 1) probsMatrix[i] = softmaxRow(logits, (b * n + i) * nLabels, nLabels);
    results[b] = probsMatrix;
  }
  return results;
}

/**
 * Runs every window, grouping same-length windows into one batched
 * `session.run` call each (see `runWindowGroup` for why length is the
 * grouping key). For `computeWindows`' output that means at most two model
 * calls for any input, however many windows it produced: one batched call
 * for the (however many) full `maxTokens` windows, one single-row call for
 * the final, usually-shorter window.
 */
async function runWindows(session, ort, meta, charToId, tokens, windows, nLabels) {
  const tensorsList = windows.map((w) => buildWindowTensors(tokens, w, meta, charToId));
  const groups = new Map(); // window length -> window indices
  tensorsList.forEach((t, idx) => {
    if (!groups.has(t.n)) groups.set(t.n, []);
    groups.get(t.n).push(idx);
  });
  const results = new Array(windows.length);
  for (const idxs of groups.values()) {
    const groupTensors = idxs.map((i) => tensorsList[i]);
    const groupResults = await runWindowGroup(session, ort, meta, groupTensors, nLabels);
    idxs.forEach((winIdx, gi) => { results[winIdx] = groupResults[gi]; });
  }
  return results;
}

/**
 * For every token, picks which window's probability row to use: the window
 * where the token sits farthest from either edge (ties -> the earlier
 * window, i.e. the smaller `start`), so every token that CAN have context on
 * both sides gets it. A token is covered by at most two windows given
 * `computeWindows`' fixed stride, but this scans all of them for simplicity
 * -- windows per call is small enough (`maxChars` / ~128) that this is not
 * worth the extra bookkeeping a two-window-only shortcut would need.
 */
function stitchWindows(numTokens, windows, windowProbs) {
  const stitched = new Array(numTokens);
  for (let t = 0; t < numTokens; t += 1) {
    let bestWin = 0;
    let bestDist = -1;
    for (let w = 0; w < windows.length; w += 1) {
      const [s, e] = windows[w];
      if (t < s || t >= e) continue;
      const dist = Math.min(t - s, e - 1 - t);
      if (dist > bestDist) { bestDist = dist; bestWin = w; }
    }
    stitched[t] = windowProbs[bestWin][t - windows[bestWin][0]];
  }
  return stitched;
}

/**
 * Runs the model over the whole text -- via one or more overlapping windows,
 * stitched into a single per-token probability matrix -- and decodes it
 * ONCE, per `opts.decode` ('argmax', the default, or 'viterbi'). Returns
 * `{ chunks, labels, nLabels }` with 0 or 1 "chunk" (never one per window
 * any more, now that decoding spans the whole stitched sequence) so both
 * `infer` (plain NER candidates) and `scoreSpansCore` (the judge) can be
 * built on exactly one inference pass over `text`, and a span can cross
 * what used to be a hard 160-token boundary.
 */
async function runInference(text, opts) {
  const o = opts || {};
  const decode = o.decode || 'argmax';
  const minScore = o.minScore == null ? 0.5 : o.minScore;
  const { session, meta, charToId, ort } = await load();
  const tokens = tokenize(text);
  const labels = meta.labels;
  const nLabels = labels.length;
  if (tokens.length === 0) return { chunks: [], labels, nLabels };
  const maxTokens = meta.max_tokens || 160;
  const overlap = Math.min(WINDOW_OVERLAP, maxTokens - 1);
  const n = tokens.length;

  const windows = computeWindows(n, maxTokens, overlap);
  const windowProbs = await runWindows(session, ort, meta, charToId, tokens, windows, nLabels);
  const stitched = stitchWindows(n, windows, windowProbs);

  // Decode FIRST (argmax: independent per token; viterbi: BIO-constrained),
  // now over the WHOLE stitched sequence rather than per window, THEN apply
  // minScore as a confidence floor on the decoded label -- same order and
  // same effect argmax always had.
  const rawTagIds = decode === 'viterbi' ? viterbiDecode(stitched, labels) : argmaxDecode(stitched);
  const tagIds = new Array(n);
  const confs = new Array(n);
  for (let i = 0; i < n; i += 1) {
    const p = stitched[i][rawTagIds[i]];
    confs[i] = p;
    tagIds[i] = p >= minScore ? rawTagIds[i] : 0;
  }
  const chunks = [{ tokens, tagIds, confs, probsMatrix: stitched }];
  return { chunks, labels, nLabels };
}

async function infer(text, minScore, decode) {
  const { chunks, labels } = await runInference(text, { minScore, decode });
  const spans = [];
  for (const c of chunks) spans.push(...decodeSpans(text, c.tokens, c.tagIds, c.confs, labels));
  return spans;
}

/**
 * The judge: one inference pass, reused for both outputs.
 *   scores[i]     = { start, end, type, agreement, dominant } for spans[i],
 *                   in the same order. `agreement` is null when `type` has no
 *                   B-/I- label pair in this model (caller passes the
 *                   candidate through unchanged); otherwise the mean, over
 *                   tokens overlapping [start, end), of P(B-type) + P(I-type).
 *                   `dominant` is the decoded (non-O) type with the most
 *                   overlapping tokens, ties broken by the lower type name
 *                   (plain `<`, not locale-aware -- type names are ASCII),
 *                   or null if every overlapping token decoded to O.
 *   candidates[]  = the ordinary NER spans from this SAME pass (decoded with
 *                   `opts.decode`, 'viterbi' by default here since this is
 *                   what 'pattern+ner-verified' needs) -- see `runNer` for
 *                   the argmax-by-default path the other modes use.
 */
function scoreSpansCore(text, spans, opts) {
  return runInference(text, opts).then(({ chunks, labels }) => {
    const labelIndex = buildLabelIndex(labels);
    const flat = [];
    for (const c of chunks) {
      for (let i = 0; i < c.tokens.length; i += 1) {
        const [, s, e] = c.tokens[i];
        flat.push({ start: s, end: e, probs: c.probsMatrix[i], tagId: c.tagIds[i] });
      }
    }
    const scores = spans.map(({ start, end, type }) => {
      const entry = labelIndex.get(type);
      if (!entry || entry.b < 0 || entry.i < 0) return { start, end, type, agreement: null, dominant: null };
      const overlap = flat.filter((t) => t.start < end && t.end > start);
      if (overlap.length === 0) return { start, end, type, agreement: 0, dominant: null };
      let sum = 0;
      const counts = new Map();
      for (const t of overlap) {
        sum += t.probs[entry.b] + t.probs[entry.i];
        const lbl = labels[t.tagId];
        if (lbl !== 'O') {
          const typ = lbl.slice(lbl.indexOf('-') + 1);
          counts.set(typ, (counts.get(typ) || 0) + 1);
        }
      }
      let dominant = null;
      let bestCount = 0;
      for (const typ of [...counts.keys()].sort()) {
        const cnt = counts.get(typ);
        if (cnt > bestCount) { bestCount = cnt; dominant = typ; }
      }
      return { start, end, type, agreement: sum / overlap.length, dominant };
    });
    const candidates = [];
    for (const c of chunks) candidates.push(...decodeSpans(text, c.tokens, c.tagIds, c.confs, labels));
    return { scores, candidates };
  });
}

/**
 * Shared setup for `runNer`/`scoreSpans`: clip to the scan limit and make
 * sure the model is loaded. Throws (never populates `degraded` itself) so
 * both callers can share one try/catch shape.
 */
async function ensureReady(text, o, degraded) {
  const maxChars = o.maxChars || DEFAULT_MAX_CHARS;
  const clipped = text.slice(0, maxChars);
  if (text.length > maxChars) {
    degraded.push({ reason: `input clipped to the ${maxChars}-char NER scan limit` });
  }
  await load();
  return clipped;
}

/**
 * opts: { minScore?, maxChars?, timeoutMs?, maxConcurrent?, failMode?, decode? }
 * `decode` defaults to 'argmax' -- every existing mode's output depends on
 * that default never changing. Returns { candidates, degraded,
 * modelsAvailable } -- the same shape the dictionary pass returns, so
 * `detector.js` fuses them identically.
 */
async function runNer(text, opts) {
  const o = opts || {};
  const candidates = [];
  const degraded = [];
  if (!text) return { candidates, degraded, modelsAvailable: false };

  const minScore = o.minScore == null ? 0.5 : o.minScore;
  const timeoutMs = o.timeoutMs || DEFAULT_TIMEOUT_MS;
  const maxConcurrent = o.maxConcurrent || 2;
  const failMode = o.failMode || 'open';
  const decode = o.decode || 'argmax';

  let clipped;
  try {
    clipped = await ensureReady(text, o, degraded);
  } catch (err) {
    degraded.push({ reason: `NER model unavailable: ${err.message}` });
    if (failMode === 'closed') throw err;
    return { candidates, degraded, modelsAvailable: false };
  }

  await acquireSlot(maxConcurrent);
  try {
    // The timer is cleared in `finally` rather than left to fire. An uncleared
    // timer per call is harmless in a script but accumulates in a server that
    // calls this thousands of times a minute, and `unref` alone only stops it
    // holding the event loop open -- it does not free it.
    let timer;
    const result = await Promise.race([
      infer(clipped, minScore, decode),
      new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error('ner-timeout')), timeoutMs);
        if (timer.unref) timer.unref();
      }),
    ]).finally(() => clearTimeout(timer));
    return { candidates: result, degraded, modelsAvailable: true };
  } catch (err) {
    if (err.message === 'ner-timeout') {
      degraded.push({ reason: `NER did not finish within the ${timeoutMs}ms soft timeout` });
      if (failMode === 'closed') throw err;
      return { candidates: [], degraded, modelsAvailable: true };
    }
    degraded.push({ reason: `NER failed: ${err.message}` });
    if (failMode === 'closed') throw err;
    return { candidates: [], degraded, modelsAvailable: true };
  } finally {
    releaseSlot();
  }
}

/**
 * opts: same as `runNer`, plus `decode` defaulting to 'viterbi' here (not
 * 'argmax') -- the judge is new, so there is no existing-behaviour default to
 * protect, and 'pattern+ner-verified' wants BIO-valid CNN spans.
 * Returns { scores, candidates, degraded, modelsAvailable }; `scores` is
 * spans.map(...) shaped (see `scoreSpansCore`'s docstring), `candidates` the
 * ordinary NER spans from the SAME inference call.
 */
async function scoreSpans(text, spans, opts) {
  const o = opts || {};
  const list = spans || [];
  const degraded = [];
  const emptyScores = () => list.map((s) => ({ start: s.start, end: s.end, type: s.type, agreement: null, dominant: null }));
  if (!text) return { scores: emptyScores(), candidates: [], degraded, modelsAvailable: false };

  const minScore = o.minScore == null ? 0.5 : o.minScore;
  const timeoutMs = o.timeoutMs || DEFAULT_TIMEOUT_MS;
  const maxConcurrent = o.maxConcurrent || 2;
  const failMode = o.failMode || 'open';
  const decode = o.decode || 'viterbi';

  let clipped;
  try {
    clipped = await ensureReady(text, o, degraded);
  } catch (err) {
    degraded.push({ reason: `NER model unavailable: ${err.message}` });
    if (failMode === 'closed') throw err;
    return { scores: emptyScores(), candidates: [], degraded, modelsAvailable: false };
  }

  await acquireSlot(maxConcurrent);
  try {
    let timer;
    const result = await Promise.race([
      scoreSpansCore(clipped, list, { minScore, decode }),
      new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error('ner-timeout')), timeoutMs);
        if (timer.unref) timer.unref();
      }),
    ]).finally(() => clearTimeout(timer));
    return { scores: result.scores, candidates: result.candidates, degraded, modelsAvailable: true };
  } catch (err) {
    if (err.message === 'ner-timeout') {
      degraded.push({ reason: `NER did not finish within the ${timeoutMs}ms soft timeout` });
      if (failMode === 'closed') throw err;
      return { scores: emptyScores(), candidates: [], degraded, modelsAvailable: true };
    }
    degraded.push({ reason: `NER failed: ${err.message}` });
    if (failMode === 'closed') throw err;
    return { scores: emptyScores(), candidates: [], degraded, modelsAvailable: true };
  } finally {
    releaseSlot();
  }
}

module.exports = {
  runNer, scoreSpans, tokenize, fnv1a32, trLower, shapeFeatures, decodeSpans,
  argmaxDecode, viterbiDecode, parseLabels, transitionAllowed, buildLabelIndex,
  TYPE_TO_CATEGORY,
  WINDOW_OVERLAP, computeWindows, stitchWindows, buildWindowTensors,
  runWindowGroup, runWindows, runInference, load,
};
