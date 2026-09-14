/**
 * Tests for the bundled char-CNN NER tier.
 *
 * These assert the CONTRACT, not the model's accuracy: accuracy is measured
 * separately against held-out and third-party data, and asserting particular
 * predictions here would turn every retrain into a test failure.
 * What must hold for any trained model is that spans are well-formed, offsets
 * slice back to the reported value, the optional dependency degrades instead of
 * throwing, and the Turkish-specific feature code behaves.
 */
'use strict';

const test = require('node:test');
const assert = require('node:assert');
const path = require('path');
const fs = require('fs');

const ner = require('../src/ner.js');
const pii = require('../src/index.js');

const HAVE_MODEL = fs.existsSync(path.join(__dirname, '..', 'model', 'tagger.onnx'));
const ALL = Object.fromEntries(pii.categories.map((c) => [c.id, true]));

test('fnv1a32 is the documented constant-based hash', () => {
  // Fixed vectors: if these change, the Python port and every trained model's
  // lexical features are invalidated together.
  assert.strictEqual(ner.fnv1a32(''), 0x811c9dc5);
  assert.strictEqual(ner.fnv1a32('a'), 0xe40c292c);
  assert.strictEqual(typeof ner.fnv1a32('yılmaz'), 'number');
  assert.ok(ner.fnv1a32('yılmaz') >= 0 && ner.fnv1a32('yılmaz') <= 0xffffffff);
});

test('trLower folds the Turkish dotted/dotless I before lowercasing', () => {
  assert.strictEqual(ner.trLower('ISTANBUL'), 'ıstanbul');
  assert.strictEqual(ner.trLower('İSTANBUL'), 'istanbul');
  // The whole point: an ALL-CAPS mention must hash to the same bucket as the
  // normal-case form, which plain toLowerCase() would not achieve.
  assert.strictEqual(ner.trLower('İstanbul'), ner.trLower('İSTANBUL'));
});

test('the tokenizer splits the Turkish suffix apostrophe', () => {
  const toks = ner.tokenize("Ahmet'in").map((t) => t[0]);
  assert.deepStrictEqual(toks, ['Ahmet', "'", 'in']);
});

test('tokenizer offsets cover the text exactly', () => {
  const text = "Ahmet Yılmaz'ın A.Ş.'deki 🙂 kaydı.";
  for (const [tok, s, e] of ner.tokenize(text)) {
    assert.strictEqual(text.slice(s, e), tok);
  }
});

test('shape features flag casing, digits and punctuation', () => {
  const [titleCase] = [ner.shapeFeatures('Ahmet', 1, 5)];
  assert.strictEqual(titleCase[0], 1, 'Titlecase flag');
  assert.strictEqual(ner.shapeFeatures('AHMET', 1, 5)[1], 1, 'ALLCAPS flag');
  assert.strictEqual(ner.shapeFeatures('ahmet', 1, 5)[2], 1, 'lowercase flag');
  assert.strictEqual(ner.shapeFeatures('12345', 1, 5)[4], 1, 'all-digit flag');
  assert.strictEqual(ner.shapeFeatures('.', 1, 5)[5], 1, 'punctuation flag');
  assert.strictEqual(ner.shapeFeatures("'", 1, 5)[6], 1, 'apostrophe flag');
});

test('decodeSpans trims a trailing suffix apostrophe but keeps an org dot', () => {
  const labels = ['O', 'B-PER', 'I-PER', 'B-ORG', 'I-ORG', 'B-LOC', 'I-LOC'];
  const text = "Ahmet'in";
  const toks = ner.tokenize(text);
  // Model over-reaches and tags the apostrophe as part of the name.
  const spans = ner.decodeSpans(text, toks, [1, 2, 2], [0.9, 0.9, 0.9], labels);
  assert.strictEqual(spans.length, 1);
  assert.strictEqual(spans[0].value, 'Ahmet', 'the apostrophe must be trimmed off');

  const org = 'A.Ş.';
  const otoks = ner.tokenize(org);
  const ospans = ner.decodeSpans(org, otoks, otoks.map((_, i) => (i === 0 ? 3 : 4)),
    otoks.map(() => 0.9), labels);
  assert.strictEqual(ospans[0].value, 'A.Ş.', 'a trailing abbreviation dot must survive');
});

test('runNer degrades rather than throwing when the text is empty', async () => {
  const r = await ner.runNer('', {});
  assert.deepStrictEqual(r.candidates, []);
  assert.strictEqual(r.modelsAvailable, false);
});

test('every returned span slices back to its own value', { skip: !HAVE_MODEL }, async () => {
  const texts = [
    "Sayın Ahmet Yılmaz'ın Cognipeer Teknoloji A.Ş.'deki talebi.",
    'John Carter from Acme Corporation in Denver.',
    'Müşteri 🙂 Zeynep Şahin ankara şubesine geldi.',
    'TCKN 10000000146 ve 0532 123 45 67 kayıtlı.',
  ];
  for (const text of texts) {
    const r = await ner.runNer(text, {});
    for (const s of r.candidates) {
      assert.strictEqual(text.slice(s.start, s.end), s.value,
        `offset/value mismatch in ${JSON.stringify(text)}`);
      assert.ok(s.start < s.end, 'span must be non-empty');
      assert.ok(['person', 'organization', 'location', 'phone', 'email', 'id', 'fin'].includes(s.category));
      assert.ok(s.baseScore > 0 && s.baseScore <= 1);
      assert.strictEqual(s.detector, 'ner');
    }
  }
});

test('spans never overlap each other', { skip: !HAVE_MODEL }, async () => {
  const r = await ner.runNer(
    'Mehmet Demir, Ayşe Kaya ve Ali Vural Ankara ofisinde Acme Ltd. Şti. için çalıştı.', {});
  const sorted = r.candidates.slice().sort((a, b) => a.start - b.start);
  for (let i = 1; i < sorted.length; i += 1) {
    assert.ok(sorted[i].start >= sorted[i - 1].end,
      `overlapping spans: ${JSON.stringify(sorted[i - 1])} / ${JSON.stringify(sorted[i])}`);
  }
});

test('minScore gates low-confidence predictions', { skip: !HAVE_MODEL }, async () => {
  const text = 'Sayın Ahmet Yılmaz ve Zeynep Kaya toplantıya katıldı.';
  const loose = await ner.runNer(text, { minScore: 0.1 });
  const strict = await ner.runNer(text, { minScore: 0.999 });
  assert.ok(strict.candidates.length <= loose.candidates.length,
    'a higher threshold must not produce more spans');
});

test('the ner mode fuses with the pattern and dictionary tiers',
  { skip: !HAVE_MODEL }, async () => {
    const text = "Sayın Ahmet Yılmaz, TCKN 10000000146, Cognipeer Teknoloji A.Ş.";
    const r = await pii.detectAsync(text,
      { categories: ALL, detection: { mode: 'pattern+dictionary+ner' } });
    const cats = new Set(r.findings.map((f) => f.category));
    assert.ok(cats.has('tc_kimlik'), 'the regex tier must still fire under ner mode');
    for (const f of r.findings) {
      assert.strictEqual(text.slice(f.start, f.end), f.value);
    }
    const sorted = r.findings.slice().sort((a, b) => a.start - b.start);
    for (let i = 1; i < sorted.length; i += 1) {
      assert.ok(sorted[i].start >= sorted[i - 1].end, 'fused findings must not overlap');
    }
  });

test('redactAsync under ner mode removes what it found',
  { skip: !HAVE_MODEL }, async () => {
    const text = 'Ahmet Yılmaz ile Ankara ofisinde görüştük.';
    const r = await pii.redactAsync(text,
      { categories: ALL, detection: { mode: 'pattern+dictionary+ner' } });
    for (const f of r.findings) {
      assert.ok(!r.outputText.includes(f.value),
        `${JSON.stringify(f.value)} survived redaction`);
    }
  });

// ── BIO-constrained Viterbi decoding ────────────────────────────────────
// Hand-made probability matrices, no model needed: these must hold for
// EITHER label set (7 today, 15 once the new model ships), since the
// decoder is generic over whatever `labels` it is given.

const LABELS7 = ['O', 'B-PER', 'I-PER', 'B-ORG', 'I-ORG', 'B-LOC', 'I-LOC'];

test('transitionAllowed: the four documented illegal transitions, and their legal neighbours', () => {
  const O = { prefix: 'O', type: null };
  const bPer = { prefix: 'B', type: 'PER' };
  const iPer = { prefix: 'I', type: 'PER' };
  const bOrg = { prefix: 'B', type: 'ORG' };
  const iOrg = { prefix: 'I', type: 'ORG' };

  // Illegal.
  assert.equal(ner.transitionAllowed(null, iPer), false, 'start -> I-X');
  assert.equal(ner.transitionAllowed(O, iPer), false, 'O -> I-X');
  assert.equal(ner.transitionAllowed(bPer, iOrg), false, 'B-X -> I-Y, X != Y');
  assert.equal(ner.transitionAllowed(iPer, iOrg), false, 'I-X -> I-Y, X != Y');

  // Legal.
  assert.equal(ner.transitionAllowed(null, O), true, 'start -> O');
  assert.equal(ner.transitionAllowed(null, bPer), true, 'start -> B-X');
  assert.equal(ner.transitionAllowed(bPer, iPer), true, 'B-X -> I-X');
  assert.equal(ner.transitionAllowed(iPer, iPer), true, 'I-X -> I-X');
  assert.equal(ner.transitionAllowed(iPer, bOrg), true, 'I-X -> B-Y (a new entity may always start)');
  assert.equal(ner.transitionAllowed(bPer, O), true, 'B-X -> O');
  assert.equal(ner.transitionAllowed(iPer, O), true, 'I-X -> O');
});

test('viterbiDecode forces O when the argmax path is BIO-illegal at the very start', () => {
  // Token 0's argmax is I-PER (0.60) but a sequence can never start on an
  // I-; token 1's argmax is I-LOC (0.65) with no preceding B-LOC/I-LOC.
  // argmaxDecode (unconstrained) must produce exactly that illegal path,
  // so the difference is entirely the BIO constraint, not the input.
  const probs = [
    [0.30, 0.05, 0.60, 0.02, 0.01, 0.01, 0.01],
    [0.10, 0.05, 0.05, 0.05, 0.05, 0.05, 0.65],
    [0.90, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01],
  ];
  assert.deepEqual(ner.argmaxDecode(probs).map((i) => LABELS7[i]), ['I-PER', 'I-LOC', 'O']);
  assert.deepEqual(ner.viterbiDecode(probs, LABELS7).map((i) => LABELS7[i]), ['O', 'O', 'O']);
});

test('viterbiDecode keeps a clean, already-legal B-X/I-X sequence unchanged', () => {
  const probs = [
    [0.05, 0.85, 0.02, 0.02, 0.02, 0.02, 0.02],
    [0.05, 0.02, 0.85, 0.02, 0.02, 0.02, 0.02],
    [0.90, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02],
  ];
  assert.deepEqual(ner.viterbiDecode(probs, LABELS7).map((i) => LABELS7[i]), ['B-PER', 'I-PER', 'O']);
});

test('viterbiDecode and argmaxDecode both break an exact tie toward the lowest label index', () => {
  const probs = [[0.5, 0.5, 0, 0, 0, 0, 0]];
  assert.equal(ner.viterbiDecode(probs, LABELS7)[0], 0);
  assert.equal(ner.argmaxDecode(probs)[0], 0);
});

test('viterbiDecode works over a 15-label set too (future model), disallowing a cross-type B->I hop', () => {
  const labels15 = ['O', 'B-PER', 'I-PER', 'B-ORG', 'I-ORG', 'B-LOC', 'I-LOC',
    'B-PHONE', 'I-PHONE', 'B-EMAIL', 'I-EMAIL', 'B-ID', 'I-ID', 'B-FIN', 'I-FIN'];
  const n = labels15.length;
  const row = (hot) => labels15.map((_, k) => (k === hot ? 0.9 : 0.1 / (n - 1)));
  // B-PHONE then argmax wants I-FIN -- illegal (different type) -- Viterbi
  // must not emit I-FIN here.
  const probs = [row(7), row(labels15.indexOf('I-FIN'))];
  const path = ner.viterbiDecode(probs, labels15).map((i) => labels15[i]);
  assert.equal(path[0], 'B-PHONE');
  assert.notEqual(path[1], 'I-FIN');
});

test('buildLabelIndex maps each type to its B-/I- pair and omits types with no I- label', () => {
  const idx = ner.buildLabelIndex(LABELS7);
  assert.deepEqual(idx.get('PER'), { b: 1, i: 2 });
  assert.deepEqual(idx.get('ORG'), { b: 3, i: 4 });
  assert.equal(idx.get('PHONE'), undefined, 'this 7-label model has no PHONE label at all');
});

// ── The judge: scoreSpans ────────────────────────────────────────────────

test('scoreSpans returns null agreement for a type absent from the model labels, real agreement for one present',
  { skip: !HAVE_MODEL }, async () => {
    const text = 'Ahmet Yılmaz ile görüştüm, 0532 123 45 67 numarasından ulaşabilirsiniz.';
    const perStart = text.indexOf('Ahmet');
    const perEnd = text.indexOf('Yılmaz') + 'Yılmaz'.length;
    const phoneStart = text.indexOf('0532');
    const r = await ner.scoreSpans(text, [
      { start: perStart, end: perEnd, type: 'PER' },
      { start: phoneStart, end: phoneStart + 14, type: 'CRYPTO' },
      { start: phoneStart, end: phoneStart + 14, type: 'PHONE' },
    ], {});
    assert.equal(r.modelsAvailable, true);
    assert.equal(r.scores[1].agreement, null, 'no model has a CRYPTO label');
    assert.equal(r.scores[1].dominant, null);
    const shippedLabels = require('../model/tagger.json').labels;
    if (shippedLabels.includes('B-PHONE')) {
      assert.ok(r.scores[2].agreement > 0.5, `expected the CNN to agree on the phone, got ${r.scores[2].agreement}`);
    } else {
      assert.equal(r.scores[2].agreement, null, 'a 7-label model has no PHONE label');
    }
    assert.ok(r.scores[0].agreement > 0.5, `expected the CNN to agree PER is a person, got ${r.scores[0].agreement}`);
    assert.equal(r.scores[0].dominant, 'PER');
    // Same inference must also yield ordinary candidates -- no second model call.
    assert.ok(r.candidates.some((c) => c.category === 'person' && c.value.includes('Ahmet')));
  });

test('scoreSpans degrades (does not throw) on empty text', async () => {
  const r = await ner.scoreSpans('', [{ start: 0, end: 1, type: 'PER' }], {});
  assert.equal(r.modelsAvailable, false);
  assert.deepEqual(r.scores, [{ start: 0, end: 1, type: 'PER', agreement: null, dominant: null }]);
});

// ── Overlapping windows: computeWindows / stitchWindows / batched runWindows ──

test('computeWindows returns a single window covering the whole text when it fits', () => {
  assert.deepEqual(ner.computeWindows(56, 160, 32), [[0, 56]]);
  assert.deepEqual(ner.computeWindows(160, 160, 32), [[0, 160]], 'exactly max_tokens still fits in one window');
});

test('computeWindows: non-final windows are exactly max_tokens, consecutive windows overlap by exactly WINDOW_OVERLAP', () => {
  for (const numTokens of [161, 200, 288, 289, 300, 320, 321, 1451, 4000]) {
    const windows = ner.computeWindows(numTokens, 160, 32);
    assert.ok(windows.length >= 2, `${numTokens} tokens must need more than one window`);
    // Every window but the last is exactly max_tokens long.
    for (let i = 0; i < windows.length - 1; i += 1) {
      assert.equal(windows[i][1] - windows[i][0], 160, `window ${i} of ${numTokens} tokens must be full-length`);
    }
    // Consecutive windows share exactly WINDOW_OVERLAP tokens, and windows
    // are contiguous (no gap): window[i+1].start = window[i].start + stride,
    // so the overlap is window[i].end - window[i+1].start.
    for (let i = 0; i < windows.length - 1; i += 1) {
      const overlap = windows[i][1] - windows[i + 1][0];
      assert.equal(overlap, 32, `windows ${i}/${i + 1} of ${numTokens} tokens must overlap by exactly WINDOW_OVERLAP`);
    }
    // Full coverage: the last window reaches numTokens, the first starts at 0.
    assert.equal(windows[0][0], 0);
    assert.equal(windows[windows.length - 1][1], numTokens);
  }
});

test('computeWindows never produces a runt window a token could fall entirely outside of', () => {
  // Every token index must be covered by at least one window, for a range
  // of lengths that land at different points relative to the 128-token stride.
  for (let numTokens = 161; numTokens <= 500; numTokens += 7) {
    const windows = ner.computeWindows(numTokens, 160, 32);
    for (let t = 0; t < numTokens; t += 1) {
      assert.ok(windows.some(([s, e]) => t >= s && t < e), `token ${t} of ${numTokens} uncovered`);
    }
  }
});

test('stitchWindows picks the window where a token sits farthest from an edge, ties -> earlier window', () => {
  const windows = [[0, 10], [6, 16]]; // tokens 6-9 are covered by both
  // Use [windowIndex, localIndex] markers instead of real probabilities --
  // stitchWindows only ever indexes into these, it never inspects them.
  const windowProbs = [
    Array.from({ length: 10 }, (_, i) => ['w0', i]),
    Array.from({ length: 10 }, (_, i) => ['w1', i]),
  ];
  const stitched = ner.stitchWindows(16, windows, windowProbs);
  // Token 7: dist in w0 = min(7-0, 9-7) = 2; dist in w1 = min(7-6, 15-7) = 1 -> w0 wins.
  assert.deepEqual(stitched[7], ['w0', 7]);
  // Token 8: dist in w0 = min(8-0, 9-8) = 1; dist in w1 = min(8-6, 15-8) = 2 -> w1 wins.
  assert.deepEqual(stitched[8], ['w1', 2]);
  // Tokens outside the overlap band come only from their one covering window.
  assert.deepEqual(stitched[0], ['w0', 0]);
  assert.deepEqual(stitched[15], ['w1', 9]);

  // Exact tie -> earlier (lower-start) window wins.
  const tieWindows = [[0, 11], [2, 13]];
  const tieProbs = [
    Array.from({ length: 11 }, (_, i) => ['t0', i]),
    Array.from({ length: 11 }, (_, i) => ['t1', i]),
  ];
  // Token 6: dist in window0 = min(6, 10-6) = 4; dist in window1 = min(6-2, 12-6) = 4 -> tie.
  const tieStitched = ner.stitchWindows(13, tieWindows, tieProbs);
  assert.deepEqual(tieStitched[6], ['t0', 6], 'a tie must resolve to the earlier window');
});

test('runWindows batches equal-length windows into one session.run call and matches running each alone',
  { skip: !HAVE_MODEL }, async () => {
    const { session, meta, charToId, ort } = await ner.load();
    const filler = 'toplantı uzun sürdü ve herkes çok yorgun düştü ancak yine de görevini tamamladı . '.repeat(20);
    const tokens = ner.tokenize(filler);
    assert.ok(tokens.length >= 150, 'need enough filler tokens for three 50-token windows');
    const windows = [[0, 50], [50, 100], [100, 150]];
    const nLabels = meta.labels.length;

    const grouped = await ner.runWindows(session, ort, meta, charToId, tokens, windows, nLabels);
    assert.equal(grouped.length, 3);

    const sequential = [];
    for (const w of windows) {
      const t = ner.buildWindowTensors(tokens, w, meta, charToId);
      const r = await ner.runWindowGroup(session, ort, meta, [t], nLabels);
      sequential.push(r[0]);
    }
    assert.deepEqual(grouped, sequential,
      'a batched call over same-length windows must be identical to running each window alone');
  });

test('an entity placed exactly across the old 160-token window boundary is found whole',
  { skip: !HAVE_MODEL }, async () => {
    // Build filler up to EXACTLY 159 tokens, then place a two-token PER
    // entity at token indices 159 and 160 -- the last token of the OLD
    // scheme's first window [0,160) and the first token of its second
    // window [160,320). Under the old non-overlapping scheme these were
    // decoded in separate session.run calls with no shared context, so the
    // name could come out split into two spans (or lose one half's tag
    // entirely). Under the new overlapping windows, token 160 falls in a
    // window that also fully covers token 159 with real context on both
    // sides, so the pair should stitch into ONE span.
    const fillerSentence = 'toplantı uzun sürdü ve herkes çok yorgun düştü ancak yine de görevini tamamladı . ';
    let filler = '';
    while (ner.tokenize(filler).length < 159) filler += fillerSentence;
    const fillerTokens = ner.tokenize(filler);
    filler = filler.slice(0, fillerTokens[158][2]); // keep exactly the first 159 tokens
    assert.equal(ner.tokenize(filler).length, 159);

    const text = `${filler} Ahmet Yılmaz sonrasında toplantı bitti .`;
    const toks = ner.tokenize(text);
    const ahmetIdx = toks.findIndex((t) => t[0] === 'Ahmet');
    assert.equal(ahmetIdx, 159, 'the probe text must place "Ahmet" exactly at token index 159');
    assert.equal(toks[160][0], 'Yılmaz', 'and "Yılmaz" exactly at token index 160 -- the old boundary');

    const r = await ner.runNer(text, {});
    const nameStart = text.indexOf('Ahmet');
    const nameEnd = nameStart + 'Ahmet Yılmaz'.length;
    const whole = r.candidates.find((c) => c.category === 'person' && c.start === nameStart && c.end === nameEnd);
    assert.ok(whole, `expected one PER span covering "Ahmet Yılmaz" whole, got ${JSON.stringify(r.candidates)}`);
    // And no leftover partial PER span at just "Ahmet" or just "Yılmaz".
    const partial = r.candidates.find((c) => c.category === 'person'
      && (c.start === nameStart || c.end === nameEnd) && !(c.start === nameStart && c.end === nameEnd));
    assert.equal(partial, undefined, `expected no split PER span, got ${JSON.stringify(partial)}`);
  });
