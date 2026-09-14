/**
 * Fusion-math tests for `detection.mode: 'pattern+ner-verified'`.
 *
 * `ner.scoreSpans` is mocked here rather than run for real: the point of
 * these tests is the ARITHMETIC in `detector.js` (agreement -> score,
 * checksum/dictionary/generic floors, the CNN-only-identifier gate), which
 * must hold with ANY model -- including the 7-label one shipped today, which
 * cannot actually produce a PHONE/EMAIL/ID/FIN agreement. Injecting the
 * agreement directly is what lets these tests assert that arithmetic without
 * waiting on the 15-label model or the real network's numeric quirks.
 *
 * Mocking works because `detector.js` does `require('./ner')` at call time
 * and Node caches modules by resolved path: this file's `require('../src/ner.js')`
 * and detector.js's `require('./ner')` return the exact same object, so
 * replacing `ner.scoreSpans` here is visible to detector.js too. Every test
 * restores the original in `finally` so mocks never leak across tests.
 */
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const ner = require('../src/ner.js');
const pii = require('../src/index.js');
const core = require('../src/detector.js');

function cats(...ids) {
  return Object.fromEntries(ids.map((id) => [id, true]));
}

/** Install a fake `scoreSpans` for the duration of `fn`, then restore. */
async function withMockScoreSpans(mock, fn) {
  const original = ner.scoreSpans;
  ner.scoreSpans = mock;
  try {
    return await fn();
  } finally {
    ner.scoreSpans = original;
  }
}

/** A mock that returns a fixed agreement (by call order) and no CNN-only candidates. */
function agreementMock(...agreements) {
  let call = 0;
  return async (text, spans) => {
    const a = agreements[call] !== undefined ? agreements[call] : agreements[agreements.length - 1];
    call += 1;
    return {
      scores: spans.map((s) => ({ ...s, agreement: a, dominant: a == null ? null : s.type })),
      candidates: [],
      degraded: [],
      modelsAvailable: true,
    };
  };
}

test('DEFAULT_VERIFY matches the documented knob defaults', () => {
  assert.deepEqual(core.DEFAULT_VERIFY, {
    agreeWeight: 0.5, floor: 0.25, checksumFloor: 0.7, contextFloor: 0.8, dictionaryFloor: 0.5, nerOnlyWeight: 0.6, nerOnlyNumberWeight: 0.35,
  });
});

test('resolveVerifyOptions overrides only the knobs the caller sets', () => {
  const v = core.resolveVerifyOptions({ verify: { agreeWeight: 0.9 } });
  assert.equal(v.agreeWeight, 0.9);
  assert.equal(v.floor, 0.25);
});

test('high agreement (>=0.5) on a checksum-backed pattern candidate noisy-ORs it up', async () => {
  const text = '10000000146'; // valid TCKN (checksum-validated)
  await withMockScoreSpans(agreementMock(0.9), async () => {
    const r = await pii.detectAsync(text, { categories: cats('tc_kimlik'), languages: ['tr'], detection: { mode: 'pattern+ner-verified' } });
    assert.equal(r.findings.length, 1);
    const f = r.findings[0];
    assert.ok(f.evidence.includes('checksum/format validated'));
    assert.ok(f.evidence.some((e) => e === 'ner-verify a=0.90'));
    // noisyOr([base, 0.5*0.9]) must be >= base (reinforced, never reduced).
    const baseline = await pii.detect(text, { categories: cats('tc_kimlik'), languages: ['tr'] });
    assert.ok(f.confidence >= baseline.findings[0].confidence);
  });
});

test('low agreement (<0.5) on a checksum-backed candidate is pulled toward checksumFloor, never to zero', async () => {
  const text = '10000000146';
  await withMockScoreSpans(agreementMock(0.2), async () => {
    const r = await pii.detectAsync(text, { categories: cats('tc_kimlik'), languages: ['tr'], detection: { mode: 'pattern+ner-verified', minConfidence: 0 } });
    const baseline = await pii.detect(text, { categories: cats('tc_kimlik'), languages: ['tr'] });
    const base = baseline.findings[0].confidence;
    const expected = base * (0.7 + (1 - 0.7) * (0.2 / 0.5)); // checksumFloor = 0.7
    assert.ok(r.findings.length >= 1);
    assert.ok(Math.abs(r.findings[0].confidence - Math.round(expected * 1000) / 1000) < 0.01,
      `expected ~${expected}, got ${r.findings[0].confidence}`);
    assert.ok(r.findings[0].confidence > 0, 'must never floor to exactly zero');
  });
});

test('low agreement on a candidate with NO checksum (email) uses the generic floor, not checksumFloor', async () => {
  const text = 'contact me at a@b.com';
  await withMockScoreSpans(agreementMock(0.0), async () => {
    const r = await pii.detectAsync(text, { categories: cats('email'), detection: { mode: 'pattern+ner-verified', minConfidence: 0 } });
    const baseline = pii.detect(text, { categories: cats('email') });
    const base = baseline.findings[0].confidence;
    const expected = base * 0.25; // floor = 0.25, agreement 0 -> base*floor exactly
    assert.ok(Math.abs(r.findings[0].confidence - Math.round(expected * 1000) / 1000) < 0.01,
      `expected ~${expected}, got ${r.findings[0].confidence}`);
  });
});

test('a dictionary candidate uses dictionaryFloor, not the pattern floors', async () => {
  const text = 'Bugün Can çok mutluydu.'; // bare first-name dictionary hit, low base score
  await withMockScoreSpans(agreementMock(0.1), async () => {
    const r = await pii.detectAsync(text, { categories: cats('person'), languages: ['tr'], detection: { mode: 'pattern+ner-verified', minConfidence: 0 } });
    const baseline = await pii.detectAsync(text, { categories: cats('person'), languages: ['tr'], detection: { mode: 'pattern+dictionary', minConfidence: 0 } });
    const base = baseline.findings[0].confidence;
    const expected = base * (0.5 + 0.5 * (0.1 / 0.5)); // dictionaryFloor = 0.5
    assert.ok(Math.abs(r.findings[0].confidence - Math.round(expected * 1000) / 1000) < 0.01,
      `expected ~${expected}, got ${r.findings[0].confidence}`);
  });
});

test('agreement === null (type absent from the model labels) passes the candidate through unchanged', async () => {
  const text = 'Sipariş 4111 2222 3333 numarasıyla oluşturuldu.';
  await withMockScoreSpans(agreementMock(null), async () => {
    const r = await pii.detectAsync(text, { categories: cats('creditCard', 'phone'), detection: { mode: 'pattern+ner-verified', minConfidence: 0 } });
    const baseline = pii.detect(text, { categories: cats('creditCard', 'phone') });
    // Same candidates, same scores, and no 'ner-verify' evidence appended.
    assert.equal(r.findings.length, baseline.findings.length);
    for (let i = 0; i < r.findings.length; i += 1) {
      assert.equal(r.findings[i].confidence, baseline.findings[i].confidence);
      assert.ok(!r.findings[i].evidence.some((e) => e.startsWith('ner-verify')));
    }
  });
});

test('every non-name category outside CATEGORY_TO_CNN_TYPE passes through untouched', () => {
  for (const id of ['url', 'ipAddress', 'apiKey', 'swift', 'cryptoWallet', 'birthDate', 'socialHandle']) {
    assert.equal(core.CATEGORY_TO_CNN_TYPE[id], undefined, `${id} must not be judged`);
  }
});

test('a CNN-only phone span with no overlapping pattern candidate enters at score * nerOnlyNumberWeight', async () => {
  const text = 'irrelevant text with no phone-shaped substring';
  const mock = async (txt, spans) => ({
    scores: spans.map((s) => ({ ...s, agreement: null, dominant: null })),
    candidates: [{
      category: 'phone', start: 5, end: 15, value: text.slice(5, 15), baseScore: 0.8,
      detector: 'ner', severity: 'high', label: 'phone', evidence: ['cnn-ner:phone score=0.80'],
    }],
    degraded: [], modelsAvailable: true,
  });
  await withMockScoreSpans(mock, async () => {
    const r = await pii.detectAsync(text, { categories: {}, detection: { mode: 'pattern+ner-verified', minConfidence: 0 } });
    const f = r.findings.find((x) => x.category === 'phone');
    assert.ok(f, 'the CNN-only phone span must appear');
    assert.ok(Math.abs(f.confidence - 0.8 * 0.35) < 0.01, `expected ~0.28, got ${f.confidence}`); // nerOnlyNumberWeight = 0.35
    assert.ok(f.evidence.some((e) => e.startsWith('ner-only weight=')));
  });
});

test('a CNN-only identifier span IS suppressed when a pattern candidate of the same coarse type already overlaps it', async () => {
  const text = 'call 0532 123 45 67 now';
  const phoneStart = text.indexOf('0532');
  const phoneEnd = phoneStart + '0532 123 45 67'.length;
  const mock = async () => ({
    scores: [{ start: phoneStart, end: phoneEnd, type: 'PHONE', agreement: 0.6, dominant: 'PHONE' }],
    candidates: [{
      category: 'phone', start: phoneStart, end: phoneEnd, value: text.slice(phoneStart, phoneEnd), baseScore: 0.8,
      detector: 'ner', severity: 'high', label: 'phone', evidence: ['cnn-ner:phone score=0.80'],
    }],
    degraded: [], modelsAvailable: true,
  });
  await withMockScoreSpans(mock, async () => {
    const r = await pii.detectAsync(text, { categories: cats('phone'), detection: { mode: 'pattern+ner-verified', minConfidence: 0 } });
    const phoneFindings = r.findings.filter((f) => f.category === 'phone');
    assert.equal(phoneFindings.length, 1, 'must not double-count the same span as both a verified pattern hit and a CNN-only addition');
  });
});

test('CNN PER/ORG/LOC spans still enter unconditionally, as in pattern+dictionary+ner', async () => {
  const text = 'irrelevant text';
  const mock = async (txt, spans) => ({
    scores: spans.map((s) => ({ ...s, agreement: null, dominant: null })),
    candidates: [{
      category: 'person', start: 0, end: 5, value: text.slice(0, 5), baseScore: 0.77,
      detector: 'ner', severity: 'high', label: 'person', evidence: ['cnn-ner:person score=0.77'],
    }],
    degraded: [], modelsAvailable: true,
  });
  await withMockScoreSpans(mock, async () => {
    const r = await pii.detectAsync(text, { categories: cats('person'), detection: { mode: 'pattern+ner-verified', minConfidence: 0 } });
    assert.ok(r.findings.some((f) => f.category === 'person' && f.value === text.slice(0, 5)));
  });
});

test("this mode's default minConfidence is 0.4 when the caller sets none, but an explicit 0 is respected", async () => {
  const text = 'Bugün Can çok mutluydu.';
  await withMockScoreSpans(agreementMock(0.0), async () => {
    const withoutOverride = await pii.detectAsync(text, { categories: cats('person'), languages: ['tr'], detection: { mode: 'pattern+ner-verified' } });
    assert.equal(withoutOverride.findings.length, 0, 'a low-confidence, low-agreement hit must be filtered by the 0.4 default');
    const withZero = await pii.detectAsync(text, { categories: cats('person'), languages: ['tr'], detection: { mode: 'pattern+ner-verified', minConfidence: 0 } });
    assert.equal(withZero.findings.length, 1, 'an explicit minConfidence: 0 must be respected, not treated as unset');
  });
});

// ── Unvalidated card candidates ('pattern+ner-verified' only) ──────────────

test('a Luhn-failing card number near a card keyword survives minConfidence, evidenced "luhn failed"', async () => {
  const text = 'kart no 4960778169641853 ile odeme basarisiz oldu'; // fails Luhn (see categories.js's validateLuhn)
  await withMockScoreSpans(agreementMock(null), async () => {
    const r = await pii.detectAsync(text, { categories: cats('creditCard'), languages: ['tr'], detection: { mode: 'pattern+ner-verified' } });
    const f = r.findings.find((x) => x.category === 'creditCard');
    assert.ok(f, 'the unvalidated card candidate must survive the 0.4 default minConfidence');
    assert.equal(f.value, '4960778169641853');
    assert.ok(f.evidence.includes('luhn failed'));
    assert.ok(!f.evidence.includes('checksum/format validated'));
    assert.ok(f.evidence.some((e) => e.startsWith('context word "')));
  });
});

test('the same Luhn-failing card number with no keyword and a disagreeing judge does not survive', async () => {
  const text = 'rastgele 4960778169641853 numara burada'; // same digits, no card keyword nearby
  await withMockScoreSpans(agreementMock(0), async () => {
    const r = await pii.detectAsync(text, { categories: cats('creditCard'), detection: { mode: 'pattern+ner-verified' } });
    assert.ok(!r.findings.some((f) => f.category === 'creditCard'), 'a bare, unboosted, judge-disagreed candidate must not clear 0.4');
  });
});

test('an unvalidated card candidate never appears outside pattern+ner-verified (other modes stay byte-identical)', async () => {
  const text = 'kart no 4960778169641853 ile odeme basarisiz oldu';
  const plain = pii.detect(text, { categories: cats('creditCard'), languages: ['tr'] });
  assert.equal(plain.findings.length, 0);
  const dictNer = await pii.detectAsync(text, { categories: cats('creditCard'), languages: ['tr'], detection: { mode: 'pattern+dictionary+ner' } });
  assert.equal(dictNer.findings.filter((f) => f.category === 'creditCard').length, 0);
});

test('a disabled creditCard category gets no unvalidated card candidate either', async () => {
  const text = 'kart no 4960778169641853 ile odeme basarisiz oldu';
  await withMockScoreSpans(agreementMock(null), async () => {
    const r = await pii.detectAsync(text, { categories: cats('phone'), languages: ['tr'], detection: { mode: 'pattern+ner-verified' } });
    assert.ok(!r.findings.some((f) => f.category === 'creditCard'));
  });
});

// ── Spelled digits are never judged by the CNN ──────────────────────────────

test('a spelled-digit candidate passes through pattern+ner-verified unchanged -- never sent to the CNN judge', async () => {
  const text = 'bir sıfır sıfır sıfır sıfır sıfır sıfır sıfır bir dört altı'; // spelled TCKN
  let sawSpelledSpan = false;
  const mock = async (txt, spans) => {
    for (const s of spans) if (s.start === 0 && s.end === text.length) sawSpelledSpan = true;
    return { scores: spans.map((s) => ({ ...s, agreement: 0.0, dominant: null })), candidates: [], degraded: [], modelsAvailable: true };
  };
  await withMockScoreSpans(mock, async () => {
    const r = await pii.detectAsync(text, { categories: cats('tc_kimlik'), languages: ['tr'], detection: { mode: 'pattern+ner-verified', minConfidence: 0 } });
    assert.ok(!sawSpelledSpan, 'the spelled-digit span must never be sent to ner.scoreSpans');
    const f = r.findings.find((x) => x.category === 'tc_kimlik');
    assert.ok(f, 'the spelled TCKN must still be reported');
    assert.equal(f.confidence, 0.95, 'unchanged by a mock agreement=0 that would otherwise have crushed it');
    assert.ok(!f.evidence.some((e) => e.startsWith('ner-verify')));
  });
});

test('model/runtime unavailable behaves like pattern+dictionary, plus a degraded note', async () => {
  const mock = async () => ({ scores: [], candidates: [], degraded: [{ reason: 'NER model unavailable: boom' }], modelsAvailable: false });
  await withMockScoreSpans(mock, async () => {
    const text = 'Sayın Ahmet Yılmaz, talebiniz alındı.';
    const verified = await pii.detectAsync(text, { categories: cats('person'), languages: ['tr'], detection: { mode: 'pattern+ner-verified', minConfidence: 0 } });
    const dictionaryOnly = await pii.detectAsync(text, { categories: cats('person'), languages: ['tr'], detection: { mode: 'pattern+dictionary', minConfidence: 0 } });
    assert.deepEqual(verified.findings.map((f) => [f.category, f.value, f.confidence]),
      dictionaryOnly.findings.map((f) => [f.category, f.value, f.confidence]));
    assert.ok(verified.degraded.some((d) => d.startsWith('ner-verify:')));
  });
});
