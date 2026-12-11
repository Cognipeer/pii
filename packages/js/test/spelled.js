'use strict';

/**
 * The spelled-number scanner (spec B1-B6): number words, the shared gate table,
 * tiers A-D, the fusion rule and the false-positive guards. Mirrors
 * packages/python/tests/test_spelled.py; both read `spelled_fixtures.json`
 * (scout positives and negatives, edge cases, a seeded random group), so a
 * pass on both sides is the parity proof. The explicit tier tests below do
 * not use the fixture: their expectations are written by hand from the spec.
 */

const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const pii = require('../src/index.js');
const ner = require('../src/ner.js');
const { isNumberWordsOnly } = require('../src/spelledDigits.js');

// Same lookup as parity.js: the packaged copy next to this test first, the
// repository's tests/parity/ otherwise.
const LOCAL = path.join(__dirname, 'spelled_parity_fixture.json');
const DEV = path.join(__dirname, '..', '..', '..', 'tests', 'parity', 'spelled_fixtures.json');
const FIXTURE = JSON.parse(fs.readFileSync(fs.existsSync(LOCAL) ? LOCAL : DEV, 'utf-8'));

const SPELLED = ['tc_kimlik', 'creditCard', 'tr_phone', 'phone', 'tr_iban', 'iban', 'tr_vkn'];
const TRU = ['sıfır', 'bir', 'iki', 'üç', 'dört', 'beş', 'altı', 'yedi', 'sekiz', 'dokuz'];

const words = (digits) => [...digits].map((c) => TRU[Number(c)]).join(' ');

function spelled(text, ...cats) {
  const categories = Object.fromEntries((cats.length ? cats : SPELLED).map((c) => [c, true]));
  return pii.detect(text, { categories }).findings.map((f) => [f.category, f.value, f.confidence, f.evidence]);
}

const TCKN = '88778932822'; // checksum-valid
const TCKN_BAD = '88778932821';
const CARD = '4746814538401915'; // Luhn-valid
const VKN = '1108436469'; // checksum-valid
const VKN_BAD = '1108436460';
const IBAN_D = '580006231797405429382577'; // TR + 24 digits, mod-97 valid
const IBAN_BAD = `${IBAN_D.slice(0, -1)}9`;

// ── fixture cases ─────────────────────────────────────────────────────────

function checkCase(c) {
  const opts = { categories: Object.fromEntries(c.categories.map((i) => [i, true])) };
  if (c.languages) opts.languages = c.languages;
  const r = pii.detect(c.text, opts);
  const actual = r.findings.map((f) => [f.category, f.value, f.start, f.end, f.confidence, f.evidence]);
  const expected = c.expected.map((e) => [e.category, e.value, e.start, e.end, e.confidence, e.evidence]);
  assert.deepEqual(actual, expected, c.id);
}

for (const c of FIXTURE.detect) {
  if (c.group === 'random') continue;
  test(`spelled fixture: ${c.id}`, () => checkCase(c));
}

test('spelled fixture: the seeded random group matches', () => {
  const cases = FIXTURE.detect.filter((c) => c.group === 'random');
  assert.ok(cases.length >= 300);
  for (const c of cases) checkCase(c);
});

test('spelled fixture: scout and edge case counts', () => {
  const count = (g) => FIXTURE.detect.filter((c) => c.group === g).length;
  assert.equal(count('scout-positive'), 40);
  assert.equal(count('scout-negative'), 40);
  assert.ok(count('edge') >= 60);
});

test('spelled fixture: every negative scout case stays silent', () => {
  for (const c of FIXTURE.detect) if (c.group === 'scout-negative') assert.deepEqual(c.expected, [], c.id);
});

// ── B1: the fold and the number words ─────────────────────────────────────

test('every table word is a number word in every case style', () => {
  for (const w of [...FIXTURE.numberWords.yes, ...FIXTURE.numberWords.yesPhrases]) assert.equal(isNumberWordsOnly(w), true, w);
});

test('other words are not number words', () => {
  for (const w of FIXTURE.numberWords.no) assert.equal(isNumberWordsOnly(w), false, w);
});

test('front o-umlaut never becomes the tens word "on"', () => {
  assert.equal(isNumberWordsOnly('ön'), false);
  assert.equal(isNumberWordsOnly('ÖN'), false);
  assert.equal(isNumberWordsOnly('on'), true);
  assert.deepEqual(spelled(`tc ön ${words(TCKN)}`, 'tc_kimlik'), [['tc_kimlik', words(TCKN), 0.95, ['spelled digits']]]);
});

test('content is never lower-cased with the locale-dependent calls', () => {
  const src = fs.readFileSync(path.join(__dirname, '..', 'src', 'spelledDigits.js'), 'utf-8');
  const code = src.split('\n').filter((l) => !/^\s*(\/\/|\*|\/\*)/.test(l)).join('\n');
  assert.ok(!/\.(toLowerCase|toLocaleLowerCase|toUpperCase|toLocaleUpperCase)\(/.test(code));
});

// ── the shared table ──────────────────────────────────────────────────────

const PY_TABLE = path.join(__dirname, '..', '..', 'python', 'cognipeer_pii', 'data', 'spelled_numbers.json');
const JS_TABLE = path.join(__dirname, '..', 'data', 'spelled_numbers.json');

test('both ports ship the same table file', { skip: !fs.existsSync(PY_TABLE) }, () => {
  assert.ok(fs.readFileSync(PY_TABLE).equals(fs.readFileSync(JS_TABLE)));
});

test('the table is written in the ASCII fold', () => {
  const table = JSON.parse(fs.readFileSync(JS_TABLE, 'utf-8'));
  assert.deepEqual(Object.keys(table.gates).sort(), ['CARD', 'IBAN', 'PHONE', 'TCKN', 'VKN']);
  for (const [gtype, triggers] of Object.entries(table.gates)) {
    assert.ok(triggers.length > 0, gtype);
    for (const t of triggers) assert.match(t, /^[a-z.]+(?: [a-z.]+)*$/, t);
  }
  for (const [key, group] of Object.entries(table.words)) {
    for (const w of Array.isArray(group) ? group : Object.keys(group)) assert.match(w, /^[a-z]+$/, `${key} ${w}`);
  }
  assert.equal(table.limits.gate_window, 44);
  assert.equal(table.limits.gate_max_filler_words, 2);
});

// ── B3 / B4: the tiers, written by hand ───────────────────────────────────

test('tier A: validated and gated keeps todays confidence and evidence', () => {
  assert.deepEqual(spelled(`tc kimlik no ${words(TCKN)}`), [['tc_kimlik', words(TCKN), 0.95, ['spelled digits']]]);
  assert.deepEqual(spelled(`kart no ${words(CARD)}`)[0].slice(2), [0.9, ['spelled digits']]);
  const iban = spelled(`iban TR ${words(IBAN_D)}`)[0];
  assert.equal(iban[0], 'tr_iban');
  assert.deepEqual(iban.slice(2), [0.9, ['spelled digits']]);
  assert.deepEqual(spelled(words(TCKN))[0].slice(2), [0.95, ['spelled digits']]);
});

test('tier B: gated, canonical length, the validator fails', () => {
  const cases = [
    [`tc ${words(TCKN_BAD)}`, 'tc_kimlik'],
    [`kart no ${words(`${CARD.slice(0, -1)}6`)}`, 'creditCard'],
    [`vergi no ${words(VKN_BAD)}`, 'tr_vkn'],
    [`iban TR ${words(IBAN_BAD)}`, 'tr_iban'],
  ];
  for (const [text, cat] of cases) {
    const out = spelled(text);
    assert.equal(out.length, 1, text);
    assert.equal(out[0][0], cat);
    assert.equal(out[0][2], 0.6);
    assert.deepEqual(out[0][3], ['spelled digits', 'unverified']);
  }
});

test('tier C: gated, wrong length takes the gates category', () => {
  assert.deepEqual(spelled(`tc ${words(TCKN.slice(0, 8))}`), [['tc_kimlik', words(TCKN.slice(0, 8)), 0.45, ['spelled digits', 'length mismatch']]]);
  assert.deepEqual(spelled(`kredi kartı ${words(CARD.slice(0, 10))}`), [['creditCard', words(CARD.slice(0, 10)), 0.45, ['spelled digits', 'length mismatch']]]);
  assert.deepEqual(spelled(`tc ${words(TCKN.slice(0, 7))}`), []); // fewer than 8 digits
});

test('tier D: a truncated IBAN keeps the marker out of the span', () => {
  const out = spelled(`paylaşıyorum TR ${words(IBAN_D.slice(0, 12))} ... isim Ali`);
  assert.deepEqual(out, [['iban', `TR ${words(IBAN_D.slice(0, 12))}`, 0.5, ['spelled digits', 'truncated']]]);
  assert.ok(!out[0][1].includes('...'));
  for (const marker of ['…', ' **', ' xx']) assert.equal(spelled(`TR ${words(IBAN_D.slice(0, 12))}${marker}`).length, 1, marker);
  assert.deepEqual(spelled(`TR ${words(IBAN_D.slice(0, 9))} ...`), []); // fewer than 10 digits
  assert.deepEqual(spelled(`TR ${words(IBAN_D.slice(0, 12))}`), []); // no truncation marker, no trigger
});

test('an ungated run never passes without a validator', () => {
  assert.deepEqual(spelled(words(TCKN_BAD)), []);
  assert.deepEqual(spelled(words(`${CARD.slice(0, -1)}6`)), []);
  assert.deepEqual(spelled(`TR ${words(IBAN_BAD)}`), []);
  assert.deepEqual(spelled(words(VKN)), []); // a VKN checksum alone is too weak
});

test('the gate is 44 characters, two fillers and no sentence punctuation', () => {
  assert.equal(spelled(`tc kimlik no ${words(TCKN_BAD)}`).length, 1);
  assert.deepEqual(spelled(`tc kimlik no. ${words(TCKN_BAD)}`), []);
  assert.deepEqual(spelled(`tc kimlik no; ${words(TCKN_BAD)}`), []);
  assert.deepEqual(spelled(`tc kimlik no! ${words(TCKN_BAD)}`), []);
  assert.deepEqual(spelled(`tc kimlik no sorgusu için bunu ${words(TCKN_BAD)}`), []);
  assert.deepEqual(spelled(`tc ${'x'.repeat(60)} ${words(TCKN_BAD)}`), []);
  assert.deepEqual(spelled(`${words(TCKN_BAD)} tc kimlik no`), []); // right side does not gate
  assert.equal(spelled(`tc: = "(/# ${words(TCKN_BAD)}`).length, 1);
});

test('the nearest trigger wins and a longer one wins a tie', () => {
  assert.deepEqual(spelled(`tc kimlik no kart no ${words(CARD)}`).map((o) => o[0]), ['creditCard']);
  assert.deepEqual(spelled(`tc kimlik no ${words(TCKN)}, kart no ${words(CARD)}`).map((o) => o[0]), ['tc_kimlik', 'creditCard']);
  assert.deepEqual(spelled(`vergi kimlik no ${words(VKN)}`).map((o) => o[0]), ['tr_vkn']);
});

test('trigger suffix is up to four letters on words of four or more', () => {
  const bad = words(`${CARD.slice(0, -1)}6`);
  assert.equal(spelled(`kartımın ${bad}`).length, 1);
  assert.deepEqual(spelled(`kartlarımız ${bad}`), []);
  assert.deepEqual(spelled(`tcx ${words(TCKN_BAD)}`), []);
  assert.deepEqual(spelled(`etc ${words(TCKN_BAD)}`), []);
});

// ── B6: guards ────────────────────────────────────────────────────────────

test('bin poisons the whole run', () => {
  assert.deepEqual(spelled(`tc kimlik no ${words(TCKN.slice(0, 5))} bin ${words(TCKN.slice(5))}`), []);
  assert.deepEqual(spelled(`tc kimlik no ${words(TCKN)} bin`), []);
});

test('counting progressions are rejected behind a trigger', () => {
  assert.deepEqual(spelled('tc kimlik no bir iki üç dört beş altı yedi sekiz dokuz on'), []);
  assert.deepEqual(spelled('kart no dokuz sekiz yedi altı beş dört üç iki bir sıfır'), []);
  assert.deepEqual(spelled(`kart no ${Array(13).fill('sıfır').join(' ')}`), []);
  // a phone trigger keeps a counted-out number a phone, as before
  assert.equal(spelled('tel bir iki üç dört beş altı yedi')[0][0], 'tr_phone');
});

test('neighbour words mark a quantity', () => {
  const bad = words(`${CARD.slice(0, -1)}6`);
  assert.deepEqual(spelled(`kart no ${bad} lira`), []);
  assert.equal(spelled(`kart no ${words(CARD)} lira`).length, 1); // a passing validator still wins
  assert.deepEqual(spelled(`${words(TCKN)} yaşında`), []);
  assert.deepEqual(spelled(`saat ${words(TCKN)}`), []);
  assert.deepEqual(spelled(`₺ ${words(TCKN)}`), []);
  assert.deepEqual(spelled(`iPhone ${words(TCKN)}`), []);
});

test('English homographs cannot anchor a run', () => {
  assert.deepEqual(spelled('The invoice was paid on 2023-09-15 and on 12 October'), []);
  assert.deepEqual(spelled('Oh my god, one two three, this is not a number'), []);
  assert.deepEqual(spelled('on on on on on on on on on on on'), []);
});

test('hundreds groups need a trigger', () => {
  const text = 'sıfır beş yüz otuz iki yüz kırk beş elli altı yetmiş sekiz';
  assert.deepEqual(spelled(text), []);
  assert.deepEqual(spelled(`cep ${text}`)[0].slice(0, 2), ['tr_phone', text]);
});

test('an ungated phone needs its prefix or a phone word', () => {
  assert.deepEqual(spelled('beş üç iki bir iki üç dört beş altı yedi'), []);
  assert.equal(spelled('sıfır beş üç iki bir iki üç dört beş altı yedi')[0][0], 'tr_phone');
});

test('a disabled category gets no finding even when the gate names it', () => {
  assert.deepEqual(spelled(`kart no ${words(CARD)}`, 'tc_kimlik'), []);
});

// ── B5: fusion ────────────────────────────────────────────────────────────

async function runVerified(text, [start, end]) {
  const original = ner.scoreSpans;
  ner.scoreSpans = async (t, spans) => ({
    scores: spans.map((s) => ({ ...s, agreement: null, dominant: null })),
    candidates: [{
      category: 'person', start, end, value: text.slice(start, end), baseScore: 0.9,
      detector: 'ner', severity: 'high', label: 'person', evidence: ['cnn-ner:person score=0.90'],
    }],
    degraded: [], modelsAvailable: true,
  });
  try {
    const r = await pii.detectAsync(text, {
      categories: { tc_kimlik: true, person: true }, languages: ['tr'], detection: { mode: 'pattern+ner-verified' },
    });
    return r.findings;
  } finally {
    ner.scoreSpans = original;
  }
}

test('a person span of number words never beats a spelled finding', async () => {
  const text = `tc ${words(TCKN.slice(0, 8))}`; // tier C, 0.45
  const out = await runVerified(text, [3, 3 + words(TCKN.slice(0, 3)).length]);
  assert.deepEqual(out.map((f) => f.category), ['tc_kimlik']);
  assert.deepEqual([out[0].start, out[0].end], [3, text.length]);
});

test('a person span with a real word still competes', async () => {
  const text = `tc ${words(TCKN.slice(0, 8))}`;
  const out = await runVerified(text, [0, 3 + 'sekiz sekiz'.length]);
  assert.deepEqual(out.map((f) => f.category), ['person']);
});

// ── the pre-check ─────────────────────────────────────────────────────────
// `mayHoldRun` skips the scan of a text that cannot hold a run. It must never
// change an output: the public function and the scan without the pre-check agree.

const { mayHoldRun, scan, foldText, fold, findSpelledDigitCandidates } = require('../src/spelledDigits.js');

const ALL = new Set(SPELLED);
const COMBINING_DOT = String.fromCharCode(0x307);
const NBSP = String.fromCharCode(0xa0);
const KELVIN = String.fromCharCode(0x212a);
const TO_ASCII = { 'ı': 'i', 'İ': 'I', 'ş': 's', 'Ş': 'S', 'ğ': 'g', 'Ğ': 'G', 'ü': 'u', 'Ü': 'U', 'ö': 'o', 'Ö': 'O', 'ç': 'c', 'Ç': 'C' };

function variants(text) {
  const upper = text.replace(/i/g, 'İ').replace(/ı/g, 'I').toUpperCase();
  return [
    text,
    upper,
    upper.replace(/İ/g, `I${COMBINING_DOT}`),
    text.replace(/[ıİşŞğĞüÜöÖçÇ]/g, (c) => TO_ASCII[c]),
    text.replace(/ /g, NBSP),
  ];
}

test('pre-check: fixture cases', () => {
  for (const c of FIXTURE.precheck.cases) {
    assert.equal(mayHoldRun(c.text), c.mayHold, c.text);
    if (!c.mayHold) assert.deepEqual(scan(c.text, ALL), [], c.text);
  }
});

test('pre-check never skips a text with a finding and never changes an output', () => {
  let seenFindings = 0;
  const texts = [...FIXTURE.detect.map((c) => c.text), ...FIXTURE.precheck.cases.map((c) => c.text)];
  for (const text of texts) {
    for (const variant of variants(text)) {
      const full = scan(variant, ALL);
      assert.deepEqual(findSpelledDigitCandidates(variant, ALL), full, variant);
      if (full.length) {
        seenFindings += 1;
        assert.equal(mayHoldRun(variant), true, variant);
      }
    }
  }
  assert.ok(seenFindings > 500);
});

test('pre-check fold is the scanner fold up to the case of ASCII letters', () => {
  const lowerAscii = (s) => s.replace(/[A-Z]/g, (c) => String.fromCharCode(c.charCodeAt(0) + 32));
  for (const text of ['BİR İKİ', 'bır ıkı', `I${COMBINING_DOT}KI`, 'üç dört', 'ÖĞRETMEN', `bir${NBSP}iki`, `bir${KELVIN}`, 'bir’ iki', '🙂']) {
    assert.equal(lowerAscii(foldText(text)), fold(text), text);
  }
});
