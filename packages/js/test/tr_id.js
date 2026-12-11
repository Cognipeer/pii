'use strict';

/**
 * Turkish-identifier work, spec sections A (VKN, IBAN mod-97, ASCII-only
 * digits) and C (SWIFT/BIC gate, crypto wallets vs apiKey), and the review fixes
 * after it (word boundaries around Turkish letters, apiKey vs the wallet shape,
 * the suffixed word "iban", one white space set, ASCII-only case folding,
 * labels). Mirrors
 * packages/python/tests/test_tr_id.py; both read `tr_id_fixtures.json`
 * (hand-written expectations plus seeded bit strings), so a pass on both sides
 * is the parity proof. The references below are written from the published
 * algorithms and share no code with the package.
 */

const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const pii = require('../src/index.js');
const {
  ISO_3166_ALPHA2, validateIban, validateIbanMod97, validateVkn,
  validateLuhn, validateTcKimlik, validateIpv4, PII_CATEGORIES, PII_CATEGORIES_BY_ID, categoryLabel, asciiPattern, portable,
  IBAN_LENGTHS, ibanRegistryShape, ibanNearRegistryShape, ibanClaimShape,
} = require('../src/categories');
const { findBoundedContextWord, findContextWord, CONTEXT_WINDOW } = require('../src/confidence');

// Same lookup as parity.js: the packaged copy next to this test first, the
// repository's tests/parity/ otherwise.
const LOCAL = path.join(__dirname, 'tr_id_parity_fixture.json');
const DEV = path.join(__dirname, '..', '..', '..', 'tests', 'parity', 'tr_id_fixtures.json');
const FIXTURE = JSON.parse(fs.readFileSync(fs.existsSync(LOCAL) ? LOCAL : DEV, 'utf-8'));

// ── independent references ────────────────────────────────────────────────

/** GIB algorithm, as published: a zero `tmp` adds nothing; otherwise
 * `tmp * 2^(9-i) mod 9`, with 0 read as 9. Powers by repeated doubling. */
function referenceVkn(s) {
  if (!/^[0-9]{10}$/.test(s)) return false;
  let total = 0;
  for (let i = 0; i < 9; i++) {
    const tmp = (Number(s[i]) + 9 - i) % 10;
    if (tmp === 0) continue;
    let power = 1;
    for (let k = 0; k < 9 - i; k++) power = (power * 2) % 9;
    const r = (tmp * power) % 9;
    total += r || 9;
  }
  return (10 - (total % 10)) % 10 === Number(s[9]);
}

function referenceIban(value) {
  const s = value.replace(/[\s-]/g, '').toUpperCase();
  if (!/^[0-9A-Z]{5,}$/.test(s)) return false;
  const digits = (s.slice(4) + s.slice(0, 4)).split('').map((c) => parseInt(c, 36)).join('');
  return BigInt(digits) % 97n === 1n;
}

/** x = (x * 1664525 + 1013904223) mod 2^32; digit = floor(x * 10 / 2^32). */
function lcg(seed) {
  let x = seed;
  return () => {
    x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
    return Math.floor((x * 10) / 4294967296);
  };
}

// ── A1: validateVkn ───────────────────────────────────────────────────────

test('vkn: the python-stdnum doctest vector is valid', () => {
  assert.equal(validateVkn('4540536920'), true);
});

test('vkn: fixture vectors', () => {
  for (const v of FIXTURE.vkn.valid) {
    assert.equal(validateVkn(v), true, v);
    assert.equal(referenceVkn(v), true, v);
  }
  for (const v of FIXTURE.vkn.invalid) assert.equal(validateVkn(v), false, v);
});

test('vkn: the old-algorithm vector is now invalid', () => {
  // 1234567899 passed while a zero `tmp` added 9; the GIB algorithm adds 0.
  assert.equal(validateVkn('1234567899'), false);
  assert.equal(referenceVkn('1234567899'), false);
});

test('vkn: numbers starting with one hit the zero-tmp branch', () => {
  // d[0] === 1 gives tmp === 0 at i === 0, so every leading-1 vector exercises the fix.
  const valid = [];
  for (let n = 0; n < 300; n++) {
    for (let c = 0; c < 10; c++) {
      const s = `1${String(n).padStart(8, '0')}${c}`;
      if (referenceVkn(s)) valid.push(s);
    }
  }
  assert.ok(valid.length >= 30);
  assert.ok(valid.every((v) => validateVkn(v)));
});

test('vkn: 10k seeded random strings, javascript == reference == recorded bits (python is checked against the same bits)', () => {
  const spec = FIXTURE.vkn;
  const next = lcg(spec.seed);
  let bits = '';
  for (let n = 0; n < spec.count; n++) {
    let s = '';
    for (let k = 0; k < 10; k++) s += String(next());
    const ours = validateVkn(s);
    assert.equal(ours, referenceVkn(s), s);
    bits += ours ? '1' : '0';
  }
  assert.equal(bits, spec.bits);
});

// ── A2: IBAN mod-97 ───────────────────────────────────────────────────────

test('iban mod-97: fixture vectors', () => {
  for (const v of FIXTURE.iban.valid) {
    assert.equal(validateIbanMod97(v), true, v);
    assert.equal(referenceIban(v), true, v);
  }
  for (const v of FIXTURE.iban.invalid) assert.equal(validateIbanMod97(v), false, v);
});

test('the generic iban validator needs length and mod-97', () => {
  assert.equal(validateIban('GB29 NWBK 6016 1331 9268 19'), true);
  assert.equal(validateIban('GB29 NWBK 6016 1331 9268 18'), false);
  assert.equal(validateIban('VF15R0M0H12345678'), false); // a 17-character chassis number
});

test('iban mod-97: 2000 seeded TR numbers, javascript == reference == recorded bits', () => {
  const spec = FIXTURE.iban;
  const next = lcg(spec.seed);
  let bits = '';
  for (let n = 0; n < spec.count; n++) {
    let body = '';
    for (let k = 0; k < 22; k++) body += String(next());
    const num = BigInt((body + 'TR00').split('').map((c) => parseInt(c, 36)).join(''));
    let value = `TR${String(98n - (num % 97n)).padStart(2, '0')}${body}`;
    if (next() < 5) value = value.slice(0, -1) + String((Number(value.slice(-1)) + 1) % 10);
    const ours = validateIbanMod97(value);
    assert.equal(ours, referenceIban(value), value);
    bits += ours ? '1' : '0';
  }
  assert.equal(bits, spec.bits);
});

// ── detection cases from the shared fixture ───────────────────────────────

for (const c of FIXTURE.detect) {
  test(`tr-id fixture: ${c.id}`, () => {
    const categories = Object.fromEntries(c.categories.map((id) => [id, true]));
    const r = pii.detect(c.text, { categories, languages: c.languages });
    // Offsets are native: UTF-16 units here, so a slice of the text is the value;
    // the fixture's are code points (they differ after a character outside the BMP).
    for (const f of r.findings) assert.equal(c.text.slice(f.start, f.end), f.value, c.id);
    const codePoints = (end) => Array.from(c.text.slice(0, end)).length;
    const actual = r.findings.map((f) => ({
      category: f.category, value: f.value, start: codePoints(f.start), end: codePoints(f.end),
      confidence: Math.round(f.confidence * 1000) / 1000, evidence: f.evidence,
    }));
    assert.deepEqual(actual, c.expected, c.id);
  });
}

test('tr-id fixture has the case groups', () => {
  const ids = FIXTURE.detect.map((c) => c.id);
  for (const prefix of ['vkn-', 'iban-', 'tr-iban-', 'ascii-', 'swift-', 'crypto-', 'boundary-', 'apikey-', 'vkn-phone-',
    'ws-', 'ic-', 'address-en-', 'astral-']) {
    assert.ok(ids.some((i) => i.startsWith(prefix)), prefix);
  }
});

// ── A2 through detect(): confidence tiers ─────────────────────────────────

test('a failing tr_iban is a finding only next to the word iban', () => {
  const bad = 'TR78-3084-7760-7414-9124-9631-34';
  const opts = { categories: { tr_iban: true }, languages: ['tr'] };
  assert.equal(pii.detect(bad, opts).findings.length, 0);
  assert.equal(pii.detect(`hesap no ${bad}`, opts).findings.length, 0);
  const withWord = pii.detect(`IBAN ${bad}`, opts).findings;
  assert.deepEqual(withWord.map((f) => [f.category, f.confidence]), [['tr_iban', 0.6]]);
  assert.deepEqual(withWord[0].evidence, ['checksum failed', 'context word "iban"']);
});

test('a failing tr_iban never gets the checksum floor in verified mode', async () => {
  const out = await pii.detectAsync('IBAN TR78-3084-7760-7414-9124-9631-34', {
    categories: { tr_iban: true }, languages: ['tr'], detection: { mode: 'pattern+ner-verified' },
  });
  for (const f of out.findings) assert.ok(!f.evidence.includes('checksum/format validated'));
});

// ── A3: ASCII-only digits ─────────────────────────────────────────────────

test('fullwidth and Arabic-Indic digits are not digits', () => {
  const categories = Object.fromEntries(['tc_kimlik', 'tr_vkn', 'creditCard', 'tr_phone', 'phone', 'ipAddress', 'cardCvv', 'pin'].map((k) => [k, true]));
  for (const text of ['TC １０００００００１４６', 'VKN ４５４０５３６９２０', 'kart ４５３２０１５１１２８３０３６６',
    'tel ٠٥٣٢ ١٢٣ ٤٥ ٦٧', 'cvv ١٢٣', 'pin １２３４']) {
    assert.equal(pii.detect(text, { categories, languages: ['tr'] }).findings.length, 0, text);
  }
});

test('validators ignore non-ASCII digits', () => {
  assert.equal(validateTcKimlik('１０００００００１４６'), false);
  assert.equal(validateLuhn('４５３２０１５１１２８３０３６６'), false);
  assert.equal(validateIpv4('１９２.168.1.1'), false);
  assert.equal(validateIpv4('².168.1.1'), false);
  assert.equal(validateIpv4('192.168.1.1'), true);
});

// ── C1: the shared country-code list ──────────────────────────────────────

test('ISO 3166-1 alpha-2 list matches the shared fixture', () => {
  assert.deepEqual([...ISO_3166_ALPHA2].sort(), FIXTURE.isoAlpha2);
  assert.equal(ISO_3166_ALPHA2.size, 249);
  for (const code of ['TR', 'DE', 'GB', 'US', 'NZ']) assert.ok(ISO_3166_ALPHA2.has(code), code);
  for (const code of ['XK', 'BU', 'UK', 'EU']) assert.ok(!ISO_3166_ALPHA2.has(code), code);
});

test('swift: a real-format BIC next to SWIFT, and without context', () => {
  const categories = { swift: true };
  const nextTo = pii.detect('SWIFT kodu TCZBTR2A', { categories }).findings;
  assert.deepEqual(nextTo.map((f) => [f.category, f.value]), [['swift', 'TCZBTR2A']]);
  // no context word: positions 5-6 are TR and it stands alone
  const alone = pii.detect('hedef TCZBTR2A olarak girildi', { categories }).findings;
  assert.deepEqual(alone.map((f) => f.value), ['TCZBTR2A']);
});

test('swift: ALL CAPS words without context are dropped', () => {
  const categories = { swift: true };
  for (const text of ['ISTANBUL', 'KULLANICI SOZLESMESI VE SARTLARI', 'ODEME ISLEMLERI YAPILDI', 'YONETIM KURULU TOPLANTISI HAKKINDA']) {
    assert.equal(pii.detect(text, { categories }).findings.length, 0, text);
  }
});

// ── review fixes ──────────────────────────────────────────────────────────

test('astral: a character outside the BMP shifts JavaScript offsets by one per character', () => {
  const text = '😀 tc kimlik no 55649162794';
  const [f] = pii.detect(text, { categories: { tc_kimlik: true }, languages: ['tr'] }).findings;
  assert.deepEqual([f.start, f.end], [16, 27]); // UTF-16 units; the fixture says 15 and 26 code points
  assert.equal(text.slice(f.start, f.end), f.value);
});

test('asciiPattern: \\b is a boundary between a word character (Turkish letters included) and anything else', () => {
  const word = 'A-Za-z0-9_ÇĞİÖŞÜçğıöşü';
  const boundary = `(?:(?<=[${word}])(?![${word}])|(?<![${word}])(?=[${word}]))`;
  assert.equal(asciiPattern('\\b\\d+[\\s]\\w', false), `${boundary}\\d+[\\s]\\w`);
  // a leading \\b before a word character is the look-behind alone; any other \\b is the full boundary
  assert.equal(asciiPattern('\\b\\d+[\\s]\\w'), `(?<![${word}])\\d+[\\s]\\w`);
  assert.equal(asciiPattern('\\b(?:\\d|x)y|\\b[a-z]+\\b'), `(?<![${word}])(?:\\d|x)y|(?<![${word}])[a-z]+${boundary}`);
  assert.equal(asciiPattern('\\b(?:\\+|x)y|\\b\\d?z|\\b[-a]|\\b[^a]|\\b(?:x|\\d)?y'),
    `${boundary}(?:\\+|x)y|${boundary}\\d?z|${boundary}[-a]|${boundary}[^a]|${boundary}(?:x|\\d)?y`);
  assert.equal(asciiPattern('\\\\b'), '\\\\b'); // an escaped backslash followed by b stays
  assert.equal(asciiPattern('[\\b]'), '[\\b]'); // a backspace inside a class stays
});

test('a run of Turkish capitals and ASCII capitals is one word', () => {
  for (const text of ['ÇALIŞMAKTADIR', 'ŞİKAYETLERİMİZ', 'ÇOCUKLARIMIZ', 'ÇOCUKLARINIZ', 'ŞARTLARIMIZI', 'ÇALIŞMAKTADIR.']) {
    assert.equal(pii.detect(text, { categories: { swift: true } }).findings.length, 0, text);
  }
});

test('the word boundary treats Turkish letters as letters', () => {
  const token = PII_CATEGORIES_BY_ID.apiKey.pattern;
  token.lastIndex = 0;
  assert.equal(token.exec('şifre3Kf9aB2cD4eF6gH8jK1mN3pQ5rS7tU9vABCD'), null);
  token.lastIndex = 0;
  assert.equal(token.exec('x:3Kf9aB2cD4eF6gH8jK1mN3pQ5rS7tU9vABCD')[0], '3Kf9aB2cD4eF6gH8jK1mN3pQ5rS7tU9vABCD');
  token.lastIndex = 0;
});

test('swift on a long all caps text is linear', () => {
  const text = 'DEUTDEFF '.repeat(6000);
  const started = Date.now();
  pii.detect(text, { categories: { swift: true } });
  // quadratic: 6000 words took about 6 s; linear: well under a second. A loose bound.
  assert.ok(Date.now() - started < 10000);
});

test('apiKey is only dropped for the wallet shapes it would misname', () => {
  const secret = 'key=1a2b3c4d5e6f7a8b9c1d2e3f4a5b6c7d';
  assert.deepEqual(pii.detect(secret, { categories: { apiKey: true } }).findings.map((f) => f.category), ['apiKey']);
  const both = pii.detect(secret, { categories: { apiKey: true, cryptoWallet: true } }).findings;
  assert.deepEqual(both.map((f) => f.category), ['cryptoWallet']);
});

test('the word iban takes a suffix of up to four letters', () => {
  const cases = [['ibanım X', 'iban'], ['ibanımız X', 'iban'], ['ibanı X', 'iban'], ['IBANIM X', 'iban'],
    ['ibanlarımız X', null], ['kaiban X', null], ['iban1 X', null]];
  for (const [text, expected] of cases) {
    const t = `${text} `;
    assert.equal(findBoundedContextWord(t, text.length - 1, text.length, ['iban'], 4), expected, text);
  }
  // without a suffix allowance a four-letter word stays whole-token only
  assert.equal(findBoundedContextWord('ibanım X', 7, 8, ['iban']), null);
});

test('python and javascript share one white space set', () => {
  const ws = new Set(FIXTURE.whitespace);
  const pattern = /^\s$/;
  for (let cp = 0; cp < 0x3100; cp++) assert.equal(pattern.test(String.fromCharCode(cp)), ws.has(cp), cp.toString(16));
  assert.equal(pattern.test('\ufeff'), true);
  for (const cp of [0x1c, 0x1d, 0x1e, 0x1f, 0x85]) assert.ok(!ws.has(cp) && !pattern.test(String.fromCharCode(cp)));
  assert.equal('\ufeff x \ufeff'.trim(), 'x'); // `trim` is the same set, used by the validators
});

test('case-insensitive patterns fold ASCII letters only', () => {
  const categories = Object.fromEntries(['password', 'pin', 'username', 'cardCvv'].map((k) => [k, true]));
  const cases = [['ŞİFRE: abc123', 'password'], ['PİN: 1234', 'pin'], ['KULLANICI ADI: ali', 'username'], ['GÜVENLİK KODU: 123', 'cardCvv']];
  for (const [text, category] of cases) {
    assert.deepEqual(pii.detect(text, { categories }).findings.map((f) => f.category), [category], text);
  }
  for (const text of ['uſername: bob', 'paſsword: abc123', '\u212aullanici: ali']) { // long s, Kelvin sign
    assert.equal(pii.detect(text, { categories }).findings.length, 0, text);
  }
});

test('every category has the same labels as the other port', () => {
  assert.deepEqual(PII_CATEGORIES.map((c) => c.id), Object.keys(FIXTURE.labels));
  for (const cat of PII_CATEGORIES) {
    assert.equal(categoryLabel(cat, 'en'), FIXTURE.labels[cat.id].en, cat.id);
    assert.equal(categoryLabel(cat, 'tr'), FIXTURE.labels[cat.id].tr, cat.id);
  }
  const [f] = pii.detect('ip 192.168.1.5', { categories: { ipAddress: true }, locale: 'tr' }).findings;
  assert.deepEqual([f.label, f.message], ['IP adresi', 'IP adresi tespit edildi']);
});

test('a context-less VKN never takes the span of a phone number', async () => {
  const opts = { categories: { tr_vkn: true, phone: true } };
  const out = pii.detect('telefonum 5061234567', opts).findings;
  assert.deepEqual(out.map((f) => [f.category, f.confidence]), [['phone', 0.85]]);
  const verified = await pii.detectAsync('telefonum 5061234567', { ...opts, detection: { mode: 'pattern+ner-verified' } });
  assert.deepEqual(verified.findings.map((f) => f.category), ['phone']);
});

test('the leading boundary shortcut means the same as the full boundary', () => {
  let seed = 11;
  const rand = (n) => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed % n; };
  const texts = FIXTURE.detect.map((c) => c.text);
  const spelledPath = fs.existsSync(path.join(__dirname, 'spelled_parity_fixture.json'))
    ? path.join(__dirname, 'spelled_parity_fixture.json')
    : path.join(path.dirname(DEV), 'spelled_fixtures.json');
  if (fs.existsSync(spelledPath)) texts.push(...JSON.parse(fs.readFileSync(spelledPath, 'utf-8')).detect.slice(0, 120).map((c) => c.text));
  const inserts = ['ş', 'İ', 'ğ', 'ı', '_', '-', ' ', '\x1c', '\ufeff', '7', 'A', '+', '😀'];
  for (const t of [...texts]) {
    for (let k = 0; k < 3; k++) {
      const i = rand(t.length + 1);
      texts.push(t.slice(0, i) + inserts[rand(inserts.length)] + t.slice(i));
    }
  }
  let checked = 0;
  for (const cat of PII_CATEGORIES) {
    if (!cat.pattern) continue;
    const full = portable(cat.patternSource, false);
    for (const t of texts) {
      const spans = (re) => [...t.matchAll(re)].map((m) => [m.index, m.index + m[0].length]);
      assert.deepEqual(spans(cat.pattern), spans(full), `${cat.id}: ${t}`);
    }
    checked += 1;
  }
  assert.ok(checked >= 25);
});

// ── round 2: dotless i in context words, IBAN tiers ──────────────────────

test('foldGeneral folds the dotless i and foldExact keeps it', () => {
  const { foldExact, foldGeneral } = require('../src/confidence');
  for (const s of ['ıban', 'IBAN', 'İBAN', 'iban', 'İban', 'Iban']) assert.equal(foldGeneral(s), 'iban', s);
  assert.equal(foldGeneral('KİMLİK NUMARASI'), 'kimlik numarasi');
  assert.equal(foldGeneral('kimlik numarası'), 'kimlik numarasi');
  assert.equal(foldExact('ısı'), 'ısı');
  assert.equal(foldExact('ISI'), 'isi');
  assert.equal(foldExact('İSİ'), 'isi');
});

test('custom phrases keep the dotless i distinct', () => {
  const { scanCustomPhrases } = require('../src/dictionary');
  const dotless = [{ value: 'ısı', categoryId: 'term' }];
  const dotted = [{ value: 'isi', categoryId: 'term' }];
  assert.deepEqual(scanCustomPhrases('sıcak ısı değeri', dotless).map((m) => m.value), ['ısı']);
  assert.deepEqual(scanCustomPhrases('sicak isi degeri', dotless), []);
  assert.deepEqual(scanCustomPhrases('sıcak ısı değeri', dotted), []);
  assert.deepEqual(scanCustomPhrases('sicak ISI degeri', dotted).map((m) => m.value), ['ISI']);
});

test('a failing generic iban is never floored in verified mode', async () => {
  const out = await pii.detectAsync('IBAN GB29 NWBK 6016 1331 9268 18', {
    categories: { iban: true }, detection: { mode: 'pattern+ner-verified' },
  });
  for (const f of out.findings) assert.ok(!f.evidence.includes('checksum/format validated'));
});

test('a rejected iban leaves no fragment in verified mode either', async () => {
  const out = await pii.detectAsync('GB29 NWBK 6016 1331 9268 18', {
    categories: { iban: true, phone: true }, detection: { mode: 'pattern+ner-verified' },
  });
  assert.deepEqual(out.findings, []);
});

test('a rejected iban does not drop a custom pattern finding', () => {
  const r = pii.detect('GB29 NWBK 6016 1331 9268 18', {
    categories: { iban: true, phone: true },
    customPatterns: [{ id: 'c1', categoryId: 'acct', label: 'Account', pattern: '6016 1331', enabled: true }],
  });
  assert.deepEqual(r.findings.map((f) => f.category), ['acct']);
});

// ── round 2 review: IBAN tails, rejected spans, context words ─────────────

for (const c of FIXTURE.detectAsync) {
  test(`tr-id async fixture: ${c.id}`, async () => {
    const opts = { detection: c.detection };
    if (c.categories) opts.categories = Object.fromEntries(c.categories.map((id) => [id, true]));
    const out = await pii.detectAsync(c.text, opts);
    const actual = out.findings.map((f) => ({
      category: f.category, value: f.value, start: f.start, end: f.end,
      confidence: Math.round(f.confidence * 1000) / 1000, evidence: f.evidence,
    }));
    assert.deepEqual(actual, c.expected, c.id);
  });
}

test('IBAN registry lengths match the shared fixture', () => {
  assert.deepEqual(IBAN_LENGTHS, FIXTURE.ibanLengths);
  assert.deepEqual(Object.keys(IBAN_LENGTHS), Object.keys(IBAN_LENGTHS).slice().sort());
  assert.ok(ibanRegistryShape('GB29 NWBK 6016 1331 9268 18') && ibanRegistryShape('TR33-0006-1005-1978-6457-8413-26'));
  assert.ok(!ibanRegistryShape('GB29 NWBK 6016 1331 9268 18 TL'));
  assert.ok(!ibanRegistryShape('US12 4532 0151 1283 0366') && !ibanRegistryShape(''));
  assert.ok(!ibanRegistryShape('constructor') && !ibanRegistryShape('__proto__'));
});

test('a valid iban with a tail is found whatever follows it', () => {
  const iban = 'GB29 NWBK 6016 1331 9268 19';
  for (const tail of ['TL', 'BIC', 'BIC: NWBKGB2L', '150', '2024', '0151 2345', 'EUR', 'KDV 18', 'AD SOYAD: ALI VELI']) {
    const text = `IBAN: ${iban} ${tail}`;
    const found = pii.detect(text, { categories: { iban: true } }).findings.filter((f) => f.category === 'iban');
    assert.deepEqual(found.map((f) => [f.value, f.confidence]), [[iban, 0.99]], text);
    assert.equal(text.slice(found[0].start, found[0].end), iban);
  }
});

test('findContextWord keeps the dotless i apart and the bounded one folds it', () => {
  assert.equal(findContextWord('Ali kept saying that it works', 0, 3, ['sayın']), null);
  assert.equal(findContextWord('Sayın Ali', 6, 9, ['sayın']), 'sayın');
  assert.equal(findContextWord('Madina badinage essaying', 0, 6, ['adına']), null);
  // What the fold is for: all-caps and ASCII Turkish still meet the word, on its own and in a phrase.
  assert.equal(findContextWord('SAYIN Ali', 6, 9, ['sayın']), 'sayın');
  assert.equal(findContextWord('sayin Ali', 6, 9, ['sayın']), 'sayın');
  assert.equal(findContextWord('KİMLİK NUMARASININ 10000000146', 19, 30, ['kimlik numarası']), 'kimlik numarası');
  assert.equal(findBoundedContextWord('ıban TR33', 5, 9, ['iban'], 4), 'iban');
});

test('the context window counts code points, as Python does', () => {
  const emoji = '\u{1F600}';
  for (const [n, found] of [[CONTEXT_WINDOW - 5, true], [CONTEXT_WINDOW - 4, false]]) {
    const text = `kart ${emoji.repeat(n)}X`;
    assert.equal(findContextWord(text, text.length - 1, text.length, ['kart']) === 'kart', found, String(n));
    assert.equal(findBoundedContextWord(text, text.length - 1, text.length, ['kart']) === 'kart', found, String(n));
  }
});

test('the bounded word takes a superscript or Roman numeral as a suffix letter, as Python does', () => {
  for (const suffix of ['²', 'ım³', 'Ⅷ']) {
    assert.equal(findBoundedContextWord(`iban${suffix} X`, 5 + suffix.length, 6 + suffix.length, ['iban'], 4), 'iban', suffix);
  }
  assert.equal(findBoundedContextWord('ibanlarımız X', 12, 13, ['iban'], 4), null);
});

// ── round 3: IBAN print forms, registry length of a prefix, claims ───────

test('iban near and claim shapes match the shared fixture', () => {
  for (const c of FIXTURE.ibanShapes) {
    assert.equal(ibanNearRegistryShape(c.value), c.near, c.value);
    assert.equal(ibanClaimShape(c.value), c.claim, c.value);
  }
});

/** A valid IBAN of `country`: a numeric account part from the seeded digit stream, check digits computed. */
function validIban(country, length, next) {
  let bban = '';
  for (let k = 0; k < length - 4; k++) bban += String(next());
  const num = BigInt((bban + country + '00').split('').map((c) => parseInt(c, 36)).join(''));
  return `${country}${String(98n - (num % 97n)).padStart(2, '0')}${bban}`;
}

test('a valid iban of every country is found whole in every print form', () => {
  // All 89 registry countries (every length mod 4, so every last-group size), compact, in groups of four and
  // dashed, followed by ten kinds of tail (two of them glued to the last character): one finding, the IBAN.
  const next = lcg(20261211);
  const tails = ['', ' TL', ' EUR', ' 150', ' 2024', ' BIC: ABCDEFGH', ', Ahmet', '.', 'TL', 'EUR'];
  let checked = 0;
  for (const [country, length] of Object.entries(IBAN_LENGTHS)) {
    const iban = validIban(country, length, next);
    assert.equal(validateIban(iban), true, iban);
    const grouped = iban.match(/.{1,4}/g).join(' ');
    for (const form of [iban, grouped, grouped.replace(/ /g, '-')]) {
      for (const tail of tails) {
        const text = `Odeme ${form}${tail}`;
        const found = pii.detect(text, { categories: { iban: true } }).findings;
        assert.deepEqual(found.map((f) => [f.category, f.value, f.start, f.confidence]), [['iban', form, 6, 0.85]], text);
        checked += 1;
      }
    }
  }
  assert.equal(checked, 89 * 3 * 10);
});
