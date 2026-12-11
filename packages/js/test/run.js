'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const pii = require('../src/index.js');

function cats(...ids) {
  return Object.fromEntries(ids.map((id) => [id, true]));
}

// ── Pattern layer (L1) ────────────────────────────────────────────────────

test('detects an email address', () => {
  const r = pii.detect('contact me at a@b.com', { categories: cats('email') });
  assert.equal(r.findings.length, 1);
  assert.equal(r.findings[0].value, 'a@b.com');
  assert.equal(r.findings[0].detector, 'pattern');
});

test('rejects a credit-card-shaped number that fails Luhn', () => {
  const r = pii.detect('4111 1111 1111 1112', { categories: cats('creditCard') });
  assert.equal(r.findings.length, 0);
});

test('detects a checksum-valid TCKN and rejects an invalid one', () => {
  const good = pii.detect('10000000146', { categories: cats('tc_kimlik'), languages: ['tr'] });
  assert.equal(good.findings.length, 1);
  const bad = pii.detect('10000000147', { categories: cats('tc_kimlik'), languages: ['tr'] });
  assert.equal(bad.findings.length, 0);
});

test('a checksum-invalid bare TCKN with a TC context word is an unverified tc_kimlik', () => {
  const opts = { categories: cats('tc_kimlik', 'phone', 'tr_phone'), languages: ['tr'] };
  for (const text of ['TC numaram 22345678901 olan', "TCKN'si 12345678901", 'Vatandaşlık No: 57683610266']) {
    const r = pii.detect(text, opts);
    assert.equal(r.findings.length, 1, text);
    assert.equal(r.findings[0].category, 'tc_kimlik', text);
    assert.equal(r.findings[0].confidence, 0.6, text);
    assert.equal(r.findings[0].evidence[0], 'checksum failed', text);
  }
  // A valid TCKN keeps its checksum score.
  const valid = pii.detect('TC numaram 10000000146', opts);
  assert.equal(valid.findings[0].confidence, 0.95);
});

test('a checksum-invalid bare 11-digit run without TC context is a phone, never dropped', () => {
  const opts = { categories: cats('tc_kimlik', 'phone', 'tr_phone'), languages: ['tr'] };
  // "etc"/"tcp" contain "tc" but are not the word "tc".
  for (const text of ['sipariş no 22345678901 tamam', 'etc 22345678901', 'tcp 22345678901']) {
    const r = pii.detect(text, opts);
    assert.equal(r.findings.length, 1, text);
    assert.equal(r.findings[0].category, 'phone', text);
  }
});

test('only the bare form is an unverified tc_kimlik: a grouped invalid run is left to phone', () => {
  const r = pii.detect('TC no 223 456 789 01', { categories: cats('tc_kimlik', 'phone'), languages: ['tr'] });
  assert.equal(r.findings.length, 1);
  assert.equal(r.findings[0].category, 'phone');
});

test('tr_vkn: low confidence without context, higher with "Vergi No"', () => {
  // 4540536920 passes the VKN checksum (python-stdnum's tr/vkn.py doctest vector)
  const bare = pii.detect('sipariş no 4540536920 işlendi', { categories: cats('tr_vkn'), languages: ['tr'] });
  assert.equal(bare.findings.length, 1);
  assert.ok(bare.findings[0].confidence < 0.5, `expected <0.5, got ${bare.findings[0].confidence}`);
  const withContext = pii.detect('Vergi No: 4540536920', { categories: cats('tr_vkn'), languages: ['tr'] });
  assert.ok(withContext.findings[0].confidence >= 0.5, `expected >=0.5, got ${withContext.findings[0].confidence}`);
});

test('tr_phone matches mobile, landline, 444 short code and 0850', () => {
  const c = cats('tr_phone');
  assert.equal(pii.detect('0532 123 45 67', { categories: c, languages: ['tr'] }).findings.length, 1);
  assert.equal(pii.detect('0312 123 45 67', { categories: c, languages: ['tr'] }).findings.length, 1);
  assert.equal(pii.detect('0850 123 45 67', { categories: c, languages: ['tr'] }).findings.length, 1);
  assert.equal(pii.detect('444 1 444 hattından arayın', { categories: c, languages: ['tr'] }).findings.length, 1);
});

test('tr_plaka accepts a valid province code and rejects an out-of-range one', () => {
  const c = cats('tr_plaka');
  assert.equal(pii.detect('34 ABC 123', { categories: c, languages: ['tr'] }).findings.length, 1);
  assert.equal(pii.detect('99 ABC 1234', { categories: c, languages: ['tr'] }).findings.length, 0);
});

test('address_tr requires a building number, not just a neighbourhood mention', () => {
  const c = cats('address_tr');
  const withNo = pii.detect('Kızılay Mahallesi Atatürk Caddesi No:12', { categories: c, languages: ['tr'] });
  assert.equal(withNo.findings.length, 1);
  const withoutNo = pii.detect('Kızılay Mahallesi çok kalabalıktı', { categories: c, languages: ['tr'] });
  assert.equal(withoutNo.findings.length, 0);
});

test('birthDate rejects a calendar-impossible date but accepts a leap-year Feb 29', () => {
  const c = cats('birthDate');
  assert.equal(pii.detect('31.02.2024', { categories: c }).findings.length, 0);
  assert.equal(pii.detect('29.02.2023', { categories: c }).findings.length, 0);
  assert.equal(pii.detect('29.02.2024', { categories: c }).findings.length, 1);
});

// ── New categories: geoCoordinates, username, password, cardCvv, pin, macAddress ──

test('geoCoordinates finds a comma-separated lat,lon pair and rejects out-of-range values', () => {
  const c = cats('geoCoordinates');
  const r = pii.detect('son konum 41.6849, 31.2242', { categories: c, languages: ['tr'] });
  assert.equal(r.findings.length, 1);
  assert.equal(r.findings[0].value, '41.6849, 31.2242');
  assert.equal(pii.detect('95.1234, 200.5678 buraya git', { categories: c, languages: ['tr'] }).findings.length, 0);
});

test('geoCoordinates does not fire on Turkish amounts, IPs or version numbers', () => {
  const c = cats('geoCoordinates');
  assert.equal(pii.detect('1.250,00 TL öderim', { categories: c, languages: ['tr'] }).findings.length, 0);
  assert.equal(pii.detect('66.500 TL maaş aldım', { categories: c, languages: ['tr'] }).findings.length, 0);
  assert.equal(pii.detect('server is at 192.168.1.100', { categories: c }).findings.length, 0);
  assert.equal(pii.detect('app version 2.1.045678 released', { categories: c }).findings.length, 0);
});

test('username reports only the value, not the keyword -- Turkish, ASCII-folded, ALL CAPS, and English', () => {
  const c = cats('username');
  let r = pii.detect('kullanıcı adı gulozge_ekin73', { categories: c, languages: ['tr'] });
  assert.equal(r.findings.length, 1);
  assert.equal(r.findings[0].value, 'gulozge_ekin73');
  r = pii.detect('kullanıcı adım hkurt74 şifremi Yaz4837#', { categories: c, languages: ['tr'] });
  assert.equal(r.findings[0].value, 'hkurt74');
  r = pii.detect('kullanici adi ozge_73', { categories: c, languages: ['tr'] }); // ASCII-folded
  assert.equal(r.findings[0].value, 'ozge_73');
  r = pii.detect('KULLANICI ADI dmanco67', { categories: c, languages: ['tr'] }); // ALL CAPS
  assert.equal(r.findings[0].value, 'dmanco67');
  r = pii.detect('login: jdoe.42', { categories: c, languages: ['en'] });
  assert.equal(r.findings[0].value, 'jdoe.42');
});

test('password reports only the value, trims one trailing sentence period, and yields "şifre pin" to the pin category', () => {
  const c = cats('password');
  let r = pii.detect('kullanıcı adım hkurt74 şifremi Yaz4837#', { categories: c, languages: ['tr'] });
  assert.equal(r.findings.length, 1);
  assert.equal(r.findings[0].value, 'Yaz4837#');
  r = pii.detect('kullanıcı adı dmanco67, şifresi Marmara.9553.', { categories: c, languages: ['tr'] });
  assert.equal(r.findings[0].value, 'Marmara.9553'); // trailing sentence period stripped
  r = pii.detect('şifresi Bulut-1939!', { categories: c, languages: ['tr'] });
  assert.equal(r.findings[0].value, 'Bulut-1939!'); // non-period trailing punctuation kept
  assert.equal(pii.detect('şifre pin 7951', { categories: c, languages: ['tr'] }).findings.length, 0);
});

test('cardCvv matches "cvv/cvc/güvenlik kodu" plus the Turkish possessive-suffix form', () => {
  const c = cats('cardCvv');
  assert.equal(pii.detect('kartımın cvv si 369', { categories: c, languages: ['tr'] }).findings[0].value, '369');
  assert.equal(pii.detect('güvenlik kodu: 4321', { categories: c, languages: ['tr'] }).findings[0].value, '4321');
  assert.equal(pii.detect('cvv 12', { categories: c, languages: ['tr'] }).findings.length, 0); // too short
});

test('pin matches "pin/pin kodu" plus the Turkish possessive-suffix form', () => {
  const c = cats('pin');
  assert.equal(pii.detect('pin i 7951', { categories: c, languages: ['tr'] }).findings[0].value, '7951');
  assert.equal(pii.detect('pin kodu 84213', { categories: c, languages: ['tr'] }).findings[0].value, '84213');
});

test('macAddress requires a consistent separator and rejects all-zero/broadcast addresses', () => {
  const c = cats('macAddress');
  assert.equal(pii.detect('cihaz adresi CD:D8:B6:BF:6F:1B', { categories: c, languages: ['tr'] }).findings.length, 1);
  assert.equal(pii.detect('AA-BB-CC-DD-EE-FF', { categories: c }).findings.length, 1);
  assert.equal(pii.detect('00:00:00:00:00:00', { categories: c }).findings.length, 0);
  assert.equal(pii.detect('FF:FF:FF:FF:FF:FF', { categories: c }).findings.length, 0);
});

test('birthDate recognises Turkish month-name dates (incl. ALL CAPS/ASCII-folded) and English forms', () => {
  const c = cats('birthDate');
  assert.equal(pii.detect('doğum tarihim 4 Haziran 1987', { categories: c, languages: ['tr'] }).findings[0].value, '4 Haziran 1987');
  assert.equal(pii.detect('doğum tarihi 23 Aralık 1997', { categories: c, languages: ['tr'] }).findings.length, 1);
  assert.equal(pii.detect('4 HAZIRAN 1987', { categories: c, languages: ['tr'] }).findings.length, 1); // ALL CAPS, ASCII-folded
  assert.equal(pii.detect('4 subat 1997', { categories: c, languages: ['tr'] }).findings.length, 1); // ASCII-folded
  assert.equal(pii.detect('born on June 4, 1987', { categories: c, languages: ['en'] }).findings[0].value, 'June 4, 1987');
  assert.equal(pii.detect('born on 4 June 1987', { categories: c, languages: ['en'] }).findings[0].value, '4 June 1987');
  assert.equal(pii.detect('31 Haziran 1987 tarihinde', { categories: c, languages: ['tr'] }).findings.length, 0); // June has 30 days
  assert.equal(pii.detect('February 30, 1990', { categories: c, languages: ['en'] }).findings.length, 0);
});

test('birthDate context words "doğan"/"doğanlara" boost a date with no "doğum tarihi" phrase nearby', () => {
  const bare = pii.detect('2 Ekim 2006 civarında bir şeyler oldu', { categories: cats('birthDate'), languages: ['tr'] });
  assert.equal(bare.findings[0].confidence, 0.4);
  const withContext = pii.detect("2 Ekim 2006'da doğanlara mektup", { categories: cats('birthDate'), languages: ['tr'] });
  assert.ok(withContext.findings[0].confidence > 0.4, `expected boosted confidence, got ${withContext.findings[0].confidence}`);
});

// ── Grouping relaxation (tc_kimlik / iban dash+dot separators) ────────────

test('tc_kimlik accepts any grouping of its 11 digits (not just 3-3-3-2), with dash or dot separators', () => {
  const c = cats('tc_kimlik');
  // A 4-4-3 grouping, checksum-valid -- measured on the external Turkish
  // PII benchmark, missed before because the pattern only allowed 3-3-3-2.
  const grouped = pii.detect('3782 5513 262', { categories: c, languages: ['tr'] });
  assert.equal(grouped.findings.length, 1);
  assert.equal(grouped.findings[0].value, '3782 5513 262');
  // Dot-separated, still 3-3-3-2.
  const dotted = pii.detect('645.175.336.66', { categories: c, languages: ['tr'] });
  assert.equal(dotted.findings.length, 1);
  // An invalid checksum in the same 4-4-3 shape is still rejected.
  const bad = pii.detect('3782 5513 263', { categories: c, languages: ['tr'] });
  assert.equal(bad.findings.length, 0);
});

test('iban (generic) and tr_iban accept dash-separated groups, not just spaces', () => {
  const generic = pii.detect('GB29-NWBK-6016-1331-9268-19', { categories: cats('iban') });
  assert.equal(generic.findings.length, 1);
  // A mod-97-valid IBAN: a failing one is only a finding next to the word "iban".
  const tr = pii.detect('TR33-0006-1005-1978-6457-8413-26', { categories: cats('tr_iban'), languages: ['tr'] });
  assert.equal(tr.findings.length, 1);
  assert.equal(tr.findings[0].value, 'TR33-0006-1005-1978-6457-8413-26');
});

// ── Spelled-out digits (front tier only) ───────────────────────────────────

test('counting out loud is not a spelled phone; a national shape or a phone keyword is', () => {
  const opts = { categories: cats('tr_phone'), languages: ['tr'] };
  assert.equal(pii.detect('çocuklar bir iki üç dört beş altı yedi sekiz dokuz diye saydı', opts).findings.length, 0);
  assert.equal(pii.detect('beni sıfır beş üç iki bir iki üç dört beş altı yedi numarasından arayın', opts).findings.length, 1);
  assert.equal(pii.detect('tel bir iki üç dört beş altı yedi', opts).findings.length, 1);
});

test('a Turkish-spelled TCKN is normalised, checksum-validated, and evidenced "spelled digits"', () => {
  const good = pii.detect('bir sıfır sıfır sıfır sıfır sıfır sıfır sıfır bir dört altı', {
    categories: cats('tc_kimlik'), languages: ['tr'],
  });
  assert.equal(good.findings.length, 1);
  assert.equal(good.findings[0].category, 'tc_kimlik');
  assert.deepEqual(good.findings[0].evidence, ['spelled digits']);
  assert.equal(good.findings[0].confidence, 0.95); // same baseScore as the digit-pattern tc_kimlik

  // Same spelling, but the last word changed so the checksum no longer
  // holds -- still no finding, exactly like a digit-written bad TCKN.
  const bad = pii.detect('bir sıfır sıfır sıfır sıfır sıfır sıfır sıfır bir dört yedi', {
    categories: cats('tc_kimlik'), languages: ['tr'],
  });
  assert.equal(bad.findings.length, 0);
});

test('ALL-CAPS and ASCII-folded Turkish spelled digits ("SIFIR", "DORT", "ALTI") are recognised too', () => {
  const r = pii.detect('BIR SIFIR SIFIR SIFIR SIFIR SIFIR SIFIR SIFIR BIR DORT ALTI', {
    categories: cats('tc_kimlik'), languages: ['tr'],
  });
  assert.equal(r.findings.length, 1);
  assert.equal(r.findings[0].category, 'tc_kimlik');
});

test('spelled digits separated by commas still form one run', () => {
  const r = pii.detect('bir, sıfır, sıfır, sıfır, sıfır, sıfır, sıfır, sıfır, bir, dört, altı', {
    categories: cats('tc_kimlik'), languages: ['tr'],
  });
  assert.equal(r.findings.length, 1);
});

test('a spelled-digit run stops at a sentence boundary, never merging two unrelated sentences', () => {
  // "bir iki üç dört" (4 digit words) + a full stop + "beş altı yedi" (3 more)
  // would concatenate to a valid 7-digit phone shape ("1234567") if the full
  // stop did not end the run -- it must, so neither half (4, then 3 words)
  // reaches the 7-word minimum on its own.
  const r = pii.detect('bir iki üç dört. beş altı yedi', {
    categories: cats('phone', 'tr_phone'), languages: ['tr'],
  });
  assert.equal(r.findings.length, 0);
});

test('a Turkish-spelled phone number is recognised as tr_phone', () => {
  const r = pii.detect('sıfır beş üç iki bir iki üç dört beş altı yedi', {
    categories: cats('tr_phone', 'phone'), languages: ['tr'],
  });
  assert.equal(r.findings.length, 1);
  assert.equal(r.findings[0].category, 'tr_phone');
  assert.equal(r.findings[0].value, 'sıfır beş üç iki bir iki üç dört beş altı yedi');
});

test('an English-spelled, Luhn-valid credit card number is recognised', () => {
  const r = pii.detect('four five three two zero one five one one two eight three zero three six six', {
    categories: cats('creditCard'),
  });
  assert.equal(r.findings.length, 1);
  assert.equal(r.findings[0].category, 'creditCard');
  assert.equal(r.findings[0].confidence, 0.9);
});

test('a spelled-out Turkish IBAN ("TR" + 24 spelled digits) is recognised as tr_iban', () => {
  const r = pii.detect(
    'TR üç üç sıfır sıfır sıfır altı bir sıfır sıfır beş bir dokuz yedi sekiz altı dört beş yedi sekiz dört bir üç iki altı',
    { categories: cats('tr_iban', 'iban'), languages: ['tr'] },
  );
  assert.equal(r.findings.length, 1);
  assert.equal(r.findings[0].category, 'tr_iban');
});

test('a disabled category gets no spelled-digit finding either', () => {
  const r = pii.detect('bir sıfır sıfır sıfır sıfır sıfır sıfır sıfır bir dört altı', {
    categories: cats('email'), languages: ['tr'], // tc_kimlik NOT enabled
  });
  assert.equal(r.findings.length, 0);
});

test('redact() replaces the value with a category tag; mask() partially obscures it', () => {
  const r = pii.redact('a@b.com', { categories: cats('email') });
  assert.equal(r.outputText, '[REDACTED_EMAIL]');
  const m = pii.mask('a@b.com', { categories: cats('email') });
  assert.ok(m.outputText.endsWith('@b.com'));
  assert.notEqual(m.outputText, 'a@b.com');
});

test('tokenize()/detokenize() round-trip, deduping repeated values', () => {
  const t = pii.tokenizeText('a@b.com said hi, then a@b.com again', { categories: cats('email') });
  const uniqueTokens = new Set(t.findings.map((f) => f.replacement));
  assert.equal(uniqueTokens.size, 1);
  const back = pii.detokenizeText(t.outputText, t.vault);
  assert.equal(back.outputText, 'a@b.com said hi, then a@b.com again');
});

// ── Dictionary layer (L2) ─────────────────────────────────────────────────

test('dictionary finds a title+first+surname person pattern regex alone cannot', () => {
  const plain = pii.detect('Sayın Ahmet Yılmaz, talebiniz alındı.', { categories: cats('person') });
  assert.equal(plain.findings.length, 0);
  return pii.detectAsync('Sayın Ahmet Yılmaz, talebiniz alındı.', {
    categories: cats('person'), languages: ['tr'], detection: { mode: 'pattern+dictionary' },
  }).then((r) => {
    assert.equal(r.findings.length, 1);
    assert.equal(r.findings[0].value, 'Sayın Ahmet Yılmaz');
    assert.ok(r.findings[0].confidence > 0.9);
  });
});

test('a lone ambiguous capitalized name scores low; the lowercase common word is never flagged', async () => {
  const r = await pii.detectAsync('Bugün deniz çok dalgalıydı ama Deniz de geldi.', {
    categories: cats('person'), languages: ['tr'], detection: { mode: 'pattern+dictionary' },
  });
  assert.equal(r.findings.length, 1);
  assert.equal(r.findings[0].value, 'Deniz');
  assert.ok(r.findings[0].confidence < 0.5);
});

test('an org suffix with an internal dot ("A.Ş.") is detected as one organization span', async () => {
  const r = await pii.detectAsync('Cognipeer Teknoloji A.Ş. ile görüştük.', {
    categories: cats('organization'), languages: ['tr'], detection: { mode: 'pattern+dictionary' },
  });
  assert.equal(r.findings.length, 1);
  assert.equal(r.findings[0].value, 'Cognipeer Teknoloji A.Ş.');
});

test('does not merge two people separated by a comma into one entity', async () => {
  const r = await pii.detectAsync('Katılımcılar: Ahmet Yılmaz, Ayşe Kaya.', {
    categories: cats('person'), languages: ['tr'], detection: { mode: 'pattern+dictionary' },
  });
  assert.deepEqual(r.findings.map((f) => f.value), ['Ahmet Yılmaz', 'Ayşe Kaya']);
});

// ── Fusion ────────────────────────────────────────────────────────────────

test('a policy-set minConfidence filters out a weak, uncorroborated dictionary hit', async () => {
  const r = await pii.detectAsync('Bugün Can çok mutluydu.', {
    categories: cats('person'), languages: ['tr'], detection: { mode: 'pattern+dictionary', minConfidence: 0.5 },
  });
  assert.equal(r.findings.length, 0);
});

// ── Custom patterns ───────────────────────────────────────────────────────

test('a custom pattern is applied and mapped to its category', () => {
  const r = pii.detect('order code XZ-9911', {
    categories: {},
    customPatterns: [{ id: 'c1', categoryId: 'order_code', label: 'Order code', pattern: 'XZ-\\d{4}', enabled: true }],
  });
  assert.equal(r.findings.length, 1);
  assert.equal(r.findings[0].category, 'order_code');
  assert.equal(r.findings[0].value, 'XZ-9911');
});

test('a catastrophically backtracking custom pattern is cut off, not waited on', () => {
  const evil = '(a+)+$';
  const text = 'a'.repeat(30) + '!';
  const t0 = Date.now();
  const r = pii.detect(text, {
    categories: {},
    customPatterns: [{ id: 'c1', categoryId: 'x', label: 'x', pattern: evil, enabled: true }],
  });
  const elapsed = Date.now() - t0;
  assert.ok(elapsed < 2000, `expected the sweep to be cut off quickly, took ${elapsed}ms`);
  assert.equal(r.findings.length, 0);
});
