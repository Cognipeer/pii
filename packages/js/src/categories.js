/**
 * Built-in PII categories: pattern (regex), checksum validator, base
 * confidence, mask strategy, i18n labels.
 *
 * `person` / `organization` / `location` carry no `pattern` — they have no
 * shape a regex can anchor on and are only ever raised by the dictionary
 * pass (`dictionary.js`). They stay in this catalog so they have real
 * label/mask/severity metadata and are selectable the same way every
 * regex category is.
 *
 * `baseScore` is this category's own confidence before any context-word
 * boost (see `confidence.js`). A checksum-validated category (IBAN, TCKN,
 * credit card) starts high; a format-only category (a bare 10-digit run, a
 * generic date) starts low and needs a nearby context word, or another
 * detector's agreement, to become a real finding under a non-zero
 * `minConfidence`.
 */

'use strict';

// ── One regex dialect for both ports ────────────────────────────────────

/**
 * Letters the built-in patterns treat as part of a word, next to `[A-Za-z0-9_]`.
 * A Turkish letter beside a digit or an ASCII letter does not open a word
 * boundary ("ÇALIŞMAKTADIR" is one word, "ğ4111111111111111" is not a card
 * number). Identical in `categories.py`.
 */
const WORD_CLASS_BODY = 'A-Za-z0-9_ÇĞİÖŞÜçğıöşü';

const WORD_CHARS = new Set('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_ÇĞİÖŞÜçğıöşü');
/** What a character class is probed against to decide it holds word characters only. */
const NON_WORD_PROBE = [];
for (let c = 0; c < 0x3100; c++) if (!WORD_CHARS.has(String.fromCharCode(c))) NON_WORD_PROBE.push(String.fromCharCode(c));
const START_WORD = `(?<![${WORD_CLASS_BODY}])`;
const FULL_BOUNDARY = `(?:(?<=[${WORD_CLASS_BODY}])(?![${WORD_CLASS_BODY}])|${START_WORD}(?=[${WORD_CLASS_BODY}]))`;

/** Index of the `]` that closes the character class opened at `src[j]`. */
function classEnd(src, j) {
  for (let k = j + 1; k < src.length; k++) {
    if (src[k] === '\\') { k += 1; continue; }
    if (src[k] === ']') return k;
  }
  return -1;
}

/** Does the token that ends at `k` have to match at least once? */
function isRequired(src, k) {
  if (k >= src.length) return true;
  const ch = src[k];
  if (ch === '?' || ch === '*') return false;
  if (ch === '{') {
    const m = /^\{(\d+)/.exec(src.slice(k));
    return Boolean(m) && Number(m[1]) > 0;
  }
  return true;
}

/**
 * True when every way the pattern text from `src[j]` can start consumes a word
 * character first (a digit, a letter, `_` or a Turkish letter). Conservative:
 * anything it cannot read says false. It lets `asciiPattern` write a leading
 * `\b` as the single look-behind `(?<![word])`, which is the same test and much
 * cheaper at every start position.
 */
function firstIsWord(src, j) {
  const n = src.length;
  if (j >= n) return false;
  const c = src[j];
  if (src.startsWith('(?:', j)) {
    let depth = 1;
    let k = j + 3;
    const starts = [k];
    let inClass = false;
    for (; k < n && depth > 0; k++) {
      const ch = src[k];
      if (ch === '\\') { k += 1; continue; }
      if (inClass) { inClass = ch !== ']'; continue; }
      if (ch === '[') inClass = true;
      else if (ch === '(') depth += 1;
      else if (ch === ')') { depth -= 1; if (depth === 0) break; }
      else if (ch === '|' && depth === 1) starts.push(k + 1);
    }
    if (depth !== 0 || !isRequired(src, k + 1)) return false;
    return starts.every((st) => firstIsWord(src, st));
  }
  if (c === '\\') {
    if (j + 1 >= n || (src[j + 1] !== 'd' && src[j + 1] !== 'w')) return false;
    return isRequired(src, j + 2);
  }
  if (c === '[') {
    const end = classEnd(src, j);
    if (end === -1 || src[j + 1] === '^') return false;
    let rx;
    try { rx = new RegExp(`^${src.slice(j, end + 1)}$`); } catch { return false; }
    if (NON_WORD_PROBE.some((ch) => rx.test(ch))) return false;
    return isRequired(src, end + 1);
  }
  if ('()|?*+{}.^$'.includes(c)) return false;
  return WORD_CHARS.has(c) && isRequired(src, j + 1);
}

/**
 * Make a built-in regex source mean the same in JavaScript as in Python:
 * `\b` becomes an explicit boundary between a word character
 * (`WORD_CLASS_BODY`) and anything else. `\d`, `\w` and `\s` are already, in
 * JavaScript, the ASCII digit/word classes and the white space set that
 * `categories.py` spells out (`WS_CHARS` there), so they are left alone.
 * A `\b` that starts the pattern (or a top-level alternative) and is followed
 * by a word character is written as the look-behind alone: same meaning, and
 * it runs at every start position of every scan. `fast = false` always writes
 * the full form (the tests compare the two).
 * Custom (user) patterns are NOT rewritten: they follow each engine's own regex
 * semantics. Identical in effect to `ascii_pattern` in `categories.py`.
 */
function asciiPattern(src, fast = true) {
  let out = '';
  let inClass = false;
  let depth = 0;
  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (ch === '\\' && i + 1 < src.length) {
      const nxt = src[i + 1];
      if (nxt === 'b' && !inClass) {
        const leading = i === 0 || (depth === 0 && src[i - 1] === '|' && !src.slice(0, i - 1).endsWith('\\'));
        out += fast && leading && firstIsWord(src, i + 2) ? START_WORD : FULL_BOUNDARY;
      } else {
        out += ch + nxt;
      }
      i += 1;
      continue;
    }
    if (inClass) {
      if (ch === ']') inClass = false;
    } else if (ch === '[') {
      inClass = true;
    } else if (ch === '(') {
      depth += 1;
    } else if (ch === ')') {
      depth -= 1;
    }
    out += ch;
  }
  return out;
}

/** A RegExp with `asciiPattern` applied to its source; same flags. */
function portable(re, fast = true) {
  return new RegExp(asciiPattern(re.source, fast), re.flags);
}

// ── Validators ──────────────────────────────────────────────────────────

function validatePhone(value) {
  const digits = value.replace(/\D/g, '');
  if (digits.length < 7 || digits.length > 15) return false;
  // A phone number never has three dots. Without this, the deliberately loose
  // phone pattern swallows every IPv4 address ("10.35.239.107"), and because
  // `phone` outranks `ipAddress` on severity the IP finding is then discarded
  // -- measured as 0/69 IP recall on the external Turkish PII benchmark before
  // this guard existed.
  // Only IP-SHAPED dotted values though: "0552.832.01.90" is a Turkish mobile
  // written with dots, and the blanket three-dots rule was dropping it.
  // A bare 11-digit run starting 2-9 is deliberately NOT rejected here. An
  // earlier guard did reject it as "the shape of a checksum-invalid TCKN",
  // but it also dropped real PII of the same shape. Measured on nym-pii, it
  // missed 68.8% of 11-digit phone numbers written without a trunk 0 and
  // 83.1% of 11-digit government IDs, and a mistyped TCKN went through a
  // guardrail with no finding at all. Such a run is a `phone` finding again,
  // unless `tc_kimlik` claims it first (see `TC_UNVERIFIED`).
  const groups = value.trim().split('.');
  if (groups.length >= 4 && groups.every((g) => /^\d{1,3}$/.test(g))
      && (groups.length > 4 || groups.every((g) => Number(g) <= 255))) return false;
  // ...nor is a date a phone number. "26.05.1953" satisfies the loose digit
  // pattern, and because `phone` outranks `birthDate` on severity the date
  // finding was being discarded -- measured on the external Turkish PII
  // benchmark, where dotted birth dates were reported as phone numbers.
  if (/^\s*\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\s*$/.test(value)) return false;
  // ISO order too: "INV-2024-11-08" left "2024-11-08" as a phone, measured on
  // a held-out identifier-probe set (6 of the date false positives).
  if (/^\s*\d{4}[./-]\d{1,2}[./-]\d{1,2}\s*$/.test(value)) return false;
  return true;
}

/** An IBAN is 15-34 characters once its grouping spaces/dashes are removed. */
function validateIbanLength(value) {
  const compact = value.replace(/[\s-]/g, '');
  return compact.length >= 15 && compact.length <= 34;
}

/**
 * ISO 13616 check: move the first four characters to the end, read letters as
 * numbers (A=10 .. Z=35), and the integer must be 1 modulo 97. Grouping spaces
 * and dashes are ignored; anything but ASCII letters and digits fails.
 */
function validateIbanMod97(value) {
  const compact = value.replace(/[\s-]/g, '');
  if (compact.length < 5 || !/^[0-9A-Za-z]+$/.test(compact)) return false;
  let remainder = 0;
  for (const ch of compact.slice(4) + compact.slice(0, 4)) {
    const code = ch.toUpperCase().charCodeAt(0);
    const n = code <= 57 ? code - 48 : code - 55;
    remainder = (remainder * (n < 10 ? 10 : 100) + n) % 97;
  }
  return remainder === 1;
}

/** The generic `iban` category: a plausible length AND the mod-97 check. */
function validateIban(value) {
  return validateIbanLength(value) && validateIbanMod97(value);
}

/**
 * The length an IBAN has in each country that issues them (the SWIFT IBAN
 * registry), grouping spaces and dashes not counted. Identical table in
 * `categories.py`; the shared fixture `tests/parity/tr_id_fixtures.json` pins
 * both. Used only to tell a mistyped IBAN (right country, right length, failing
 * check digits) from a code that merely begins like one: see `ibanRegistryShape`.
 */
const IBAN_LENGTHS = {
  AD: 24, AE: 23, AL: 28, AT: 20, AZ: 28, BA: 20, BE: 16, BG: 22, BH: 22, BI: 27,
  BR: 29, BY: 28, CH: 21, CR: 22, CY: 28, CZ: 24, DE: 22, DJ: 27, DK: 18, DO: 28,
  EE: 20, EG: 29, ES: 24, FI: 18, FK: 18, FO: 18, FR: 27, GB: 22, GE: 22, GI: 23,
  GL: 18, GR: 27, GT: 28, HN: 28, HR: 21, HU: 28, IE: 22, IL: 23, IQ: 23, IS: 26,
  IT: 27, JO: 30, KW: 30, KZ: 20, LB: 28, LC: 32, LI: 21, LT: 20, LU: 20, LV: 21,
  LY: 25, MC: 27, MD: 24, ME: 22, MK: 19, MN: 20, MR: 27, MT: 31, MU: 30, NI: 28,
  NL: 18, NO: 15, OM: 23, PK: 24, PL: 28, PS: 29, PT: 25, QA: 29, RO: 24, RS: 22,
  RU: 33, SA: 24, SC: 31, SD: 18, SE: 24, SI: 19, SK: 24, SM: 27, SO: 23, ST: 25,
  SV: 28, TL: 23, TN: 24, TR: 26, UA: 29, VA: 22, VG: 24, XK: 20, YE: 30,
};

/** Is this the length an IBAN of its own country has? Case-sensitive on the country
 * code, like the ISO check beside it. Says nothing about the check digits. */
function ibanRegistryShape(value) {
  const compact = value.replace(/[\s-]/g, '');
  return Object.prototype.hasOwnProperty.call(IBAN_LENGTHS, compact.slice(0, 2)) && IBAN_LENGTHS[compact.slice(0, 2)] === compact.length;
}

/**
 * The length of an IBAN of its own country, give or take one character: the
 * commonest typo of an IBAN is a character lost or doubled, and such a value is
 * still an IBAN that someone mistyped. Same country-code rule as
 * `ibanRegistryShape`. Mirrors `iban_near_registry_shape`.
 */
function ibanNearRegistryShape(value) {
  const compact = value.replace(/[\s-]/g, '');
  const country = compact.slice(0, 2);
  if (!Object.prototype.hasOwnProperty.call(IBAN_LENGTHS, country)) return false;
  return Math.abs(compact.length - IBAN_LENGTHS[country]) <= 1;
}

/**
 * May a failed IBAN-shaped value claim its span from every other category? It
 * must be near the registry length (`ibanNearRegistryShape`) AND look like an
 * IBAN's account part: after the four-character header, every space/dash-separated
 * group holds a digit, except for at most one all-letter group of exactly four
 * letters (a bank code: "NWBK", "RABO"); a value with no separator needs more
 * digits than letters. "NO12 AHMET YILMAZ" or "SE12 JOHN SMITH 0532 123 45 67"
 * have the length of a Norwegian or a Swedish IBAN and are a name, not an
 * account: they claim nothing. Mirrors `iban_claim_shape`.
 */
function ibanClaimShape(value) {
  if (!ibanNearRegistryShape(value)) return false;
  const groups = value.slice(4).split(/[\s-]/).filter((g) => g !== '');
  if (groups.length === 0) return false;
  if (groups.length === 1) {
    const digits = (groups[0].match(/[0-9]/g) || []).length;
    return digits * 2 > groups[0].length;
  }
  let bankCodes = 0;
  for (const g of groups) {
    if (/[0-9]/.test(g)) continue;
    if (/^[A-Za-z]{4}$/.test(g)) {
      bankCodes += 1;
      if (bankCodes > 1) return false;
      continue;
    }
    return false;
  }
  return true;
}

/**
 * `tr_iban` has the exact shape (TR + 24 digits) but its mod-97 check fails: a
 * mistyped or synthetic IBAN. It is still reported, at a low confidence, but
 * only next to the word "iban" -- otherwise any 26-character TR-prefixed number
 * would be a finding. Mirrors `TC_UNVERIFIED`. The generic `iban` category
 * still drops a value whose LENGTH is wrong outright (a 17-character chassis
 * number has the generic shape).
 *
 * The generic `iban` category uses the same tier (see `detector.js`): a value of
 * a plausible length whose mod-97 check fails is kept at this score next to the
 * word "iban", and dropped, together with what lies inside its span, without it.
 * A value of the `tr_iban` shape is left to `tr_iban`.
 */
const TR_IBAN_UNVERIFIED = {
  score: 0.6,
  contextWords: ['iban'],
  // "iban" takes a Turkish suffix of up to four letters ("ibanım", "ibanımız",
  // "ibanı"): see the `suffix` argument of `findBoundedContextWord`.
  suffix: 4,
};

/**
 * The `tr_iban` shape: TR + 24 digits, a space or dash allowed between groups.
 * `detector.js` also uses it as a whole-value test: `apiKey` does not claim a
 * dashed Turkish IBAN (32 characters, the length of an `apiKey`), and the
 * generic `iban` leaves such a value to `tr_iban`.
 */
const TR_IBAN_SOURCE = '\\bTR\\d{2}[-\\s]?\\d{4}[-\\s]?\\d{4}[-\\s]?\\d{4}[-\\s]?\\d{4}[-\\s]?\\d{4}[-\\s]?\\d{2}\\b';

/**
 * ISO 3166-1 alpha-2 codes (249 officially assigned). Positions 5-6 of a BIC
 * are the bank's country code. Identical list in `categories.py`; the shared
 * test fixture `tests/parity/tr_id_fixtures.json` pins both to one list.
 */
const ISO_3166_ALPHA2 = new Set((
  'AD AE AF AG AI AL AM AO AQ AR AS AT AU AW AX AZ '
  + 'BA BB BD BE BF BG BH BI BJ BL BM BN BO BQ BR BS BT BV BW BY BZ '
  + 'CA CC CD CF CG CH CI CK CL CM CN CO CR CU CV CW CX CY CZ '
  + 'DE DJ DK DM DO DZ EC EE EG EH ER ES ET FI FJ FK FM FO FR '
  + 'GA GB GD GE GF GG GH GI GL GM GN GP GQ GR GS GT GU GW GY '
  + 'HK HM HN HR HT HU ID IE IL IM IN IO IQ IR IS IT JE JM JO JP '
  + 'KE KG KH KI KM KN KP KR KW KY KZ LA LB LC LI LK LR LS LT LU LV LY '
  + 'MA MC MD ME MF MG MH MK ML MM MN MO MP MQ MR MS MT MU MV MW MX MY MZ '
  + 'NA NC NE NF NG NI NL NO NP NR NU NZ OM '
  + 'PA PE PF PG PH PK PL PM PN PR PS PT PW PY QA RE RO RS RU RW '
  + 'SA SB SC SD SE SG SH SI SJ SK SL SM SN SO SR SS ST SV SX SY SZ '
  + 'TC TD TF TG TH TJ TK TL TM TN TO TR TT TV TW TZ UA UG UM US UY UZ '
  + 'VA VC VE VG VI VN VU WF WS YE YT ZA ZM ZW'
).split(' '));

/**
 * A SWIFT/BIC-shaped word is a finding only next to one of these words (bounded
 * match, see `findBoundedContextWord`) or when it passes the country-code and
 * ALL CAPS run check in `detector.js`'s `swiftGate`.
 */
const SWIFT_CONTEXT_WORDS = ['swift', 'bic', 'banka'];

/**
 * The `cryptoWallet` shapes: 0x + 40 hex, bech32 `bc1` (all lower or all upper
 * case), legacy base58 starting 1 or 3. `apiKey` must not claim a value that
 * matches this (see `detector.js`) when `cryptoWallet` is enabled, and must not
 * claim one that matches the unambiguous `CRYPTO_WALLET_STRONG_SOURCE` shapes
 * (0x + 40 hex, bech32) even when it is not. The legacy base58 shape is only
 * 26-35 characters of a common alphabet: an API token can fit it, so with
 * `cryptoWallet` off such a token stays an `apiKey`.
 */
const CRYPTO_STRONG = '0x[a-fA-F0-9]{40}|bc1[ac-hj-np-z02-9]{11,71}|BC1[AC-HJ-NP-Z02-9]{11,71}';
const CRYPTO_WALLET_STRONG_SOURCE = `\\b(?:${CRYPTO_STRONG})\\b`;
const CRYPTO_WALLET_SOURCE = `\\b(?:${CRYPTO_STRONG}|[13][a-km-zA-HJ-NP-Z1-9]{25,34})\\b`;

/** Reject 999.999.999.999 and friends: every octet must be 0-255. */
function validateIpv4(value) {
  const parts = value.split('.');
  return parts.length === 4 && parts.every((p) => {
    if (!/^\d{1,3}$/.test(p)) return false;
    const n = Number.parseInt(p, 10);
    return n >= 0 && n <= 255;
  });
}

function validateLuhn(value) {
  const digits = value.replace(/\D/g, '');
  if (digits.length < 13 || digits.length > 19) return false;
  let sum = 0;
  let alternate = false;
  for (let i = digits.length - 1; i >= 0; i--) {
    let n = Number.parseInt(digits[i], 10);
    if (alternate) {
      n *= 2;
      if (n > 9) n -= 9;
    }
    sum += n;
    alternate = !alternate;
  }
  return sum % 10 === 0;
}

/**
 * Turkish national ID (TC Kimlik No). Reference algorithm (Wikipedia, the
 * e-government docs):
 *   1) 11 digits, first digit != 0
 *   2) (sum of digits 1,3,5,7,9 x 7) - (sum of digits 2,4,6,8) == digit10 (mod 10)
 *   3) sum of digits 1..10 == digit11 (mod 10)
 */
function validateTcKimlik(value) {
  const d = value.replace(/\D/g, '');
  if (d.length !== 11) return false;
  if (d[0] === '0') return false;
  const n = d.split('').map((c) => Number.parseInt(c, 10));
  const oddSum = n[0] + n[2] + n[4] + n[6] + n[8];
  const evenSum = n[1] + n[3] + n[5] + n[7];
  const c10 = (oddSum * 7 - evenSum) % 10;
  if (((c10 + 10) % 10) !== n[9]) return false;
  const totalFirst10 = n.slice(0, 10).reduce((a, b) => a + b, 0);
  return (totalFirst10 % 10) === n[10];
}

/**
 * A bare 11-digit run that FAILS `validateTcKimlik` is still reported as
 * `tc_kimlik` when a TC context word sits within `CONTEXT_WINDOW` of it ("TC
 * numaram 22345678901"). It gets a medium score and the evidence 'checksum
 * failed', so it never earns `checksumFloor`. A mistyped or test TCKN is
 * still a TCKN to the person who wrote it. Without a context word nothing is
 * claimed here, and `phone` picks the run up instead.
 *
 * Only the bare form: grouped 11-digit runs that fail the checksum are IPv4
 * addresses and account-number fragments on the external Turkish PII
 * benchmark ("115.93.253.254", "9478-5727128-953").
 *
 * The words are matched on a word boundary, unlike `findContextWord`'s
 * substring match, because "tc" alone is a substring of "etc" and "tcp".
 */
const TC_UNVERIFIED = {
  shape: /^[1-9]\d{10}$/,
  score: 0.6,
  contextWords: ['tc', 't.c.', 'tckn', 'tc kimlik', 'tc no', 'kimlik no', 'kimlik numara',
    'vatandaşlık no', 'vatandaslik no', 'nüfus cüzdanı', 'nufus cuzdani'],
};

/**
 * Turkish VKN (Vergi Kimlik Numarasi) checksum, the GIB algorithm: for the
 * first nine digits `tmp = (d[i] + 9 - i) % 10`; a zero `tmp` adds 0, any other
 * `tmp` adds `(tmp * 2**(9-i)) % 9` with 0 read as 9; the tenth digit is
 * `(10 - sum % 10) % 10`. Checked against python-stdnum's `tr/vkn.py` doctest
 * vector (4540536920) and an independent reference in the test suites. A
 * `tr_vkn` finding is still context-dependent (its `baseScore` is low).
 */
function validateVkn(value) {
  const d = value.replace(/\D/g, '');
  if (d.length !== 10) return false;
  const digits = d.split('').map((c) => Number.parseInt(c, 10));
  let total = 0;
  for (let i = 0; i < 9; i++) {
    const tmp = (digits[i] + (9 - i)) % 10;
    if (tmp !== 0) {
      const v = (tmp * 2 ** (9 - i)) % 9;
      total += v === 0 ? 9 : v;
    }
  }
  const check = (10 - (total % 10)) % 10;
  return check === digits[9];
}

/**
 * Calendar-plausibility check: rejects "31.02.2024"-style dates a bare
 * regex accepts. Not a future-date or age-plausibility check -- just
 * "could this date exist".
 */
function validateCalendarDate(value) {
  const parts = value.split(/[./-]/).map((p) => Number.parseInt(p, 10));
  if (parts.length !== 3 || parts.some((p) => Number.isNaN(p))) return validateMonthNameDate(value);
  const [a, b, c] = parts;
  const isIso = String(parts[0]).length === 4 || a > 31;
  const year = isIso ? a : c;
  const month = b;
  const day = isIso ? c : a;
  return daysInMonthOk(day, month, year);
}

function daysInMonthOk(day, month, year) {
  if (month < 1 || month > 12 || day < 1) return false;
  const isLeap = (year % 4 === 0 && year % 100 !== 0) || year % 400 === 0;
  const daysInMonth = [31, isLeap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
  return day <= daysInMonth[month - 1];
}

const TR_MONTH_NAMES = ['ocak', 'subat', 'mart', 'nisan', 'mayis', 'haziran',
  'temmuz', 'agustos', 'eylul', 'ekim', 'kasim', 'aralik'];
const EN_MONTH_NAMES = ['january', 'february', 'march', 'april', 'may', 'june',
  'july', 'august', 'september', 'october', 'november', 'december'];

// A manual, explicit character map -- NOT `toLocaleLowerCase('tr')` or plain
// `toLowerCase()` -- because this exact fold must produce byte-identical
// output to `packages/python/cognipeer_pii/categories.py`'s port, and Python
// has no built-in Turkish-locale-aware case conversion to port that call to.
// A fixed table sidesteps the whole "which engine's Unicode casing tables
// agree with which locale" question for both languages at once.
const TR_ASCII_FOLD_MAP = {
  İ: 'i', I: 'i', ı: 'i', i: 'i', Ş: 's', ş: 's', Ğ: 'g', ğ: 'g',
  Ü: 'u', ü: 'u', Ö: 'o', ö: 'o', Ç: 'c', ç: 'c',
};

function foldTrAscii(word) {
  let out = '';
  for (const ch of word) out += TR_ASCII_FOLD_MAP[ch] !== undefined ? TR_ASCII_FOLD_MAP[ch] : ch.toLowerCase();
  return out;
}

/** Turkish or English month NAME to its 1-12 number (0 if not recognised). */
function monthNumberFromWord(word) {
  const folded = foldTrAscii(word);
  let idx = TR_MONTH_NAMES.indexOf(folded);
  if (idx === -1) idx = EN_MONTH_NAMES.indexOf(folded);
  return idx === -1 ? 0 : idx + 1;
}

/**
 * "4 Haziran 1987" / "4 June 1987" (day MonthName year) and
 * "June 4, 1987" (MonthName day, year). Reached only once the plain
 * numeric dd/mm/yyyy or yyyy/mm/dd parse above has already failed --
 * `validateCalendarDate` is this function's only caller.
 */
function validateMonthNameDate(value) {
  const v = value.trim();
  let m = /^(\d{1,2})\s+([A-Za-zÇĞİÖŞÜçğıöşü]+)\s+(\d{4})$/.exec(v);
  if (m) {
    const month = monthNumberFromWord(m[2]);
    return month !== 0 && daysInMonthOk(Number.parseInt(m[1], 10), month, Number.parseInt(m[3], 10));
  }
  m = /^([A-Za-zÇĞİÖŞÜçğıöşü]+)\s+(\d{1,2}),\s*(\d{4})$/.exec(v);
  if (m) {
    const month = monthNumberFromWord(m[1]);
    return month !== 0 && daysInMonthOk(Number.parseInt(m[2], 10), month, Number.parseInt(m[3], 10));
  }
  return false;
}

/**
 * A decimal "lat, lon" (or "lat lon") pair. Re-splits the matched string
 * rather than reading capture groups -- the pattern itself has none, same
 * convention as `validateCalendarDate` -- and checks both halves are within
 * real-world range (latitude +/-90, longitude +/-180).
 */
function validateGeoCoordinates(value) {
  const parts = value.trim().split(/\s*,\s*|\s+/);
  if (parts.length !== 2) return false;
  const lat = Number.parseFloat(parts[0]);
  const lon = Number.parseFloat(parts[1]);
  if (Number.isNaN(lat) || Number.isNaN(lon)) return false;
  return lat >= -90 && lat <= 90 && lon >= -180 && lon <= 180;
}

/** Six hex octet pairs, one consistent ':' or '-' separator throughout
 * (enforced by the pattern's own backreference). Rejects the all-zero and
 * broadcast addresses -- shapes real enough to appear in logs/config as
 * placeholders, never as an actual device identity worth redacting. */
function validateMacAddress(value) {
  const hex = value.replace(/[:-]/g, '').toLowerCase();
  if (hex.length !== 12) return false;
  if (/^0{12}$/.test(hex)) return false;
  if (/^f{12}$/.test(hex)) return false;
  return true;
}

// ── Built-in categories ─────────────────────────────────────────────────

const PII_CATEGORIES = [
  {
    id: 'email', label: 'Email address', labels: { tr: 'E-posta adresi' },
    description: 'RFC-style email addresses (user@domain.tld).',
    languages: ['global'], severity: 'high',
    pattern: /[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+/g,
    baseScore: 0.9, mask: { kind: 'keep-domain' }, defaultEnabled: true,
  },
  {
    id: 'phone', label: 'Phone number', labels: { tr: 'Telefon numarası' },
    description: 'International or local phone numbers (7-15 digits).',
    languages: ['global'], severity: 'medium',
    pattern: /(?:\+?\d[\d\s().-]{7,}\d)/g, validate: validatePhone,
    baseScore: 0.5, mask: { kind: 'keep-last', tail: 4 }, defaultEnabled: true,
  },
  {
    id: 'creditCard', label: 'Credit card number', labels: { tr: 'Kredi kartı numarası' },
    description: '13-19 digit credit card numbers (Luhn-validated).',
    languages: ['global'], severity: 'high',
    pattern: /\b(?:\d[ -]*?){13,19}\b/g, validate: validateLuhn,
    baseScore: 0.9, mask: { kind: 'keep-last', tail: 4 }, defaultEnabled: true,
  },
  {
    id: 'iban', label: 'IBAN', labels: { tr: 'IBAN' },
    description: 'International Bank Account Number.',
    languages: ['global'], severity: 'high',
    // Whitespace-tolerant, like `tr_iban` already was: the normal way a human
    // writes an IBAN is in four-character groups, and requiring one unbroken
    // run silently missed every correctly-formatted non-Turkish IBAN. Dashes
    // too ("TR78-3084-7760-7414-9124-9631-34" is a real grouping style,
    // measured on the external Turkish PII benchmark).
    // The optional last group of ONE character: an IBAN whose length is 1 mod 4
    // ("CH93 0076 2011 6238 5295 7", Swiss, Portuguese, Croatian, Latvian...)
    // prints with a 1-character final group, which the 2-6 groups cannot take.
    // The boundary comes BEFORE that group (it holds wherever the group can start,
    // a separator is not a word character) and the group has its own: the same
    // matches as `(?:[ -][0-9A-Z])?\b`, and a failed attempt stops at the first
    // boundary instead of trying the group at every way of cutting a long token.
    pattern: /\b[A-Z]{2}[0-9]{2}(?:[ -]?[0-9A-Z]{2,6}){2,8}\b(?:[ -][0-9A-Z]\b)?/g, validate: validateIban,
    baseScore: 0.85, mask: { kind: 'keep-edges', head: 4, tail: 4 }, defaultEnabled: true,
  },
  {
    id: 'swift', label: 'SWIFT/BIC code', labels: { tr: 'SWIFT/BIC kodu' },
    description: 'SWIFT (BIC) bank identifier code.',
    languages: ['global'], severity: 'medium',
    pattern: /\b[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?\b/g,
    baseScore: 0.5, mask: { kind: 'keep-edges', head: 4, tail: 0 }, defaultEnabled: false,
  },
  {
    id: 'ipAddress', label: 'IP address', labels: { tr: 'IP adresi' },
    description: 'IPv4 addresses.',
    languages: ['global'], severity: 'low',
    pattern: /\b(?:\d{1,3}\.){3}\d{1,3}\b/g, validate: validateIpv4,
    baseScore: 0.5, mask: { kind: 'fixed', replacement: '[IP]' }, defaultEnabled: false,
  },
  {
    id: 'url', label: 'URL', labels: { tr: 'URL' },
    description: 'Web URLs (http/https/www).',
    languages: ['global'], severity: 'low',
    pattern: /\b(?:https?:\/\/|www\.)\S+\b/g,
    baseScore: 0.6, mask: { kind: 'fixed', replacement: '[URL]' }, defaultEnabled: false,
  },
  {
    id: 'socialHandle', label: 'Social handle', labels: { tr: 'Sosyal medya kullanıcı adı' },
    description: '@handle-style social media usernames.',
    languages: ['global'], severity: 'low',
    pattern: /@[a-zA-Z0-9_]{3,30}\b/g,
    baseScore: 0.4, mask: { kind: 'fixed', replacement: '[@handle]' }, defaultEnabled: false,
  },
  {
    id: 'apiKey', label: 'API token or secret', labels: { tr: 'API anahtarı veya gizli anahtar' },
    description: 'Long opaque tokens (32+ characters of [A-Za-z0-9_-]).',
    languages: ['global'], severity: 'high',
    pattern: /\b[A-Za-z0-9_-]{32,}\b/g,
    baseScore: 0.7, mask: { kind: 'keep-edges', head: 4, tail: 4 }, defaultEnabled: false,
  },
  {
    id: 'cryptoWallet', label: 'Crypto wallet address', labels: { tr: 'Kripto cüzdan adresi' },
    description: 'Bitcoin (legacy and bech32 bc1) or Ethereum wallet addresses.',
    languages: ['global'], severity: 'medium',
    pattern: new RegExp(CRYPTO_WALLET_SOURCE, 'g'),
    baseScore: 0.6, mask: { kind: 'keep-edges', head: 6, tail: 4 }, defaultEnabled: false,
  },
  {
    id: 'birthDate', label: 'Date of birth', labels: { tr: 'Doğum tarihi' },
    description: 'Common date formats (dd/mm/yyyy, dd.mm.yyyy, yyyy-mm-dd) plus Turkish/English '
      + 'month-name dates ("4 Haziran 1987", "June 4, 1987"), calendar-validated.',
    languages: ['global'], severity: 'medium',
    // Turkish month names (all 12, ALL-CAPS and ASCII-folded via the classes
    // below -- "ı/i/İ/I" fold to one class so "Mayıs"/"MAYIS"/"Mayis" all
    // match) and English "Month day, year" / "day Month year". Kept as
    // alternatives on the SAME pattern (not a second category) so the
    // existing numeric forms are untouched -- see `validateCalendarDate`,
    // which falls back to `validateMonthNameDate` only when the numeric
    // dd/mm/yyyy parse fails.
    pattern: /\b\d{2}[./-]\d{2}[./-]\d{4}\b|\b\d{4}[./-]\d{2}[./-]\d{2}\b|\b\d{1,2}\s+(?:Ocak|[ŞS]ubat|Mart|N[İIıi]san|May[İIıi]s|Haz[İIıi]ran|Temmuz|A[ĞG]ustos|Eyl[ÜU]l|Ek[İIıi]m|Kas[İIıi]m|Aral[İIıi]k)\s+\d{4}\b|\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s*\d{4}\b|\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b/gi,
    validate: validateCalendarDate,
    baseScore: 0.4, mask: { kind: 'fixed', replacement: '[DOB]' }, defaultEnabled: false,
  },
  {
    id: 'address_en', label: 'Street address', labels: { tr: 'Sokak adresi (İngilizce)' },
    description: 'English-language street addresses (Street, Ave, Blvd, ...).',
    languages: ['en'], severity: 'medium',
    pattern: /\d+\s[A-Za-z]+\s(?:Street|St|Avenue|Ave|Boulevard|Blvd|Road|Rd|Lane|Ln|Drive|Dr|Court|Ct|Square|Sq|Place|Pl|Terrace|Ter|Parkway|Pkwy|Commons|Cmns)\b/g,
    baseScore: 0.5, mask: { kind: 'fixed', replacement: '[ADDRESS]' }, defaultEnabled: false,
  },
  {
    id: 'ssn_us', label: 'US Social Security Number', labels: { tr: 'ABD Sosyal Güvenlik Numarası' },
    description: 'US SSN in 123-45-6789 format.',
    languages: ['en'], severity: 'high',
    pattern: /\b\d{3}[-.\s]\d{2}[-.\s]\d{4}\b/g,
    baseScore: 0.55, mask: { kind: 'keep-last', tail: 4 }, defaultEnabled: false,
  },
  {
    id: 'passport_en', label: 'Passport number', labels: { tr: 'Pasaport numarası' },
    description: 'Common passport number patterns (e.g. A1234567, AB123456).',
    languages: ['en'], severity: 'high',
    pattern: /\b(?:[A-Z]{1}\d{6,8}|[A-Z]{2}\d{6,7})\b/g,
    baseScore: 0.4, mask: { kind: 'keep-edges', head: 2, tail: 2 }, defaultEnabled: false,
  },
  {
    id: 'tc_kimlik', label: 'Turkish National ID (TC Kimlik No)', labels: { tr: 'TC Kimlik No' },
    description: '11-digit Turkish national identification number (with checksum). Tolerates the space- and hyphen-grouped forms people actually type.',
    languages: ['tr'], severity: 'high',
    // Grouped forms ("645-175-336-66") are common in real records and every
    // one of them in the external Turkish PII benchmark is checksum-valid;
    // requiring one fixed 3-3-3-2 grouping missed differently-grouped ones
    // ("3782 5513 262", a 4-4-3 grouping, is also checksum-valid and real).
    // So: any grouping of the 11 digits, with a single space/dash/dot between
    // any two of them -- one optional separator per digit boundary, never two
    // in a row. The checksum runs on the digits alone, and rejects a leading
    // zero, so ordinary Turkish phone numbers written with spaces do not slip
    // through.
    pattern: /\b[1-9](?:[-\s.]?\d){10}\b/g, validate: validateTcKimlik,
    baseScore: 0.95, mask: { kind: 'keep-last', tail: 4 }, defaultEnabled: true,
  },
  {
    id: 'tr_phone', label: 'Turkish phone number', labels: { tr: 'Türkiye telefon numarası' },
    description: 'Turkish mobile (5xx), landline (2xx/3xx/4xx area code), 444 short-code and 0850 numbers (BTK numbering plan).',
    languages: ['tr'], severity: 'medium',
    pattern: /\b(?:\+90[\s.-]?|0)?(?:5\d{2}|4[0-6]\d|3\d{2}|2\d{2}|850)[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2}\b|\b444[\s.-]?\d[\s.-]?\d{3}\b/g,
    validate: validatePhone,
    baseScore: 0.55, mask: { kind: 'keep-last', tail: 4 }, defaultEnabled: true,
  },
  {
    id: 'tr_iban', label: 'Turkish IBAN', labels: { tr: 'Türkiye IBAN' },
    description: 'Turkish IBAN starting with TR followed by 24 digits.',
    languages: ['tr'], severity: 'high',
    // Dashes as well as spaces between groups ("TR78-3084-7760-7414-9124-
    // 9631-34" is a real grouping style, measured on the external Turkish PII
    // benchmark).
    pattern: new RegExp(TR_IBAN_SOURCE, 'g'),
    // mod-97 is a confidence tier here, not a rejection: see TR_IBAN_UNVERIFIED.
    validate: validateIbanMod97,
    baseScore: 0.9, mask: { kind: 'keep-edges', head: 4, tail: 4 }, defaultEnabled: true,
  },
  {
    id: 'tr_vkn', label: 'Turkish Tax ID (VKN)', labels: { tr: 'Vergi Kimlik Numarası (VKN)' },
    description: '10-digit Turkish tax identification number, checksum-validated. Low base confidence -- needs a nearby context word ("vergi no", "VKN") to become a real finding.',
    languages: ['tr'], severity: 'high',
    pattern: /\b\d{10}\b/g, validate: validateVkn,
    baseScore: 0.25, mask: { kind: 'keep-last', tail: 4 }, defaultEnabled: false,
  },
  {
    id: 'tr_plaka', label: 'Turkish license plate', labels: { tr: 'Türkiye araç plakası' },
    description: 'Turkish vehicle plate: 2-digit province code (01-81) + 1-3 letters + 2-5 digits.',
    languages: ['tr'], severity: 'medium',
    pattern: /\b(?:0[1-9]|[1-7]\d|8[01])\s?[A-PR-VYZ]{1,3}\s?\d{2,5}\b/g,
    baseScore: 0.5, mask: { kind: 'keep-edges', head: 2, tail: 0 }, defaultEnabled: false,
  },
  {
    id: 'tr_passport', label: 'Turkish passport number', labels: { tr: 'Türkiye pasaport numarası' },
    description: 'Current-format Turkish passport number (U + 8 digits).',
    languages: ['tr'], severity: 'high',
    pattern: /\bU\d{8}\b/g,
    baseScore: 0.35, mask: { kind: 'keep-edges', head: 1, tail: 2 }, defaultEnabled: false,
  },
  {
    id: 'address_tr', label: 'Turkish street address', labels: { tr: 'Türkiye adresi' },
    description: 'Neighbourhood (Mahalle/Mah.) + a following "No:" building number, optionally with Daire/Kat.',
    languages: ['tr'], severity: 'medium',
    pattern: /(?:[A-ZÇĞİÖŞÜ][\wçğıöşüÇĞİÖŞÜ.]*\s+){1,3}(?:Mahallesi|Mah\.)[^.;\n]{0,80}?No\s*:?\s*\d+(?:[^.;\n]{0,20}?(?:Daire|D\.?|Kat)\s*:?\s*\d+)?/gu,
    baseScore: 0.55, mask: { kind: 'fixed', replacement: '[ADRES]' }, defaultEnabled: false,
  },
  {
    id: 'de_phone', label: 'German phone number', labels: { tr: 'Almanya telefon numarası' },
    description: 'German phone numbers (+49 / 0 prefix).',
    languages: ['de'], severity: 'medium',
    pattern: /\b(?:\+49[\s-]?|0)\d{2,4}[\s-]?\d{3,4}[\s-]?\d{2,6}\b/g,
    baseScore: 0.5, mask: { kind: 'keep-last', tail: 4 }, defaultEnabled: false,
  },
  {
    id: 'geoCoordinates', label: 'GPS coordinates', labels: { tr: 'GPS koordinatları' },
    description: 'A decimal latitude,longitude pair (comma- or space-separated, at least 4 '
      + 'decimal places each), range-validated so it cannot be a Turkish amount ("1.250,00 TL") or an IP.',
    languages: ['global'], severity: 'high',
    // 4+ decimal digits is the load-bearing guard: a Turkish thousands/decimal
    // amount ("66.500", "1.250,00") never has more than 2-3 digits after its
    // last dot, and an IPv4 octet run has none at all -- see
    // `validateGeoCoordinates` for the lat/lon range check on top.
    pattern: /[+-]?\d{1,2}\.\d{4,}(?:\s*,\s*|\s+)[+-]?\d{1,3}\.\d{4,}/g,
    validate: validateGeoCoordinates,
    // defaultEnabled: measured 3/3000 findings on a random 3,000-row sample
    // of realistic text (all genuine-looking coordinate mentions) and 0/157
    // on a held-out identifier-probe set's negatives -- precise enough to
    // be on.
    baseScore: 0.55, mask: { kind: 'fixed', replacement: '[GEO]' }, defaultEnabled: true,
  },
  {
    id: 'username', label: 'Username', labels: { tr: 'Kullanıcı adı' },
    description: 'The token right after a username-introducing keyword ("kullanıcı adı", '
      + '"username", "login", ...) -- only the value itself is the finding, not the keyword.',
    languages: ['global'], severity: 'medium',
    // Group 1 (the value) is the only capturing group -- see detector.js's
    // `valueGroup` handling, which reports THIS group's span/text as the
    // finding instead of the whole match (the keyword is context, not PII).
    // [İIıi] covers Turkish "ı" and its ASCII fold "i" plus both capitals in
    // one class, so "kullanıcı", "kullanici" and "KULLANICI" all match; the
    // 'i' flag alone folds the plain-ASCII letters around it.
    // The separator before the value must be NON-EMPTY (at least one space,
    // or a bare ':'/'=') -- a fully-optional separator let the bare
    // "kullanıcı" branch glue onto a Turkish suffix with no space at all
    // ("Kullanıcının" -> value "nın", "kullanıcıya" -> value "ya"), measured
    // on a random 3,000-row sample of realistic text.
    pattern: /(?:kullan[İIıi]c[İIıi]\s+ad(?:[İIıi]n[İIıi]z|[İIıi]m|[İIıi])|kullan[İIıi]c[İIıi]|user\s*name|log[İIıi]n)(?:\s+[:=]?|[:=])\s*([A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*)/gi,
    valueGroup: 1,
    // defaultEnabled stays false: measured on a random 3,000-row sample of
    // realistic text, roughly half of all findings were false positives -- the bare
    // "kullanıcı"/"login" keywords (no "adı" suffix) fire on ordinary
    // following words ("kullanıcı profili", "kullanıcı tarafından", "login
    // alert", "username is X") as often as on a real value.
    baseScore: 0.75, mask: { kind: 'fixed', replacement: '[USERNAME]' }, defaultEnabled: false,
  },
  {
    id: 'password', label: 'Password', labels: { tr: 'Şifre/Parola' },
    description: 'The token right after a password-introducing keyword ("şifre(m/mi/si)", '
      + '"parola(m)", "password", "pwd") -- only the value is the finding.',
    languages: ['global'], severity: 'high',
    // The value group excludes a bare TRAILING dot (a sentence-ending period,
    // "sifresi Marmara.9553." -> "Marmara.9553") while still allowing a dot
    // INSIDE the value ("Marmara.9553"). The negative lookahead on bare
    // "şifre" keeps it from swallowing "pin" out of the separate "şifre pin"
    // PIN keyword (see the `pin` category below) -- without it, "şifre pin
    // 7951" reported a bogus password finding with value "pin".
    // Suffix alternatives ordered longest-first ("mi"/"si" before bare "m"):
    // regex alternation commits to the FIRST branch that lets the rest of the
    // pattern succeed, not the longest one -- "m" before "mi" left a stray
    // "i" from "şifremi" to be captured as if it were the value itself.
    // Value excludes ',' and ';' outright (a "field: value, field: value"
    // record dump -- extremely common in this corpus -- otherwise left a
    // trailing comma glued onto the password, e.g. "pwd e^!+8L#r^W, acct ..."
    // captured "e^!+8L#r^W," instead of "e^!+8L#r^W"), and a bare trailing
    // '.' (a sentence-ending period, "sifresi Marmara.9553." -> "Marmara.9553")
    // while still allowing a '.' INSIDE the value ("Marmara.9553"). Both
    // measured on a random 3,000-row sample of realistic text. The non-empty
    // separator and suffix-ordering/lookahead notes are just above.
    pattern: /(?:[Şş][İIıi]fre(?:m[İIıi]|s[İIıi]|m)?(?!\s*p[İIıi]n\b)|parola(?:m)?|password|pwd)(?:\s+[:=]?|[:=])\s*([^\s,;.]+(?:\.[^\s,;.]+)*)/gi,
    valueGroup: 1,
    // defaultEnabled stays false: measured on a random 3,000-row sample of
    // realistic text, roughly half of all findings were false positives -- bare
    // "şifre" (no suffix) fires on ordinary following words ("şifre
    // kilitlenme", "şifre sıfırlama"), "parola" collides with ordinary
    // Italian vocabulary in the multilingual corpus, and a linking word
    // between keyword and value ("password temporanea <value>") captures the
    // wrong token.
    baseScore: 0.85, mask: { kind: 'fixed', replacement: '[PASSWORD]' }, defaultEnabled: false,
  },
  {
    id: 'cardCvv', label: 'Card CVV/CVC code', labels: { tr: 'Kart güvenlik kodu (CVV/CVC)' },
    description: 'A 3-4 digit card security code right after "cvv"/"cvc"/"güvenlik kodu", '
      + 'including the Turkish possessive-suffix form ("cvv si 369" = "cvv\'si").',
    languages: ['global'], severity: 'high',
    pattern: /(?:g[ÜüUu]venl[İIıi]k\s*kodu|cvv|cvc)(?:\s*'?\s*s[İIıi])?(?:\s+[:=]?|[:=])\s*(\d{3,4})(?!\d)/gi,
    valueGroup: 1,
    // defaultEnabled: measured 10/3000 findings on a random 3,000-row sample
    // of realistic text, every one a genuine "CVV"/"güvenlik kodu" mention
    // with a real digit value next to it (spot-checked against full,
    // untruncated text) -- precise enough to be on.
    baseScore: 0.85, mask: { kind: 'fixed', replacement: '[CVV]' }, defaultEnabled: true,
  },
  {
    id: 'pin', label: 'PIN code', labels: { tr: 'PIN kodu' },
    description: 'A 4-6 digit PIN right after "pin"/"pin kodu"/"şifre pin", including the '
      + 'Turkish possessive-suffix form ("pin i 7951" = "pin\'i").',
    languages: ['global'], severity: 'high',
    pattern: /(?:[Şş][İIıi]fre\s*p[İIıi]n|p[İIıi]n\s*kodu|p[İIıi]n)(?:\s*'?\s*[İIıi])?(?:\s+[:=]?|[:=])\s*(\d{4,6})(?!\d)/gi,
    valueGroup: 1,
    // defaultEnabled: measured 1/3000 findings on a random 3,000-row sample
    // of realistic text (a genuine "PIN"-context match) and 0/157 on a
    // held-out identifier-probe set's negatives -- precise enough to be on.
    baseScore: 0.85, mask: { kind: 'fixed', replacement: '[PIN]' }, defaultEnabled: true,
  },
  {
    id: 'macAddress', label: 'MAC address', labels: { tr: 'MAC adresi' },
    description: 'Six hex octet pairs, one consistent \':\' or \'-\' separator throughout; '
      + 'rejects the all-zero and broadcast (FF:FF:FF:FF:FF:FF) addresses.',
    languages: ['global'], severity: 'high',
    pattern: /\b[0-9A-Fa-f]{2}([:-])(?:[0-9A-Fa-f]{2}\1){4}[0-9A-Fa-f]{2}\b/g,
    validate: validateMacAddress,
    // defaultEnabled: measured 14/3000 findings on a random 3,000-row sample
    // of realistic text, every one a well-formed, genuine-looking MAC
    // address, and 0/157 on a held-out identifier-probe set's negatives --
    // precise enough to be on.
    baseScore: 0.75, mask: { kind: 'fixed', replacement: '[MAC]' }, defaultEnabled: true,
  },
  // Dictionary-only -- no `pattern`. `baseScore: 0` is a placeholder never
  // read on this path; dictionary.js candidates carry their own per-match
  // baseScore instead.
  {
    id: 'person', label: 'Person name', labels: { tr: 'Kişi adı' },
    description: "A person's name, found by the gazetteer (dictionary) pass -- not a regex category.",
    languages: ['global'], severity: 'high',
    baseScore: 0, mask: { kind: 'fixed', replacement: '[PERSON]' }, defaultEnabled: false,
  },
  {
    id: 'organization', label: 'Organization name', labels: { tr: 'Kurum/şirket adı' },
    description: 'A company/organization name, found by the gazetteer pass.',
    languages: ['global'], severity: 'medium',
    baseScore: 0, mask: { kind: 'fixed', replacement: '[ORG]' }, defaultEnabled: false,
  },
  {
    id: 'location', label: 'Location', labels: { tr: 'Konum' },
    description: 'A province/district or other place name, found by the gazetteer pass.',
    languages: ['global'], severity: 'low',
    baseScore: 0, mask: { kind: 'fixed', replacement: '[LOCATION]' }, defaultEnabled: false,
  },
];

// Every built-in pattern goes through `asciiPattern` (word boundaries, see above).
for (const cat of PII_CATEGORIES) {
  if (!cat.pattern) continue;
  cat.patternSource = cat.pattern; // as written, for the tests that compare the fast and the full rewrite
  cat.pattern = portable(cat.pattern);
}

const PII_CATEGORIES_BY_ID = Object.fromEntries(PII_CATEGORIES.map((c) => [c.id, c]));

/**
 * Categories whose `languages` overlap `requested`. `requested` may
 * include 'global' explicitly or omit it -- 'global' categories are ALWAYS
 * returned. An empty/absent `requested` returns every category.
 */
function filterCategoriesByLanguages(requested, list) {
  list = list || PII_CATEGORIES;
  if (!requested || requested.length === 0) return list;
  const set = new Set(requested);
  return list.filter((c) => c.languages.includes('global') || c.languages.some((l) => set.has(l)));
}

function categoryLabel(category, locale) {
  return (category.labels && category.labels[locale || 'en']) || category.label;
}

function categoryDescription(category, locale) {
  return (category.descriptions && category.descriptions[locale || 'en']) || category.description;
}

module.exports = {
  PII_CATEGORIES,
  PII_CATEGORIES_BY_ID,
  filterCategoriesByLanguages,
  categoryLabel,
  categoryDescription,
  validatePhone,
  validateLuhn,
  validateTcKimlik,
  TC_UNVERIFIED,
  validateVkn,
  validateCalendarDate,
  validateIbanLength,
  validateIpv4,
  validateIbanMod97,
  validateIban,
  IBAN_LENGTHS,
  ibanRegistryShape,
  ibanNearRegistryShape,
  ibanClaimShape,
  TR_IBAN_UNVERIFIED,
  TR_IBAN_SOURCE,
  ISO_3166_ALPHA2,
  SWIFT_CONTEXT_WORDS,
  CRYPTO_WALLET_SOURCE,
  CRYPTO_WALLET_STRONG_SOURCE,
  asciiPattern,
  portable,
  WORD_CLASS_BODY,
  validateGeoCoordinates,
  validateMacAddress,
};
