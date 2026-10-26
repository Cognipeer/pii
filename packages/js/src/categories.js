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
 * Turkish VKN (Vergi Kimlik Numarasi) checksum -- a best-effort port of the
 * algorithm commonly published for GIB-issued tax IDs. UNLIKE
 * `validateTcKimlik` above, this has not been checked against an official
 * test vector -- treat a `tr_vkn` finding as context-dependent (its
 * `baseScore` is deliberately low), not checksum-certain.
 */
function validateVkn(value) {
  const d = value.replace(/\D/g, '');
  if (d.length !== 10) return false;
  const digits = d.split('').map((c) => Number.parseInt(c, 10));
  let total = 0;
  for (let i = 0; i < 9; i++) {
    const tmp = (digits[i] + (9 - i)) % 10;
    if (tmp === 0) {
      total += 9;
    } else {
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
    pattern: /\b[A-Z]{2}[0-9]{2}(?:[ -]?[0-9A-Z]{2,6}){2,8}\b/g, validate: validateIbanLength,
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
    description: 'Bitcoin or Ethereum wallet addresses.',
    languages: ['global'], severity: 'medium',
    pattern: /\b(?:0x[a-fA-F0-9]{40}|[13][a-km-zA-HJ-NP-Z1-9]{25,34})\b/g,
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
    pattern: /\d+\s[A-Za-z]+\s(?:Street|St|Avenue|Ave|Boulevard|Blvd|Road|Rd|Lane|Ln|Drive|Dr|Court|Ct|Square|Sq|Place|Pl|Terrace|Ter|Parkway|Pkwy|Commons|Cmns)\b/gi,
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
    pattern: /\bTR\d{2}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{2}\b/g,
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
    pattern: /(?:kullan[İIıi]c[İIıi]\s+ad(?:[İIıi]n[İIıi]z|[İIıi]m|[İIıi])|kullan[İIıi]c[İIıi]|user\s*name|login)(?:\s+[:=]?|[:=])\s*([A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*)/gi,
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
    pattern: /(?:şifre(?:mi|si|m)?(?!\s*pin\b)|parola(?:m)?|password|pwd)(?:\s+[:=]?|[:=])\s*([^\s,;.]+(?:\.[^\s,;.]+)*)/gi,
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
    pattern: /(?:g[üu]venlik\s*kodu|cvv|cvc)(?:\s*'?\s*si)?(?:\s+[:=]?|[:=])\s*(\d{3,4})(?!\d)/gi,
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
    pattern: /(?:şifre\s*pin|pin\s*kodu|pin)(?:\s*'?\s*[iı])?(?:\s+[:=]?|[:=])\s*(\d{4,6})(?!\d)/gi,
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
  validateGeoCoordinates,
  validateMacAddress,
};
