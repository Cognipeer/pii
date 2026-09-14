/**
 * Spelled-out digit normalisation for the front (regex) tier.
 *
 * Measured on the CC0 Turkish PII masking benchmark: call-centre / speech-
 * to-text style records spell digits out as words --
 * "tc sıfır sekiz iki beş üç dört beş dokuz yedi altı dokuz",
 * "kart no dört iki yedi dokuz yedi bir dört iki sıfır altı sıfır",
 * "IBAN TR sekiz bir bir ...", even ALL-CAPS "KART NO ÜÇ BİR DOKUZ SIFIR" --
 * and no regex can see any of it. This cost TCKN 0.628 (81/129) and IBAN
 * 0.612 (41/67) recall on that benchmark.
 *
 * This module finds runs of consecutive digit-word tokens, reconstructs the
 * plain digit string they spell, and hands that string to the EXACT SAME
 * validators the digit-shaped categories already use (tc_kimlik's checksum,
 * Luhn, IBAN length, phone digit-count) -- a spelled-out number becomes a
 * candidate only when it would have been a real finding written as digits.
 *
 * Deliberately front-tier (L1) only -- see `detector.js`'s `detect()`, which
 * is where this is called from. Every candidate's evidence is exactly
 * `'spelled digits'`, which `detectAsync`'s `'pattern+ner-verified'` branch
 * uses to skip sending it to the CNN judge: the model was never trained on
 * spelled-out numbers and has no basis to agree or disagree with one, so it
 * passes through unchanged like any other category outside
 * `CATEGORY_TO_CNN_TYPE`.
 */

'use strict';

const { foldGeneral } = require('./confidence');
const { validateTcKimlik, validateLuhn, validatePhone, validateIbanLength } = require('./categories');
const { findContextWord } = require('./confidence');
const { CONTEXT_WORDS } = require('./contextWords');

const PHONE_SHAPE_RE = /^(?:0|90|0090)?[2-5]\d{9}$/;
const PHONE_WORDS = [...new Set([...(CONTEXT_WORDS.tr_phone || []), ...(CONTEXT_WORDS.phone || [])])];

/** A phone has no checksum, and Turkish prose counts out loud: "bir iki üç
 * dört beş altı yedi sekiz dokuz" came out as a tr_phone at 0.55 in every
 * mode. A spelled run counts as a phone only in a Turkish national shape
 * (optional 0/90/0090, then a 2-5 area or mobile code and nine digits) or
 * next to a phone keyword. */
function plausibleSpelledPhone(text, start, end, digits) {
  if (PHONE_SHAPE_RE.test(digits)) return true;
  return Boolean(findContextWord(text, start, end, PHONE_WORDS));
}

// Turkish digit words, case-folded via `foldGeneral` (NOT a Turkish-locale
// fold -- see that function's header). That fold lower-cases 'İ' correctly
// but leaves a dotless 'ı' alone and turns ASCII 'I' into ASCII 'i': typed
// lowercase "sıfır"/"altı" fold to themselves (matched below with the actual
// diacritics), while ALL-CAPS "SIFIR"/"ALTI" fold to the ASCII "sifir"/
// "alti" -- which is also exactly how speech-to-text engines that drop
// Turkish diacritics entirely spell these five words. Both forms are listed
// so either case style is recognised; "bir/iki/yedi/sekiz/dokuz" have no
// diacritics and need no ASCII counterpart.
const TR_DIGIT_WORDS = {
  'sıfır': '0', sifir: '0',
  bir: '1',
  iki: '2',
  'üç': '3', uc: '3',
  'dört': '4', dort: '4',
  'beş': '5', bes: '5',
  'altı': '6', alti: '6',
  yedi: '7',
  sekiz: '8',
  dokuz: '9',
};

// English spelled digits ride along on the same run scanner -- Turkish
// first (it is what the benchmark data actually looks like), English too.
const EN_DIGIT_WORDS = {
  zero: '0', oh: '0',
  one: '1',
  two: '2',
  three: '3',
  four: '4',
  five: '5',
  six: '6',
  seven: '7',
  eight: '8',
  nine: '9',
};

// The shortest identifier this front tier validates (phone: 7-15 digits)
// sets the floor; the longest (a spelled Turkish IBAN: "TR" + 24 digit
// words) sets the ceiling. Outside this range no category can possibly
// validate, so there is nothing to gain reconstructing the run at all.
const MIN_RUN_WORDS = 7;
const MAX_RUN_WORDS = 32;

const WORD_LETTERS_RE = /\p{L}+/gu;
// A run only continues across whitespace, commas or hyphens -- exactly what
// the task asks for. A full stop or any other punctuation ends it, so
// "... dokuz. Yeni cümle bir kere ..." never joins two unrelated sentences
// into one spelled number.
const SEPARATOR_RE = /^[\s,-]*$/;

function digitForToken(folded) {
  if (Object.prototype.hasOwnProperty.call(TR_DIGIT_WORDS, folded)) return { digit: TR_DIGIT_WORDS[folded], lang: 'tr' };
  if (Object.prototype.hasOwnProperty.call(EN_DIGIT_WORDS, folded)) return { digit: EN_DIGIT_WORDS[folded], lang: 'en' };
  return null;
}

function tokenize(text) {
  const tokens = [];
  let m;
  WORD_LETTERS_RE.lastIndex = 0;
  while ((m = WORD_LETTERS_RE.exec(text)) !== null) {
    const folded = foldGeneral(m[0]);
    const hit = digitForToken(folded);
    tokens.push({
      start: m.index, end: m.index + m[0].length, folded,
      digit: hit ? hit.digit : null, lang: hit ? hit.lang : null,
    });
  }
  return tokens;
}

function isRunSeparator(text, aEnd, bStart) {
  return SEPARATOR_RE.test(text.slice(aEnd, bStart));
}

/**
 * Maximal runs of consecutive digit-word tokens, each optionally preceded by
 * a standalone "TR" marker token (the spelled-out form of an IBAN's country
 * code -- the literal two letters, not spelled out digit-by-digit).
 */
function findRuns(text, tokens) {
  const runs = [];
  let i = 0;
  while (i < tokens.length) {
    if (tokens[i].digit == null) { i += 1; continue; }
    let j = i;
    while (j + 1 < tokens.length && tokens[j + 1].digit != null
           && isRunSeparator(text, tokens[j].end, tokens[j + 1].start)) {
      j += 1;
    }
    const runTokens = tokens.slice(i, j + 1);
    if (runTokens.length >= MIN_RUN_WORDS && runTokens.length <= MAX_RUN_WORDS) {
      const prev = i > 0 ? tokens[i - 1] : null;
      const hasTrPrefix = !!prev && prev.folded === 'tr' && isRunSeparator(text, prev.end, runTokens[0].start);
      runs.push({ tokens: runTokens, trToken: hasTrPrefix ? prev : null });
    }
    i = j + 1;
  }
  return runs;
}

/**
 * `activeCategoryIds` is a Set of category ids currently enabled for this
 * scan (`detector.js` derives it from the same `pickActiveBuiltins(config)`
 * result it already computed) -- a category disabled in config, or filtered
 * out by `languages`, must not get a spelled-digit finding either.
 *
 * Returns candidates shaped `{ categoryId, value, start, end }`, already
 * validated; the caller attaches label/mask/severity/confidence/evidence the
 * same way it does for a regular pattern match.
 */
function findSpelledDigitCandidates(text, activeCategoryIds) {
  if (!text) return [];
  const relevant = ['tc_kimlik', 'creditCard', 'tr_phone', 'phone', 'tr_iban', 'iban'];
  if (!relevant.some((id) => activeCategoryIds.has(id))) return [];

  const tokens = tokenize(text);
  const runs = findRuns(text, tokens);
  const out = [];

  for (const run of runs) {
    const digits = run.tokens.map((t) => t.digit).join('');
    const lang = run.tokens[0].lang;
    const runStart = run.tokens[0].start;
    const runEnd = run.tokens[run.tokens.length - 1].end;

    const emit = (categoryId, start, end) => {
      if (!activeCategoryIds.has(categoryId)) return;
      out.push({ categoryId, value: text.slice(start, end), start, end });
    };

    if (run.trToken) {
      // Exactly the Turkish IBAN's own shape (24 digits after "TR") gets the
      // specific category; tr_iban has no separate validator (same as its
      // digit-pattern form), so the length check IS the validation. Any
      // other length within the generic IBAN's 15-34 total-length window
      // still counts as an (untyped) IBAN.
      const start = run.trToken.start;
      if (digits.length === 24) emit('tr_iban', start, runEnd);
      else if (validateIbanLength(`TR${digits}`)) emit('iban', start, runEnd);
      continue;
    }

    // tc_kimlik is a Turkish-only concept -- only consider it for a run
    // spelled in Turkish words.
    if (lang === 'tr' && digits.length === 11 && validateTcKimlik(digits)) {
      emit('tc_kimlik', runStart, runEnd);
    }
    if (digits.length >= 13 && digits.length <= 19 && validateLuhn(digits)) {
      emit('creditCard', runStart, runEnd);
    }
    if (digits.length >= 7 && digits.length <= 15 && validatePhone(digits) && plausibleSpelledPhone(text, runStart, runEnd, digits)) {
      emit(lang === 'tr' ? 'tr_phone' : 'phone', runStart, runEnd);
    }
  }
  return out;
}

module.exports = { findSpelledDigitCandidates, TR_DIGIT_WORDS, EN_DIGIT_WORDS };
