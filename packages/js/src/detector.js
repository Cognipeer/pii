/**
 * PII detector core. Pure functions -- no I/O beyond loading the bundled
 * gazetteer JSON.
 *
 *   - regex matching with global semantics + optional checksum validation
 *   - a confidence score per finding: category baseScore + a context-word
 *     boost (see `confidence.js`)
 *   - `detect()`: L1 (pattern) only, synchronous, zero dependencies beyond
 *     this package -- this is the fast path and the one whose output never
 *     changes shape based on `detection.mode`.
 *   - `detectAsync()`: opt-in L2 (dictionary) and L3 (bundled char-CNN NER)
 *     passes, fused with L1 via noisy-OR + confidence-aware overlap
 *     resolution.
 */

'use strict';

const {
  PII_CATEGORIES,
  PII_CATEGORIES_BY_ID,
  filterCategoriesByLanguages,
  categoryLabel,
  validateLuhn,
  validateIban,
  validateIbanLength,
  ibanRegistryShape,
  ibanClaimShape,
  IBAN_LENGTHS,
  TC_UNVERIFIED,
  TR_IBAN_UNVERIFIED,
  TR_IBAN_SOURCE,
  ISO_3166_ALPHA2,
  SWIFT_CONTEXT_WORDS,
  CRYPTO_WALLET_SOURCE,
  CRYPTO_WALLET_STRONG_SOURCE,
  asciiPattern,
} = require('./categories');
const { CONTEXT_WORDS } = require('./contextWords');
const { findContextWord, findBoundedContextWord, applyContextBoost, noisyOr } = require('./confidence');
const { scanDictionary } = require('./dictionary');
const { findSpelledDigitCandidates, isNumberWordsOnly } = require('./spelledDigits');
const { execRuleBounded, explainCustomPatternError, DEFAULT_MAX_INPUT_CHARS, DEFAULT_MAX_MATCHES, DEFAULT_BUDGET_MS, MAX_PATTERN_SOURCE_CHARS } = require('./regexSafe');

const SEVERITY_WEIGHT = { low: 1, medium: 2, high: 3 };

// ── SWIFT/BIC gate (see `swiftGate`) ──────────────────────────────────────

const CAPS_RUN_SEPARATORS = ' \t';
const CAPS_RUN_WORD_BREAKS = ' \t\r\n';
const CAPS_EDGE_RE = /^[^A-Za-z0-9ÇĞİÖŞÜçğıöşü]+|[^A-Za-z0-9ÇĞİÖŞÜçğıöşü]+$/g;
const CAPS_WORD_RE = /^[A-ZÇĞİÖŞÜ0-9]+$/;
const CAPS_LETTER_RE = /[A-ZÇĞİÖŞÜ]/g;
// A candidate inside a run of this many ALL CAPS words (itself included) is a
// shouted headline word, not a bank code.
const CAPS_RUN_LIMIT = 3;

/** ALL CAPS word: after trimming edge punctuation only upper-case letters and
 * digits remain, and at least two of them are letters. */
function isAllCapsWord(token) {
  const core = token.replace(CAPS_EDGE_RE, '');
  if (!CAPS_WORD_RE.test(core)) return false;
  const letters = core.match(CAPS_LETTER_RE);
  return letters !== null && letters.length >= 2;
}

/** Number of consecutive ALL CAPS words (separated by spaces or tabs only, a
 * line break ends the run) around the word that holds [start, end), counting
 * that word itself. Counting stops at `CAPS_RUN_LIMIT`: the gate only asks
 * "are there that many or more", and walking a whole long run for every
 * candidate was quadratic. */
function capsRunLength(text, start, end) {
  let tokStart = start;
  while (tokStart > 0 && !CAPS_RUN_WORD_BREAKS.includes(text[tokStart - 1])) tokStart -= 1;
  let tokEnd = end;
  while (tokEnd < text.length && !CAPS_RUN_WORD_BREAKS.includes(text[tokEnd])) tokEnd += 1;
  let count = 1;
  let cursor = tokStart;
  while (count < CAPS_RUN_LIMIT) {
    let gap = cursor;
    while (gap > 0 && CAPS_RUN_SEPARATORS.includes(text[gap - 1])) gap -= 1;
    if (gap === cursor || gap === 0 || CAPS_RUN_WORD_BREAKS.includes(text[gap - 1])) break;
    let wordStart = gap;
    while (wordStart > 0 && !CAPS_RUN_WORD_BREAKS.includes(text[wordStart - 1])) wordStart -= 1;
    if (!isAllCapsWord(text.slice(wordStart, gap))) break;
    count += 1;
    cursor = wordStart;
  }
  cursor = tokEnd;
  while (count < CAPS_RUN_LIMIT) {
    let gap = cursor;
    while (gap < text.length && CAPS_RUN_SEPARATORS.includes(text[gap])) gap += 1;
    if (gap === cursor || gap === text.length || CAPS_RUN_WORD_BREAKS.includes(text[gap])) break;
    let wordEnd = gap;
    while (wordEnd < text.length && !CAPS_RUN_WORD_BREAKS.includes(text[wordEnd])) wordEnd += 1;
    if (!isAllCapsWord(text.slice(gap, wordEnd))) break;
    count += 1;
    cursor = wordEnd;
  }
  return count;
}

/**
 * Does the SWIFT/BIC-shaped match [start, end) stay a finding? Yes when a
 * swift/bic/banka context word sits in the bounded window, or when its
 * positions 5-6 are an ISO 3166-1 alpha-2 country code and it is not inside an
 * ALL CAPS run of `CAPS_RUN_LIMIT` or more words. Returns the context word,
 * `true` for the country-code route, or `null` to drop it.
 */
function swiftGate(text, start, end) {
  const word = findBoundedContextWord(text, start, end, SWIFT_CONTEXT_WORDS);
  if (word) return word;
  if (ISO_3166_ALPHA2.has(text.slice(start + 4, start + 6)) && capsRunLength(text, start, end) < CAPS_RUN_LIMIT) return true;
  return null;
}

/** Whole-value tests for "this string has a crypto wallet's shape": every shape,
 * and only the unambiguous ones (0x + 40 hex, bech32), see `CRYPTO_WALLET_SOURCE`. */
const CRYPTO_WALLET_SHAPE = new RegExp(`^(?:${asciiPattern(CRYPTO_WALLET_SOURCE)})$`);
const CRYPTO_WALLET_STRONG_SHAPE = new RegExp(`^(?:${asciiPattern(CRYPTO_WALLET_STRONG_SOURCE)})$`);

/** Whole-value test for the `tr_iban` shape (TR + 24 digits, spaces or dashes between groups). */
const TR_IBAN_SHAPE = new RegExp(`^(?:${asciiPattern(TR_IBAN_SOURCE)})$`);

/** The two IBAN categories. A failed IBAN claims its span from every OTHER category. */
const IBAN_CATEGORIES = ['iban', 'tr_iban'];

const ASCII_ALNUM = /^[0-9A-Za-z]$/;

/**
 * The generic `iban` pattern is greedy: it takes the group after an IBAN too
 * ("TR33 ... 26 TL", "DE89 ... 00 150"), or letters glued to its end ("... 26TL"),
 * and a span that long fails mod-97. For such a match that fails: `['valid', n]`
 * when its first n characters are a valid IBAN of their own country (the right
 * length for the country code AND mod-97; the cut may fall inside a group when
 * something is glued to the IBAN), `['shaped', n]` when none is valid but the first
 * n, cut at a group boundary, are within one character of the length of an IBAN of
 * their country (a mistyped IBAN followed by something; the longest such prefix),
 * else null. A match that already has the length of an IBAN of its own country is a
 * mistyped IBAN as it stands (null). Mirrors `_iban_split`.
 */
function ibanSplit(value) {
  if (ibanRegistryShape(value)) return null;
  const country = value.slice(0, 2);
  if (!Object.prototype.hasOwnProperty.call(IBAN_LENGTHS, country)) return null;
  const want = IBAN_LENGTHS[country];
  // [cut, compact length] at every group boundary, shortest first; no prefix is
  // shorter than 15 characters, the shortest IBAN.
  const boundary = [];
  let validCut = null;
  let seen = 0;
  for (let i = 0; i < value.length; i++) {
    const ch = value[i];
    if (ch === ' ' || ch === '-') {
      if (i >= 15 && ASCII_ALNUM.test(value[i - 1])) boundary.push([i, seen]);
      continue;
    }
    seen += 1;
    if (seen === want && i + 1 < value.length) validCut = i + 1;
  }
  if (validCut !== null && validateIban(value.slice(0, validCut))) return ['valid', validCut];
  for (let k = boundary.length - 1; k >= 0; k--) {
    if (Math.abs(boundary[k][1] - want) <= 1) return ['shaped', boundary[k][0]];
  }
  return null;
}

// ── 'pattern+ner-verified' -- see `detectAsync`'s branch below for the mode
// itself; these are the static tables and knob defaults it uses.

/**
 * Regex/dictionary category id -> the coarse CNN type it corresponds to, for
 * asking `ner.scoreSpans` "does the model agree this span is a PHONE/EMAIL/
 * ID/FIN/PER/ORG/LOC". Categories with no entry here (url, ipAddress, apiKey,
 * swift, cryptoWallet, birthDate, socialHandle, any custom pattern) are never
 * judged -- they pass through the mode unchanged.
 */
const CATEGORY_TO_CNN_TYPE = {
  phone: 'PHONE', tr_phone: 'PHONE', de_phone: 'PHONE',
  email: 'EMAIL',
  tc_kimlik: 'ID', ssn_us: 'ID', passport_en: 'ID', tr_passport: 'ID', tr_vkn: 'ID', tr_plaka: 'ID',
  iban: 'FIN', tr_iban: 'FIN', creditCard: 'FIN',
  address_tr: 'LOC', address_en: 'LOC',
  person: 'PER', organization: 'ORG', location: 'LOC',
  // the CNN's own coarse identifier categories (see ner.js TYPE_TO_CATEGORY)
  id: 'ID', fin: 'FIN',
};

const NAME_CATEGORIES = new Set(['person', 'organization', 'location']);

const DEFAULT_VERIFY = { agreeWeight: 0.5, floor: 0.25, checksumFloor: 0.7, contextFloor: 0.8, dictionaryFloor: 0.5, nerOnlyWeight: 0.6, nerOnlyNumberWeight: 0.35 };

function resolveVerifyOptions(detection) {
  return { ...DEFAULT_VERIFY, ...((detection && detection.verify) || {}) };
}

function rangesOverlap(a, b) {
  return a.start < b.end && a.end > b.start;
}

/** Was this candidate's regex/format backed by a validator function? See
 * `detect()`'s `push()`: every category with a `validate` -- a real checksum
 * (Luhn, TCKN, VKN, IBAN) or a stricter format check (calendar date, plate
 * province range) -- already records this evidence string; nothing new to
 * track, just read it back. */
function hasChecksumEvidence(c) {
  return CHECKSUM_CATEGORIES.has(c.category)
    && Array.isArray(c.evidence) && c.evidence.includes('checksum/format validated');
}

/** Only arithmetic the CNN cannot learn earns the soft veto floor. A phone or
 * SSN "validator" is a format check -- measured on a held-out
 * identifier-probe set, letting those keep checksumFloor left 7 English
 * case/policy numbers in the 3-2-4 SSN shape standing. IBAN is here for its
 * fixed country+check-digit structure even though its validator only checks
 * length. */
const CHECKSUM_CATEGORIES = new Set(['tc_kimlik', 'tr_vkn', 'creditCard', 'iban', 'tr_iban']);

function hasContextEvidence(c) {
  return Array.isArray(c.evidence) && c.evidence.some((e) => e.startsWith('context word "'));
}

/** A front-tier candidate reconstructed from spelled-out digit words (see
 * spelledDigits.js) rather than found by a regex on digits. The CNN was
 * never trained on spelled numbers, so `'pattern+ner-verified'` must not ask
 * it to judge one -- treat it exactly like a category outside
 * `CATEGORY_TO_CNN_TYPE`: pass through unchanged. */
function hasSpelledDigitsEvidence(c) {
  return Array.isArray(c.evidence) && c.evidence.includes('spelled digits');
}

/** A gazetteer or CNN PERSON/ORG/LOC span made only of number words ("Elli",
 * "Yüz Yirmi") that overlaps a spelled-number finding is dropped before
 * fusion, so it can neither beat nor split that finding. */
function dropNumberWordNames(candidates) {
  const spelled = candidates.filter(hasSpelledDigitsEvidence);
  if (spelled.length === 0) return candidates;
  return candidates.filter((c) => !(
    NAME_CATEGORIES.has(c.category) && !hasSpelledDigitsEvidence(c)
    && spelled.some((s) => rangesOverlap(c, s))
    && isNumberWordsOnly(c.value)));
}

function defaultBaseScoreForSeverity(severity) {
  return severity === 'high' ? 0.7 : severity === 'medium' ? 0.55 : 0.4;
}

function compileBuiltin(cat, locale) {
  let flags = cat.pattern.flags.includes('g') ? cat.pattern.flags : `${cat.pattern.flags}g`;
  // `valueGroup`: this category's finding is capture group N, not the whole
  // match (a keyword-anchored category like `username`/`password` -- the
  // keyword is context, not part of the value). The 'd' (hasIndices) flag is
  // how the exact [start,end) of that group is recovered without resorting
  // to a fragile `indexOf` on the matched text -- see the push loop below.
  if (cat.valueGroup && !flags.includes('d')) flags += 'd';
  return {
    source: 'builtin', categoryId: cat.id, severity: cat.severity,
    regex: new RegExp(cat.pattern.source, flags), validate: cat.validate,
    label: categoryLabel(cat, locale), mask: cat.mask, baseScore: cat.baseScore,
    valueGroup: cat.valueGroup,
  };
}

function customFlags(p) {
  return (p.flags || '').includes('g') ? (p.flags || 'g') : `${p.flags || ''}g`;
}

function compileCustom(p, locale) {
  if (!p.enabled) return null;
  if (!p.pattern || typeof p.pattern !== 'string') return null;
  if (p.pattern.length > MAX_PATTERN_SOURCE_CHARS) return null;
  let regex;
  try {
    regex = new RegExp(p.pattern, customFlags(p));
  } catch {
    return null;
  }
  const severity = p.severity || 'medium';
  return {
    source: 'custom', categoryId: p.categoryId, severity, regex,
    label: (p.labels && p.labels[locale]) || p.label,
    mask: { kind: 'fixed', replacement: `[REDACTED_${p.categoryId.toUpperCase()}]` },
    baseScore: defaultBaseScoreForSeverity(severity), custom: p,
  };
}

function customAppliesToLanguages(p, langs) {
  if (!p.languages || p.languages.length === 0) return true;
  if (!langs || langs.length === 0) return true;
  return p.languages.some((l) => langs.includes(l));
}

function pickActiveBuiltins(config) {
  const langFiltered = filterCategoriesByLanguages(config.languages);
  if (!config.categories) return langFiltered.filter((c) => c.defaultEnabled);
  return langFiltered.filter((c) => config.categories[c.id] === true);
}

function buildReplacement(value, mask, categoryId) {
  switch (mask.kind) {
    case 'fixed':
      return mask.replacement;
    case 'keep-edges': {
      const fill = mask.fillChar || '*';
      if (value.length <= mask.head + mask.tail) return fill.repeat(value.length);
      const head = value.slice(0, mask.head);
      const tail = mask.tail > 0 ? value.slice(-mask.tail) : '';
      const middle = fill.repeat(Math.max(0, value.length - mask.head - mask.tail));
      return `${head}${middle}${tail}`;
    }
    case 'keep-last': {
      const fill = mask.fillChar || '*';
      if (value.length <= mask.tail) return fill.repeat(value.length);
      const tail = value.slice(-mask.tail);
      const middle = fill.repeat(value.length - mask.tail);
      return `${middle}${tail}`;
    }
    case 'keep-domain': {
      const at = value.indexOf('@');
      if (at <= 0) return `[REDACTED_${categoryId.toUpperCase()}]`;
      const local = value.slice(0, at);
      const domain = value.slice(at);
      const masked = local.length <= 1 ? '*' : `${local[0]}${'*'.repeat(Math.max(1, local.length - 1))}`;
      return `${masked}${domain}`;
    }
    default:
      return `[REDACTED_${categoryId.toUpperCase()}]`;
  }
}

function redactReplacement(categoryId) {
  return `[REDACTED_${categoryId.toUpperCase()}]`;
}

function sortFindings(findings) {
  return findings.slice().sort((a, b) => (a.start !== b.start ? a.start - b.start : (b.end - b.start) - (a.end - a.start)));
}

/** Severity rank for overlap resolution. A `tr_vkn` with no context word is a
 * 10-digit number that passes a checksum 1 time in 10, whatever it is: it ranks
 * below everything else (it still stands alone), so it never takes a phone
 * number's span from it. */
function overlapWeight(f) {
  if (f.category === 'tr_vkn') {
    const evidence = f.evidence || [];
    // a spelled-out VKN is always gated by a vergi/VKN trigger
    if (!evidence.includes('spelled digits') && !evidence.some((e) => e.startsWith('context word "'))) return 0;
  }
  return SEVERITY_WEIGHT[f.severity];
}

/** Drop overlapping findings: higher severity wins; ties by length. A
 * context-less `tr_vkn` counts below the lowest severity (`overlapWeight`). */
function resolveOverlaps(findings) {
  if (findings.length <= 1) return findings;
  const sorted = sortFindings(findings);
  const out = [];
  for (const f of sorted) {
    const last = out[out.length - 1];
    if (!last || f.start >= last.end) { out.push(f); continue; }
    const scoreA = overlapWeight(last) * 1000 + (last.end - last.start);
    const scoreB = overlapWeight(f) * 1000 + (f.end - f.start);
    if (scoreB > scoreA) out[out.length - 1] = f;
  }
  return out;
}

const MESSAGE_TEMPLATES = {
  en: (l) => `${l} detected`,
  tr: (l) => `${l} tespit edildi`,
};

function formatMessage(label, locale) {
  const fmt = MESSAGE_TEMPLATES[locale] || MESSAGE_TEMPLATES.en;
  return fmt(label);
}

/**
 * Detect PII findings in `text` given `config`. L1 (pattern) only, always
 * synchronous, zero dependency on the dictionary/NER passes -- see
 * `detectAsync` for those.
 *
 * `actionMode` controls the `replacement` field: 'redact' -> a tag like
 * [REDACTED_EMAIL]; 'mask'/'detect'/anything else -> the category's partial
 * mask (j***@gmail.com).
 */
function detect(text, config, actionMode) {
  return detectCore(text, config, actionMode).findings;
}

/**
 * `detect()`'s work. Returns `{ findings, rejectedIbans }`: the spans of
 * IBAN-shaped values dropped for failing mod-97, which `detectAsync` needs to
 * keep out of the candidates it adds afterwards.
 */
function detectCore(text, config, actionMode) {
  config = config || {};
  actionMode = actionMode || 'detect';
  if (!text) return { findings: [], rejectedIbans: [] };

  const locale = config.locale || 'en';
  const builtins = [];
  const customs = [];
  const skipped = [];
  const skip = (p, reason) => skipped.push({ patternId: p.id, categoryId: p.categoryId, reason });

  for (const cat of pickActiveBuiltins(config)) {
    if (!cat.pattern) continue;
    builtins.push(compileBuiltin(cat, locale));
  }

  for (const p of config.customPatterns || []) {
    if (!p.enabled) continue;
    if (!customAppliesToLanguages(p, config.languages)) continue;
    const c = compileCustom(p, locale);
    if (c) customs.push(c);
    else skip(p, explainCustomPatternError(p.pattern, p.flags) || 'pattern does not compile');
  }

  const contextBoostEnabled = !config.detection || config.detection.contextBoost !== false;

  const raw = [];
  const walletActive = builtins.some((c) => c.categoryId === 'cryptoWallet');
  const trIbanActive = builtins.some((c) => c.categoryId === 'tr_iban');
  const ibanActive = trIbanActive || builtins.some((c) => c.categoryId === 'iban');
  // Spans of IBAN-shaped values (the length of an IBAN of their country, give or take
  // one character, and an account part that has digits: `ibanClaimShape`) dropped
  // for failing mod-97 without an "iban" word. Nothing else built in is reported from
  // inside one: no fragment of a rejected IBAN. A code that only begins like an IBAN
  // ("TR34 ISTANBUL 0532...", "CA94105 415-555-0132") or a name that has the length
  // of one ("NO12 AHMET YILMAZ") claims nothing.
  const rejectedIbans = [];
  // Push one match. Returns where the scan should resume when the match was the
  // generic `iban` pattern's over-long one and only its first part was used.
  const push = (c, value, start) => {
    let valid = c.validate ? c.validate(value) : null;
    if (valid && c.source === 'builtin' && c.categoryId === 'iban'
        && Object.prototype.hasOwnProperty.call(IBAN_LENGTHS, value.slice(0, 2)) && !ibanRegistryShape(value)) {
      // Passes mod-97 by chance (one in 97) with the wrong length for its own country: an
      // IBAN and a group or a character after it, or no IBAN. The same rule as for a prefix.
      valid = false;
    }
    if (c.source === 'builtin' && c.categoryId === 'iban' && c.validate && !valid) {
      const split = ibanSplit(value);
      if (split) {
        const cut = split[1];
        pushOne(c, value.slice(0, cut), start);
        // Past the separator when the cut is a group boundary; right at the cut when
        // something is glued to the IBAN.
        return start + cut + (value[cut] === ' ' || value[cut] === '-' ? 1 : 0);
      }
    }
    pushOne(c, value, start, valid);
    return null;
  };
  // `valid` is `c.validate(value)` when the caller already has it.
  const pushOne = (c, value, start, valid) => {
    const end = start + value.length;
    let confidence;
    const evidence = [];
    if (c.source === 'builtin' && c.categoryId === 'swift' && !swiftGate(text, start, end)) return;
    // `apiKey` leaves a string with a crypto wallet's shape to `cryptoWallet`. With
    // that category off, only the unambiguous shapes (0x + 40 hex, bech32) are
    // left out: the legacy base58 shape is 26-35 characters of a common
    // alphabet, and a real 32-character secret that starts with 1 or 3 would
    // otherwise be reported by neither category.
    if (c.source === 'builtin' && c.categoryId === 'apiKey'
        && (walletActive ? CRYPTO_WALLET_SHAPE : CRYPTO_WALLET_STRONG_SHAPE).test(value)) return;
    // A dashed Turkish IBAN is 32 characters, an `apiKey`'s length, and `apiKey` outranks
    // the unverified `tr_iban` tier (0.7 against 0.6), so it must not claim one. Like the wallet
    // rule, by shape and only while an IBAN category is there to take the value.
    if (c.source === 'builtin' && c.categoryId === 'apiKey' && ibanActive && TR_IBAN_SHAPE.test(value)) return;
    if (c.validate && !(valid === undefined ? c.validate(value) : valid)) {
      // See `TC_UNVERIFIED` / `TR_IBAN_UNVERIFIED`: the validator failures that can still be a finding.
      let unverified;
      if (c.categoryId === 'tc_kimlik' && TC_UNVERIFIED.shape.test(value)) unverified = TC_UNVERIFIED;
      else if (c.categoryId === 'tr_iban') unverified = TR_IBAN_UNVERIFIED;
      else if (c.categoryId === 'iban' && validateIbanLength(value) && ISO_3166_ALPHA2.has(value.slice(0, 2))) {
        // A plausible length and a real country code with a failing mod-97: the same tier as
        // `tr_iban`. (Any two letters match the generic pattern; "JF26FGG19XXCX0PR4", a chassis
        // number, is not an IBAN next to the word "iban".) A value of the `tr_iban` shape is
        // `tr_iban`'s while that category is on (one finding, not two).
        if (trIbanActive && TR_IBAN_SHAPE.test(value)) return;
        unverified = TR_IBAN_UNVERIFIED;
      } else return;
      const word = findBoundedContextWord(text, start, end, unverified.contextWords, unverified.suffix || 0);
      if (!word) {
        if (IBAN_CATEGORIES.includes(c.categoryId) && ibanClaimShape(value)) rejectedIbans.push([start, end]);
        return;
      }
      confidence = unverified.score;
      evidence.push('checksum failed', `context word "${word}"`);
    } else {
      const contextWord = contextBoostEnabled ? findContextWord(text, start, end, CONTEXT_WORDS[c.categoryId]) : null;
      confidence = applyContextBoost(c.baseScore, !!contextWord);
      if (c.validate) evidence.push('checksum/format validated');
      if (contextWord) evidence.push(`context word "${contextWord}"`);
    }
    const replacement = actionMode === 'redact' ? redactReplacement(c.categoryId) : buildReplacement(value, c.mask, c.categoryId);
    raw.push({
      category: c.categoryId, source: c.source, severity: c.severity, value, start, end,
      label: c.label, message: formatMessage(c.label, locale), action: actionMode,
      block: actionMode === 'block', replacement, confidence, detector: 'pattern', evidence,
    });
  };

  for (const c of builtins) {
    c.regex.lastIndex = 0;
    let m;
    while ((m = c.regex.exec(text)) !== null) {
      let resume = null;
      if (c.valueGroup) {
        // See `compileBuiltin`: the finding is capture group N, found via its
        // own [start,end) (the 'd' flag's `m.indices`), not the whole match.
        const idx = m.indices && m.indices[c.valueGroup];
        if (!idx || idx[0] === idx[1]) { if (m[0].length === 0) c.regex.lastIndex += 1; continue; }
        resume = push(c, m[c.valueGroup], idx[0]);
      } else {
        if (m[0].length === 0) { c.regex.lastIndex += 1; continue; }
        resume = push(c, m[0], m.index);
      }
      // Scan again from there: a second IBAN may follow the first.
      if (resume !== null) c.regex.lastIndex = resume;
    }
  }

  // Spelled-out digits ("tc sıfır sekiz iki beş üç dört beş dokuz yedi altı
  // dokuz") -- see spelledDigits.js's header for why this is front-tier only
  // and what it fixes. `builtinsByCategory` reuses the SAME compiled
  // category metadata (label/mask/baseScore/severity) every regex match
  // above already used, so a spelled candidate looks identical to a digit
  // one except for its evidence.
  const builtinsByCategory = Object.fromEntries(builtins.map((c) => [c.categoryId, c]));
  const activeCategoryIds = new Set(builtins.map((c) => c.categoryId));
  for (const cand of findSpelledDigitCandidates(text, activeCategoryIds)) {
    const c = builtinsByCategory[cand.categoryId];
    const replacement = actionMode === 'redact' ? redactReplacement(c.categoryId) : buildReplacement(cand.value, c.mask, c.categoryId);
    raw.push({
      category: c.categoryId, source: c.source, severity: c.severity, value: cand.value, start: cand.start, end: cand.end,
      label: c.label, message: formatMessage(c.label, locale), action: actionMode, block: actionMode === 'block',
      replacement, detector: 'pattern',
      // Tier A (validator passed): the category's own score and exactly
      // ['spelled digits']. Tiers B-D carry their own confidence and evidence
      // (see spelledDigits.js).
      confidence: cand.confidence !== undefined ? cand.confidence
        : (cand.contextBoost ? applyContextBoost(c.baseScore, true) : c.baseScore),
      evidence: cand.evidence ? [...cand.evidence] : ['spelled digits'],
    });
  }

  if (customs.length > 0) {
    const maxInputChars = (config.detection && config.detection.maxCustomPatternInputChars) || DEFAULT_MAX_INPUT_CHARS;
    if (text.length > maxInputChars) {
      for (const c of customs) if (c.custom) skip(c.custom, `input of ${text.length} characters is over the ${maxInputChars} scan limit`);
    } else {
      const budgetMs = (config.detection && config.detection.customPatternBudgetMs) || DEFAULT_BUDGET_MS;
      const deadline = Date.now() + budgetMs;
      for (const c of customs) {
        const remaining = deadline - Date.now();
        if (remaining <= 0) { if (c.custom) skip(c.custom, `not run: the ${budgetMs}ms scan budget was spent by earlier patterns`); continue; }
        const swept = execRuleBounded(c.regex, text, DEFAULT_MAX_MATCHES, remaining);
        if (swept.timedOut) {
          if (c.custom) skip(c.custom, `pattern did not finish within the ${budgetMs}ms scan budget on ${text.length} characters -- it likely backtracks catastrophically`);
          continue;
        }
        for (const m of swept.matches) push(c, m.whole, m.index);
        if (swept.hitCap && c.custom) skip(c.custom, `stopped after ${DEFAULT_MAX_MATCHES} matches`);
      }
    }
  }

  const kept = rejectedIbans.length === 0 ? raw : raw.filter((f) => !(
    f.source === 'builtin' && !IBAN_CATEGORIES.includes(f.category)
    && rejectedIbans.some(([s, e]) => s <= f.start && f.end <= e)));

  const resolved = resolveOverlaps(kept);
  resolved.skipped = skipped;
  const minConfidence = config.detection && config.detection.minConfidence;
  if (!minConfidence || minConfidence <= 0) return { findings: resolved, rejectedIbans };
  const filtered = resolved.filter((f) => (f.confidence == null ? 1 : f.confidence) >= minConfidence);
  filtered.skipped = skipped;
  return { findings: filtered, rejectedIbans };
}

/** Is this candidate (not an IBAN itself) wholly inside a rejected IBAN's span? */
function inRejectedIban(c, rejected) {
  return !IBAN_CATEGORIES.includes(c.category) && rejected.some(([s, e]) => s <= c.start && c.end <= e);
}

// ── Fusion (L1 + L2 + L3) ───────────────────────────────────────────────

function findingToCandidate(f) {
  return { category: f.category, start: f.start, end: f.end, value: f.value, baseScore: f.confidence == null ? 0.5 : f.confidence, detector: 'pattern', severity: f.severity, label: f.label, evidence: f.evidence || [] };
}

function candidateToFinding(c, locale, actionMode) {
  const catDef = PII_CATEGORIES_BY_ID[c.category];
  const mask = (catDef && catDef.mask) || { kind: 'fixed', replacement: `[REDACTED_${c.category.toUpperCase()}]` };
  const replacement = actionMode === 'redact' ? redactReplacement(c.category) : buildReplacement(c.value, mask, c.category);
  return {
    category: c.category, source: 'builtin', severity: c.severity, value: c.value, start: c.start, end: c.end,
    label: c.label, message: formatMessage(c.label, locale), action: actionMode, block: actionMode === 'block',
    replacement, confidence: Math.round(c.baseScore * 1000) / 1000, detector: c.detector, evidence: c.evidence,
  };
}

/**
 * Merge every layer's candidates into a final set:
 *   1. Same-category overlaps combine via noisy-OR.
 *   2. Remaining cross-category overlaps resolve by highest confidence,
 *      EXCEPT a span that fully CONTAINS another prefers the container
 *      unless the contained span is >=30% more confident -- otherwise a
 *      short, very-confident dictionary hit (e.g. "Kızılay") silently
 *      replaces a longer structural match (e.g. the whole `address_tr`
 *      span) that happens to overlap it, throwing away real information.
 *   3. `minConfidence` filters last, once, on the fused score.
 */
function fuseCandidates(text, candidates, minConfidence) {
  if (candidates.length === 0) return [];

  const byCategory = new Map();
  for (const c of candidates) {
    const list = byCategory.get(c.category);
    if (list) list.push(c); else byCategory.set(c.category, [c]);
  }

  const merged = [];
  for (const list of byCategory.values()) {
    const sorted = list.slice().sort((a, b) => (a.start !== b.start ? a.start - b.start : (b.end - b.start) - (a.end - a.start)));
    for (const c of sorted) {
      const last = merged[merged.length - 1];
      if (last && last.category === c.category && c.start < last.end) {
        last.baseScore = noisyOr([last.baseScore, c.baseScore]);
        last.start = Math.min(last.start, c.start);
        last.end = Math.max(last.end, c.end);
        last.value = text.slice(last.start, last.end);
        last.evidence = [...last.evidence, ...c.evidence];
        continue;
      }
      merged.push({ ...c });
    }
  }
  merged.sort((a, b) => a.start - b.start);

  const resolved = [];
  for (const c of merged) {
    const last = resolved[resolved.length - 1];
    if (last && c.start < last.end) {
      const lastContainsC = last.start <= c.start && last.end >= c.end;
      const cContainsLast = c.start <= last.start && c.end >= last.end;
      if (lastContainsC && last.end - last.start > c.end - c.start) {
        if (c.baseScore > last.baseScore * 1.3) resolved[resolved.length - 1] = c;
        continue;
      }
      if (cContainsLast && c.end - c.start > last.end - last.start) {
        if (last.baseScore <= c.baseScore * 1.3) resolved[resolved.length - 1] = c;
        continue;
      }
      const scoreLast = last.baseScore * 1000 + SEVERITY_WEIGHT[last.severity] * 10;
      const scoreC = c.baseScore * 1000 + SEVERITY_WEIGHT[c.severity] * 10;
      if (scoreC > scoreLast) resolved[resolved.length - 1] = c;
      continue;
    }
    resolved.push(c);
  }

  return resolved.filter((c) => c.baseScore >= minConfidence);
}

/**
 * 'pattern+ner-verified'-ONLY: a 13-19 digit, card-shaped number (issuer
 * prefix 3/4/5/6/9792) that FAILS Luhn still becomes a `creditCard`
 * candidate, at a low base score, evidenced `'luhn failed'` rather than
 * `'checksum/format validated'` -- so `hasChecksumEvidence` is false for it
 * and it never gets `checksumFloor`. Only a nearby context word (`boost()`,
 * applied by the caller) or CNN agreement can carry it over `minConfidence`.
 *
 * Why this exists only here, never in `detect()` itself or any other mode:
 * card numbers in the CC0 benchmark are mostly SYNTHETIC and fail Luhn
 * ("kart no 4960778169641853", "kart 5813779347234343") -- measured as
 * 0.043 (4/94) KART recall, because `detect()`'s `push()` throws a
 * Luhn-failing number away outright (`creditCard`'s `validate` IS
 * `validateLuhn`). Every other mode's output must stay byte-identical, so
 * this candidate is generated inside `detectAsync`'s own
 * `'pattern+ner-verified'` branch, never inside `detect()`.
 *
 * Reuses the `creditCard` category's own regex SHAPE (grouped-or-plain
 * 13-19 digits) rather than a separate pattern, so a card-shaped run is
 * recognised exactly the same way whether or not it happens to pass Luhn.
 */
function findUnvalidatedCardCandidates(text, locale) {
  const shape = PII_CATEGORIES_BY_ID.creditCard.pattern;
  const regex = new RegExp(shape.source, shape.flags.includes('g') ? shape.flags : `${shape.flags}g`);
  const label = categoryLabel(PII_CATEGORIES_BY_ID.creditCard, locale);
  const out = [];
  let m;
  while ((m = regex.exec(text)) !== null) {
    if (m[0].length === 0) { regex.lastIndex += 1; continue; }
    const digits = m[0].replace(/\D/g, '');
    if (!/^(?:[3-6]|9792)/.test(digits)) continue;
    if (validateLuhn(m[0])) continue; // a real card -- detect() already reported it
    // Without Luhn the only evidence left is a card keyword; with none, a
    // barcode or serial number is all this shape is. Measured without the
    // guard: identifier-probe false positives 7.0 -> 12.1 per 100 negative
    // texts, 10 of the 11 new ones card-shaped serials/order numbers.
    if (!findContextWord(text, m.index, m.index + m[0].length, CONTEXT_WORDS.creditCard)) continue;
    out.push({
      category: 'creditCard', start: m.index, end: m.index + m[0].length, value: m[0],
      baseScore: 0.3, detector: 'pattern', severity: 'high', label, evidence: ['luhn failed'],
    });
  }
  return out;
}

/**
 * The opt-in async pipeline: `detect()` (L1) as always, plus -- only when
 * `config.detection.mode` asks for it -- the dictionary pass, fused via
 * `fuseCandidates`.
 *
 * `mode: 'pattern'` (the default) is EXACTLY `detect()`'s own output: no
 * dictionary scan, no fusion pass. This is what makes the 'pattern' arm of
 * a benchmark a fair baseline rather than a slightly different code path.
 *
 * `mode: 'pattern+ner-verified'` flips L3's role from "another vote added to
 * the noisy-OR" to "a judge asked whether L1/L2 already agree with it": every
 * pattern/dictionary candidate whose category maps to a CNN type (see
 * `CATEGORY_TO_CNN_TYPE`) gets its score pulled up or down by the CNN's
 * agreement with that exact span, rather than only ever being reinforced.
 * See `resolveVerifyOptions` for the knobs and README.md for the full math.
 */
async function detectAsync(text, config, actionMode) {
  config = config || {};
  actionMode = actionMode || 'detect';
  const mode = (config.detection && config.detection.mode) || 'pattern';
  if (mode === 'pattern' || !text) return { findings: detect(text, config, actionMode), degraded: [] };

  const locale = config.locale || 'en';
  const detection = config.detection || {};
  const minConfidenceSet = detection.minConfidence != null;
  const minConfidence = minConfidenceSet ? detection.minConfidence : (mode === 'pattern+ner-verified' ? 0.4 : 0);
  const contextBoostEnabled = detection.contextBoost !== false;
  const degraded = [];

  const { findings: patternFindings, rejectedIbans } = detectCore(text, { ...config, detection: { ...detection, minConfidence: 0 } }, actionMode);
  const candidates = patternFindings.map(findingToCandidate);
  // What `detect()` does for the regex front: nothing is reported from inside a
  // rejected IBAN's span, whichever tier found it (dictionary, NER, an
  // unvalidated card candidate).
  const add = (c) => { if (!inRejectedIban(c, rejectedIbans)) candidates.push(c); };

  const boost = (c) => {
    if (!contextBoostEnabled) return c;
    const contextWord = findContextWord(text, c.start, c.end, CONTEXT_WORDS[c.category]);
    if (!contextWord) return c;
    return { ...c, baseScore: applyContextBoost(c.baseScore, true), evidence: [...c.evidence, `context word "${contextWord}"`] };
  };

  if (mode === 'pattern+dictionary' || mode === 'pattern+dictionary+ner' || mode === 'pattern+ner-verified') {
    for (const c of scanDictionary(text, config.languages)) add(boost(c));
  }

  if (mode === 'pattern+dictionary+ner') {
    const ner = require('./ner'); // lazy: onnxruntime-node is an optional dependency
    const nerResult = await ner.runNer(text, detection.ner || {});
    // This mode's contract is "NER adds names". A model that also tags
    // identifiers must not let a coarse `id`/`fin` span displace the regex's
    // checksum-validated `tc_kimlik`/`iban` finding here: measured, it cut ID
    // recall on a held-out identifier-probe set from 0.79 to 0.15.
    for (const c of nerResult.candidates) if (NAME_CATEGORIES.has(c.category)) add(boost(c));
    for (const note of nerResult.degraded) degraded.push(`ner: ${note.reason}`);
  }

  if (mode === 'pattern+ner-verified') {
    const ner = require('./ner'); // lazy: onnxruntime-node is an optional dependency
    const verify = resolveVerifyOptions(detection);

    // Unvalidated card candidates -- ONLY here, never in another mode (see
    // `findUnvalidatedCardCandidates`'s own header for why). Pushed before
    // `toJudgeIdx` is built so they participate in CNN judging like any
    // other `creditCard` candidate.
    if (pickActiveBuiltins(config).some((c) => c.id === 'creditCard')) {
      for (const cand of findUnvalidatedCardCandidates(text, locale)) add(boost(cand));
    }

    const toJudgeIdx = [];
    const spansForJudge = [];
    candidates.forEach((c, idx) => {
      const type = CATEGORY_TO_CNN_TYPE[c.category];
      // A spelled-digit candidate (see spelledDigits.js) never goes to the
      // CNN judge: the model was never trained on spelled-out numbers, so it
      // has no basis to agree or disagree with one -- pass through unchanged,
      // exactly like a category outside CATEGORY_TO_CNN_TYPE.
      if (type && !hasSpelledDigitsEvidence(c)) { toJudgeIdx.push(idx); spansForJudge.push({ start: c.start, end: c.end, type }); }
    });

    const judged = await ner.scoreSpans(text, spansForJudge, detection.ner || {});
    for (const note of judged.degraded) degraded.push(`ner-verify: ${note.reason}`);

    if (judged.modelsAvailable) {
      // Pull each already-found candidate's score toward the CNN's opinion of
      // that exact span -- up when it agrees, down (never to zero) when it
      // doesn't. `agreement === null` means this model has no B-/I- label for
      // the type at all (today's 7-label model, for every identifier type) --
      // passthrough unchanged rather than penalise a candidate the model was
      // never trained to judge.
      toJudgeIdx.forEach((idx, i) => {
        const { agreement } = judged.scores[i];
        if (agreement == null) return;
        const c = candidates[idx];
        let floorVal = c.detector === 'dictionary'
          ? verify.dictionaryFloor
          : (hasChecksumEvidence(c) ? verify.checksumFloor : verify.floor);
        // A category keyword right next to the match ("tel", "pasaport",
        // "plaka") is evidence the CNN cannot overrule on its own: in
        // comma-separated record dumps it read "Konak/İstanbul tel
        // 05064390859" as part of the address and vetoed a real phone
        // (CC0 benchmark TEL 0.93 -> 0.76, PASAPORT 1.00 -> 0.44).
        if (c.detector !== 'dictionary' && hasContextEvidence(c)) floorVal = Math.max(floorVal, verify.contextFloor);
        const newScore = agreement >= 0.5
          ? noisyOr([c.baseScore, verify.agreeWeight * agreement])
          : c.baseScore * (floorVal + (1 - floorVal) * (agreement / 0.5));
        candidates[idx] = { ...c, baseScore: newScore, evidence: [...c.evidence, `ner-verify a=${agreement.toFixed(2)}`] };
      });

      // CNN spans from that SAME inference: PER/ORG/LOC are added exactly as
      // 'pattern+dictionary+ner' already does (fusion resolves any overlap
      // with a dictionary hit). An identifier type (PHONE/EMAIL/ID/FIN) --
      // only possible once a 15-label model ships -- is added, at a
      // discount, ONLY where no pattern candidate of that same coarse type
      // already covers it: where one does, that candidate was already pulled
      // toward the CNN's opinion above, and adding the raw span too would
      // double-count the same evidence.
      for (const s of judged.candidates) {
        const type = CATEGORY_TO_CNN_TYPE[s.category];
        const isIdentifier = type === 'PHONE' || type === 'EMAIL' || type === 'ID' || type === 'FIN';
        if (!isIdentifier) { add(s); continue; }
        // The regex front owns identifier existence and type wherever it
        // fired (it has the checksums); the CNN adds an identifier only where
        // no identifier candidate of ANY type overlaps.
        const alreadyCovered = candidates.some((c) => {
          const t = CATEGORY_TO_CNN_TYPE[c.category];
          return (t === 'PHONE' || t === 'EMAIL' || t === 'ID' || t === 'FIN') && rangesOverlap(c, s);
        });
        if (alreadyCovered) continue;
        // A number the regex front did not report has already failed every
        // format and checksum rule; the CNN alone read checksum-invalid
        // 11-digit TCKN shapes as phones at 0.96. Emails have no checksum to
        // fail, so they keep the lighter discount (CC0 EMAIL 1.00 vs 0.96).
        const w = type === 'EMAIL' ? verify.nerOnlyWeight : verify.nerOnlyNumberWeight;
        add({ ...s, baseScore: s.baseScore * w, evidence: [...s.evidence, `ner-only weight=${w.toFixed(2)}`] });
      }
    }
  }

  const fused = fuseCandidates(text, dropNumberWordNames(candidates), minConfidence);
  const findings = fused.map((c) => candidateToFinding(c, locale, actionMode)).sort((a, b) => a.start - b.start);
  return { findings, degraded };
}

// ── Redaction / tokenization ─────────────────────────────────────────────

function applyReplacements(text, findings) {
  if (findings.length === 0) return text;
  const sorted = findings.slice().sort((a, b) => a.start - b.start);
  let out = '';
  let cursor = 0;
  for (const f of sorted) {
    if (f.start < cursor) continue;
    out += text.slice(cursor, f.start);
    out += f.replacement;
    cursor = f.end;
  }
  out += text.slice(cursor);
  return out;
}

function tokenPrefix(categoryId) {
  const cleaned = categoryId.toUpperCase().replace(/[^A-Z0-9]+/g, '_').replace(/^_+|_+$/g, '');
  return cleaned || 'PII';
}

/**
 * Replace each finding with a unique, reversible token (e.g. [EMAIL_1]) and
 * return a vault mapping token -> original value. Identical (category,
 * value) pairs share one token.
 */
function tokenize(text, findings) {
  const sorted = findings.slice().sort((a, b) => a.start - b.start);
  const tokenByKey = new Map();
  const counters = new Map();
  const vault = {};
  const tokenized = [];
  for (const f of sorted) {
    const key = `${f.category}\u241f${f.value}`;
    let token = tokenByKey.get(key);
    if (!token) {
      const prefix = tokenPrefix(f.category);
      const n = (counters.get(prefix) || 0) + 1;
      counters.set(prefix, n);
      token = `[${prefix}_${n}]`;
      tokenByKey.set(key, token);
      vault[token] = { value: f.value, category: f.category };
    }
    tokenized.push({ ...f, action: 'tokenize', block: false, replacement: token });
  }
  return { outputText: applyReplacements(text, tokenized), vault, findings: tokenized };
}

/** Restore original values from a vault. Tokens are replaced longest-first; unknown tokens are left untouched. */
function detokenize(text, vault) {
  if (!text || !vault) return text;
  const tokens = Object.keys(vault).sort((a, b) => b.length - a.length);
  let out = text;
  for (const token of tokens) {
    if (!token) continue;
    out = out.split(token).join(vault[token].value);
  }
  return out;
}

function builtinCategoryIds() {
  return PII_CATEGORIES.map((c) => c.id);
}

module.exports = {
  detect, detectAsync, fuseCandidates, applyReplacements, tokenize, detokenize,
  builtinCategoryIds, PII_CATEGORIES, PII_CATEGORIES_BY_ID,
  CATEGORY_TO_CNN_TYPE, DEFAULT_VERIFY, resolveVerifyOptions,
};
