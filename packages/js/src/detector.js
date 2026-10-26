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
  TC_UNVERIFIED,
} = require('./categories');
const { CONTEXT_WORDS } = require('./contextWords');
const { findContextWord, findBoundedContextWord, applyContextBoost, noisyOr } = require('./confidence');
const { scanDictionary } = require('./dictionary');
const { findSpelledDigitCandidates } = require('./spelledDigits');
const { execRuleBounded, explainCustomPatternError, DEFAULT_MAX_INPUT_CHARS, DEFAULT_MAX_MATCHES, DEFAULT_BUDGET_MS, MAX_PATTERN_SOURCE_CHARS } = require('./regexSafe');

const SEVERITY_WEIGHT = { low: 1, medium: 2, high: 3 };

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

/** Drop overlapping findings: higher severity wins; ties by length. */
function resolveOverlaps(findings) {
  if (findings.length <= 1) return findings;
  const sorted = sortFindings(findings);
  const out = [];
  for (const f of sorted) {
    const last = out[out.length - 1];
    if (!last || f.start >= last.end) { out.push(f); continue; }
    const scoreA = SEVERITY_WEIGHT[last.severity] * 1000 + (last.end - last.start);
    const scoreB = SEVERITY_WEIGHT[f.severity] * 1000 + (f.end - f.start);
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
  config = config || {};
  actionMode = actionMode || 'detect';
  if (!text) return [];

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
  const push = (c, value, start) => {
    const end = start + value.length;
    let confidence;
    const evidence = [];
    if (c.validate && !c.validate(value)) {
      // See `TC_UNVERIFIED`: the one validator failure that can still be a finding.
      if (c.categoryId !== 'tc_kimlik' || !TC_UNVERIFIED.shape.test(value)) return;
      const tcWord = findBoundedContextWord(text, start, end, TC_UNVERIFIED.contextWords);
      if (!tcWord) return;
      confidence = TC_UNVERIFIED.score;
      evidence.push('checksum failed', `context word "${tcWord}"`);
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
      if (c.valueGroup) {
        // See `compileBuiltin`: the finding is capture group N, found via its
        // own [start,end) (the 'd' flag's `m.indices`), not the whole match.
        const idx = m.indices && m.indices[c.valueGroup];
        if (!idx || idx[0] === idx[1]) { if (m[0].length === 0) c.regex.lastIndex += 1; continue; }
        push(c, m[c.valueGroup], idx[0]);
      } else {
        if (m[0].length === 0) { c.regex.lastIndex += 1; continue; }
        push(c, m[0], m.index);
      }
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
      replacement, confidence: c.baseScore, detector: 'pattern', evidence: ['spelled digits'],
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

  const resolved = resolveOverlaps(raw);
  resolved.skipped = skipped;
  const minConfidence = config.detection && config.detection.minConfidence;
  if (!minConfidence || minConfidence <= 0) return resolved;
  const filtered = resolved.filter((f) => (f.confidence == null ? 1 : f.confidence) >= minConfidence);
  filtered.skipped = skipped;
  return filtered;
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

  const patternFindings = detect(text, { ...config, detection: { ...detection, minConfidence: 0 } }, actionMode);
  const candidates = patternFindings.map(findingToCandidate);

  const boost = (c) => {
    if (!contextBoostEnabled) return c;
    const contextWord = findContextWord(text, c.start, c.end, CONTEXT_WORDS[c.category]);
    if (!contextWord) return c;
    return { ...c, baseScore: applyContextBoost(c.baseScore, true), evidence: [...c.evidence, `context word "${contextWord}"`] };
  };

  if (mode === 'pattern+dictionary' || mode === 'pattern+dictionary+ner' || mode === 'pattern+ner-verified') {
    for (const c of scanDictionary(text, config.languages)) candidates.push(boost(c));
  }

  if (mode === 'pattern+dictionary+ner') {
    const ner = require('./ner'); // lazy: onnxruntime-node is an optional dependency
    const nerResult = await ner.runNer(text, detection.ner || {});
    // This mode's contract is "NER adds names". A model that also tags
    // identifiers must not let a coarse `id`/`fin` span displace the regex's
    // checksum-validated `tc_kimlik`/`iban` finding here: measured, it cut ID
    // recall on a held-out identifier-probe set from 0.79 to 0.15.
    for (const c of nerResult.candidates) if (NAME_CATEGORIES.has(c.category)) candidates.push(boost(c));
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
      for (const cand of findUnvalidatedCardCandidates(text, locale)) candidates.push(boost(cand));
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
        if (!isIdentifier) { candidates.push(s); continue; }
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
        candidates.push({ ...s, baseScore: s.baseScore * w, evidence: [...s.evidence, `ner-only weight=${w.toFixed(2)}`] });
      }
    }
  }

  const fused = fuseCandidates(text, candidates, minConfidence);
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
