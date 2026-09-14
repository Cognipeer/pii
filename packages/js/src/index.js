/**
 * pii -- offline PII detection for Turkish and English (and beyond),
 * CPU-only, no network calls.
 *
 *   const pii = require('pii');
 *   pii.detect('e-postam ahmet@example.com', { categories: { email: true } });
 *   // { findings: [{ category: 'email', value: 'ahmet@example.com', ... }], outputText: '...', hasBlocking: false }
 *
 * Two tiers, opt-in via `options.detection.mode`:
 *   'pattern'                  (default) regex + checksum. Zero dependencies.
 *   'pattern+dictionary'       + person/organization/location via a small
 *                              built-in Turkish name/place gazetteer. Zero
 *                              dependencies (a bundled ~5 KB data file).
 *                              `detectAsync`/`redactAsync`/... only.
 */

'use strict';

const { PII_CATEGORIES, PII_CATEGORIES_BY_ID, categoryLabel, categoryDescription, filterCategoriesByLanguages } = require('./categories');
const core = require('./detector');

function buildDefaultCategories() {
  const out = {};
  for (const c of PII_CATEGORIES) out[c.id] = c.defaultEnabled;
  return out;
}

function toScanResult(findings, text, action, languages, degraded) {
  const result = {
    inputLength: text.length,
    findings,
    outputText: action === 'detect' || action === 'block' ? text : core.applyReplacements(text, findings),
    hasBlocking: findings.some((f) => f.block),
    action,
    languages: languages || ['global'],
  };
  if (degraded && degraded.length > 0) result.degraded = degraded;
  return result;
}

function normalizeOptions(options) {
  const opts = options || {};
  return {
    categories: opts.categories || buildDefaultCategories(),
    customPatterns: opts.customPatterns,
    languages: opts.languages,
    locale: opts.locale || 'en',
    detection: opts.detection,
  };
}

// ── Synchronous, pattern-only (L1) ───────────────────────────────────────

function detect(text, options) {
  const opts = normalizeOptions(options);
  const findings = core.detect(text, opts, 'detect');
  return toScanResult(findings, text, 'detect', opts.languages);
}

function redact(text, options) {
  const opts = normalizeOptions(options);
  const findings = core.detect(text, opts, 'redact');
  return toScanResult(findings, text, 'redact', opts.languages);
}

function mask(text, options) {
  const opts = normalizeOptions(options);
  const findings = core.detect(text, opts, 'mask');
  return toScanResult(findings, text, 'mask', opts.languages);
}

function tokenizeText(text, options) {
  const opts = normalizeOptions(options);
  const findings = core.detect(text, opts, 'tokenize');
  const { outputText, vault, findings: tokenized } = core.tokenize(text, findings);
  return { inputLength: text.length, findings: tokenized, outputText, hasBlocking: false, action: 'tokenize', languages: opts.languages || ['global'], vault };
}

function detokenizeText(text, vault) {
  return { outputText: core.detokenize(text, vault) };
}

// ── Async, opt-in dictionary (L2) ────────────────────────────────────────

async function detectAsync(text, options) {
  const opts = normalizeOptions(options);
  const { findings, degraded } = await core.detectAsync(text, opts, 'detect');
  return toScanResult(findings, text, 'detect', opts.languages, degraded);
}

async function redactAsync(text, options) {
  const opts = normalizeOptions(options);
  const { findings, degraded } = await core.detectAsync(text, opts, 'redact');
  return toScanResult(findings, text, 'redact', opts.languages, degraded);
}

async function maskAsync(text, options) {
  const opts = normalizeOptions(options);
  const { findings, degraded } = await core.detectAsync(text, opts, 'mask');
  return toScanResult(findings, text, 'mask', opts.languages, degraded);
}

async function tokenizeAsync(text, options) {
  const opts = normalizeOptions(options);
  const { findings, degraded } = await core.detectAsync(text, opts, 'tokenize');
  const { outputText, vault, findings: tokenized } = core.tokenize(text, findings);
  const out = { inputLength: text.length, findings: tokenized, outputText, hasBlocking: false, action: 'tokenize', languages: opts.languages || ['global'], vault };
  if (degraded && degraded.length > 0) out.degraded = degraded;
  return out;
}

module.exports = {
  detect, redact, mask, tokenizeText, detokenizeText,
  detectAsync, redactAsync, maskAsync, tokenizeAsync,
  categories: PII_CATEGORIES,
  categoriesById: PII_CATEGORIES_BY_ID,
  categoryLabel, categoryDescription, filterCategoriesByLanguages,
  buildDefaultCategories,
};
