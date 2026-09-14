/**
 * A bounded regex sweep for CALLER-SUPPLIED custom patterns.
 *
 * REDOS POSTURE, stated honestly: a custom pattern is caller-authored and
 * runs on caller-controlled text, so a catastrophically backtracking
 * pattern is a self-inflicted denial of service. A synchronous JS matcher
 * cannot interrupt itself -- the only thing that can is running it inside a
 * `vm` context with a `timeout`, which is what this file does. Everything
 * else here (source length cap, input length cap, match count cap) bounds a
 * DIFFERENT failure mode (a huge-but-linear match) and does not touch
 * catastrophic backtracking at all -- measured elsewhere (see the
 * console app this package was extracted from): `(a+)+$` against 29
 * characters held the event loop for over 10 seconds despite a match-count
 * cap of 1. The `vm` timeout is the bound that actually holds.
 */

'use strict';

const vm = require('node:vm');

/** Longest pattern SOURCE accepted. Bounds how much nesting one pattern can express. */
const MAX_PATTERN_SOURCE_CHARS = 512;
/** Longest string a pattern sweeps in one call. */
const DEFAULT_MAX_INPUT_CHARS = 262144;
/** Matches kept per pattern before the sweep gives up. */
const DEFAULT_MAX_MATCHES = 1000;
/** Wall-clock budget per sweep call. */
const DEFAULT_BUDGET_MS = 150;

const SWEEP_SOURCE = `(() => {
  const out = [];
  __regex.lastIndex = 0;
  let m;
  while ((m = __regex.exec(__text)) !== null) {
    if (m[0].length === 0) { __regex.lastIndex += 1; continue; }
    out.push({ index: m.index, whole: m[0] });
    if (out.length >= __maxMatches) return { matches: out, hitCap: true };
  }
  return { matches: out, hitCap: false };
})()`;

let sweepContext;
let sweepScript;

function sweep() {
  if (!sweepContext) sweepContext = vm.createContext(Object.create(null));
  if (!sweepScript) sweepScript = new vm.Script(SWEEP_SOURCE);
  return { context: sweepContext, script: sweepScript };
}

/**
 * Run `regex` against `text` inside a timeout-bounded VM context.
 * @returns {{matches: Array<{index:number, whole:string}>, hitCap: boolean, timedOut: boolean}}
 */
function execRuleBounded(regex, text, maxMatches, timeoutMs) {
  const { context, script } = sweep();
  context.__regex = regex;
  context.__text = text;
  context.__maxMatches = maxMatches;
  try {
    const result = script.runInContext(context, { timeout: Math.max(1, Math.ceil(timeoutMs)) });
    return { matches: result.matches, hitCap: result.hitCap, timedOut: false };
  } catch {
    // A timeout throws; so would an out-of-memory inside the sweep. Either
    // way this pattern did not produce an answer, and the context is not
    // worth trusting again.
    sweepContext = undefined;
    return { matches: [], hitCap: false, timedOut: true };
  } finally {
    context.__regex = undefined;
    context.__text = undefined;
  }
}

/** Why a custom pattern will be refused at compile time, or null if it will run. */
function explainCustomPatternError(pattern, flags) {
  if (!pattern || typeof pattern !== 'string') return 'pattern is empty, so it can never fire';
  if (pattern.length > MAX_PATTERN_SOURCE_CHARS) {
    return `pattern source is ${pattern.length} characters, over the ${MAX_PATTERN_SOURCE_CHARS} character limit`;
  }
  try {
    // eslint-disable-next-line no-new
    new RegExp(pattern, (flags || '').includes('g') ? flags : `${flags || ''}g`);
    return null;
  } catch (error) {
    return `pattern does not compile: ${error instanceof Error ? error.message : String(error)}`;
  }
}

module.exports = {
  MAX_PATTERN_SOURCE_CHARS,
  DEFAULT_MAX_INPUT_CHARS,
  DEFAULT_MAX_MATCHES,
  DEFAULT_BUDGET_MS,
  execRuleBounded,
  explainCustomPatternError,
};
