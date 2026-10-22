/**
 * Confidence primitives shared by every detection layer (pattern,
 * dictionary). Pure functions -- no I/O.
 *
 * `Candidate` shape (documented, not a class):
 *   { category, start, end, value, baseScore, detector: 'pattern'|'dictionary',
 *     severity: 'low'|'medium'|'high', label, evidence: string[] }
 */

'use strict';

const TRIM_EDGE_CHARS = " \t'\u2019`\u00b4,;:!?\"()[]";
const APOSTROPHE_CHARS = ["'", '\u2019', '\u00b4', '`'];

/**
 * Trim characters an entity span can never legitimately begin or end with,
 * and cut a Turkish case suffix off the end.
 *
 * Turkish attaches case suffixes to proper nouns after an apostrophe
 * ("Ahmet'in", "İstanbul'dan", "EDA KURT'UN"), and the entity is the part
 * before it. Cut there when the tail is short AND its case matches the
 * suffix pattern: lowercase after a normally-cased name, or uppercase after
 * an all-uppercase one, because ALL-CAPS Turkish text capitalises the suffix
 * too. An apostrophe genuinely inside a name never looks like that --
 * "O'Brien" continues with a capital after a non-capital, "O'BRIEN" has a
 * 5-character tail. No suffix list needed, and the rule is inert in English.
 *
 * Shared by the dictionary and NER tiers: before this existed the dictionary
 * tier reported "Turan'a" and "Sayın Ahmet Yılmaz'ın", and on the Turkish
 * homonym set 48% of everything it found had the wrong edges.
 */
function trimEntitySpan(text, start, end) {
  while (end > start && TRIM_EDGE_CHARS.includes(text[end - 1])) end -= 1;
  while (start < end && TRIM_EDGE_CHARS.includes(text[start])) start += 1;
  let apos = -1;
  for (const a of APOSTROPHE_CHARS) {
    const i = text.lastIndexOf(a, end - 1);
    if (i > apos) apos = i;
  }
  if (apos > start && apos < end - 1) {
    const tail = text.slice(apos + 1, end);
    const head = text.slice(start, apos);
    const headUpper = head === head.toLocaleUpperCase('tr') && /\p{L}/u.test(head);
    const tailLower = /^\p{Ll}+$/u.test(tail);
    const tailUpper = /^\p{Lu}+$/u.test(tail);
    if (tail.length <= 4 && (tailLower || (tailUpper && headUpper))) end = apos;
  }
  return [start, end];
}


const CONTEXT_WINDOW = 60;

/**
 * Case-fold for content whose LANGUAGE IS NOT KNOWN (a scanned window that
 * could be Turkish, English, or mixed; a caller-supplied custom phrase).
 *
 * This is deliberately NOT `toLocaleLowerCase('tr')` -- the two halves of
 * the "Turkish I problem" pull in opposite directions and there is no
 * single fold that gets both right without knowing the text's language:
 *   - `'NINE'.toLocaleLowerCase('tr')` -> "nıne" (dotless ı) -- WRONG for
 *     English/ASCII content, which this function must also handle.
 *   - `'İstanbul'.toLowerCase()` (locale-independent) -> "i̇stanbul" -- an
 *     extra U+0307 COMBINING DOT ABOVE codepoint, breaking a plain
 *     substring match against "istanbul".
 * Fix: replace 'İ' (U+0130) with plain 'i' BEFORE the locale-independent
 * lowercase, so a dotted capital folds correctly (no combining mark) and a
 * plain ASCII 'I' folds the English way. `dictionary.js` uses a SEPARATE,
 * Turkish-locale fold for matching against the Turkish gazetteer, where the
 * opposite choice is correct -- see that file's header.
 */
function foldGeneral(s) {
  return s.replace(/İ/g, 'i').toLowerCase();
}

/**
 * Case-insensitive substring search for any of `words` within
 * CONTEXT_WINDOW characters either side of [start, end). Returns the first
 * matching word or null.
 */
function findContextWord(text, start, end, words) {
  if (!words || words.length === 0) return null;
  const from = Math.max(0, start - CONTEXT_WINDOW);
  const to = Math.min(text.length, end + CONTEXT_WINDOW);
  const window = foldGeneral(text.slice(from, to));
  for (const word of words) {
    if (window.includes(foldGeneral(word))) return word;
  }
  return null;
}

/**
 * `findContextWord` on word boundaries. A word must not start inside a
 * longer token. A word of four characters or fewer must not end inside one
 * either ("tc" in "etc" or "tcp"); a longer word may, so that "kimlik numara"
 * still matches the suffixed "kimlik numaram" and "kimlik numarası".
 */
function findBoundedContextWord(text, start, end, words) {
  if (!words || words.length === 0) return null;
  const from = Math.max(0, start - CONTEXT_WINDOW);
  const to = Math.min(text.length, end + CONTEXT_WINDOW);
  const window = foldGeneral(`${text.slice(from, start)} ${text.slice(end, to)}`);
  for (const word of words) {
    const folded = foldGeneral(word).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const tail = word.length <= 4 ? '(?![\\p{L}\\p{N}])' : '';
    if (new RegExp(`(?<![\\p{L}\\p{N}])${folded}${tail}`, 'u').test(window)) return word;
  }
  return null;
}

/** Apply the fixed context boost, capped below 1. */
function applyContextBoost(base, matched) {
  if (!matched) return base;
  return Math.min(0.99, base + 0.35);
}

/**
 * Combine N independent detectors' opinions of the SAME thing:
 * 1 - Prod(1 - c_i). Two weak-but-independent signals (0.4 and 0.5) compound
 * into a stronger one (0.7) without either alone clearing a 0.5 threshold.
 */
function noisyOr(scores) {
  if (scores.length === 0) return 0;
  let survival = 1;
  for (const raw of scores) {
    const s = Math.min(0.999, Math.max(0, raw));
    survival *= 1 - s;
  }
  return 1 - survival;
}

module.exports = {
  trimEntitySpan, CONTEXT_WINDOW, foldGeneral, findContextWord, findBoundedContextWord, applyContextBoost, noisyOr };
