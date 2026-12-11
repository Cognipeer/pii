/**
 * Spelled-number scanner for the front (regex) tier. The Python port is
 * `cognipeer_pii/spelled_digits.py` -- keep the two in sync. The words, the
 * gate table, the guards and the tier constants are one shared file,
 * `data/spelled_numbers.json`, which both ports load.
 *
 * Measured on the CC0 Turkish PII masking benchmark: call-centre / speech-to-
 * text style records spell numbers out as words --
 * "tc sıfır sekiz iki beş üç dört beş dokuz yedi altı dokuz",
 * "kimlik numaram altmış yedi elli dört ...", "IBAN TR sekiz bir bir ... ...",
 * even ALL-CAPS "KART NO ÜÇ BİR DOKUZ SIFIR" -- and no regex can see any of it.
 *
 * The scanner finds a run of number tokens (units, tens words, `yüz` groups,
 * English words, literal numerals), reconstructs the digit string it spells,
 * and decides in tiers, with the trigger phrase to its left (the GATE) naming
 * the type:
 *
 *  - A  the validator passes (TCKN checksum, Luhn, IBAN mod-97, VKN checksum,
 *       Turkish phone shape). Gated or not; today's confidence.
 *  - B  gated, canonical length, the validator fails: confidence 0.6,
 *       evidence `spelled digits` + `unverified`.
 *  - C  gated, wrong length, at least 8 digits: the gate's category,
 *       confidence 0.45, evidence `spelled digits` + `length mismatch`.
 *  - D  `TR` marker, at least 10 digits and a truncation marker (`...`):
 *       `iban`, confidence 0.5, evidence `spelled digits` + `truncated`.
 * An ungated run is never accepted without a validator pass.
 *
 * Deliberately front-tier (L1) only -- see `detector.js`. Every candidate's
 * evidence STARTS with `'spelled digits'`, which `detectAsync`'s
 * `'pattern+ner-verified'` branch uses to skip the CNN judge: the model was
 * never trained on spelled-out numbers.
 *
 * Folding is one explicit 1:1 ASCII fold (see FOLD); `toLowerCase()` is never
 * called on content. Tokens use the same explicit character class in both
 * ports, never `\w` / `\p{L}`, so Python and JS agree.
 */

'use strict';

const fs = require('fs');
const path = require('path');
const { findContextWord } = require('./confidence');
const {
  validateTcKimlik, validateLuhn, validatePhone, validateVkn, validateIban, validateIbanMod97,
} = require('./categories');
const { CONTEXT_WORDS, dataDir } = require('./contextWords');

const TABLE = JSON.parse(fs.readFileSync(path.join(dataDir(), 'spelled_numbers.json'), 'utf-8'));

const LIMITS = TABLE.limits;
const TIERS = TABLE.tiers;
const RUN_SEPS = new Set(TABLE.separators.run);
const GATE_SEPS = new Set(TABLE.separators.gate);
const WS = ' \t\n\r\f\u000b ';
const W = TABLE.words;
// Maps, not plain objects: a token like "constructor" must not hit a prototype member.
const TR_UNIT = new Map(Object.entries(W.tr_unit));
const TR_TENS = new Map(Object.entries(W.tr_tens));
const TR_HUNDRED = new Set(W.tr_hundred);
const THOUSAND = new Set(W.thousand);
const EN_UNIT = new Map(Object.entries(W.en_unit));
const EN_TEEN = new Map(Object.entries(W.en_teen));
const EN_TENS = new Map(Object.entries(W.en_tens));
const EN_REPEAT = new Map(Object.entries(W.en_repeat));
const WEAK_ANCHORS = new Set(TABLE.weak_anchors);
const RAW_COLLISIONS = new Map(Object.entries(TABLE.raw_collisions));
const GUARD_WORDS = new Set(TABLE.guards.words);
const GUARD_SYMBOLS = new Set(TABLE.guards.symbols);

const GATE_WINDOW = LIMITS.gate_window;
const MAX_FILLERS = LIMITS.gate_max_filler_words;
const SUFFIX_MIN_WORD = LIMITS.gate_suffix_min_word_letters;
const SUFFIX_MAX = LIMITS.gate_suffix_max_letters;

// Gate table: [type, trigger words] for every trigger; the words of a trigger
// are joined by one run of whitespace in the text.
const GATES = [];
for (const [gtype, trigs] of Object.entries(TABLE.gates)) {
  for (const trig of trigs) GATES.push([gtype, trig.split(' ')]);
}

// Token class: Turkish and ASCII letters plus U+0307 (a decomposed dotted
// capital I), or a run of ASCII digits. Identical in the Python port.
const TOKEN_LETTERS = 'A-Za-zÇĞİÖŞÜçğıöşü̇';
const TOKEN_RE = new RegExp(`[${TOKEN_LETTERS}]+|[0-9]+`, 'g');
const ALNUM_EXTRA = 'ÇĞİÖŞÜçğıöşü̇';

// The one explicit 1:1 fold, the table of `categories.js`'s `foldTrAscii`;
// A-Z lower-case by ASCII arithmetic, everything else is unchanged.
const FOLD = new Map(Object.entries({
  'İ': 'i', I: 'i', 'ı': 'i', i: 'i', 'Ş': 's', 'ş': 's', 'Ğ': 'g', 'ğ': 'g',
  'Ü': 'u', 'ü': 'u', 'Ö': 'o', 'ö': 'o', 'Ç': 'c', 'ç': 'c',
}));
const COMBINING_DOT = '̇';

/** ASCII fold of text. U+0307 (a combining dot from a decomposed İ) is
 * dropped, so the decomposed and the precomposed capital fold alike. */
function fold(s) {
  let out = '';
  for (let k = 0; k < s.length; k++) {
    const ch = s[k];
    if (ch === COMBINING_DOT) continue;
    const mapped = FOLD.get(ch);
    if (mapped !== undefined) out += mapped;
    else if (ch >= 'A' && ch <= 'Z') out += String.fromCharCode(ch.charCodeAt(0) + 32);
    else out += ch;
  }
  return out;
}

function isDigit(ch) { return ch >= '0' && ch <= '9'; }
/** A letter of the token class (ASCII + Turkish + U+0307). */
function isLetter(ch) { return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ALNUM_EXTRA.includes(ch); }
function isAlnum(ch) { return isDigit(ch) || isLetter(ch); }
function isFoldLetter(ch) { return ch >= 'a' && ch <= 'z'; }

// ── tokens ──────────────────────────────────────────────────────────────

/** `[kind, value, lang]` of a number word, or null. Table keys are ASCII. */
function classify(raw, folded) {
  const collisions = RAW_COLLISIONS.get(folded);
  if (collisions && collisions.some((c) => raw.includes(c))) return null; // Turkish "ön" (front) is not "on"
  if (TR_UNIT.has(folded)) return ['U', TR_UNIT.get(folded), 'tr'];
  if (TR_TENS.has(folded)) return ['T', TR_TENS.get(folded), 'tr'];
  if (TR_HUNDRED.has(folded)) return ['H', 100, 'tr'];
  if (THOUSAND.has(folded)) return ['K', 1000, 'tr'];
  if (EN_UNIT.has(folded)) return ['U', EN_UNIT.get(folded), 'en'];
  if (EN_TEEN.has(folded)) return ['N', EN_TEEN.get(folded), 'en'];
  if (EN_TENS.has(folded)) return ['T', EN_TENS.get(folded), 'en'];
  if (EN_REPEAT.has(folded)) return ['R', EN_REPEAT.get(folded), 'en'];
  return null;
}

/** kind: 'D' numeral, 'U' unit, 'T' tens, 'N' English teen, 'H' yuz, 'K' bin,
 * 'R' double/triple, null for any other word. */
function tokenize(text) {
  const tokens = [];
  TOKEN_RE.lastIndex = 0;
  let m;
  while ((m = TOKEN_RE.exec(text)) !== null) {
    const raw = m[0];
    const start = m.index;
    const end = start + raw.length;
    if (isDigit(raw[0])) {
      tokens.push({ start, end, raw, folded: raw, kind: 'D', value: raw, lang: null });
      continue;
    }
    const folded = fold(raw);
    const hit = classify(raw, folded);
    if (hit) tokens.push({ start, end, raw, folded, kind: hit[0], value: hit[1], lang: hit[2] });
    else tokens.push({ start, end, raw, folded, kind: null, value: null, lang: null });
  }
  return tokens;
}

function gapIs(text, a, b, seps) {
  for (let i = a; i < b; i++) if (!seps.has(text[i])) return false;
  return true;
}

/** Maximal runs of number tokens (token index ranges, inclusive) joined by
 * whitespace, commas or hyphens only: a full stop or any other punctuation
 * ends one. */
function findRuns(text, tokens) {
  const runs = [];
  const n = tokens.length;
  let i = 0;
  while (i < n) {
    if (tokens[i].kind === null) { i += 1; continue; }
    let j = i;
    while (j + 1 < n && tokens[j + 1].kind !== null && gapIs(text, tokens[j].end, tokens[j + 1].start, RUN_SEPS)) j += 1;
    runs.push([i, j]);
    i = j + 1;
  }
  return runs;
}

// ── digit groups ────────────────────────────────────────────────────────

/** The digit groups a run spells, or null when it cannot be read.
 *
 * A unit is one digit (`sıfır` is always `0`); a tens word followed by a unit
 * 1-9 is one 2-digit group (`yirmi beş` = 25), alone it is T0 (`kırk` = 40);
 * an English teen is its two digits; `double`/`triple` repeat the next unit;
 * `[1-9] yüz [tens] [unit]` is a 3-digit group; a numeral token is itself.
 * The result is the concatenation of the groups, with no cardinal arithmetic
 * across them. */
function parseGroups(run) {
  const out = [];
  const n = run.length;
  let i = 0;
  const unitNonzero = (k) => k < n && run[k].kind === 'U' && run[k].value > 0;
  while (i < n) {
    const t = run[i];
    const k = t.kind;
    if (k === 'D') {
      out.push(t.value);
      i += 1;
    } else if (k === 'U' && t.value > 0 && i + 1 < n && run[i + 1].kind === 'H') {
      let val = t.value * 100;
      i += 2;
      if (i < n && run[i].kind === 'T') { val += run[i].value; i += 1; }
      if (unitNonzero(i)) { val += run[i].value; i += 1; }
      out.push(String(val));
    } else if (k === 'H') {
      let val = 100;
      i += 1;
      if (i < n && run[i].kind === 'T') { val += run[i].value; i += 1; }
      if (unitNonzero(i)) { val += run[i].value; i += 1; }
      out.push(String(val));
    } else if (k === 'R') {
      if (i + 1 < n && run[i + 1].kind === 'U') {
        out.push(String(run[i + 1].value).repeat(t.value));
        i += 2;
      } else {
        return null;
      }
    } else if (k === 'T') {
      if (unitNonzero(i + 1)) { out.push(String(t.value + run[i + 1].value)); i += 2; }
      else { out.push(String(t.value)); i += 1; }
    } else if (k === 'K') {
      return null;
    } else { // U, N
      out.push(String(t.value));
      i += 1;
    }
  }
  return out;
}

/** Counting out loud or a placeholder: at least four groups that are all equal
 * or all step by +1 or all by -1 ("bir iki üç dört ..."). A run of single digits
 * may wrap around ("... sekiz dokuz sıfır"): the step is then taken modulo 10. */
function isProgression(groups) {
  if (groups.length < LIMITS.progression_min_groups) return false;
  const nums = [];
  for (const g of groups) {
    if (g.length > 9) return false;
    nums.push(parseInt(g, 10));
  }
  if (nums.every((x) => x === nums[0])) return true;
  const single = groups.every((g) => g.length === 1);
  const mod = (n) => ((n % 10) + 10) % 10;
  let asc = true;
  let desc = true;
  for (let i = 0; i < nums.length - 1; i++) {
    const up = nums[i + 1] - nums[i];
    const down = nums[i] - nums[i + 1];
    if ((single ? mod(up) : up) !== 1) asc = false;
    if ((single ? mod(down) : down) !== 1) desc = false;
  }
  return asc || desc;
}

/** Times and years read out as two-digit groups: at least four groups, an even
 * number of them, every one of two digits, and each pair either two values up to
 * 59 (hour and minute: "on dört otuz" = 14:30, "twelve thirty fifteen forty
 * five"; or minutes and seconds) or a year ("twenty twenty six" = 20 26,
 * "nineteen eighty five" = 19 85). Nobody spells an identifier like that, and a
 * validator that passes on such a run is chance. */
function isClockOrYear(groups) {
  if (groups.length < LIMITS.progression_min_groups || groups.length % 2 !== 0 || groups.some((g) => g.length !== 2)) return false;
  const nums = groups.map((g) => parseInt(g, 10));
  for (let i = 0; i < nums.length; i += 2) {
    const small = nums[i] <= LIMITS.clock_max_group && nums[i + 1] <= LIMITS.clock_max_group;
    if (!small && !LIMITS.year_first_groups.includes(nums[i])) return false;
  }
  return true;
}

// ── gate ────────────────────────────────────────────────────────────────

/** After a trigger: only separators and at most two filler words made of
 * letters. Anything else (a digit, `.`, `;`, `!`, `?`) breaks it. */
function restIsFillers(w, q) {
  const n = w.length;
  let fillers = 0;
  let i = q;
  while (i < n) {
    const c = w[i];
    if (GATE_SEPS.has(c)) {
      i += 1;
    } else if (isFoldLetter(c)) {
      while (i < n && isFoldLetter(w[i])) i += 1;
      fillers += 1;
      if (fillers > MAX_FILLERS) return false;
    } else {
      return false;
    }
  }
  return true;
}

/** The trigger phrase left of `pos` that names the identifier type, or null:
 * a trigger, then at most two filler words and separators only, in a
 * 44-character window. The trigger nearest the run wins (a longer one on a
 * tie), so "vergi kimlik no" is a VKN gate, not a TCKN one. A word of four or
 * more letters may take a suffix of up to four letters (kartım, ibanım). */
function findGate(text, pos) {
  const lo = Math.max(0, pos - GATE_WINDOW);
  const w = fold(text.slice(lo, pos));
  const n = w.length;
  let best = null; // [end, start, type, trigger]
  for (const [gtype, words] of GATES) {
    const first = words[0];
    let p = w.indexOf(first);
    while (p !== -1) {
      let leftOk;
      if (p > 0) leftOk = !isAlnum(w[p - 1]);
      else leftOk = lo === 0 || !isAlnum(text[lo - 1]);
      if (leftOk) {
        let q = p;
        let ok = true;
        for (let wi = 0; wi < words.length; wi++) {
          const word = words[wi];
          if (wi > 0) {
            const s = q;
            while (q < n && WS.includes(w[q])) q += 1;
            if (q === s) { ok = false; break; }
          }
          if (!w.startsWith(word, q)) { ok = false; break; }
          q += word.length;
        }
        if (ok) {
          let letters = 0;
          for (const c of words[words.length - 1]) if (isFoldLetter(c)) letters += 1;
          if (letters >= SUFFIX_MIN_WORD) {
            let k = 0;
            while (k < SUFFIX_MAX && q < n && isFoldLetter(w[q])) { q += 1; k += 1; }
          }
          if ((q >= n || !isAlnum(w[q])) && restIsFillers(w, q)) {
            if (best === null || q > best[0] || (q === best[0] && p < best[1])) best = [q, p, gtype, words.join(' ')];
          }
        }
      }
      p = w.indexOf(first, p + 1);
    }
  }
  return best === null ? null : { type: best[2], trigger: best[3] };
}

// ── guards ──────────────────────────────────────────────────────────────

/** A run directly followed or preceded by an age, money, time, year, floor or
 * flat word (or a currency symbol), or by a product name, is a quantity. */
function neighborBlocked(text, start, end, checkPrev, checkNext) {
  const n = text.length;
  if (checkNext) {
    let i = end;
    while (i < n && GATE_SEPS.has(text[i])) i += 1;
    if (i < n) {
      if (GUARD_SYMBOLS.has(text[i])) return true;
      if (isLetter(text[i])) {
        let j = i;
        while (j < n && isLetter(text[j])) j += 1;
        if (GUARD_WORDS.has(fold(text.slice(i, j)))) return true;
      }
    }
  }
  if (checkPrev) {
    let i = start;
    while (i > 0 && GATE_SEPS.has(text[i - 1])) i -= 1;
    if (i > 0) {
      if (GUARD_SYMBOLS.has(text[i - 1])) return true;
      if (isLetter(text[i - 1])) {
        let j = i;
        while (j > 0 && isLetter(text[j - 1])) j -= 1;
        if (GUARD_WORDS.has(fold(text.slice(j, i)))) return true;
      }
    }
  }
  return false;
}

/** `...` (two or more dots), `…`, `**` or `xx` within the six characters
 * after the run, after at most one whitespace character. */
function truncationFollows(text, end) {
  const limit = Math.min(text.length, end + LIMITS.truncation_lookahead);
  let i = end;
  if (i < limit && WS.includes(text[i])) i += 1;
  if (i >= limit) return false;
  const c = text[i];
  if (c === '…') return true;
  if (i + 1 >= limit) return false;
  const d = text[i + 1];
  if (c === '.' && d === '.') return true;
  if (c === '*' && d === '*') return true;
  return (c === 'x' || c === 'X') && (d === 'x' || d === 'X');
}

// ── phone ───────────────────────────────────────────────────────────────

const PHONE_SHAPE_RE = /^(?:0|90|0090)[2-5][0-9]{9}$/;
const PHONE_WORDS = [...new Set([...(CONTEXT_WORDS.tr_phone || []), ...(CONTEXT_WORDS.phone || [])])];

/** A phone has no checksum, and Turkish prose counts out loud. Without a gate
 * a spelled run is a phone only in a Turkish national shape WITH its prefix
 * (0, 90 or 0090, then a 2-5 area or mobile code and nine digits) or next to
 * a phone keyword. */
function plausibleUngatedPhone(text, start, end, digits) {
  if (PHONE_SHAPE_RE.test(digits)) return true;
  return Boolean(findContextWord(text, start, end, PHONE_WORDS));
}

// ── pre-check ───────────────────────────────────────────────────────────
//
// The scanner runs on every text, and almost no text holds a spelled number.
// `mayHoldRun` answers "could this text hold a run the scanner can turn into a
// finding?" without tokenizing. It may say yes for a text that yields nothing;
// it must never say no for one that does (a differential test checks that).
//
// A run the scanner looks at has at least `min_number_words` (2) number words
// (non-numeral tokens), and its tokens are consecutive: between two
// neighbouring words there are only run separators and numeral tokens. So the
// text must hold a number word, then only separators and digits, then another
// number word. That is all this tests (the weak anchors, `bin` and the other
// run rules are left to the scanner: dropping them keeps it simple and only
// costs a scan, never a finding).
//
// Why it never says no wrongly: after the fold (every token letter becomes
// `a-z`, U+0307 is dropped, nothing else becomes `a-z`) a whole token is a
// maximal `[a-z]` run, so the pair of real tokens matches the pattern: the
// first word is followed by a non-letter (`(?![a-z])`), the second is started
// by the separator / digit / non-letter before it and ended the same way. The
// first word has no left bound on purpose (a lookbehind slows the regex
// engine's search for a possible first letter): a word that ends another word
// ("telefon bir") is a false yes, which costs one scan. A text with fewer than
// two words cannot match. The word lists and the separators are the shared
// table's; with `min_number_words` below 2 the check is off.

/** One regex source for `words` as a prefix tree (fast to run). */
function trieRegex(words) {
  const root = new Map();
  for (const word of words) {
    let node = root;
    for (const ch of word) {
      if (!node.has(ch)) node.set(ch, new Map());
      node = node.get(ch);
    }
    node.set('', new Map());
  }
  const emit = (node) => {
    const branches = [...node.keys()].filter((ch) => ch !== '').sort()
      .map((ch) => ch + emit(node.get(ch)));
    const body = branches.length === 1 ? branches[0] : `(?:${branches.join('|')})`;
    if (node.has('')) return branches.length ? `(?:${body})?` : '';
    return body;
  };
  return `(?:${emit(root)})`;
}

function buildPrecheck() {
  const allWords = [...new Set([
    ...TR_UNIT.keys(), ...TR_TENS.keys(), ...TR_HUNDRED, ...THOUSAND,
    ...EN_UNIT.keys(), ...EN_TEEN.keys(), ...EN_TENS.keys(), ...EN_REPEAT.keys(),
  ])].sort();
  if (!allWords.every((w) => /^[a-z]+$/.test(w))) throw new Error('spelled_numbers.json: a number word is not a-z');
  const gap = `[${[...RUN_SEPS].map((c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, '0')}`).join('')}0-9]*`;
  const word = `${trieRegex(allWords)}(?![a-z])`;
  // The `i` flag (without `u`) makes `a-z` match `A-Z` only: in that mode a
  // non-ASCII character never matches an ASCII letter (the Kelvin sign is not
  // `k`, the dotless i is not `i`), unlike `toLowerCase()`, which is not exact
  // outside ASCII.
  return new RegExp(word + gap + word, 'i');
}

const PRECHECK_RE = buildPrecheck();
const PAIR_RULE = LIMITS.min_number_words >= 2;
// The fold of `fold` for a whole text, as a few `replace` calls on the
// non-ASCII letters (one regex a target letter) and U+0307 (dropped). Case is
// left to the `i` flag of the regex; every other character stays as it is.
const FOLD_REPLACE = (() => {
  const byTarget = new Map();
  for (const [k, v] of FOLD) if (k.charCodeAt(0) > 127) byTarget.set(v, (byTarget.get(v) || '') + k);
  return [...byTarget].map(([v, chars]) => [new RegExp(`[${chars}]`, 'g'), v])
    .concat([[new RegExp(COMBINING_DOT, 'g'), '']]);
})();
const NON_ASCII_RE = /[^\u0000-\u007f]/;

/** `fold` of a whole text up to the case of ASCII letters (see above). */
function foldText(text) {
  if (!NON_ASCII_RE.test(text)) return text;
  let s = text;
  for (const [re, to] of FOLD_REPLACE) s = s.replace(re, to);
  return s;
}

/** False only when `text` cannot hold a run the scanner would look at (see the
 * block comment above). */
function mayHoldRun(text) {
  if (!PAIR_RULE) return true;
  return PRECHECK_RE.test(foldText(text));
}

// ── the scanner ─────────────────────────────────────────────────────────

const RELEVANT = ['tc_kimlik', 'creditCard', 'tr_phone', 'phone', 'tr_iban', 'iban', 'tr_vkn'];

/** The standalone token `TR` (or `Tr`); a lower-case `tr` only after an `iban`
 * trigger, since "tr" alone is also a word. */
function isTrMarker(tok, ibanGated) {
  return tok.raw === 'TR' || tok.raw === 'Tr' || (ibanGated && tok.folded === 'tr');
}

/**
 * `activeCategoryIds` is the Set of category ids enabled for this scan
 * (`detector.js` derives it from the same `pickActiveBuiltins(config)` result
 * it already computed) -- a category disabled in config, or filtered out by
 * `languages`, must not get a spelled-digit finding either.
 *
 * Returns candidates `{ categoryId, value, start, end }` plus, for tiers B-D,
 * `confidence` and `evidence`; a tier A candidate has neither and the caller
 * uses the category's own score and `['spelled digits']`. VKN tier A carries
 * `contextBoost: true` (the category's base score is only meaningful next to a
 * context word, and the gate is one). Sorted by `(start, end, categoryId)`,
 * duplicates removed.
 */
function findSpelledDigitCandidates(text, activeCategoryIds) {
  if (!text) return [];
  if (!RELEVANT.some((id) => activeCategoryIds.has(id))) return [];
  if (!mayHoldRun(text)) return [];
  return scan(text, activeCategoryIds);
}

/** The scan itself, without the pre-check. The differential test calls it
 * directly; `findSpelledDigitCandidates` is its only other caller. */
function scan(text, activeCategoryIds) {
  const tokens = tokenize(text);
  const out = [];
  const seen = new Set();

  const emit = (categoryId, start, end, confidence, evidence, boost) => {
    if (!activeCategoryIds.has(categoryId)) return;
    const key = `${start}:${end}:${categoryId}`;
    if (seen.has(key)) return;
    seen.add(key);
    const cand = { categoryId, value: text.slice(start, end), start, end };
    if (confidence !== undefined) { cand.confidence = confidence; cand.evidence = [...evidence]; }
    if (boost) cand.contextBoost = true;
    out.push(cand);
  };

  const unverified = TIERS.unverified;
  const mismatch = TIERS.length_mismatch;
  const truncated = TIERS.truncated;
  const tierCMin = LIMITS.min_digits_gated_tier_c;
  const tierCMax = LIMITS.max_digits_gated_tier_c;

  for (const [a, b] of findRuns(text, tokens)) {
    const run = tokens.slice(a, b + 1);
    const words = run.filter((t) => t.kind !== 'D');
    if (words.length < LIMITS.min_number_words || run.length > LIMITS.max_run_tokens) continue;
    if (words.some((t) => t.kind === 'K')) continue; // bin: a cardinal number, not an identifier
    const langs = new Set(words.map((t) => t.lang));
    if (langs.size > 1) continue; // Turkish and English words never form one number
    const lang = [...langs][0];
    if (words.every((t) => WEAK_ANCHORS.has(t.folded))) continue; // on / oh / one cannot anchor a run
    const groups = parseGroups(run);
    if (groups === null) continue;
    const digits = groups.join('');
    const nDigits = digits.length;
    const nGroups = groups.length;
    const runStart = run[0].start;
    const runEnd = run[run.length - 1].end;
    const hasHundred = run.some((t) => t.kind === 'H');
    const clock = isClockOrYear(groups);
    const counting = isProgression(groups);
    const progression = counting || clock;

    const gate = findGate(text, runStart);

    // ── a TR marker: the IBAN tiers ──
    if (a > 0 && !progression) {
      const prev = tokens[a - 1];
      if (prev.kind === null && gapIs(text, prev.end, runStart, RUN_SEPS)) {
        const gateTr = findGate(text, prev.start);
        const ibanGated = Boolean(gateTr && gateTr.type === 'IBAN');
        if (isTrMarker(prev, ibanGated)) {
          const spanStart = prev.start;
          if (validateIban(`TR${digits}`)) {
            if (gateTr || !neighborBlocked(text, spanStart, runEnd, true, true)) {
              emit(nDigits === 24 ? 'tr_iban' : 'iban', spanStart, runEnd);
              continue;
            }
          } else if (nDigits === 24 && ibanGated) {
            if (!neighborBlocked(text, spanStart, runEnd, false, true)) {
              emit('tr_iban', spanStart, runEnd, unverified.confidence, unverified.evidence);
              continue;
            }
          } else if (nDigits >= LIMITS.min_digits_truncated_iban && nDigits !== 24 && truncationFollows(text, runEnd)) {
            if (!neighborBlocked(text, spanStart, runEnd, !gateTr, true)) {
              emit('iban', spanStart, runEnd, truncated.confidence, truncated.evidence);
              continue;
            }
          } else if (ibanGated && nDigits >= tierCMin && nDigits <= tierCMax && nDigits !== 24) {
            if (!neighborBlocked(text, spanStart, runEnd, false, true)) {
              emit('iban', spanStart, runEnd, mismatch.confidence, mismatch.evidence);
              continue;
            }
          }
        }
      }
    }

    // ── gated: the trigger names the type ──
    if (gate) {
      const gtype = gate.type;
      if (gtype === 'PHONE') {
        // a phone is validated by its digit count; a counted-out number after
        // "tel" stays a finding, as it always was. A list of times or years is
        // not a number.
        if (!clock && validatePhone(digits)) emit(lang === 'tr' ? 'tr_phone' : 'phone', runStart, runEnd);
        continue;
      }
      if (counting) continue;
      let category;
      let canonical;
      let tierA;
      if (gtype === 'TCKN') {
        if (lang !== 'tr') continue;
        category = 'tc_kimlik';
        canonical = nDigits === 11;
        tierA = canonical && validateTcKimlik(digits);
      } else if (gtype === 'CARD') {
        category = 'creditCard';
        canonical = nDigits >= 13 && nDigits <= 19;
        tierA = canonical && validateLuhn(digits);
      } else if (gtype === 'VKN') {
        category = 'tr_vkn';
        canonical = nDigits === 10;
        tierA = canonical && validateVkn(digits);
      } else { // IBAN with no TR marker, or one that did not qualify
        canonical = nDigits === 24;
        category = canonical ? 'tr_iban' : 'iban';
        tierA = canonical && validateIbanMod97(`TR${digits}`);
      }
      if (tierA) emit(category, runStart, runEnd, undefined, undefined, category === 'tr_vkn');
      else if (clock) continue; // times or years: no unverified tier for them
      else if (neighborBlocked(text, runStart, runEnd, false, true)) continue;
      else if (canonical) emit(category, runStart, runEnd, unverified.confidence, unverified.evidence);
      else if (nDigits >= tierCMin && nDigits <= tierCMax) emit(category, runStart, runEnd, mismatch.confidence, mismatch.evidence);
      continue;
    }

    // ── ungated: a validator must pass ──
    if (progression || hasHundred) continue;
    if (neighborBlocked(text, runStart, runEnd, true, true)) continue;
    if (lang === 'tr' && nDigits === 11 && nGroups >= LIMITS.min_groups_ungated_tckn && validateTcKimlik(digits)) {
      emit('tc_kimlik', runStart, runEnd);
    }
    if (nDigits >= 13 && nDigits <= 19 && nGroups >= LIMITS.min_groups_ungated_card && validateLuhn(digits)) {
      emit('creditCard', runStart, runEnd);
    }
    if (nDigits >= 7 && nDigits <= 15 && nGroups >= LIMITS.min_groups_ungated_phone && validatePhone(digits)
        && plausibleUngatedPhone(text, runStart, runEnd, digits)) {
      emit(lang === 'tr' ? 'tr_phone' : 'phone', runStart, runEnd);
    }
  }

  out.sort((x, y) => (x.start - y.start) || (x.end - y.end)
    || (x.categoryId < y.categoryId ? -1 : x.categoryId > y.categoryId ? 1 : 0));
  return out;
}

// ── fusion helper (B5) ──────────────────────────────────────────────────

/** True when `text` is made only of number words (no numeral, no other word).
 * A CNN or gazetteer PERSON/ORG/LOC span like that ("Elli", "Yüz Bin") must
 * never beat or split a spelled-number finding. */
function isNumberWordsOnly(text) {
  let seen = false;
  for (const tok of tokenize(text)) {
    if (tok.kind === null || tok.kind === 'D') return false;
    seen = true;
  }
  return seen;
}

// `scan`, `mayHoldRun`, `foldText` and `fold` are exported for the pre-check's differential test only.
module.exports = { findSpelledDigitCandidates, isNumberWordsOnly, scan, mayHoldRun, foldText, fold };
