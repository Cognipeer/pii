/**
 * L2 -- the dictionary / gazetteer pass. Produces `person` / `organization`
 * / `location` candidates for text a regex cannot see at all: a name, a
 * company, a district has no fixed shape a pattern can anchor on.
 *
 * ── WORD SEGMENTATION: A DELIBERATE OWN TOKENIZER, NOT Intl.Segmenter ────
 * An earlier version of this logic (in the console app this package was
 * extracted from) used `Intl.Segmenter`. Two things ruled it out here:
 *   1. It is JS-only -- there is no equivalent built into Python, and the
 *      closest thing (ICU bindings, or the third-party `regex` package) is
 *      an extra dependency this package deliberately avoids, and would not
 *      guarantee identical output to Node's ICU version anyway.
 *   2. Its behaviour was already inconsistent in ways that mattered: it
 *      sometimes folds a Turkish possessive suffix into its word
 *      ("Yılmaz'ın" as ONE segment) and sometimes doesn't ("12'de" splits
 *      into "12", "'", "de") -- there is no single rule to write around that
 *      isn't just "define our own tokenizer instead".
 * `WORD_RE` below is that tokenizer: a run of Unicode letters/digits,
 * optionally followed by an apostrophe + letters (a Turkish possessive/case
 * suffix). It is intentionally simple, defined ONCE here and ported
 * unchanged to `cognipeer_pii/dictionary.py` -- this is what makes the two
 * language ports byte-for-byte comparable instead of each inheriting its
 * platform's own Unicode quirks. See `tests/parity/` for the fixtures that
 * check this.
 *
 * ── WHY SEGMENT+SET, NOT A FLAT AHO-CORASICK SCAN ─────────────────────────
 * Aho-Corasick (`ahoCorasick.js`) is used below for `scanCustomPhrases`
 * (arbitrary, uncontrolled-length phrases) but NOT for the built-in
 * gazetteer, for one reason: whether "Ahmet Yılmaz" is a person is a
 * SEQUENCE question (title? first name? surname? in what order) that needs
 * segment-level adjacency reasoning regardless of how the individual-word
 * lookup is implemented. A flat substring automaton returns "these bytes
 * matched" and none of that grammar.
 */

'use strict';

const { trimEntitySpan } = require('./confidence');

const fs = require('fs');
const path = require('path');
const { AhoCorasick, isWordBoundaryMatch, resolveAcOverlaps } = require('./ahoCorasick');
const { foldExact } = require('./confidence');

// Prefer the copy vendored inside the installed package; fall back to the
// repository's shared `data/` when running from a source checkout. Without the
// first branch an installed package throws ENOENT on require -- there is no
// repo root next to node_modules. The packaged copy is vendored from the
// shared source as a build step; keep both in sync if you edit the source
// data.
function dataDir() {
  const packaged = path.join(__dirname, '..', 'data');
  if (fs.existsSync(packaged)) return packaged;
  return path.join(__dirname, '..', '..', '..', 'data');
}

const GAZETTEER = JSON.parse(fs.readFileSync(path.join(dataDir(), 'gazetteer', 'tr.json'), 'utf-8'));

const fold = (s) => s.toLocaleLowerCase('tr');

function toSet(list) {
  return new Set(list.map(fold));
}

const FIRST_NAMES = toSet(GAZETTEER.firstNames);
const SURNAMES = toSet(GAZETTEER.surnames);
const PROVINCES = toSet(GAZETTEER.provinces);
const DISTRICTS = toSet(GAZETTEER.districtsSeed);
const normalizeMultiWord = (s) => fold(s).replace(/\s+/g, ' ').trim().replace(/\.+$/, '');
const TITLES = new Set(GAZETTEER.titles.map(normalizeMultiWord));
const SUFFIX_TITLES = toSet(GAZETTEER.nameSuffixTitles);

/**
 * Org suffixes are matched against the RAW TEXT by regex lookahead
 * (`matchOrgSuffixAt` below), not via the word-segment Set every other
 * dictionary lookup uses. Found while building this: the custom `WORD_RE`
 * tokenizer (see file header) splits "A.Ş." into TWO one-letter segments,
 * "A" and "Ş" -- neither alone matches the suffix Set, so an org suffix
 * containing an internal dot was silently never detected. A raw-text regex
 * (with internal dots and whitespace made optional/flexible) sidesteps
 * word segmentation for this one case entirely.
 */
function escapeRegExp(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}
function toFlexiblePattern(suffix) {
  return escapeRegExp(suffix).replace(/\\\./g, '\\.?').replace(/\s+/g, '\\s*');
}
const ORG_SUFFIX_RE = new RegExp(
  `^(?:${GAZETTEER.orgSuffixes.map((s) => toFlexiblePattern(fold(s))).sort((a, b) => b.length - a.length).join('|')})`,
);

/**
 * Does a known org suffix start at raw-text offset `pos` (after skipping
 * whitespace)? Matches against a TURKISH-LOCALE-FOLDED copy of the tail --
 * `fold()` is char-length-preserving for every letter this data uses, so
 * the match length in the folded string is exactly the span length in the
 * original text.
 */
function matchOrgSuffixAt(text, pos) {
  let p = pos;
  while (p < text.length && /\s/.test(text[p])) p += 1;
  const m = ORG_SUFFIX_RE.exec(fold(text.slice(p)));
  if (!m) return null;
  return { end: p + m[0].length };
}

const SORTED_SUFFIXES = [...GAZETTEER.nameSuffixes].sort((a, b) => b.length - a.length);

/** Strip a trailing Turkish possessive/case suffix, apostrophe form only (bare-suffix stripping is too ambiguous with a seed-sized dictionary). */
function stripSuffix(word) {
  for (const suf of SORTED_SUFFIXES) {
    if (!suf.startsWith("'")) continue;
    if (word.length > suf.length && word.endsWith(suf)) return word.slice(0, -suf.length);
  }
  return word;
}

function isCapitalized(s) {
  return /^\p{Lu}/u.test(s);
}

/** A run of letters/digits, optionally + apostrophe + letters. See file header. */
const WORD_RE = /[\p{L}\p{N}]+(?:['’][\p{L}]+)?/gu;

function segmentWords(text) {
  const out = [];
  let m;
  WORD_RE.lastIndex = 0;
  while ((m = WORD_RE.exec(text)) !== null) {
    const segment = m[0];
    if (/^[\p{N}]+$/u.test(segment)) continue; // digit-only "words" (dates, amounts) can never be a name/place/org
    out.push({
      text: segment,
      start: m.index,
      end: m.index + segment.length,
      key: stripSuffix(fold(segment)),
      capitalized: isCapitalized(segment),
    });
  }
  return out;
}

/** Two word segments are "adjacent" if only whitespace separates them -- a comma or newline between them means two different mentions. */
function adjacent(text, a, b) {
  return /^\s*$/.test(text.slice(a.end, b.start));
}

const EV = (s) => [s];

function scanPersonsAndOrgs(text, words) {
  // In ALL-CAPS text every token is capitalised, so "is capitalised" carries
  // no information and the half-known-name rule below degenerates into
  // swallowing whatever word sits next to a known one -- measured as
  // "İMAR BAŞVURUSUNDA TOPRAK" for the name TOPRAK.
  const ALL_CAPS_TEXT = !/\p{Ll}/u.test(text);
  const out = [];
  let i = 0;
  while (i < words.length) {
    const w = words[i];
    const isTitle = TITLES.has(w.key) || TITLES.has(normalizeMultiWord(w.text));
    const isFirst = FIRST_NAMES.has(w.key);
    const isSurname = SURNAMES.has(w.key);

    if (isTitle) {
      const n1 = words[i + 1];
      if (n1 && adjacent(text, w, n1) && FIRST_NAMES.has(n1.key)) {
        const n2 = words[i + 2];
        if (n2 && adjacent(text, n1, n2) && SURNAMES.has(n2.key)) {
          out.push({ category: 'person', start: w.start, end: n2.end, value: text.slice(w.start, n2.end), baseScore: 0.92, detector: 'dictionary', severity: 'high', label: 'Person name', evidence: EV(`title "${w.text}" + first name + surname`) });
          i += 3; continue;
        }
        out.push({ category: 'person', start: w.start, end: n1.end, value: text.slice(w.start, n1.end), baseScore: 0.85, detector: 'dictionary', severity: 'high', label: 'Person name', evidence: EV(`title "${w.text}" + first name`) });
        i += 2; continue;
      }
    }

    if (isFirst) {
      const n1 = words[i + 1];
      if (n1 && adjacent(text, w, n1) && SURNAMES.has(n1.key)) {
        const n2 = words[i + 2];
        if (n2 && adjacent(text, n1, n2) && SUFFIX_TITLES.has(n2.key)) {
          out.push({ category: 'person', start: w.start, end: n2.end, value: text.slice(w.start, n2.end), baseScore: 0.9, detector: 'dictionary', severity: 'high', label: 'Person name', evidence: EV(`first name + surname + "${n2.text}"`) });
          i += 3; continue;
        }
        out.push({ category: 'person', start: w.start, end: n1.end, value: text.slice(w.start, n1.end), baseScore: 0.78, detector: 'dictionary', severity: 'high', label: 'Person name', evidence: EV('first name + surname') });
        i += 2; continue;
      }
      if (n1 && adjacent(text, w, n1) && SUFFIX_TITLES.has(n1.key)) {
        out.push({ category: 'person', start: w.start, end: n1.end, value: text.slice(w.start, n1.end), baseScore: 0.8, detector: 'dictionary', severity: 'high', label: 'Person name', evidence: EV(`first name + "${n1.text}"`) });
        i += 2; continue;
      }
    }

    if (w.capitalized) {
      let j = i;
      const run = [w];
      while (run.length < 3 && words[j + 1] && words[j + 1].capitalized && adjacent(text, words[j], words[j + 1])) {
        // If a known suffix already starts right after `words[j]`, stop the
        // run here instead of swallowing the suffix's first letter as just
        // another "capitalized word" -- see `matchOrgSuffixAt`'s header for
        // why this can't be a Set lookup on `words[j + 1]` alone.
        if (matchOrgSuffixAt(text, words[j].end)) break;
        j += 1;
        run.push(words[j]);
      }
      const suffixMatch = matchOrgSuffixAt(text, words[j].end);
      if (suffixMatch) {
        out.push({ category: 'organization', start: w.start, end: suffixMatch.end, value: text.slice(w.start, suffixMatch.end), baseScore: 0.85, detector: 'dictionary', severity: 'medium', label: 'Organization name', evidence: EV('capitalized run + org suffix') });
        // Skip every word the matched suffix's raw span swallowed (it may
        // cover more than one segment, e.g. "Ltd." + "Şti.").
        let nextI = j + 1;
        while (words[nextI] && words[nextI].start < suffixMatch.end) nextI += 1;
        i = Math.max(nextI, j + 1);
        continue;
      }
      // A gazetteer is always missing half of some names. "Eda Kaya" has
      // Kaya on the surname list and Eda on nothing, "Selin Seven" the other
      // way round, and reporting only the known half is a WRONG span rather
      // than a partial one -- it redacts the surname and leaves the given
      // name in the clear. So a capitalised run whose first or last token is
      // known counts as a person, at a confidence between the both-known
      // case (0.78) and a bare single-token hit (0.3).
      if (run.length >= 2 && run.length <= 3 && !ALL_CAPS_TEXT) {
        // Extend by exactly ONE token past the known half, never across the
        // whole capitalised run: a Turkish name is given name + surname, so
        // one unknown neighbour is the most that can belong to it. Spanning
        // the run turned "Dosyayı Eda Kaya" into a single three-word name.
        const lastKnown = SURNAMES.has(run[run.length - 1].key);
        const firstKnown = FIRST_NAMES.has(run[0].key);
        const first = lastKnown ? run[run.length - 2] : run[0];
        const last = lastKnown ? run[run.length - 1] : run[1];
        if (first && last
            && ((lastKnown && !FIRST_NAMES.has(first.key) && !SURNAMES.has(first.key))
                || (firstKnown && !SURNAMES.has(last.key) && !FIRST_NAMES.has(last.key)))) {
          // Sentence-initial capitalisation is not evidence of a name -- every
          // sentence starts with a capital. "Tutanağı Şahin'e ilettim" opens
          // with an ordinary noun. The span is still reported, because the
          // alternative is redacting half a name, but at a confidence a
          // caller's `minConfidence` can filter.
          const initial = first === run[0] && i === 0;
          out.push({ category: 'person', start: first.start, end: last.end,
            value: text.slice(first.start, last.end), baseScore: initial ? 0.45 : 0.6,
            detector: 'dictionary', severity: 'high', label: 'Person name',
            evidence: EV(lastKnown ? 'known surname + preceding capitalized word'
                                   : 'known first name + following capitalized word') });
          i = words.indexOf(last) + 1;
          continue;
        }
      }
    }

    if (isFirst) {
      out.push({ category: 'person', start: w.start, end: w.end, value: w.text, baseScore: w.capitalized ? 0.35 : 0, detector: 'dictionary', severity: 'high', label: 'Person name', evidence: EV('bare first-name dictionary hit') });
    } else if (isSurname) {
      out.push({ category: 'person', start: w.start, end: w.end, value: w.text, baseScore: w.capitalized ? 0.3 : 0, detector: 'dictionary', severity: 'high', label: 'Person name', evidence: EV('bare surname dictionary hit') });
    }
    i += 1;
  }
  return out.filter((c) => c.baseScore > 0);
}

function scanLocations(text, words) {
  const out = [];
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    if (!w.capitalized) continue;
    const isProvince = PROVINCES.has(fold(w.text));
    const isDistrict = DISTRICTS.has(fold(w.text));
    if (!isProvince && !isDistrict) continue;
    const n1 = words[i + 1];
    const sep = n1 ? text.slice(w.end, n1.start) : '';
    const pairedSep = /^\s*[/,]\s*$/.test(sep);
    if (n1 && pairedSep && (PROVINCES.has(fold(n1.text)) || DISTRICTS.has(fold(n1.text))) && n1.capitalized) {
      out.push({ category: 'location', start: w.start, end: n1.end, value: text.slice(w.start, n1.end), baseScore: 0.75, detector: 'dictionary', severity: 'low', label: 'Location', evidence: EV('district/province pair') });
      i += 1; continue;
    }
    out.push({ category: 'location', start: w.start, end: w.end, value: w.text, baseScore: isProvince ? 0.55 : 0.5, detector: 'dictionary', severity: 'low', label: 'Location', evidence: EV(isProvince ? 'province gazetteer hit' : 'district gazetteer hit') });
  }
  return out;
}

/**
 * The built-in gazetteer pass. `languages` gates it -- the seed lists are
 * Turkish-only, so this is a no-op unless 'tr' (or no restriction) is
 * requested.
 */
function scanDictionary(text, languages) {
  if (!text) return [];
  const langs = languages && languages.length > 0 ? languages : ['tr'];
  if (!langs.includes('tr') && !langs.includes('global')) return [];
  const words = segmentWords(text);
  const raw = [...scanPersonsAndOrgs(text, words), ...scanLocations(text, words)];
  // Applied once here rather than at each emit site: the gazetteer matches a
  // Turkish case suffix in order to FIND a name ("Turan'a" proves the token
  // before it is a name) but must not report it as part of the entity.
  // Measured before this: 48% of dictionary spans on the Turkish homonym set
  // had the wrong edges.
  return raw.map((c) => {
    const [start, end] = trimEntitySpan(text, c.start, c.end);
    if (start === c.start && end === c.end) return c;
    return { ...c, start, end, value: text.slice(start, end) };
  }).filter((c) => c.value.trim());
}

/**
 * Caller-supplied custom phrase list (arbitrary strings). One Aho-Corasick
 * pass over the casefolded text; every match must land on a word boundary
 * in the ORIGINAL text.
 */
function scanCustomPhrases(text, phrases) {
  if (!text || !phrases || phrases.length === 0) return [];
  // `foldExact`, not `foldGeneral`: a caller's phrase keeps 'ı' and 'i' apart.
  const folded = foldExact(text);
  const ac = new AhoCorasick(phrases.map((p) => foldExact(p.value)));
  const boundaryMatches = ac.search(folded).filter((m) => isWordBoundaryMatch(text, m.start, m.end));
  const resolved = resolveAcOverlaps(boundaryMatches);
  return resolved.map((m) => {
    const phrase = phrases[m.patternIndex];
    return {
      category: phrase.categoryId,
      start: m.start,
      end: m.end,
      value: text.slice(m.start, m.end),
      baseScore: 0.8,
      detector: 'dictionary',
      severity: phrase.severity || 'medium',
      label: phrase.categoryId,
      evidence: [`custom phrase list match: "${phrase.value}"`],
    };
  });
}

module.exports = { scanDictionary, scanCustomPhrases, segmentWords, WORD_RE };
