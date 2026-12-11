/**
 * Per-category context keyword lists (`../../../data/context_words.json`),
 * used by `confidence.js`'s `findContextWord` to boost a candidate's score
 * when a relevant word appears within +/-60 characters.
 *
 * Flat, not split per language, on purpose: the risk of a context word from
 * language A boosting a candidate detected under language B is negligible
 * (they're topically related -- "vergi"/"tax" both only ever show up near
 * tax-id-shaped numbers), and a single flat list per category is far
 * simpler than a per-language map.
 */

'use strict';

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

const fs = require('fs');
const path = require('path');

const CONTEXT_WORDS = JSON.parse(
  fs.readFileSync(path.join(dataDir(), 'context_words.json'), 'utf-8'),
);

// `dataDir` is shared with spelledDigits.js, which loads its own table from
// the same folder.
module.exports = { CONTEXT_WORDS, dataDir };
