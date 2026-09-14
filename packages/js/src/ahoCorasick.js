/**
 * A small, self-contained Aho-Corasick automaton for multi-pattern
 * substring search in a single pass over the text.
 *
 * Used by `dictionary.js` for caller-supplied CUSTOM PHRASE lists
 * (arbitrary, uncontrolled-length phrase sets) where the built-in
 * gazetteer's segment+Set lookup doesn't apply -- a custom phrase can be
 * any string and the list can be large, so anything worse than one linear
 * pass over the text, independent of pattern count, would not scale.
 *
 * Callers are responsible for case-folding text and patterns identically
 * before calling `search` -- this class does no normalization of its own.
 */

'use strict';

class AhoCorasick {
  constructor(patterns) {
    this.patterns = patterns;
    this.root = { children: new Map(), fail: null, output: [] };
    this._built = false;
    for (let i = 0; i < patterns.length; i++) this._insert(patterns[i], i);
  }

  _insert(pattern, index) {
    let node = this.root;
    for (const ch of pattern) {
      let next = node.children.get(ch);
      if (!next) {
        next = { children: new Map(), fail: null, output: [] };
        node.children.set(ch, next);
      }
      node = next;
    }
    node.output.push(index);
  }

  _build() {
    if (this._built) return;
    const queue = [];
    for (const child of this.root.children.values()) {
      child.fail = this.root;
      queue.push(child);
    }
    while (queue.length > 0) {
      const node = queue.shift();
      for (const [ch, child] of node.children) {
        queue.push(child);
        let f = node.fail;
        while (f && !f.children.has(ch)) f = f.fail;
        child.fail = f ? (f.children.get(ch) || this.root) : this.root;
        if (child.fail.output.length > 0) child.output = child.output.concat(child.fail.output);
      }
    }
    this._built = true;
  }

  /**
   * Every occurrence of every pattern in `text`, one pass. Overlapping
   * matches are all returned -- callers pick among them (e.g.
   * `resolveAcOverlaps`, longest-match-wins).
   * @returns {Array<{start: number, end: number, patternIndex: number}>}
   */
  search(text) {
    this._build();
    const results = [];
    let node = this.root;
    for (let i = 0; i < text.length; i++) {
      const ch = text[i];
      while (node !== this.root && !node.children.has(ch)) node = node.fail || this.root;
      node = node.children.get(ch) || this.root;
      if (node.output.length > 0) {
        for (const patternIndex of node.output) {
          const len = this.patterns[patternIndex].length;
          results.push({ start: i - len + 1, end: i + 1, patternIndex });
        }
      }
    }
    return results;
  }
}

/** A Unicode "letter" check good enough to tell a real word boundary from a mid-word cut. */
function isLetter(ch) {
  return !!ch && /\p{L}/u.test(ch);
}

/** True if [start, end) in `text` is not glued to a letter on either side. */
function isWordBoundaryMatch(text, start, end) {
  return !isLetter(text[start - 1]) && !isLetter(text[end]);
}

/**
 * Longest-match-wins de-overlap: sort by start then by descending length,
 * keep a match only if it doesn't overlap one already kept.
 */
function resolveAcOverlaps(matches) {
  const sorted = matches.slice().sort((a, b) => (a.start !== b.start ? a.start - b.start : (b.end - b.start) - (a.end - a.start)));
  const out = [];
  for (const m of sorted) {
    const last = out[out.length - 1];
    if (!last || m.start >= last.end) out.push(m);
  }
  return out;
}

module.exports = { AhoCorasick, isWordBoundaryMatch, resolveAcOverlaps };
