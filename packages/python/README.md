# cognipeer-pii (Python)

Offline PII detection for Turkish and English. CPU-only, no network calls.
See the [repository README](../../README.md) for the full picture (why this
exists, cross-language parity, benchmarks); this file covers the Python API.
The distribution is named `cognipeer-pii`; the import package is
`cognipeer_pii`.

## Install

```bash
pip install cognipeer-pii
```

Zero dependencies for the `pattern` and `pattern+dictionary` tiers.

The `pattern+dictionary+ner` tier runs a **bundled** 1.45 MB (int8,
Gather-only quantised) char-CNN -- the model file ships inside this package,
nothing is downloaded at install or at runtime. Only the runtime that
executes it is an extra:

```bash
pip install "cognipeer-pii[ner]"
```

## Usage

```python
import asyncio
import cognipeer_pii as pii

# Synchronous: pattern tier only (email, phone, IBAN, TC Kimlik, ...)
pii.detect("e-postam ahmet@example.com, IBAN: TR330006100519786457841326")
pii.redact("...")   # findings removed from outputText
pii.mask("...")     # findings replaced with [CATEGORY] placeholders

# Reversible tokenization
result = pii.tokenize_text("Kart no: 4111111111111111")
pii.detokenize_text(result["outputText"], result["vault"])  # restores the original

# Async: opt into the dictionary tier (person/organization/location)
async def with_dictionary():
    return await pii.detect_async(
        "Ahmet Yılmaz, Cognipeer Teknoloji A.Ş.'de çalışıyor.",
        detection={"mode": "pattern+dictionary"},
    )

# Async: add the bundled char-CNN tagger, which finds names the gazetteer has
# never heard of. Still CPU-only and offline.
async def with_ner(text):
    return await pii.detect_async(
        text,
        detection={
            "mode": "pattern+dictionary+ner",
            "ner": {"minScore": 0.5, "maxConcurrent": 2, "timeoutS": 1.5},
        },
    )

# Async: the CNN as a JUDGE instead of another vote -- re-scores every
# pattern/dictionary candidate by how much the CNN agrees with that exact
# span (up OR down), rather than only ever reinforcing it. See the
# repository README's "pattern+ner-verified" section for the full math.
async def with_verification(text):
    return await pii.detect_async(text, detection={"mode": "pattern+ner-verified"})

asyncio.run(with_dictionary())
```

## Options

`detect`/`redact`/`mask`/`tokenize_text` and their `_async` counterparts
share the same keyword arguments:

| Argument | Default | What it does |
|---|---|---|
| `categories` | all `default_enabled` categories on | `{"email": True, "tc_kimlik": False, ...}` -- explicitly enable/disable per category |
| `custom_patterns` | none | your own regex rules, run under a `SIGALRM`-based timeout (POSIX + main-thread only -- see `regex_safe.py`'s docstring for this platform limitation) |
| `languages` | `None` (all) | restrict to categories tagged for these languages, e.g. `["tr"]` |
| `locale` | `"en"` | passed through to category label lookups |
| `detection` | `None` (pattern tier) | `{"mode": "pattern" \| "pattern+dictionary" \| "pattern+dictionary+ner" \| "pattern+ner-verified", "ner"?: {...}, "verify"?: {...}}` |
| `detection["ner"]` | -- | `{"minScore", "maxChars", "timeoutS", "maxConcurrent", "failMode", "decode"}`. `decode` is `"argmax"` (default, used by `pattern+dictionary+ner`) or `"viterbi"` (BIO-constrained, used by `pattern+ner-verified`). A missing `onnxruntime` degrades to the dictionary tier with a note in `degraded`, it never throws. |
| `detection["verify"]` | see README | `pattern+ner-verified`-only: `{"agreeWeight": 0.5, "floor": 0.25, "checksumFloor": 0.7, "contextFloor": 0.8, "dictionaryFloor": 0.5, "nerOnlyWeight": 0.6, "nerOnlyNumberWeight": 0.35}` |

## Categories

31 built-in categories (11 on by default) -- import `PII_CATEGORIES`/
`PII_CATEGORIES_BY_ID` from `cognipeer_pii` to inspect them, or see the
table and the "front tier" section in the repository README for which ones
and why.

## Testing

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest tests/                                   # unit + parity, incl. NER + pattern+ner-verified parity
```

## Benchmarking

See the top-level README's Benchmarks section, and
[`benchmarks/BENCHMARK.md`](../../benchmarks/BENCHMARK.md) for the reference
numbers on the shipped model.
