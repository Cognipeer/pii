# Benchmark

Headline numbers for the shipped model (v10, 2026-09-25).
This is a numbers-only summary: no example text, no false-positive rows, no
dataset excerpts -- see [`metrics.json`](metrics.json) in this directory for
the same numbers as data. Evaluation harness internals and per-category
breakdowns are not published; what follows is what was measured, not how.

CPU-only, both languages (Python and Node), same categories enabled unless
noted.

## Detection quality

| Suite | `pattern` alone | `pattern+dictionary+ner` | `pattern+ner-verified` |
|---|---:|---:|---:|
| Identifier probes, F1 | 0.768 | -- | 0.920 |
| Held-out Turkish (same synthetic distribution as training), strict span F1 | -- | -- | 0.934 |
| Turkish homonym minimal-pair challenge, strict F1 | -- | -- | 0.823 |
| External CC0 Turkish PII benchmark, all-types recall | -- | -- | 0.884 |
| External CC0 Turkish PII benchmark, PER/ORG/LOC recall | -- | -- | 0.852 |

"External CC0 Turkish PII benchmark" is a third-party, CC0-licensed Turkish
PII dataset never used in training, scored per the categories it defines.
"Identifier probes" is a hand-written, independent probe suite (phone,
email, national ID, IBAN/card) covering both true and look-alike
non-PII numbers, also never used in training.

The probe suite scores a checksum-invalid 11-digit TCKN as a look-alike, so
a finding on one counts as a false positive. Since 0.1.3 the package reports
these on purpose: as `tc_kimlik` (confidence 0.6, evidence 'checksum
failed') when a TC context word is nearby, and as `phone` otherwise. A
mistyped or test TCKN must not pass a guardrail unflagged. That choice
accounts for the whole drop from 0.795 / 0.934 in 0.1.2.

## Against other published systems

Two comparisons with independently published or independently reproduced
numbers, so this package's score is not graded on its own curve:

| Benchmark | This package (verified) | Reference systems |
|---|---:|---|
| Turkish homonym minimal-pair challenge, strict F1 | 0.823 | `akdeniz27` Turkish BERT NER: 0.773 |
| External CC0 Turkish PII benchmark, PER/ORG/LOC recall | 0.852 | `akdeniz27` Turkish BERT NER: 0.871 |
| External CC0 Turkish PII benchmark, spans, strict F1 | 0.359 | `akdeniz27` Turkish BERT NER: 0.253 |
| English Text Anonymization Benchmark, strict span F1 | 0.409 | BERT 0.262 / Presidio 0.209 / spaCy 0.210 |
| English Text Anonymization Benchmark, official token recall | 0.682 | fine-tuned RoBERTa (published TAB baseline): 0.906 |
| English Text Anonymization Benchmark, official token precision | 0.593 | -- |

`akdeniz27/bert-base-turkish-cased-ner` is a 441 MB fine-tuned Turkish BERT
NER model; Presidio and spaCy are Microsoft Presidio and bare spaCy NER on
the same English set. The Text Anonymization Benchmark (TAB) is scored with
the benchmark's own evaluator against its published baselines -- see the
top-level README for why this package scores considerably lower there than
on its own suites: TAB's definition of "identifying" is much wider than this
package's category list (case numbers, nationalities, and generic quantities
are all in scope for TAB and out of scope here).

## Latency

Single-call latency, CPU, one thread, p50 milliseconds:

| Mode | p50 (ms) |
|---|---:|
| `pattern` | well under 0.1 |
| `pattern+dictionary+ner` | 0.84 |
| `pattern+ner-verified` | 0.79 |

## Model

| | |
|---|---:|
| Parameters | 753,703 |
| BIO labels | 15 |
| On-disk size (int8, Gather-only) | 1.45 MB |

Resident memory and cold-load latency for the current model have not been
re-measured since an earlier, smaller version of the tagger and are not
included here pending remeasurement.
