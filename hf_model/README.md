---
license: mit
library_name: onnx
pipeline_tag: token-classification
language:
- tr
- en
tags:
- token-classification
- ner
- pii-detection
- privacy
- turkish
---

# cognipeer/pii

A from-scratch, offline character-CNN NER tagger for finding person/
organization/location mentions (and corroborating phone/email/national-ID/
financial-identifier candidates) in Turkish + English text. No embeddings
download, no network call at inference time -- runs on ONNX Runtime,
CPU-only, 1.45 MB.

Source, packages and benchmarks: [cognipeer/pii](https://github.com/cognipeer/pii)
-- see `benchmarks/BENCHMARK.md` there for how it compares with other NER/PII
tools. This is the L3 (NER) tier of a three-tier pipeline; L1 (regex +
checksum) and L2 (built-in Turkish gazetteer) need no model at all.

## Model

Shipped model: **v9** (2026-09-14) -- 753,703
parameters, 15 BIO labels, int8 (Gather-only) 1.45 MB.

## Test-set results

| Benchmark | Metric | Score |
|---|---|---|
| CC0 spans, all types (verified) | recall | 0.888 |
| Held-out TR (strict span F1) | F1 | 0.936 |
| ID probes (verified judge) | F1 | 0.942 |
| TAB (strict span F1, verified) | F1 | 0.362 |

Full numbers, including comparisons against BERT/Presidio/spaCy baselines,
are in `benchmarks/BENCHMARK.md` in the source repo.

## Usage

Ready-to-use packages bundle this model directly (no download needed, and no
way to point them at a different copy -- both packages hardcode their own
bundled `model/` directory):
- Python: `pip install cognipeer-pii`
- JS/Node: `npm install @cognipeer/pii`

This repository exists for visibility (a model card people can find, and a
pinned copy for anyone building their own port). `tagger.onnx` expects tokens
already encoded by the package's char/word/shape featurizer (see
`cognipeer_pii/ner.py` / `src/ner.js` in the packages) -- it is not runnable standalone
without reimplementing that featurizer. `tagger.json` has the label set,
character vocabulary, hashed-embedding bucket count and other
hyper-parameters needed to reproduce it.

## Known limits

Not a general-purpose NER model, not a safety/content filter, and not a
substitute for legal review of what counts as personal data in your
jurisdiction -- one signal among the three tiers (`pattern`, `dictionary`,
`ner`) the package combines.

## Training data

Trained on licence-cleared public datasets plus LLM-generated synthetic text.
The training data is not published; attributions are in `NOTICE`.
