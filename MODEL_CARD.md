# Model card: the bundled NER tagger

Shipped model: **v10** (2026-09-25) -- 753,703
parameters, 15 BIO labels, int8 (Gather-only) 1.45
MB. This tagger is the L3 tier described in the top-level README; L1 (regex +
checksum) and L2 (the built-in Turkish gazetteer) need no model at all.

## Intended use

A CPU-only, offline component for finding person/organization/location
mentions (and, as a judge, corroborating or down-weighting phone/email/
national-ID/financial-identifier candidates) inside a larger PII detection
pipeline. It is designed to run inside the same process as the calling
application -- no network call, no external service, no GPU -- and to be
small enough to ship inside an npm and a PyPI package rather than be
downloaded separately.

It is not a general-purpose NER model, not a safety/content filter, and not
a substitute for legal review of what counts as personal data in your
jurisdiction. It is one signal among the three tiers (`pattern`,
`dictionary`, `ner`) this package combines.

## Architecture

```
per token   char embedding (24d) -> Conv1d widths 2/3/4, 32 filters -> max-pool  (96d)
            FNV-1a hashed word embedding, 16384 buckets                          (32d)
            16 shape features (casing, digits, punctuation, position, length,
                                4 identifier-shape features)                     (16d)
                                                                     concat -> 144d
sentence    Linear -> 128d, mask applied BEFORE the first conv block too
            4x [Conv1d k=3, dilation 1/2/4/8] + GELU + residual + LayerNorm
per token   Linear -> 15 BIO logits (O, B/I- x {PER, ORG, LOC, PHONE, EMAIL, ID, FIN})
```

753,703 parameters, 2.91 MB as fp32, **1.45 MB after
int8 dynamic quantisation, applied to the embedding (`Gather`) tables only**
-- quantising the convolution layers too was tried and measured slower on CPU
at this size, so only the embeddings are quantised.

- **Character CNN**, because Turkish is agglutinative (`Yılmaz`, `Yılmaz'ın`,
  `Yılmaz'dan`, `Yılmazlar` are one stem with different endings) and a fixed
  word vocabulary handles that poorly.
- **Hashed word embedding** (the Bloom-embedding trick spaCy uses) gives the
  model lexical memory -- "`Yılmaz` is usually a surname" -- as one weight
  matrix, with no vocabulary file to ship or keep synchronised between the
  two language ports.
- **16 explicit shape features**, because capitalisation is the strongest
  Turkish NER cue and handing the network that cue directly (rather than
  making the char CNN rediscover it) measurably helps; four of the sixteen
  are identifier-shape features (digit-run length, leading zero, alphanumeric
  mix) added specifically so the model can tell a phone number from a
  national-ID-shaped run of similar length.
- **Dilated convolutions (1/2/4/8), not a BiLSTM or a CRF.** Wide enough
  receptive field to separate `Sayın X` (person) from `X A.Ş.`
  (organisation), export cleanly to ONNX, and run several times faster than
  an LSTM on CPU at this size. Sequence-level legality (a valid BIO
  transition) is instead enforced at *inference* time by a
  BIO-constrained Viterbi decoder over an untrained transition matrix --
  no CRF weights to keep in sync between the JS and Python ports.
- **Overlapping windows.** A single model call covers a fixed token budget;
  longer text is scored in overlapping windows (rather than cut at a hard
  boundary) and stitched into one decode, so an entity that would otherwise
  straddle a window boundary is scored with real context on both sides.

## The regex-front / CNN-judge design

The model is not the only thing deciding whether a span is PII. Three tiers
combine:

1. **Pattern** (regex + checksum): fast, zero-dependency, and the only tier
   that validates real arithmetic (a national-ID or IBAN checksum digit, a
   Luhn-valid card number).
2. **Dictionary**: a small, auditable Turkish name/place/organization
   gazetteer -- catches a large share of person/organization/location
   mentions before a model is ever loaded.
3. **NER** (this model), in one of two roles:
   - *Additive* (`pattern+dictionary+ner`): the model's candidates are one
     more noisy-OR input. It can add recall but never subtracts a pattern
     tier's own false positive.
   - *Judge* (`pattern+ner-verified`): the model re-scores every
     pattern/dictionary candidate by how much it agrees with that exact
     span, pulling the score up **or down**. This is why the tag set
     includes PHONE/EMAIL/ID/FIN alongside PER/ORG/LOC: judging "is this
     11-digit run actually a phone number in context" needs the model to
     have an opinion about identifiers, not just names.

See the top-level README's "The CNN as a judge" section for the fusion
arithmetic (agreement thresholds, floors per category, discounted
CNN-only identifier spans).

## Training data

Trained on datasets whose licences allow commercial training, plus synthetic
text generated for this project. Full attribution is in
[`NOTICE`](NOTICE); in summary:

- **`Wismut/nym-pii-multilingual-data`** (MIT) -- form- and record-shaped PII
  text in Turkish and English.
- **`BTX24/turkish-privacy-pii-ner`** (CC BY 4.0) -- Turkish PII sentences
  with character-level person and address spans.
- **`nvidia/Nemotron-PII`, train split only** (CC BY 4.0) -- English
  PII-annotated text.
- **Synthetic text**, generated for this project with an Azure OpenAI model
  under our own account: vocabulary lists (names, companies, streets),
  slot-filled templates (prose and CRM-style record dumps, so entity offsets
  are correct by construction rather than LLM-written), combinatorial
  identifier formats generated as **minimal pairs** (the same digit shape
  once as a real identifier with a valid checksum or a context keyword, and
  once as a look-alike non-PII number -- an invoice ID, a barcode -- in an
  otherwise near-identical sentence), homonym minimal pairs (a word that is
  both an everyday Turkish word and a first name, used both ways), and
  natural sentences covering harder surface forms specifically (sentence-
  initial names, ALL-CAPS/lowercase names, organisations that contain a
  person or place name, and a court/news register for English and Turkish).

Datasets are not vendored in this repository, and none of the above are
redistributed.

## Evaluation summary

Measured on held-out data and on external, never-trained-on benchmarks. Full
methodology and per-category tables: [`BENCHMARK.md`](BENCHMARK.md).

| Metric | Value |
|---|---:|
| Held-out Turkish (same synthetic distribution as training), strict span F1 | 0.934 |
| Turkish homonym minimal-pair challenge, strict F1 | 0.823 |
| External CC0 Turkish PII benchmark, all-types recall | 0.884 |
| External CC0 Turkish PII benchmark, PER/ORG/LOC recall | 0.852 |
| Identifier probe suite, F1 (`pattern+ner-verified`) | 0.934 |
| Identifier probe suite, F1 (`pattern` tier alone) | 0.795 |
| English Text Anonymization Benchmark, strict span F1 | 0.409 |
| English Text Anonymization Benchmark, official token recall / precision | 0.682 / 0.593 |
| Single-call latency, p50 (`pattern+ner-verified`) | 0.79 ms |
| Single-call latency, p50 (`pattern+dictionary+ner`) | 0.84 ms |

## Limitations and known gaps

- **The homonym suite is not an unseen-word test.** Its probe words (Deniz,
  Umut, Can, and others that are both ordinary Turkish words and common
  first names) also appear as person names in the model's own generated
  training data. The homonym score above measures telling a *known* name
  from the same word in ordinary use, not generalisation to a name the
  model has never seen used as a name.
- **English is a secondary language.** Training data and tuning effort are
  Turkish-first; the English numbers above (particularly the official TAB
  token recall, well below a model trained specifically for anonymising
  court text) reflect that gap honestly rather than hiding it.
- **`username`/`password` are keyword-anchored, not shape-validated**, and
  off by default in the pattern tier: a credential with no introducing
  keyword nearby is never found, and a bare keyword in ordinary prose was a
  common false trigger in manual review.
- **`birthDate`, when enabled, matches every calendar-valid date**, not only
  birth dates -- the model and the regex tier alike have no signal to
  distinguish a birth date from any other date without a keyword nearby.
- **CNN-only identifier spans are deliberately down-weighted.** The regex
  front stays in charge of whether a number-shaped entity is a candidate at
  all; the model can corroborate or reject a candidate but is not trusted to
  invent an identifier span the regex tier rejected, at full confidence.
- **Resident memory and cold-load latency for the current
  15-label / 1.45 MB model have not been
  re-measured** since an earlier, smaller version of the tagger. Treat the
  parameter count and on-disk size above as current, and other resource
  figures as pending remeasurement.

## Licence

MIT -- see [`LICENSE`](LICENSE). Training-data attributions: [`NOTICE`](NOTICE).
