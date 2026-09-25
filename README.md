# @cognipeer/pii

**Offline PII detection for Turkish and English.** No API calls, no model
download, no GPU -- regex + checksum + a built-in gazetteer, plus an optional
bundled 1.45 MB neural tagger, all running inside your process
from Python or Node.

```python
import cognipeer_pii as pii

pii.mask("TC kimlik no: 12345678950, e-postam ahmet@example.com")
# {'findings': [{'category': 'tc_kimlik', 'value': '12345678950', ...},
#               {'category': 'email', 'value': 'ahmet@example.com', ...}],
#  'outputText': 'TC kimlik no: [TC_KIMLIK], e-postam [EMAIL]',
#  'hasBlocking': False, 'action': 'mask', ...}
```

```js
const pii = require('@cognipeer/pii');

pii.mask('TC kimlik no: 12345678950, e-postam ahmet@example.com');
// { findings: [{ category: 'tc_kimlik', value: '12345678950', ... },
//              { category: 'email', value: 'ahmet@example.com', ... }],
//   outputText: 'TC kimlik no: [TC_KIMLIK], e-postam [EMAIL]',
//   hasBlocking: false, action: 'mask', ... }
```

31 built-in categories across four opt-in tiers/modes:

| Tier | Adds | Dependencies |
|---|---|---|
| `pattern` (default) | `email`, `phone`, `creditCard`, `iban`, `swift`, `ipAddress`, `url`, `socialHandle`, `apiKey`, `cryptoWallet`, `birthDate`, `ssn_us`, `passport_en`, `address_en`, `tc_kimlik`, `tr_phone`, `tr_iban`, `tr_vkn`, `tr_plaka`, `tr_passport`, `address_tr`, `de_phone`, `geoCoordinates`, `username`, `password`, `cardCvv`, `pin`, `macAddress` | none |
| `pattern+dictionary` | `person`, `organization`, `location` (via a built-in TR name/place gazetteer) | none |
| `pattern+dictionary+ner` | the same three categories, generalised past the gazetteer by a **bundled 1.45 MB char-CNN** | `onnxruntime` / `onnxruntime-node` (optional extra; the model itself ships inside the package) |
| `pattern+ner-verified` | same candidates as above, but the CNN acts as a **judge** rather than another vote: every regex/dictionary hit is re-scored by how much the CNN agrees with that exact span, instead of only ever reinforcing it -- see "The CNN as a judge" below | same as `pattern+dictionary+ner` |

`detect` / `redact` / `mask` / `tokenizeText`+`detokenizeText` cover four
actions (report-only, remove, replace-with-a-placeholder, and
reversible-token-with-a-vault); each has an `Async` counterpart
(`detectAsync`, `redactAsync`, ...) that's the only way to reach the
dictionary and NER tiers.

The first two tiers are zero-dependency. The third adds a neural tagger that
is **bundled, not downloaded**: 1.45 MB of int8 (Gather-only) ONNX
inside the package, CPU only, no network call at any point. It exists because
a gazetteer can only recognise names that are on the list, and the model was
built from scratch rather than shrunk from a large one -- see
[`MODEL_CARD.md`](MODEL_CARD.md) for the architecture and the training data.

### The front tier: what `defaultEnabled` means

The `pattern` tier's 28 regex/checksum categories are not all on by default.
`defaultEnabled: true` (11 categories) means the category is precise enough
to ship active: `email`, `phone`, `creditCard`, `iban`, `tc_kimlik`,
`tr_phone`, `tr_iban`, `geoCoordinates`, `cardCvv`, `pin`, `macAddress`. The
rest (`swift`, `ipAddress`, `url`, `socialHandle`, `apiKey`, `cryptoWallet`,
`birthDate`, `address_en`, `ssn_us`, `passport_en`, `tr_vkn`, `tr_plaka`,
`tr_passport`, `address_tr`, `de_phone`, `username`, `password`) are opt-in.

`username` and `password` are keyword-anchored (`kullanıcı`, `login`,
`şifre`, `parola`, ...) rather than shape-validated, and roughly half of what
those bare keywords fire on in ordinary Turkish prose ("kullanıcı profili",
"şifre sıfırlama", "login alert") is not actually a credential -- so they
stay usable (enable them explicitly via `categories`) but off by default.

`tc_kimlik` and `tr_vkn` validate a real checksum digit, not just digit
count, so a random 11-digit or 10-digit run does not false-positive just
because of its length -- `tr_vkn` stays off by default anyway because its
checksum algorithm has not been checked against an official test vector, so
a `tr_vkn` finding is context-dependent, not checksum-certain, and its
`baseScore` is deliberately low.

## Install

```bash
npm install @cognipeer/pii
```

```bash
npm install @cognipeer/pii onnxruntime-node   # + the char-CNN tier
```

The Python package is not on PyPI yet. Install it from source in the
meantime:

```bash
git clone https://github.com/Cognipeer/pii
pip install ./pii/packages/python           # zero dependencies
pip install "./pii/packages/python[ner]"    # + the char-CNN tier
```

Once published it will be `pip install cognipeer-pii` (import name stays
`cognipeer_pii` either way). Turning the NER tier on is one option, and
nothing is fetched at runtime:

```js
await pii.detectAsync(text, { detection: { mode: 'pattern+dictionary+ner' } });
```
```python
await pii.detect_async(text, detection={"mode": "pattern+dictionary+ner"})
```

## Quick start

```js
const pii = require('@cognipeer/pii');

pii.detect('e-postam ahmet@example.com, IBAN: TR330006100519786457841326');
pii.redact('...');   // findings removed from outputText
pii.mask('...');     // findings replaced with [CATEGORY] placeholders

const { outputText, vault } = pii.tokenizeText('Kart no: 4111111111111111');
pii.detokenizeText(outputText, vault); // restores the original text

const result = await pii.detectAsync(
  'Ahmet Yılmaz, Cognipeer Teknoloji A.Ş.\'de çalışıyor.',
  { detection: { mode: 'pattern+dictionary' } },
);
```

```python
import asyncio
import cognipeer_pii as pii

pii.detect("e-postam ahmet@example.com, IBAN: TR330006100519786457841326")
pii.redact("...")
pii.mask("...")

result = pii.tokenize_text("Kart no: 4111111111111111")
pii.detokenize_text(result["outputText"], result["vault"])

async def with_dictionary():
    return await pii.detect_async(
        "Ahmet Yılmaz, Cognipeer Teknoloji A.Ş.'de çalışıyor.",
        detection={"mode": "pattern+dictionary"},
    )

asyncio.run(with_dictionary())
```

### `pattern+ner-verified`: the CNN as a judge

`pattern+dictionary+ner` is purely additive: the CNN's candidates are one
more noisy-OR input, so it can reinforce a false positive but never veto one
-- `Sipariş 4111 2222 3333`, an invoice id, or a bare 11-digit run can still
come out scored as a `creditCard`/`tc_kimlik`/`phone` finding even though
nothing in the sentence is actually PII, because the regex/checksum layer's
own score never gets a chance to be pulled *down*.

`pattern+ner-verified` reruns fusion with the CNN in front of the same
candidates (pattern findings, dictionary hits, and NER spans decoded with a
**BIO-constrained Viterbi** rather than unconstrained argmax) but changes its
role: for every candidate whose category has a CNN counterpart (phone
numbers, emails, national IDs, IBANs/cards, names, orgs, locations), it asks
the model "does the token span you'd tag agree with this exact span", and
pulls the score up or down accordingly rather than only ever up:

```js
await pii.detectAsync(text, { detection: { mode: 'pattern+ner-verified' } });
```
```python
await pii.detect_async(text, detection={"mode": "pattern+ner-verified"})
```

The model has 15 BIO labels -- PER/ORG/LOC plus PHONE/EMAIL/ID/
FIN, trained specifically so this judging is real rather than a no-op (see
[`MODEL_CARD.md`](MODEL_CARD.md)). Concretely:

- Agreement `a >= 0.5`: noisy-ORed in as reinforcement (`agreeWeight`, default 0.5).
- Agreement `a < 0.5`: the score is pulled toward a floor instead of dropped
  to zero:
  - `checksumFloor` (0.7) -- only for a category whose validator checks real
    arithmetic the CNN cannot learn: `tc_kimlik`, `tr_vkn`, `iban`, `tr_iban`,
    `creditCard`.
  - `contextFloor` (0.8) -- raises whichever floor applies (never lowers it)
    when a category keyword sits next to the match (`tel`, `pasaport`,
    `plaka`, ...), so the CNN cannot overrule a plate or passport number
    just because the number itself looks unfamiliar to it.
  - `dictionaryFloor` (0.5) for a gazetteer hit, `floor` (0.25) otherwise.
- Categories with no CNN counterpart (`url`, `ipAddress`, `apiKey`, `swift`,
  `cryptoWallet`, `birthDate`, `socialHandle`, `geoCoordinates`, `username`,
  `password`, `cardCvv`, `pin`, `macAddress`, any custom pattern) pass through
  **unjudged**, at their pattern-tier score. So does a candidate reconstructed
  from spelled-out digit words: the model was never trained on spelled
  numbers.
- A **Luhn-failed card candidate** (13-19 digits, issuer-prefix-shaped, but
  the checksum fails) is a real thing in this mode only: it enters as a
  low-confidence `creditCard` candidate that needs a nearby card keyword or
  CNN agreement to clear `minConfidence`.
- A CNN identifier span (phone/email/ID/financial) with no overlapping
  pattern candidate at all is added at a discount -- `nerOnlyNumberWeight`
  (0.35) for phone/ID/financial, `nerOnlyWeight` (0.6) for email; CNN
  person/org/location spans are added exactly as in `pattern+dictionary+ner`.
- All seven knobs live under `config.detection.verify` and default as above;
  this mode's own default `minConfidence` is 0.4 when the caller sets none.
- Model/runtime unavailable -> same degrade-not-throw behaviour as
  `pattern+dictionary+ner`, with a `degraded: ["ner-verify: ..."]` note.

**Recommendation for Turkish production use: `pattern+ner-verified`.** It has
the best identifier precision of any mode (F1 0.934 on a
held-out identifier probe set, against 0.795 for the
pattern tier alone) and the best all-types recall on an external Turkish PII
benchmark (0.884), for a latency cost of roughly
**0.79 ms p50** per call versus
**0.84 ms** for `pattern+dictionary+ner` and well
under 0.1 ms for the zero-dependency `pattern` tier alone.
`pattern+dictionary+ner` remains the right choice only if you specifically
want the CNN's candidates to add recall and never subtract it -- e.g. a
review queue where a human looks at every flagged span and a false positive
costs a glance, not a decision.

## Why this exists

Commercial and open-source PII detectors (Microsoft Presidio, spaCy NER,
AWS Comprehend PII) are built English-first, and most treat Turkish -- when
they support it at all -- as one more spaCy language pack. That misses
Turkish-specific failure modes this package addresses directly:

- **The Turkish-I problem.** `"İstanbul".toLowerCase()` is `"i̇stanbul"` in
  a Turkish locale but `"istanbul"` under a naive ASCII fold, and
  `"I".toLowerCase()` is `"ı"` (dotless) in Turkish but `"i"` almost
  everywhere else. Gazetteer lookups need the Turkish-aware fold; generic
  text normalization needs the ASCII-safe one. This package keeps both,
  deliberately, as two separate functions in both languages
  (`fold`/`tr_fold` vs `foldGeneral`/`fold_general`) rather than picking one
  and getting the other case wrong.
- **A real, checksummed Turkish ID layer.** `tc_kimlik` (national ID) and
  `tr_vkn` (tax ID) validate their official checksum digits, not just digit
  count, so `12345678901` doesn't false-positive just because it's 11
  digits.
- **A small, auditable gazetteer instead of a full NER model as the only
  option.** 81 provinces, ~90 first names, ~70 surnames, common Turkish
  organization suffixes (`A.Ş.`, `Ltd. Şti.`, ...) -- enough to catch a
  large share of person/organization/location mentions with **zero
  dependencies and sub-millisecond latency**, before you ever need to load
  a model. NER is there as an opt-in accuracy upgrade, not a requirement.

## Cross-language parity

The JS and Python ports are two independent implementations of the same
algorithm, not one wrapping the other. Both are checked against the same
recorded fixtures (`packages/js/test/parity_fixture.json` and its NER/judge
counterparts) so a caller gets byte-identical spans and categories from
either language.

**Offsets are in each runtime's own string units.** JavaScript strings are
UTF-16 and Python strings are code points, so for text containing a non-BMP
character (an emoji) the integer offsets differ by one per such character.
Each is correct for slicing in its own language and `redact()` output is
identical in both; a caller moving offsets between runtimes must convert
them.

## Results

Measured on held-out and third-party evaluation data; see
[`benchmarks/BENCHMARK.md`](benchmarks/BENCHMARK.md) for the full tables and
methodology, and [`MODEL_CARD.md`](MODEL_CARD.md) for what the model was
trained and evaluated on.

| Benchmark | This package (`pattern+ner-verified`) | Reference |
|---|---:|---|
| Turkish held-out (same synthetic distribution as training), strict span F1 | 0.934 | -- |
| Turkish homonym minimal-pair challenge, strict F1 | 0.823 | `akdeniz27` Turkish BERT NER: 0.773 |
| External CC0 Turkish PII benchmark, all-types recall | 0.884 | -- |
| External CC0 Turkish PII benchmark, PER/ORG/LOC recall | 0.852 | `akdeniz27` Turkish BERT NER: 0.871 |
| English Text Anonymization Benchmark, strict span F1 | 0.409 | BERT 0.262 / Presidio 0.209 / spaCy 0.210 |
| English Text Anonymization Benchmark, official token recall | 0.682 | fine-tuned RoBERTa (published baseline): 0.906 |

**This package comes off worse on the Text Anonymization Benchmark than on
our own tests, on purpose left in.** TAB scores against a much wider
definition of "identifying" than this package's category list (case numbers,
nationalities, generic quantities are all in scope for TAB and out of scope
here), and a model trained specifically for anonymising court text still
leads by a wide margin on official token recall. Read that row as "this is
not a court-redaction tool," not as a bug.

## Known gaps in detection quality

- **The homonym challenge is not an unseen-word test.** Its words (Deniz,
  Umut, Can, ...) also appear as person names in the model's training data,
  so the number above measures telling a *known* name from the same
  everyday word, not handling a word never seen as a name.
- **Turkish names on real third-party text are still slightly behind a much
  larger Turkish BERT NER model** on pure PER/ORG/LOC recall (see the table
  above), while running at a fraction of the size and latency.
- **English is secondary.** Training data and tuning effort are
  Turkish-first; the TAB numbers above reflect that.
- **`username`/`password` are keyword-anchored and off by default**: a value
  with no introducing keyword is never found, and a bare keyword in ordinary
  prose is a common false trigger, which is why these stay opt-in.
- **CNN-only identifier spans are deliberately down-weighted**: the regex
  front stays in charge of whether a number-shaped entity exists at all.
- **`birthDate`, when enabled, matches every calendar-valid date**, not only
  birth dates -- it has no way to tell them apart without a keyword.
- **Resident memory and cold-load latency for the current
  15-label / 1.45 MB model have not been
  re-measured** since an earlier, smaller version of the tagger; treat the
  model-size figure above as current and other resource figures as pending
  remeasurement.

## What is in here

| Path | What it is |
|---|---|
| `packages/js/` | the `@cognipeer/pii` npm package (CommonJS, Node 18+) |
| `packages/python/` | the `cognipeer-pii` PyPI package (import name `cognipeer_pii`) |
| `MODEL_CARD.md` | architecture, training data (at the licence/attribution level -- see `NOTICE`), and evaluation summary for the bundled model |
| `benchmarks/` | headline evaluation numbers for the shipped model |

## Licence

MIT -- see [`LICENSE`](LICENSE). Third-party dataset attributions for the
bundled model: [`NOTICE`](NOTICE).
