# Automatic Cardinal, Decimal, and Year Formatting

Voice Muffin formats spoken en-US numbers during the pure transcription render.
The feature is automatic by default; `numeral` remains a strict one-shot
override, and `literal` protects the next complete numeric phrase.

The supported semantic range is signed cardinals through `999,999,999`, exact
decimals with up to 12 fractional digits, and the documented year readings in
the inclusive configured range (1900 through 2100 by default). Ordinals, true
fractions, currency, percentages, scientific notation, and spoken `plus` are
not supported numeric forms.

## Where conversion happens

The text path is:

```text
recognition -> directive interpretation -> candidate scanning -> semantic parsing
            -> number formatting -> capitalization/spacing -> final OpText
```

Recognition supplies canonical text. Directive interpretation removes leading
and inline directive phrases and builds the effective state for each retained
text segment. The renderer then scans those segments for numeric candidates,
parses them without floating point, and applies number formatting before
capitalization, external smart spacing, and final `OpText` construction.

This distinction matters diagnostically:

- `numbers` recognized upstream as `it's` is a recognition substitution. The
  number parser never received `numbers` and cannot repair it.
- `recognition_no_text` means recognition supplied no text. Candidate scanning
  and rendering did not run.
- A `NumberRenderDecision` proves that recognized text reached numeric
  scanning. Recognition evidence and render evidence remain separate.

`number` and `numbers` are ordinary dictation words. They are neither numeric
vocabulary nor directive aliases. Only the exact directive `numeral` forces a
numeric target.

## Candidate opening and release

Scanning is transactional. It can look ahead without committing ordinary words
to a numeric candidate.

A candidate opens immediately at:

- a digit token, including a signed digit token such as `-5`; or
- a value word such as `zero`, `five`, `nineteen`, or `twenty`.

The following words open a tentative envelope only when the next token has a
numeric role:

- signs: `minus`, `negative`;
- decimal markers: `point`, `decimal`;
- the fractional/year zero word `oh`;
- scale words such as `hundred`, `thousand`, and `million`; and
- unsupported numeric operators/scales such as `plus` and `billion`, so a real
  attempted numeric construction can be diagnosed atomically.

If lookahead reaches ordinary text or the end, the tentative word is released
silently. It produces no candidate and no number decision:

| Text | Numeric candidates |
| --- | --- |
| `negative thoughts then twenty five` | `twenty five` |
| `good point then twenty five` | `twenty five` |
| `oh well then twenty five` | `twenty five` |
| `million reasons` | none |

`and` never opens a candidate. The parser consumes it only after a hundred when
the following sub-hundred group completes. Otherwise it backtracks before
`and`, leaving the connector as ordinary text:

- `one hundred and five` is one candidate, `105`.
- `one hundred and Mary saw two` contains `one hundred` and `two`; `and Mary
  saw` is ordinary text.
- `one and two` contains two independent cardinal candidates.
- `one hundred and` parses `one hundred`; the trailing `and` is released.

General cardinal grammar does not consume `and` after `thousand` or `million`.
The enumerated two-thousand year forms do accept it.

## Complete parses, malformed envelopes, and precedence

At one start position, the parser may find more than one complete meaning. The
single selection rule is:

1. choose the complete parse consuming the most source tokens;
2. at equal length, prefer `year` over `decimal` over `cardinal`.

A valid numeric prefix followed immediately by more hard numeric vocabulary is
not converted partially. The complete contiguous envelope is malformed. For
example:

- `point hundred` is malformed because a fraction must contain digits;
- `one point hundred` is malformed;
- `twenty five six` is one malformed envelope, not `25` followed by `6`;
- `one million million` is malformed scale ordering; and
- `one billion` is an unsupported numeric form.

Released soft words and an uncommitted `and` are outside the malformed
envelope. Automatic rendering preserves one malformed envelope, records one
`skipped` decision, and resumes scanning after it. A pending `numeral` instead
rejects when its first actual target is malformed.

Current failure reasons are `mixed_words_digits`, `number_like_tail`,
`ambiguous`, `out_of_range`, `unsupported_form`, `invalid_arrangement`, and
`fraction_too_long`.

## Cardinal grammar

The parser supports zero and strictly descending `million`, `thousand`, and
`hundred` groups through `999,999,999`.

Accepted examples include:

| Spoken form | Value |
| --- | ---: |
| `zero` | 0 |
| `ninety nine` / `ninety-nine` | 99 |
| `one hundred five` | 105 |
| `one hundred and five` | 105 |
| `one thousand five` | 1,005 |
| `one million two hundred thirty four thousand five hundred sixty seven` | 1,234,567 |
| `negative five` / `minus five` | -5 |

Only a tens-plus-unit hyphen is normalized as a compound numeric token, such as
`fifty-three`. Scale ordering must descend, each scale may appear only in its
valid position, and the result must not exceed the configured maximum scale or
the global ceiling.

Spoken signs always make a cardinal render numerically in automatic mode, even
when the unsigned magnitude is below the mixed-style threshold.

## Decimal grammar

Decimals are exact strings; no binary floating-point conversion occurs.

- A leading decimal marker implies a numeric whole part of zero while preserving
  its omission in rendered text: `point five` becomes `.5`, and `point oh five`
  becomes `.05`.
- Both `point` and `decimal` are accepted.
- A fraction may be spoken digit by digit. `zero` and `oh` both represent a
  fractional zero: `one point oh five` becomes `1.05`.
- One complete `0..99` fractional group is accepted. `one point fifty-three`
  becomes `1.53`, while `one point fifty` becomes `1.50`.
- Fractional width and trailing zeroes are preserved.
- The default and absolute maximum is 12 fractional digits.

Grouping, when enabled, applies to a newly rendered decimal's integer part.
The configured decimal separator is used in the result.

## Year grammar

Only the following common shapes receive the ungrouped `year` interpretation.
They must fall inside `numbers.year.minimum..maximum` (1900 through 2100 by
default).

| Shape | Examples |
| --- | --- |
| paired century | `nineteen eighty four` -> `1984`; `twenty twenty six` -> `2026` |
| explicit zero suffix | `twenty oh six` / `twenty zero six` -> `2006` |
| hundred form | `nineteen hundred` -> `1900`; `nineteen hundred and five` -> `1905` |
| two-thousand form | `two thousand five` -> `2005`; `two thousand and five` -> `2005`; `two thousand twenty six` -> `2026` |
| upper boundary | `twenty one hundred` / `two thousand one hundred` -> `2100` |

A paired-century single-digit suffix requires `oh` or `zero`. Therefore
`twenty five` is cardinal `25`, not year `2005`.

The year interpretation wins an equal-length tie. The enumerated form
`nineteen hundred five` is therefore year `1905`. By contrast, `one thousand
nine hundred five` is not an enumerated year shape; it is cardinal `1,905` and
uses cardinal grouping.

## Automatic, `numeral`, and `literal`

The precedence within each retained text segment is:

1. identify punctuation and complete valid/malformed numeric envelopes;
2. let pending `literal` protect the earliest eligible complete phrase;
3. let pending `numeral` target the first unprotected valid or malformed
   numeric candidate;
4. apply automatic formatting to every remaining non-overlapping candidate;
5. apply spoken punctuation, capitalization, spacing, and final text assembly.

Automatic behavior is controlled by the number styles:

- default mixed cardinal style preserves unsigned `zero` through `nine` and
  converts values 10 and above;
- signed cardinals, decimals, and years render as digits by default;
- already-digitized recognizer output is preserved automatically, without
  adding grouping; and
- grouping applies only to cardinals and decimal integer parts that the
  renderer newly creates. Years remain ungrouped unless explicitly enabled.

`numeral` skips released ordinary words. Its explicit numeric intent enables
the reviewed integer homophone repairs (`to` -> `two`, `for` -> `four`, and so
on), then forces its first actual valid target to digits regardless of
automatic styles. A malformed repaired or exact target rejects the complete
render and preserves pending state. Text with no numeric target inserts
normally and leaves `numeral` pending. Automatic dictation never enables these
repairs.

The `o` -> `oh` repair accepts recognizer spellings such as `three o one` -> `301`
in numeric command slots, Show's general recognition, and explicit `numeral`
requests. A standalone `o` still is not a number.

`literal` protects the complete valid or malformed numeric envelope from both
automatic and explicit conversion. If `literal` protects the only target while
`numeral` is also pending, only the literal one-shot is applicable; `numeral`
remains pending.

All one-shot consumption remains complete-delivery-only. Preparing a proposal,
a render rejection, preflight refusal, partial delivery, failed delivery, or
indeterminate delivery never commits consumption.

## Configuration

Transcription-guideline schema version 2 is required. Schema version 1 fails
with an explicit unsupported-schema error. The shipped baseline is:

```yaml
schema_version: 2
# ...
baseline:
  # ...
  numbers:
    automatic: true
    cardinal:
      style: mixed
      mixed_minimum: 10
      maximum_scale: million
    decimal:
      style: digits
      separator: "."
      maximum_fraction_digits: 12
    grouping:
      enabled: true
      separator: ","
      sizes: [3]
      minimum_integer_digits: 4
    year:
      style: digits
      minimum: 1900
      maximum: 2100
      grouping: false
```

Cardinal `style` accepts `spoken`, `mixed`, or `digits`. Decimal and year
`style` accept `spoken` or `digits`. `maximum_scale` accepts `hundred`,
`thousand`, or `million`.

Grouping sizes are read from right to left and repeat the final size:

- `[3]` renders `1234567` as `1,234,567`;
- `[3, 2]` renders it as `12,34,567`.

The decimal and grouping separators must differ. Each may be dot, comma,
ordinary space, NBSP (`U+00A0`), or narrow NBSP (`U+202F`). Group sizes,
thresholds, fraction limits, scale, year range, and separators are validated at
configuration load.

Partial number overrides are allowed at user, profile, endpoint, and execution
observation layers. Every number leaf has ordinary guideline source tracking.
The shipped `endpoint-code` overlay disables grouping for code targets.

### Common locale-style examples

US:

```yaml
numbers:
  decimal: {separator: "."}
  grouping: {enabled: true, separator: ",", sizes: [3]}
```

European:

```yaml
numbers:
  decimal: {separator: ","}
  grouping: {enabled: true, separator: ".", sizes: [3]}
```

Indian grouping:

```yaml
numbers:
  grouping: {enabled: true, separator: ",", sizes: [3, 2]}
```

Space or nonbreaking-space grouping:

```yaml
numbers:
  grouping: {enabled: true, separator: " ", sizes: [3]}
# Use "\u00a0" for NBSP or "\u202f" for narrow NBSP in generated data.
```

All number properties, the guideline semantic digest, and the number-catalog
identity participate in the application configuration generation.

## Shared explicit-intent repairs and recognition bias

Integer command slots use the same semantic parser. They accept cardinal and
year readings, reject decimal readings, and then apply the slot's existing
`min` and `max` bounds. Reviewed homophone repair (`to` -> `two`, `for` ->
`four`, and so on) is limited to explicit numeric intent: an integer command
slot or an active `numeral` directive. Automatic dictation always uses the
exact recognized catalog form.

Parser vocabulary and hard recognition bias are intentionally separate:

- automatic formatting does not inject every numeric word into the global
  Vosk command grammar;
- an integer slot exports canonical cardinal/year vocabulary and only the
  scale/sign words allowed by its bounds; and
- `oh` is parser-only and is never exported to the hard Vosk grammar. The
  unconstrained general lane may still recognize it, while `zero` is the
  equivalent biased form for years and fractions.

## Diagnostics

Every genuine candidate considered by active automatic formatting produces one
`NumberRenderDecision`; strict `numeral` produces one decision for the target
it converts or rejects. Released `oh`, `point`, signs, scales, and `and` never
produce decisions.

A decision records:

- `source`: `automatic` or `numeral`;
- `kind`: `cardinal`, `decimal`, `year`, or `malformed`;
- `outcome`: `converted`, `preserved`, `skipped`, or `rejected`;
- `reason`;
- exact `text` and exact rendered `output`; and
- token and character spans; and
- ordered homophone `repairs`, each with its token index plus exact observed
  and canonical tokens. Automatic decisions always carry an empty repair list.

Successful conversions retain the existing `number_digits` applied transform.
The pure `TextInsertionProposal`, typed render failures, and terminal
`MixedTextConsumed` evidence retain number decisions. In `run_commands`, find
the `mixed_text` row and inspect `number_decisions=[...]` beside
`text_transforms`. One logical row can wrap visually.

Representative successful evidence:

```text
number_decisions=[{'source': 'automatic', 'kind': 'year', 'outcome': 'converted', 'reason': None, 'text': 'twenty twenty six', 'output': '2026', 'token_span': (0, 3), 'character_span': (0, 17), 'repairs': []}]
```

Representative repaired `numeral` evidence:

```text
{'source': 'numeral', 'kind': 'cardinal', 'outcome': 'converted', 'reason': None, 'text': 'to', 'output': '2', ..., 'repairs': [{'token_index': 0, 'observed': 'to', 'canonical': 'two'}]}
```

Representative automatic malformed evidence:

```text
{'source': 'automatic', 'kind': 'malformed', 'outcome': 'skipped', 'reason': 'invalid_arrangement', 'text': 'one point hundred', 'output': 'one point hundred', ...}
```

Representative strict failure evidence appears on the terminal `mixed_text`
row with `stage=render`, a failure code such as
`text_render_malformed_number_phrase_number_like_tail`, and a decision whose
`source='numeral'`, `outcome='rejected'`, and exact `text` names the rejected
envelope. The target application remains unchanged because rendering failed
before `OpText` delivery.
