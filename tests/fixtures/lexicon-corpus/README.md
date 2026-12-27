# M127 lexicon quality-gate corpus

This corpus feeds the quality gate, the measurement that decides whether the
phonetic matcher is trusted to rewrite dictation without asking:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.benchmark_phonetics --gate
```

## What this corpus is, and is not

**Every sentence here was written by hand.** The M127 plan asks for
*recognizer-produced* text collected with `voice_muffin.devtools.record_utterances`,
and this is not that. Hand-written prose contains none of the substitution
errors a real recognizer makes, so what the gate measures against this corpus
is the matcher's **self-consistency** — that it applies what it should and
leaves ordinary English alone — and not its accuracy on live speech. The
numbers read optimistically and should be quoted that way.

The corpus is deliberately small enough to read in one sitting, so a surprising
gate result can be traced to a specific sentence rather than buried in a
distribution.

**Upgrade path.** To measure real accuracy, dictate ordinary prose and
vocabulary-bearing sentences through `record_utterances`, take the recognized
text from the run directory's utterance JSON, and append those sentences here
in the same format. Nothing about the gate changes; only the evidence improves.
Raise `[lexicon.gate] min_unchanged_sentences` and `min_mixed_sentences` in
`config/default.toml` once the corpus is large enough to support the limits it
is being held to — at 68 sentences the false-change rate can only take the
values 0, 1/68, 2/68 and so on, so a 0.5 % limit really means "no false
changes at all".

## Files

| File | Contents |
| --- | --- |
| `vocabulary.json` | 100 vocabulary entries in `LexiconStore` layout, each with an `auto` pronunciation and one or two `sounds_like` respellings. |
| `unchanged.jsonl` | Ordinary sentences that must come out unchanged. One `{"id", "text"}` per line. |
| `mixed.jsonl` | Sentences containing a respelling the matcher should replace. One `{"id", "text", "expected": [{"start", "end", "entry_id"}]}` per line, with character spans into `text`. |
| `near-miss.jsonl` | Read only by `--chooser`, never by the gate. Sentences where one vocabulary word of 5-8 phones is misspelled by about one sound (`grafona`, `podmen`), in the `mixed.jsonl` format. |
| `homophones.jsonl` | Read only by `--chooser`. 32 sentences that each hold one wrong member of a shipped homophone set or spelling-variant group (`we should meet their at noon`). The `mixed.jsonl` format with `replacement`, the intended member, in place of `entry_id`. Also hand-written, so it measures self-consistency, not field accuracy. M132B tuned `catalog_frequency_weight`, `min_catalog_score` and `catalog_last` on it. |
| `homophones-multi.jsonl` | Read only by `--chooser`'s column report (M132D). 23 sentences that each hold two or three wrong catalog members, in the `homophones.jsonl` format with one `expected` entry per wrong word. Hand-written, so it measures self-consistency, not field accuracy. It is the evidence for applying the column view without "done" (M132D S14): how often the intended picks would fill every column. |
| `sound-alikes.jsonl` | Read only by `--chooser`'s sound-alike report (M200). 65 sentences that each hold one wrong ordinary word that sounds close to the intended one (`we walked along the peach` for `beach`), in the `homophones.jsonl` format. `//` comment lines group them by class: voicing, vowel, consonant, inflection and two-edit. No pair is a shipped catalog pair. Hand-written, so it measures self-consistency, not field accuracy. M200 tuned the distance table, the shipped list's floor and the sound-alike weights on it. |
| `vocabulary-close.jsonl` | Read only by `--chooser`'s sound-alike report (M200). 25 sentences in the `mixed.jsonl` format whose heard form is ordinary words that sound close to a corpus vocabulary entry without being one of its respellings (`data dug` for Datadog). M200 tuned `vocabulary_min_similarity` on it. |

`vocabulary.json` carries cached phones stamped with the eSpeak build that
wrote them. The gate and the chooser report use them when that stamp matches
the installed eSpeak. Otherwise they re-pronounce the vocabulary in memory.
Neither ever writes the file back.

## Measured behaviour

The recall figure is dominated by one deliberate design decision rather than by
matcher error. Nineteen of the fifty expected replacements are held back by the
**common-word guard**: respellings such as `air flow`, `data dog`, `pie test`
and `click house` consist entirely of ordinary English words, so the scoring
formula charges `common_word_penalty` and the match is offered to
`correct that` instead of being applied silently. Each of those scores exactly
0.731, the value the plan's own calibration predicts for a perfect match made
of common words.

Which words count as ordinary is set by `[lexicon.scoring]
common_word_min_count`, a count in the shipped word-frequency list. M132B
chose it by re-running this gate at several cut points of that list (2026-09-30):

| Rank cut | Count | Common words | False-change | Precision | Recall | Gate |
| --- | --- | --- | --- | --- | --- | --- |
| 5,000 | 6815 | 5,000 | 0.0000 | 1.0000 | 0.80 | pass |
| 10,000 | 2435 | 10,003 | 0.0000 | 1.0000 | 0.70 | pass |
| 12,000 | 1823 | 12,003 | 0.0000 | 1.0000 | 0.64 | pass |
| 15,000 | 1273 | 15,001 | 0.0000 | 1.0000 | 0.62 | pass |
| 20,000 | 784 | 20,004 | 0.0000 | 1.0000 | 0.54 | pass |
| 30,000 | 379 | 30,010 | 0.0000 | 1.0000 | 0.40 | fail |
| 40,000 | 218 | 40,045 | 0.0000 | 1.0000 | 0.28 | fail |
| whole list | 159 | 46,965 | 0.0000 | 1.0000 | 0.28 | fail |

The shipped value is 1273, the rank-15,000 cut, chosen by the user on
2026-10-01. It sits between the cut that keeps the 0.70 recall of the earlier
dictionary-based list (rank 10,000) and the broadest cut that still passes
(rank 20,000): it gives up some recall to guard ordinary words such as
`flask`, `rust` and `python` against a vocabulary entry of the same sound. A
broader set guards more words, but the frequency list also counts lowercased
names and rare tokens, so the further the cut goes the more it guards the
respellings themselves.

That is the guard doing its job: a vocabulary entry must not silently rewrite
ordinary speech. The remedy the design provides is the per-entry `boost`, and
one positive GUI step (+1.0 logit) lifts such a candidate to 0.881, past the
0.85 apply threshold. A user who only ever says "air flow" to mean Airflow
raises the boost on that entry.
