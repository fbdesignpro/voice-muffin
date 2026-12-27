# Nearby phonetic selection

Voice Muffin can resolve a recognized phrase such as `right` to nearby captured
`write`. It uses Phonemizer 3.3.0 with eSpeak NG 1.52.0 and RapidFuzz's normalized
Levenshtein distance over phoneme tokens. No audio phoneme model or CMUdict is
needed. Correction learning and custom vocabulary are future consumers of the
`PronunciationProvider` batch interface.

## Setup and behavior

From the repository root, with the included Python environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m voice_muffin.devtools.prepare_phonetics
```

The preparation command downloads checksum-pinned official artifacts, extracts
the MSI into `build/` without a system-wide installation, and verifies native
pronunciation. Windows Installer may require elevation for administrative
extraction. Subsequent staging can use `--offline` with the cached downloads.
For Linux source execution, install the distribution's eSpeak NG shared library
and data package. No Windows files are imported on that path.

`[phonetics]` in `config/default.toml` enables fallback and selects `en-us`.
Set `enabled = false` to disable it. Explicit `library_path` and `data_path`
override environment variables, then bundled/staged paths, then system discovery.
An unusable native provider disables phonetic matching for the session and records
the cause; exact matching remains available.

Exact captured lookup, evidence-backed leading-`to` repair, and eligible exact
retained-dictation lookup take precedence. Phonetic discovery uses only captured
before/selected/after text, excluding selection gaps, line breaks, embedded
objects and possibly incomplete words at truncated outer edges. A uniquely
localized document anchor lets the chosen nearby span use document coordinates
for direct UI Automation. Execution verifies the captured spelling and signature;
it does not rescore changed document text.

Defaults: minimum similarity 0.80, proximity band 0.05, maximum 16 lexical tokens
per query/candidate, 8,192 cached word pronunciations, one worker. Among scores
within the band of the best match, the nearest caret/selection boundary wins.
Ties prefer forward, overlap, backward, then source offset. Enclosing spans with
no score improvement are discarded. Spelling boundaries may differ between the
query and candidate; punctuation inside a selected span is retained.

## Copy diagnostics

The recognition log's **Copy** button exports the readable summary followed by
**Detailed evidence**, including all retained structured entries. This is normal
application behavior, including portable builds. The compact panels are unchanged.
Recognized text, model alternatives, target spelling, phonemes, candidate scores,
backend details and captured/read-back text remain visible when supplied.
Missing context snapshots and password classifications do not hide other evidence.

For a phonetic selection, paste the copied output into a text editor and find
`context.text_target_resolution` under **Detailed evidence**. Verify
`phonetic_status=matched`, `phonetic_text="write"`, `phonetic_similarity=1.0`,
and populated `phonetic_query_phones` and `phonetic_phones`. The **Phonetic
comparison** table lists every searchable word and scored multiword span, with
phonemes, similarity, phone edits, caret gap in characters, direction, source
offsets and its selection/rejection reason. The rule appears above the rows and
the final decision below them. Single words rejected by the phone-length bound
still get diagnostic scores; structurally excluded words and unscored multiword
spans are not candidates. The structured event/JSON export retains both the full
`phonetic_candidates` collection and the compact `phonetic_shortlist`.
This requires recognition of `right` against nearby `write`, as in the smoke
checks below; an exact match does not need phonetic evidence.

`<unavailable>` means that particular evidence was not supplied. Empty text is
shown as `""`. An explicit `[debug] allow_sensitive_transcript_text = false`
opt-out is shown as `<omitted by configuration>` for text-target evidence. The
default text setting applies consistently to runtime event consumers and Copy.

## Worker benchmark

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.benchmark_phonetics --recognition-load --output build/phonetics-benchmark.json
```

This measures lookup on 4,000 characters from the README, with repeated recorded
speech being decoded by Vosk Small concurrently. It does not capture a microphone.
Five trials on the development machine on 2026-09-15 gave these medians:

| Jobs | Cold backend/cache | Cached lookup | Cached context, new query |
| --- | ---: | ---: | ---: |
| 1 | 151 ms | 3.1 ms | 3.1 ms |
| 2 | 247 ms | 4.1 ms | 57.2 ms |
| 4 | 294 ms | 5.5 ms | 57.7 ms |

These are machine-specific observations, not timing guarantees. The first cold
trial also includes Python imports/process startup; later trials may reuse worker
processes. `jobs` remains configurable for different workloads. Spawned workers
receive explicit native-library/data initialization. Frozen Windows builds use
the standard multiprocessing backend supported by PyInstaller's `freeze_support`.

## Actionable smoke checks

1. Run the deterministic offline command:

   ```powershell
   .\.venv\Scripts\python.exe -m voice_muffin.devtools.command_repl --context-json tests/fixtures/phonetic-selection-context.json --utterance "select right"
   ```

   Below the terminal's **Match Ranking** table, look for
   `Selected command: edit.select_text` and the `Resolved text:` line containing
   `text='write'` with `strategy=phonetic`. Following those lines, the
   `repl text_target_resolution` line must include
   `match_strategy='phonetic'`, `phonetic_status='matched'`,
   `phonetic_text='write'`, `phonetic_similarity=1.0`, `phonetic_phone_edit_distance=0`,
   `target_start=7`, and `target_end=12`. One logical line wraps visually.
   The dry-run fixture has no visible effect in another application.

2. Run the same command with `--utterance "cursor before right"` and then
   `--utterance "cursor after right"`. Look in that same terminal line for
   `edge='before'` or `edge='after'`, respectively, and the same `write` target.

3. Run the live session:

   ```powershell
   .\.venv\Scripts\python.exe -m voice_muffin.devtools.run_commands --live
   ```

   In Notepad, type `Please write here.` and place the caret immediately after
   `write`. Say **select right**. Look in Notepad: only `write` should be selected.
   Say **cursor before right** and then **cursor after right**. Look in Notepad:
   the caret should move to the beginning and then the end of `write`.
   Look in the session terminal, in the command-matching/target-resolution
   section: the standalone `<utterance-id> text_target_resolution` line occurs
   after `matched` and before execution. A representative excerpt is
   `match_strategy=phonetic phonetic_status=matched phonetic_text='write'
   phonetic_similarity=1.0 phonetic_phone_edit_distance=0` (fields have other fields between
   them). The recognition section must show a payload spelled `right`; if the
   engine instead recognizes `write`, exact matching is correct and the offline
   fixture remains the deterministic phonetic proof.

4. Add `right` to the same Notepad document and say **select right** again.
   Look in Notepad: the literally spelled `right` should be selected even if a
   `write` is nearer. Look in the terminal target-resolution line for
   `match_strategy=exact_normalized`.

## Portable distribution

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.build_release --repo-root .
```

The builder checks the staged manifest, copies native data beside the executable,
records exact package versions and native hashes, and includes source archives
and license notices. eSpeak/Phonemizer's GPL-covered combined distribution must
comply with GPLv3; see the bundled `phonetics/espeak-ng/NOTICE.txt` and `COPYING`.
The current Voice Muffin source, including dirty working-tree changes, is bundled
in `sources/voice-muffin.zip`.

Copy the built folder to another path containing spaces, disconnect networking,
and run from a different working directory:

```powershell
& 'D:\path with spaces\VoiceMuffin\VoiceMuffin.exe' --verify-bundle 'D:\path with spaces\verification.json'
```

Replace the two example absolute paths with the copied folder/report locations.
Look in the JSON report: `success` must be `true`; the `checks` entry named
`phonetics` must have `status: "passed"`, nonempty equal `right`/`write` phone
sequences, `score: 1.0`, and passing `parallel_jobs` entries for 2 and 4. The verifier
supplies the bundled native paths explicitly and requires no system eSpeak or
network. No application text, caret or selection should change during verification.
