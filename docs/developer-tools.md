# Voice Muffin Developer Tools

Run the developer tools from the root of your Voice Muffin checkout using
the project virtual environment.

```powershell
.\.venv\Scripts\python.exe -m <module>
```

Most tools read `config/default.toml` unless `--config` is provided. Current
defaults are 16 kHz mono PCM, 20 ms audio blocks, WebRTC VAD endpointing, debug
outputs under `debug_runs`, and the immediate Vosk path from
`[models].vosk_small_path`.
The five command-pack tools use `[commands].packs_dir`; an explicit `--packs`
always overrides that value.

Developer tools never read the personal `settings.toml`
(`%LOCALAPPDATA%\Voice Muffin\settings.toml`), and they look up relative model
paths only from the current working directory, which should be the checkout
root. The GUI differs on both counts: it applies `settings.toml` over the base
configuration and looks for models under the personal data folder before the
checkout. To make a GUI run match a tool's configuration, launch it with
`--no-user-settings`:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.gui --config .\config\default.toml --no-user-settings
```

**DEBUG → Startup details** in the GUI, and the console of a source GUI run,
show what that run used, one logical line per record:

```text
settings_load state=applied write=allowed base="...\config\default.toml" overlay="...\Voice Muffin\settings.toml"
settings_override key=whisper.beam_size base=5 override=3
model_lookup role=quality origin=user result=missing path="...\Voice Muffin\models\.managed\small\active.json" missing=["active.json"]
model_lookup role=quality origin=user result=missing path="...\Voice Muffin\models\whisper\small.en" missing=["model directory"]
model_lookup role=quality origin=application result=selected path="...\models\whisper\small.en"
```

`state` is `absent` (no file), `applied`, `rejected` (the whole file was
ignored; `error_type` and `error` follow) or `disabled` (`--no-user-settings`).
`write=blocked` means a model choice would not be saved this run. Each
`model_lookup` result is `missing`, `incomplete` (with `missing=[...]`),
`inaccessible` (with `error=`) or `selected`; a selected path is the tree
handed to the model loader, not proof that it loaded.

## Quick Manual Test Order

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.validate_packs
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon validate
.\.venv\Scripts\python.exe -m voice_muffin.devtools.punctuation validate
.\.venv\Scripts\python.exe -m voice_muffin.devtools.audit_port
.\.venv\Scripts\python.exe -m voice_muffin.devtools.list_audio_devices
.\.venv\Scripts\python.exe -m voice_muffin.devtools.check_vosk_model
.\.venv\Scripts\python.exe -m voice_muffin.devtools.show_context
.\.venv\Scripts\python.exe -m voice_muffin.devtools.inspect_caret_anchor --focus-delay 5
.\.venv\Scripts\python.exe -m voice_muffin.devtools.show_chooser --anchor=400,300,2,18 --fixture basic --timeout 20
.\.venv\Scripts\python.exe -m voice_muffin.devtools.inspect_show_targets --max-targets 25
.\.venv\Scripts\python.exe -m voice_muffin.devtools.run_commands --transcribe-only
.\.venv\Scripts\python.exe -m voice_muffin.devtools.run_commands
```

Only use `--live` after dry-run behavior looks correct.

## Command Pack Tools

### Mouse-wheel actions

The `wheel` action sends vertical wheel notches at the current pointer location:

```yaml
schema_version: 1
category: { id: examples, label: Examples }
commands:
  example.wheel_down:
    spoken: ["wheel down [<n>]"]
    slots:
      n: { type: integer, min: 1, max: 99, default: 3 }
    auto_release: false
    do: [ { wheel: { direction: down, notches: "{n}" } } ]
```

Set `pointer_target: active_window_center` to resolve the live foreground
window, move to the center of its outer bounds, and send the same wheel records:

```yaml
  example.scroll_down:
    spoken: ["scroll down [<n>]"]
    slots:
      n: { type: integer, min: 1, max: 99, default: 3 }
    window_precondition: false
    auto_release: false
    do:
      - { wheel: { direction: down, notches: "{n}", pointer_target: active_window_center } }
```

`direction` is `up` or `down`. `notches` accepts an integer, a decimal integer
string, or an exact integer-slot reference such as `"{n}"`. Omitting the action's
`notches` field defaults to one; the shipped voice commands instead supply their
own optional slot, whose authored default is three. Resolved counts must be
1-99, which bounds how long one paced command runs; booleans, fractions, zero,
and out-of-range values are rejected before input. Wheel commands remain
`single_only` and preserve modifiers with `auto_release: false`, matching click.
`pointer_target` is either the default `current` or `active_window_center`.

Windows emits one marked `MOUSEEVENTF_WHEEL` record per notch, with +120 for up
and -120 for down, each in its own `SendInput` call separated by the cancellable
`[actions].wheel_notch_interval_ms` pause (10 ms by default), like a physical
wheel. Two alternatives failed. One batch of about 20 or more notches overflowed
Windows' mouse input buffer: Windows dropped some notches and beeped while
`SendInput` still reported every record inserted. One record carrying the
summed delta scrolled Chromium-based applications such as Claude far less than
the same number of single notches.

With the default `current` target, wheel input does not move the pointer,
click, or change focus; each notch lands wherever the pointer is when it is
sent. Cancellation is checked before the first notch and during every pause,
and stops the remaining notches; notches already submitted cannot be withdrawn.
A rejected notch stops the command without a keyboard fallback or retry. The
existing foreground preflight still applies when context provides a guard.

For `active_window_center`, Windows reads `GetForegroundWindow` and the outer
`GetWindowRect` under per-monitor-v2 DPI awareness, then submits one absolute
move together with the first notch in one marked batch; the remaining notches
follow at the pointer's location, paced as above. The shipped `scroll` commands
set `window_precondition: false`, so a foreground change retargets the new live
window. Missing or unusable geometry falls back before submission to paced
notches at the old pointer location. A partial `SendInput` result is never
retried because the move may already have been accepted.

Plans render as `mouse_wheel(direction=down, notches=3)`. On a successful live
`executed` row, `effects=1/1` counts one wheel operation and
`evidence=input_delivered` means Windows accepted the input, not that a pane
visibly scrolled. Dry-run rows instead use `evidence=not_applicable` and include
`simulated=true` in `details`. Native failures retain `requested_records`,
`inserted_records`, `send_error`, and `inserted_roles` diagnostics; wheel
records hold no button and therefore require no release cleanup.
Centered plans additionally render `pointer_target=active_window_center`; live
details report either `pointer_move=moved`, coordinates, and
`fallback=not_used`, or `pointer_move=skipped`, `fallback=wheel_in_place`, and
`fallback_reason=<reason>`.

### `voice_muffin.devtools.validate_packs`

Loads YAML command packs, validates them, and prints a summary table.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.validate_packs [--config PATH] [--packs PATH] [--command-data-dir PATH] [--show-slots]
```

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--config PATH` | `config/default.toml` | TOML config path. |
| `--packs PATH` | `[commands].packs_dir` | Command packs directory override. |
| `--command-data-dir PATH` | `[commands].data_dir` | Folder of the user's `commands.json`; both overrides enter the configuration, so the tool sees the runtime's effective commands and identity. |
| `--show-slots` | off | Print effective slot policies, including integer homophone repair. |

Exit code is `1` if pack validation has errors. The summary counts categories,
declared commands and formatters by their real kind (a command with variants is
one declaration), and the compiled specs (one per variant). It also prints the
content-addressed configuration generation and command-pack digest plus the
directive catalog version, locale, and semantic digest. These values identify
the exact config/data authority used by a run without exposing transcript
content.

Example:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.validate_packs
```

### `voice_muffin.devtools.export_vosk_grammar`

Exports a JSON word list for Vosk grammar-constrained recognition. The word list
contains literal pattern words, choice-slot words, canonical integer words,
spoken key chord vocabulary, every finite `character_sequence` word used by the
shipped spelling command, configured directive words, and `[unk]`. Typed
integer repair never adds its
homophone surface forms or repair provenance to this grammar; an independently
declared literal or dynamic context term retains its own source only.
Integer slots export the bounded cardinal/year vocabulary and scales they can
consume. Parser-only `oh` is deliberately absent from this hard grammar; use
`zero` as the constrained equivalent, while unconstrained general recognition
may still supply `oh` to the shared parser.
Locale-scoped directive repair follows the same rule: `know -> no` affects
interpretation and catalog provenance, never grammar generation or bias
vocabulary versioning.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.export_vosk_grammar [--packs PATH] [--output PATH] [--audit] [--config PATH]
```

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--packs PATH` | `[commands].packs_dir` | Command packs directory override. |
| `--command-data-dir PATH` | `[commands].data_dir` | Folder of the user's `commands.json`; both overrides enter the configuration, so the tool sees the runtime's effective commands and identity. |
| `--output PATH`, `-o PATH` | print to console | Write grammar JSON to a file. |
| `--audit` | off | Check every grammar word against the configured Vosk model lexicon and report missing words with their command/directive sources. |
| `--config PATH` | `config/default.toml` | TOML config path for packs and the Vosk model. |

Examples:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.export_vosk_grammar
.\.venv\Scripts\python.exe -m voice_muffin.devtools.export_vosk_grammar --output grammar.json
.\.venv\Scripts\python.exe -m voice_muffin.devtools.export_vosk_grammar --audit
```

## Context, Command Matching, And Runtime Tools

### `voice_muffin.devtools.show_context`

Captures the current Windows foreground identity and top-level window catalog
through the same bounded capture service used by command sessions. The default
view is human-readable; `--json` prints a structured report and `--raw` shows the
unsanitized platform attempt without bypassing the capture worker or timeout.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.show_context [--config PATH] [--json] [--raw] [--watch] [--interval SECONDS]
```

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--config PATH` | `config/default.toml` | TOML config path. |
| `--json` | off | Print machine-readable JSON. |
| `--raw` | off | Show the raw, bounded platform capture rather than the core retry/sanitization result. |
| `--watch` | off | Repeat captures until Ctrl+C. |
| `--interval SECONDS` | `1.0` | Delay between watch captures. |

Every view reports the active application/window, catalog, requested and
obtained groups, capabilities, quality, foreground consistency, source,
environment generation, Voice Muffin state epoch, capture duration, and barrier
wait. With speculation enabled it also starts the optional Windows hook pump and
reports startup state, pump liveness, and foreground/keyboard/mouse counters. An
unavailable process creation time intentionally weakens Windows identity
validation to HWND+PID and appears as approximate active-window quality.

When a capture worker misses its deadline, the stable error remains
`capture_timeout`, while diagnostic output includes a bounded
`error_details` breadcrumb. `last_stage` names the last operation the worker
entered, `stage_ms` is the time spent there when the timeout was recorded, and
`elapsed_ms` is the worker's total elapsed time. The same detail reports
`live_workers`, `abandoned_live_workers`, `calling_live_workers`, and
`speculative_live_workers` so an isolated slow call can be distinguished from
workers accumulating toward the configured cap. Treat `last_stage` as the last
observed operation, not by itself as proof that the named provider operation
caused the delay.

On Windows, a surrounding-text side already proven to be at the focused
document edge is returned as empty without another UIA range call. After focus
safety evidence is complete, optional selection, surrounding-text, and
full-document calls also reserve one configured UIA-call timeout for cleanup,
the final foreground check, and snapshot publication. Exhausting that internal
budget degrades the optional fields with
`uia_optional_budget_exhausted: <operation>` instead of sacrificing the
completed focus/window evidence to an outer `capture_timeout`.

Captures pass through the application rules compiled from the application
entries (built-in ones plus the user's saved `application-settings.json`, read
only), the same stage production sessions apply: known-degraded application
states (currently Google Docs with screen-reader support disabled, without
braille support, or with an ambiguous empty document) have their untrustworthy
document and surrounding text suppressed and report a structured hint on the
`hints:` line as `id(severity)@app/application`, e.g.
`docs_screen_reader_off(warning)@chrome/google_docs` or
`docs_braille_off_or_empty(warning)@chrome/google_docs`. A warning whose
application has a note adds a `note[google_docs]: '...'` line. The next line,
`applications: google_docs[typing=default docs_accessibility]; typing_from=-`,
lists the entries the active window matches, most specific first, and which one
sets dictation typing. The `--raw` Pretty dump still shows the unadjudicated
platform capture so the suppressed accessibility-shell text remains visible for
diagnosis.

Examples:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.show_context
.\.venv\Scripts\python.exe -m voice_muffin.devtools.show_context --json
.\.venv\Scripts\python.exe -m voice_muffin.devtools.show_context --raw
.\.venv\Scripts\python.exe -m voice_muffin.devtools.show_context --watch --interval 0.5
```

### `voice_muffin.devtools.inspect_show_targets`

Discovers the controls that numbered Show mode can target without rendering
hints or sending input. On Windows it captures the complete top-level Z-order,
walks eligible UI Automation control trees foreground-owner first, and
subtracts higher-window coverage. With `[show].verify_targets = true`, it
accepts a point only after both Win32 and UIA hit tests identify the expected
owner and element. With the shipped `false` setting, capture instead retains a
visible provider click point or a deterministic visible fallback without those
two point proofs. A spoken displayed number then clicks that retained point
directly; the live click path does not repeat the Win32/UIA target proof. All
rectangles and click points are physical virtual-screen pixels, including
negative coordinates on a monitor positioned above or left of the primary
display.

Show labels skip every number containing a zero to avoid ambiguous spoken
"oh" forms: `1` through `9`, then `11` through `19`, and so on; `199` is
followed by `211`. The cap counts controls, not the highest label. A capture
of 999 controls therefore uses labels through `1329`. Foreground and final
captures use the same sequence, preserving already displayed labels.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.inspect_show_targets --delay 8 --max-targets 150
```

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--config PATH` | `config/default.toml` | TOML config path. |
| `--delay SECONDS` | `0` | Start the input monitor, then wait so windows can be arranged. |
| `--json` | off | Print the complete capture as machine-readable JSON. |
| `--max-targets N` | `[show].max_targets` | Cap the final numbered list after deterministic ordering. |
| `--timeout-ms N` | `[show].capture_timeout_ms` | One absolute deadline for window capture, UIA walking, and hit testing. |

The standalone `show-target-capture` line reports target/candidate/window
counts, each omission category, truncation, capture time, foreground identity
plus best-effort app/title labels, environment generation, and
input-observation status/counts. Each following
`show-target` line includes the exact owner and encoded element identities,
control type, full UIA rectangle, chosen visible fragment, and click point.
Find the `show-target-diagnostic` line containing
`show_target_capture_verification`; its `enabled`, `ownership`, and
`uia_identity` fields report whether the two capture-time proofs ran.
`input_status=ready` is the only status for which an empty count set is observed
evidence; `unavailable`, `stopped`, and `failed` retain discovery but print an
adjacent `input_diagnostic` explaining why the counts are not authoritative.

The output can expose window/process identities, UIA runtime IDs, control
roles, screen geometry, and the positions of controls in sensitive
applications. Treat console logs and JSON captures as sensitive local UI
metadata. The tool is read-only: actionable UIA patterns are queried only for
availability and are never invoked.

### `voice_muffin.devtools.inspect_uia`

Captures a bounded, read-only Windows UI Automation focus path and a raw-view
neighborhood around the focused element. Use it when `show_context` reports no
document or surrounding text: the tree shows which focused node, ancestors, or
descendants expose Text, Text2, Value, or LegacyIAccessible patterns. `--find`
highlights a phrase wherever UIA exposes it, while `--html` writes a
self-contained expandable visualization.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.inspect_uia --delay 5 --find "hello"
.\.venv\Scripts\python.exe -m voice_muffin.devtools.inspect_uia --delay 5 --find "hello" --html debug_runs\uia.html
.\.venv\Scripts\python.exe -m voice_muffin.devtools.inspect_uia --delay 5 --json
```

During the delay, focus the target control and leave its caret in place. The
defaults inspect one raw-view ancestor above focus, up to 160 nodes and seven
levels, with a five-second overall deadline. Increase `--root-ancestor` to add
siblings or broader application context, and keep `--max-nodes`, `--max-depth`,
and `--timeout` bounded because some third-party UIA providers are slow or
unresponsive. The report can contain on-screen text and should be treated as
potentially sensitive diagnostic data.

For the focused element, the report also includes a read-only TextPattern2
caret probe (Step 0 of the coherent-caret plan). The console section
`Focused caret probe (TextPattern2, read-only)` and the JSON `caret_probe`
object report `text2_available`, `caret_call_status`, `caret_active`,
`caret_collapsed`, `caret_contained`, the caret-to-document endpoint
comparisons, `caret_enclosing_runtime_id` versus `focus_runtime_id`, bounded
`caret_before`/`caret_after` text, the TextPattern2 document text with
completeness and truncation, and the same bounded evidence for the ordinary
selection range (`selection_enclosing_runtime_id`, `selection_before`,
`selection_after`). The probe only clones ranges; it never calls `Select()`,
moves a live range, sends input, or changes focus.

### `voice_muffin.devtools.inspect_caret_anchor`

Observes one fresh physical-pixel anchor for correction-popup placement without
starting recognition or changing selection, caret, text, or focus. After the
focus delay, it snapshots the foreground identity, tries `text_pattern2`,
`text_selection`, `gui_thread`, `focused_element`, `focused_window`, and
`foreground_window` in that order, then verifies the foreground again. A
native/window fallback is a successful observation under its own source token,
not a claim that it found a precise text caret.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.inspect_caret_anchor --focus-delay 5
.\.venv\Scripts\python.exe -m voice_muffin.devtools.inspect_caret_anchor --focus-delay 5 --json
```

Both forms accept `--config PATH`. During the five-second delay, focus the
target and place its caret. In human output, find the ordered
`caret_anchor_attempt` lines and then the standalone `caret_anchor` summary.
Each attempt reports `status`, `reason`, `budget_ms`, `elapsed_ms`,
`completed_calls`, `last_operation`, `worker_generation`, and exact failure
detail. The summary reports the final `status`, true `source`, `rect`, target
identities, and total `elapsed_ms`. JSON includes the same observation plus
worker replacement, late-result, and health diagnostics.

`unavailable` and `target_changed` exit nonzero after preserving their
evidence. No `(0,0)` anchor is invented. A provider call that remains in flight
is abandoned after the effective `[context].uia_call_timeout_ms`; native
fallbacks continue, and one replacement UIA worker is available on the next
observation. Unsupported platforms return an unavailable observation without
importing Windows UI libraries.

### `voice_muffin.devtools.correct_preview`

Runs the `correct that` engine on a text offline, with no microphone, document
or runtime session, and prints what the chooser would list. It reads the
lexicon folder but never writes to it, and spends no replay (it has no
dictation record).

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.correct_preview --text "I write to the principle" --lexicon-dir $LexiconDir
.\.venv\Scripts\python.exe -m voice_muffin.devtools.correct_preview --text "I write to the principle" --lexicon-dir $LexiconDir --flat
.\.venv\Scripts\python.exe -m voice_muffin.devtools.correct_preview --text "I write to the principle" --lexicon-dir $LexiconDir --json
```

The first line is `view=column` or `view=flat`. In the column view (the
shipped default, M132D) each column prints as `column=<n> span=(…) text='…'
labels=C,F`, its rows beneath as `<label>. display='…'` (the whole column after
that one edit) with the row's kind, source, score and score components, then
its exact binding values (`expected_visible`, `applied_text`, `final_span`,
`resulting_text`). `--flat` forces the numbered list (`column_view = false`).
`--json` prints the whole result, including `view`, `columns` and `labels`.
Exclusions follow as `excluded: CorrectionExclusion(...)`, with the column
view's own reasons `column_row_limit` (more than `column_max_choices` in one
column) and `duplicate_route` (a catalog route repeating a learned one).
`--no-phones` skips pronunciation, and `--context-json` supplies surrounding
text.

With `[lexicon.sound_alikes] enabled = true` (M200), a shipped sound-alike
prints as `kind=sound_alike score_base=sound_alike`, and a close-vocabulary row
as `kind=vocabulary score_base=sound_alike`; the matcher's own vocabulary rows
keep `score_base=matcher`. Their exclusions are `below_min_sound_alike_score`
and `sound_alike_scope_limit` (each with `detail="'beach'->'preach'
score=0.0412"`), `sound_alike_heard_differs` (a word rewritten after
recognition, on the record path), and `sound_alikes_unavailable` (no list or
no phone-distance table for the locale, with the reason in `detail`).
`--no-phones` still lists the shipped sound-alikes, which need no phones, and
no close-vocabulary row.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.correct_preview --text "beach" --lexicon-dir $LexiconDir
```

### `voice_muffin.devtools.show_chooser`

Displays the Milestone 130 clickable, nonactivating correction popup from
deterministic fixture rows. Clicking a row prints the chosen epoch, Show label,
zero-based choice index, and exact full sentence, then closes the popup. It
does **not** edit the target application or mutate the lexicon. A timeout or
Ctrl+C hides the popup and releases its native resources.

```powershell
# Focus a target during the delay, then click a row.
.\.venv\Scripts\python.exe -m voice_muffin.devtools.show_chooser --focus-delay 5 --fixture basic --timeout 20

# Deterministic geometry: skips focus delay and all UIA anchor work.
.\.venv\Scripts\python.exe -m voice_muffin.devtools.show_chooser --anchor=400,300,2,18 --fixture overflow --max-choices 99 --timeout 30

# Real native rendering benchmark; no synthesized mouse or keyboard input.
.\.venv\Scripts\python.exe -m voice_muffin.devtools.show_chooser --anchor=400,300,2,18 --fixture wrapped --benchmark --iterations 100
```

The fixtures are `basic`, `wrapped`, `overflow`, `columns`, `deep-column` and
`adjacent`.
The first three show the numbered list whatever `[lexicon.chooser]
column_view` says.
`overflow` contains all 99 rows and therefore needs `--max-choices 99` with the
authored configuration.

`columns` shows the M132D column view of "I want to right a letter to the
principle about their too": two plain columns and a merged one (`their too`,
bridged by a phrase row). Clicking an alternative toggles its pick locally,
as the session does (another alternative in the same column replaces it,
clicking it again clears it), redraws in place through `update`, and prints a
`chooser_pick` line with the picks and the update status. Done closes with
`chooser_closed … reason=done picks=…`. After showing, and after each pick,
it prints the painted geometry: `chooser_column_layout` (origin, scroll,
content size, line height, picks, Done rectangle), one `chooser_column_line`
per line (band height, text top), one `chooser_column_piece` per run of text
or column slot, and one `chooser_column_alternative` per alternative (its
rectangle, wrapped lines and picked state).

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.show_chooser --anchor=400,300,2,18 --fixture columns --timeout 30
```

`deep-column` (M200) is a narrow target in the column view: the selected word
"beach" with eight alternatives stacked above it, a homophone (`beech`) and
seven sound-alikes, labelled C F H J K L T U. It behaves and prints as
`columns` does. Anchor it near the top of the screen for `placement=below`
and near the bottom for `placement=above`.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.show_chooser --anchor=400,300,2,18 --fixture deep-column --timeout 30
```

`adjacent` has three contested words in a row, in "Please right hear by the
door": `right` (`write`, `rite`), `hear` (`here`) and `by` (`buy`, `bye`).
Neighbouring columns share one rule between their grey bands. It behaves and
prints as `columns` does.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.show_chooser --anchor=400,300,2,18 --fixture adjacent --timeout 30
```
It includes precomposed and decomposed accents, U+1F600, a deletion position,
emoji modifiers, a regional-indicator flag, and a ZWJ sequence. Explicit
anchors accept signed physical `x,y,width,height` values; width and height must
be positive. Use the equals form when x is negative, such as
`--anchor=-800,300,2,18`. `--timeout` changes only how long the tool owns the
visible popup. `--config` selects the normal TOML file.

Output order is anchor evidence, every `chooser_row`, every
`chooser_text_layout`, `chooser_shown`, an optional `chooser_choice`, and
`chooser_closed`. Layout lines retain the exact text and report Python and
UTF-16 line spans, grapheme boundaries, expanded emphasis, deletion-marker
adjustment, `text_stack=uniscribe`, and native errors. `chooser_shown` reports
popup/work-area bounds, DPI, placement, phase timings, and the effective
chooser-owned font settings. Verify `foreground_unchanged=True` on a clicked
row when testing nonactivation. If capture is unavailable or the target changes,
the tool exits nonzero before creating the renderer and emits no
`chooser_shown` or `chooser_choice`.

`[lexicon.chooser].font_size_px` and
`[lexicon.chooser].font_scale_multipliers` exclusively control correction
font height. Number badges, sentences, source tags, and scroll captions all
use the bundled static Noto Sans Regular (sentences through Uniscribe) at the
same size. These settings are independent of Show and Grid. Noto Sans covers
the required Latin accents but is not the full Noto collection or an emoji
font. Uniscribe asks Windows for fallback for uncovered script/emoji runs, so
the exact fallback glyph can differ by Windows installation; the tool reports
offset/layout evidence, not proof that every glyph exists.

The benchmark emits `chooser_performance` after `chooser_closed` with actual
sample counts, viewport, DPI, cold startup, anchor, layout, paint, present,
show, and scroll timings. It fails if warm show p95 exceeds 50 ms, scroll p95
exceeds 16.7 ms, any scroll exceeds 50 ms, or the fixture does not overflow.
On the 2026-09-22 development run at 144 DPI with an 840x630 viewport, 100
fresh wrapped shows measured p95 47 ms and 100 scroll presentations measured
p95 16 ms / max 31 ms; `budget_passed=True`. Treat that as recorded reference
evidence, not a machine-independent CI timing assertion.

### `voice_muffin.devtools.inspect_accessibility`

Compares Windows UI Automation and IAccessible2 (IA2) without a Chrome
extension or a production context-provider change. It repeatedly samples both
providers, follows Chrome render-widget child windows when the top-level IA2
object only contains embedded-object markers, records IA2 unique IDs and
stale/transient states, checks the root IA2 object's caret target, and assigns
evidence-based suitability scores. The HTML report visualizes provider text,
focus identity, caret/selection state, errors, and the IA2 discovery tree over
time.

```powershell
# Read-only comparison; focus the target during the delay.
.\.venv\Scripts\python.exe -m voice_muffin.devtools.inspect_accessibility --delay 5 --find "hello"

# Longer timeline for manually changing selections while sampling.
.\.venv\Scripts\python.exe -m voice_muffin.devtools.inspect_accessibility --delay 5 --find "hello" --samples 10 --interval 0.75 --html debug_runs\accessibility.html

# Explicitly opt in to sequential IA2 selection/restore tests.
.\.venv\Scripts\python.exe -m voice_muffin.devtools.inspect_accessibility --delay 5 --find "hello" --test-selection --selection-occurrences 3
```

The default mode is read-only. Multiple samples detect focus-ID, text-hash,
caret, and selection changes; changing the selection manually during a longer
timeline is the least disruptive transience test. `--test-selection` is a
separate opt-in effect: it selects up to the configured number of exposed
phrase occurrences, reacquires IA2 after each change, compares the observed
offsets and unique ID, and restores and verifies the original selection or
caret. The test refuses to start when it cannot identify an existing selection
or a focused, selectable caret that can be restored. A provider hang can outlive
the reporting deadline, so use the effect test only in a scratch document even
though restoration is attempted in `finally`.

Useful options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--samples N` | `4` | Number of UIA/IA2 observation pairs. |
| `--interval SECONDS` | `0.25` | Delay between pairs; increase it for manual selection changes. |
| `--find TEXT` | unavailable | Rate whether each provider exposes the intended target. |
| `--text-chars N` | `10000` | Bound text requested per provider node. |
| `--ia2-max-nodes N` | `600` | Bound IA2 nodes across foreground and descendant HWND trees. |
| `--timeout SECONDS` | `4.0` | Deadline for each provider observation. |
| `--test-selection` | off | Run the reversible IA2 effect test; requires `--find`. |
| `--selection-occurrences N` | `3` | Maximum matching IA2 ranges tested sequentially. |
| `--html PATH` | unavailable | Write the self-contained timeline/tree visualization. |
| `--json` | off | Print the complete machine-readable evidence. |

Scores are diagnostic heuristics, not production routing policy. A high score
requires usable provider text and, when `--find` is supplied, visibility of that
target; IA2 availability alone is not treated as sufficient. Direct selection
is reported separately as unavailable, untested, verified, or failed. Tree and
text bounds are surfaced as errors so a missing target can be distinguished
from an exhausted scan. The generated JSON/HTML can include window titles,
URLs, accessible names, and document text and must be treated as sensitive.

The IA2 COM declarations are limited to the inspected interfaces and follow the
[Linux Foundation IA2 discovery rules](https://accessibility.linuxfoundation.org/a11yspecs/ia2/docs/html/_general_info.html),
the official
[IAccessibleText contract](https://accessibility.linuxfoundation.org/a11yspecs/ia2/docs/html/interface_i_accessible_text.html),
and Chromium's vendored
[IA2 IDL](https://chromium.googlesource.com/chromium/src/+/refs/heads/main/third_party/iaccessible2/ia2_api_all.idl).

Google Docs can change its Windows accessibility tree substantially when
**Tools > Accessibility > Turn on screen reader support** and braille support
are enabled. On the July 2026 Chrome/Docs test system, UIA changed from exposing
only the editor shell to exposing the focused `Document content`, stable full
document text, a collapsed selection, and surrounding text. The production
`show_context --raw` capture then advertised
`can_get_full_document_text`, `can_get_surrounding_text`, and
`can_select_text_range`. IA2 reached the same focused editor and returned a
caret offset, but its text remained embedded-object markers and did not contain
the test phrase. Treat this as an environment-specific result and rerun the
comparison after Chrome or Docs updates.

Do not call `IAccessible2_2::accessibleWithCaret` speculatively on every IA2
tree node. A proof-of-concept version did so and caused the Docs provider process
to terminate before reporting. The retained probe calls it only on the root
accessible and otherwise follows focus and bounded child traversal.

### `voice_muffin.devtools.command_repl`

Resolves typed utterances against loaded command packs. In dry-run mode it
prints match ranking, repair cost/provenance, and the planned operations. With
`--live`, it executes via the Windows backend after a 2 second countdown and
refreshes a bounded
WINDOWS-only context snapshot before each utterance. `--app` and
`--window-title` synthesize an active window so app/title conditions and
variants can be tested without platform capture. `--context-json` supplies an
offline snapshot fixture for full contextual match, target resolution,
planning, and dry-run execution. The legacy dry-run-only
`--preview-m14a-text-contracts` option prints target contracts for selection
and both caret edges and stops before all backend execution; it cannot be
combined with `--live`. `correct that` is a dedicated preview in this REPL:
it prints ranked correction candidates for a captured noncollapsed selection
or `--correction-record-text`, then stops with zero effects even under `--live`.
The retained live session owns the chooser and verified replacement.

For a final plain or directive-prefix payload, the REPL also prints
`Inline timeline`. Its `chains` entries show timeline position, directive id,
matched phrase, and repairs; its `segments` entries show exact retained text,
escaped tokens, and the effective state at each segment. This is rendering
evidence only: an inline phrase never enters the command plan.

`command_repl --live` is not a supported semantic-text transport because
it has no streaming general/command-bias arbitration, quality-payload binding,
or endpoint-generation transaction. If raw ranking chooses a `document_text`
form, it returns `semantic_live_requires_session` before resolving a target or
constructing a semantic worker. Live window activation, active-window state,
and ordinary commands remain available in the REPL.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.command_repl [--config PATH] [--packs PATH] [--utterance TEXT] [--app NAME] [--window-title TITLE] [--context-json PATH] [--correction-record-text TEXT] [--preview-m14a-text-contracts] [--live]
```

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--config PATH` | `config/default.toml` | TOML config path. |
| `--packs PATH` | `[commands].packs_dir` | Command packs directory override. |
| `--command-data-dir PATH` | `[commands].data_dir` | Folder of the user's `commands.json`; both overrides enter the configuration, so the tool sees the runtime's effective commands and identity. |
| `--utterance TEXT`, `-u TEXT` | interactive stdin | Resolve one utterance and exit. |
| `--app NAME` | unavailable | Synthetic active application name for condition matching. |
| `--window-title TITLE` | unavailable | Synthetic active window title for condition matching. |
| `--context-json PATH` | unavailable | Offline snapshot fixture merged over synthetic context; mutually exclusive with `--live`. |
| `--correction-record-text TEXT` | unavailable | Supply the exact retained text for `correct that` preview when no selection is captured. |
| `--preview-m14a-text-contracts` | off | Print selection/caret target contracts without backend execution; mutually exclusive with `--live`. |
| `--live` | off | Execute supported commands through `WindowsBackend`; `document_text` forms require the retained `run_commands --live` session. |

Examples:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.command_repl
.\.venv\Scripts\python.exe -m voice_muffin.devtools.command_repl --utterance "up five"
.\.venv\Scripts\python.exe -m voice_muffin.devtools.command_repl --utterance "up for"
.\.venv\Scripts\python.exe -m voice_muffin.devtools.command_repl --utterance "press control zed"
.\.venv\Scripts\python.exe -m voice_muffin.devtools.command_repl --utterance "e c assert"
.\.venv\Scripts\python.exe -m voice_muffin.devtools.command_repl --utterance "how long cap is that"
.\.venv\Scripts\python.exe -m voice_muffin.devtools.command_repl --utterance "comment that" --app code --window-title "main.py - Voice Muffin"
.\.venv\Scripts\python.exe -m voice_muffin.devtools.command_repl --utterance "switch to chrome" --context-json .\tests\fixtures\m12-window-context.json
.\.venv\Scripts\python.exe -m voice_muffin.devtools.command_repl --context-json .\tests\fixtures\m14a-document-tie-context.json --utterance "select hit"
.\.venv\Scripts\python.exe -m voice_muffin.devtools.command_repl --preview-m14a-text-contracts --context-json .\tests\fixtures\m14a-document-tie-context.json --utterance "select hit"
.\.venv\Scripts\python.exe -m voice_muffin.devtools.command_repl --utterance "correct that" --correction-record-text Write
.\.venv\Scripts\python.exe -m voice_muffin.devtools.command_repl --live --utterance "e c assert"
```

The context fixture accepts the `active_window`, `catalog`, `focus`,
`selection`, `document`, `surrounding_text`, and `capabilities` fields emitted
by `show_context --json`. For dry-run activation, set
`capabilities.can_list_windows` and `capabilities.can_activate_window` to
`true`. For `maximize window`, `minimize window`, or `restore window`, set
`capabilities.can_set_window_state` to `true` and provide an `active_window`
whose reference resolves to an entry in `catalog`. Window entries require a
`ref` (an object with `backend` and `opaque_id`, or a shorthand string);
`is_visible` defaults to `true` in this offline fixture format.

An optional top-level `semantic_result` object forces the dry-run result for a
resolved one-operation selection, caret, or window-state plan. For a
window-state plan, the execution details include `operation=set_window_state`
and `requested_state=maximize|minimize|restore`; text-strategy fields do not
apply. This makes every evidence tier testable without Windows input:

```json
{
  "semantic_result": {
    "status": "success",
    "details": "fixture_result",
    "executed_ops": 1,
    "total_ops": 1,
    "effect_evidence": "verified",
    "semantic_disposition": "selected",
    "semantic_effect_boundary": "invoked",
    "chosen_strategy": "uia"
  }
}
```

`effect_evidence` accepts `not_applicable`, `verified`,
`provider_acknowledged`, `input_delivered`, or `indeterminate`;
`chosen_strategy` is `uia` or `keyboard`. The semantic plan total must be one.
The execution row prints status, exact executed/total counts, typed evidence,
disposition, effect boundary, and bounded details as independent fields.

The REPL prints the retained action profile's `semantic_text_strategy` and
`semantic_keyboard_max_steps`. Offline fixtures can exercise target resolution,
strategy/cap propagation, dry-run counts, and typed evidence, but they never
enable live semantic text effects in the REPL; use the retained `run_commands`
session for live effects.

Use a safe target such as Notepad before trying `--live`.

### `voice_muffin.devtools.run_commands`

Runs the command path: mic capture, endpointing, dual immediate Vosk recognition,
command matching, planning, and dry-run or live execution. It drains
`CommandSession.events` and prints runtime events with timing, capture source,
requested/obtained groups, quality/consistency, hook state/counts, and execution
precondition details. Plan and step rows include authoritative executed/total
effect counts and typed effect evidence.

Context, status, and observation lines print `hints=<id>@<application>` for a
hint credited to an application entry (for example
`hints=docs_braille_off_or_empty@google_docs`), and one indented
`note[<application>]='...'` line per warning whose application has a note. The
`mixed_text` line reports `policy_source=` (`endpoint`,
`execution_observation`, `application`, or `configured_default`),
`policy_rule=`, and `policy_application=`, the application entry whose typing
decided when no rule matched (`-` otherwise).

When immediate recognition selects ordinary dictation, enabled quality
recognition also tries its complete Q0 phrase as a command. Already recognized
fast commands keep their immediate execution path. Ambiguous, unmatched, or
ineligible Q0 commands fall back to dictating the entire quality phrase;
ordinary rendering still applies, but command matching is not repeated on that
text. Transcription-only and sleeping-microphone behavior are unchanged.

For an attempted fallback, look in the recognition/arbitration part of the raw
terminal stream: one `quality` line has `purpose=whole_utterance` and, on
success, `use=whole_utterance_candidate`. The following
`quality_command_fallback` line records `decision=command|dictation|aborted`,
`reason`, the quality `candidate`, considered `commands`/`directives`, and exact
`fast_text`/`quality_text`. An admitted argument also has `payload_text` and
`payload_tokens=[start,end)`; these are Q0 token coordinates, not audio timing.
This is followed by final `arbitration`, before any `matched`/`executed` lines.
A representative decision line is below (one logical line may wrap in the
terminal):

```text
example quality_command_fallback decision=command reason=quality_command_selected candidate=example:quality:top commands=up directives=- fast_text='cup' quality_text='up' payload_text=None payload_tokens=[None,None)
```

For that rescue, final arbitration reports `source=quality`, and `matched`
reports `source=quality`. A `decision=dictation` followed by successful text
delivery is a successful fallback, not a failed command. `decision=aborted`
means cancellation or context/microphone freshness prevented either route from
acting. The GUI explanation and Logs card label a rescued command **High
Accuracy**, retaining the full recognized phrase and any selected argument.
Existing logs using `fast_plain_payload` remain supported.

Use deterministic fake-provider coverage to check routing independently of
model accuracy; no microphone or external application is needed:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.run_tests tests/test_quality_command_fallback.py tests/test_quality_payload_projection.py tests/test_quality_fallback_routing.py tests/test_session_quality.py
```

Look at pytest's terminal summary for zero failures. These tests supply exact
fast/Q0 phrases, assert command or dictation effects on simulated backends,
and verify a single Q0 outcome with no argument re-decode. They do not validate
real microphone accuracy or cause visible application edits.

The exact commands `maximize window`, `minimize window`, and `restore window`
resolve to `set_window_state(maximize|minimize|restore)`. Live execution binds
the reliably captured foreground window, revalidates its HWND, PID,
process-creation identity, and foreground status immediately before posting a
Win32 state request, then confirms the resulting `IsIconic`/`IsZoomed` state
within `actions.activation_confirm_ms`. The `executed` row exposes
`window_state_result`, `requested_state`, `target_hwnd`,
`effect_boundary_crossed`, `request_result`, `confirmation_polls`, and
`possible_late_change` in `details`. A state already observed succeeds with
`effects=0/1`; a posted and confirmed transition succeeds with `effects=1/1`.
The Boolean returned by `ShowWindowAsync` is reported as prior-visibility
evidence (`previously_visible` or `previously_hidden`), not request acceptance.

Context-capture `error_details` remain visible. A successful collapsed-caret
boundary repair reports `document_text_length`, `focused_text_length`,
`adjacent_text_length`, and `normalized_adjacent_text_length`, but does not
repeat those text values. A failed boundary comparison keeps its bounded
caret-side previews because the mismatch contents are diagnostic evidence.

Every per-utterance `context` block includes a dedicated caret line rendered
at the `source=` column, on both `source=prefetch` and `source=fresh`
captures:

```text
caret_source=legacy_selection caret_active=- caret_contained=False caret_repair=boundary_text_mismatch caret_retry=still_mismatched caret_retry_yield_ms=0
```

- `caret_source` is `legacy_selection` when the ordinary TextPattern selection
  supplied the caret, `none` when no rich text capture ran.
- `caret_contained` reports the selection-versus-DocumentRange containment
  result (`-` when it could not be evaluated).
- `caret_repair` is the typed boundary-repair outcome: `none` (contained),
  `caret_clamped`/`selection_clamped` (repair succeeded),
  `boundary_text_mismatch`/`repaired_text_mismatch` (text proof failed),
  `not_attempted`, `repair_failed`, or `unknown`.
- `caret_retry` is the one-shot in-capture reacquisition disposition:
  `not_attempted(<skip_reason>)`, `repaired`, or `still_mismatched`.
  Skip reasons are `no_trigger`, `identity_changed`, `deadline_insufficient`
  (a configured `context.retry_yield_ms` that lost to the capture deadline —
  also flagged as a `caret_retry_yield_skipped_by_deadline` error), and
  `reacquire_failed`.
- When a mismatch persists after the retry, the second refusal appears in
  `error_details` under the distinct code
  `surrounding_text.document_range_failed_after_retry` and carries the bounded
  tails of both the focused document and the adjacent stream (existing preview
  caps), so the stream's lag distance is measurable from logs. A
  `caret_retry_still_mismatched` summary line reports the applied yield and
  both attempts' triggers.

### Reading the utterance timing ledger

Every utterance that reaches a terminal outcome publishes one
`UtteranceTimingLedger`. In the raw `run_commands` stream it is the single
`timing_ledger` line immediately before that utterance's `utterance_outcome`
line (after `context`, `recognized`, `quality`, `arbitration`, and any
`matched`/`executed`/`mixed_text` lines). It prints every field on one logical
line, which usually wraps in the terminal; `-` means the waypoint or span was
never reached, never zero:

```text
utt_0002 timing_ledger route=plain_dictation enqueued_ms=1.0 transaction_start_ms=3.0 capture_wait_ms=0.4 capture_source=prefetch window_vocabulary_offer_ms=0.1 fast_wait_ms=0.0 fast_final_available_ms=31.2 fast_final_consumed_ms=3.6 immediate_arbitration_ms=12.1 q0_provider_id=whisper q0_requested_ms=15.6 q0_worker_started_ms=15.6 q0_decode_ms=151.0 q0_casing_repair_ms=0.3 q0_result_ready_ms=171.9 q0_wait_ms=156.2 q0_consumed_ms=172.0 q0_status=success q0_use=whole_utterance_candidate quality_arbitration_ms=6.0 qpayload_wait_ms=- render_ms=4.1 lexicon_wait_ms=15.2 lexicon_status=ok lexicon_decision_count=0 execution_start_ms=198.3 delivery_ms=3.2 state_commit_ms=0.8 terminal_ms=205.0 emit_ms_total=2.4 unattributed_ms=6.6
```

With `--explain concise` the same ledger appears as one `timing` line after
the `outcome` line, for example
`timing      endpoint→text 198 ms: handoff 1 · queue 2 · capture 0 (prefetch) · …`.
On the GUI Debug page, click **Copy** on a card to get the same summary and
every ledger field under the `timing.ledger` entry in `Detailed evidence`.

All values are milliseconds after `SpeechEnd.ended_at_monotonic`.

| Field | Meaning |
| --- | --- |
| `route` | `plain_dictation`, `command` (exact command or closed-command program), `program` (commands with payload or directives), `modal` (Show, Grid, correction, overlay controls), `failed` (no candidates, refusals, internal errors), or `stopped`. |
| `enqueued_ms` | The audio producer handed the utterance to the session queue. `-` for direct `process_speech_end` calls. |
| `transaction_start_ms` | The session worker began the transaction. |
| `capture_wait_ms`, `capture_source` | Time the transaction waited for context capture, and whether it reused the `prefetch` or captured `fresh`. |
| `window_vocabulary_offer_ms` | Offering window-title vocabulary to the immediate recognizer. |
| `fast_wait_ms`, `fast_final_available_ms`, `fast_final_consumed_ms` | Time spent waiting for the immediate (Vosk) result, when that result completed, and when the session received it. |
| `immediate_arbitration_ms` | The first arbitration over the immediate candidates, including program parsing. |
| `q0_provider_id`, `q0_status`, `q0_use` | The whole-utterance quality outcome, for example `success`/`whole_utterance_candidate` or `cancelled`/`discarded_q0` for a closed command. |
| `q0_requested_ms`, `q0_worker_started_ms`, `q0_result_ready_ms` | Routing asked for the whole phrase, the quality worker began `finish()`, and the provider result was recorded. |
| `q0_decode_ms`, `q0_casing_repair_ms` | Provider decode work (session start, audio, and finish; excluding casing) and intrinsic casing repair, both measured on the quality worker. |
| `q0_wait_ms`, `q0_consumed_ms` | Time the session thread waited in Q0 selection, and when it returned. |
| `quality_arbitration_ms` | Arbitration over the Q0 candidate (the command-fallback or formatting-dispute probe). |
| `qpayload_wait_ms` | Time waited for an explicit-payload (Qpayload) decode. |
| `render_ms` | Mixed-text preparation, excluding the lexicon wait. |
| `lexicon_wait_ms`, `lexicon_status`, `lexicon_decision_count` | The phonetic vocabulary/learned-corrections pass: its bounded wait, status, and decision count. |
| `execution_start_ms`, `delivery_ms` | First command execution or text delivery, and time spent in execution or guarded text delivery. |
| `state_commit_ms` | State-store prepare and commit time. |
| `terminal_ms` | When the ledger was built, immediately before the outcome. |
| `emit_ms_total` | Time the transaction spent publishing events (diagnostic sinks and the explanation queue). |
| `unattributed_ms` | `terminal_ms - transaction_start_ms` minus every session-thread span above (`capture_wait`, `window_vocabulary_offer`, `fast_wait`, `immediate_arbitration`, `q0_wait`, `quality_arbitration`, `qpayload_wait`, `render`, `lexicon_wait`, `delivery`, `state_commit`, and `emit`). A large value means the next waypoint belongs inside the stage that hides it. |

Spans are exclusive: time inside a nested span, such as the lexicon wait within
rendering or an event emitted during delivery, counts only once, so the spans
and `unattributed_ms` add up to the transaction. Derived values are read off
the fields: queue wait is `transaction_start_ms - enqueued_ms`, Q0 pickup is
`q0_worker_started_ms - q0_requested_ms`, and Q0 result-to-consume is
`q0_consumed_ms - q0_result_ready_ms`.

Clock resolution matters when reading small values. `ended_at_monotonic`, the
quality worker stamps (`q0_requested_ms`, `q0_worker_started_ms`,
`q0_result_ready_ms`), and `enqueued_ms` use `time.monotonic`, which on
Windows with Python 3.12 advances in 15.625 ms steps; their differences are 0
or multiples of about 15.6 ms. Session-thread spans and marks use the
high-resolution performance counter anchored once to the endpoint, so they are
precise relative to each other and share one anchor offset of up to one tick.
A Q0 result-to-consume difference, which mixes both clocks, can therefore read
a few milliseconds negative.

The `quality` line also reports `device` and `compute` (Whisper: from
`[whisper]`; Vosk: `cpu`), `casing_ms`, and the worker handshake intervals
`request_to_start_ms` and `request_to_result_ms`. Copy shows the same values
in the `recognition.timing.q0` entry.

### Measuring the caret-retry disposition over a Codex burst

To decide whether Steps 3-4 of the coherent-caret plan are needed, dictate a
burst of back-to-back utterances into the Codex composer with `run_commands`
verbose output, then tally `caret_retry=` values across the per-utterance
`context` lines. Near-total `repaired` means immediate reacquisition fixes the
transient mismatch and Steps 3-4 stay shelved. Partial repair: read the
bounded tails in the `..._after_retry` `error_details` to size the residue.
No repair at `retry_yield_ms = 0`: set `context.retry_yield_ms` from the
measured lag distance rather than a guessed constant, and re-measure.

`run_commands --live` through its one retained `CommandSession` is the supported
M14A-E live path for `select <phrase>` and `cursor before|after <phrase>`. It
preserves one free-text payload, one endpoint snapshot/generation transaction,
and one backend until process exit. General is primary and supplies the normal
payload fallback. A constrained candidate may own only an exact open-tail prefix
and timed boundary for a quality-required Qpayload restart; it never supplies the
payload value, and unavailable quality rejects. The startup row prints the
configured semantic strategy and keyboard cap. Execution details report
configured/chosen strategy, typed direct
disposition/effect boundary, requested caret edge, endpoint versus live target
basis, recipe
direction, provider versus estimator movement basis, taps/cap, requested and
inserted records, cleanup outcome, observation disposition, authoritative
effect count, and typed evidence. Keyboard observation diagnostics also report
whether the immediate read was sufficient or one 40 ms read-only recheck was
used, plus the total observation-attempt count.

The `[actions]` defaults are:

```toml
semantic_text_strategy = "best_available" # or "uia_only" / "keyboard_only"
semantic_keyboard_max_steps = 512
program_step_delay_ms = 50
text_effect_timeout_ms = 3000
max_live_text_utf16_units = 2048
text_cancel_chunk_utf16_units = 64
wheel_notch_interval_ms = 10
```

`best_available` attempts direct UIA selection/caret placement and uses bounded
marked keyboard input only from a typed proven pre-effect limitation.
`keyboard_only` is useful for controlled scratch-document acceptance;
`uia_only` is useful for direct-path regression checks. These settings apply
symmetrically to selection and caret placement; they do not activate insertion,
replacement, or live semantic execution in `command_repl`.

`program_step_delay_ms` is the cancellable settle time after each successful
closed-command step when another closed command follows in the same utterance.
It defaults to 50 ms because input injection can finish before an application,
particularly a browser-based editor, has processed the effect. Set it to `0`
to restore immediate back-to-back execution.

The three text-effect settings apply only to guarded generic `OpText` delivery:
one absolute deadline, a lower post-render UTF-16 ceiling, and the maximum
UTF-16 units between cancellation/deadline checkpoints. The chunk size does
not create additional logical platform operations.

The normal command runner installs the Phase 4 production consumer unless
`--transcribe-only` or `--record-mixed-text` is selected. Without `--live`, the
consumer executes against the simulated dry-run backend and an isolated state
store; plans and proposed state are visible, but `committed=false` and no OS
input occurs. With `--live`, one rendered generic `OpText` can be delivered
through the retained Windows backend after final active-window, focus-owner,
editability, neutral-modifier, poison, awake-state, UTF-16-bound, deadline, and
cancellation checks. Password classification is captured and printed as
observe-only evidence; it does not alter delivery or redaction. Complete
delivery and the matching directive/history update are finalized by one
prepared root swap.

M21 terminal diagnostics use the same phase-neutral stage on the utterance,
program, and mixed-text rows: `admission`, `commands`, `observation`, `payload`,
`render`, `text_effect`, `state_commit`, `consumer`, or `complete`. Rows print
independent primary/secondary failure reasons, insertion policy/rule/source,
guideline overlay/property sources, render status, platform text totals and
evidence, and state transaction disposition/role/epoch. Receipt roles are
`mixed_success`, `failure_bookkeeping`, or `isolated_simulation`; they prevent
recording/dry-run bookkeeping from being read as a production commit.

M20 uses the same retained authority for independent pending `cap`, `numeral`,
and `literal` operations and for the exact
`spell <character_sequence>` command. Mixed-text diagnostics expose only
categorical punctuation transforms and join decisions plus exact structured
`number_decisions`. Each number entry reports `source`, `kind`, `outcome`,
`reason`, exact `text` and `output`, token/character spans, and any ordered
`numeral` homophone repairs with exact observed and canonical tokens. Released
soft number words produce no entry. `number` and `numbers` remain ordinary
general text. See the [number-formatting reference](number-formatting.md) for
candidate and failure semantics. Diagnostics also retain ordered literal target
kinds, pending/applicable/consumed one-shot axes, character counts, output
length, and stable failure codes. Ordered character item ids and modifier positions require
the existing sensitive-debug opt-in. Password
classification does not add a second suppression rule. A spell plan contains
exactly one guarded
`OpText`; ordinary platform executors reject it if it bypasses the session
guard.

`--record-mixed-text` installs the non-live recording consumer. It prepares a
pure typed directive proposal, prints conditional execution-observation and
handoff diagnostics, and deliberately performs no text insertion or applied
directive-state commit. For payload forms it also compiles and renders a pure
text proposal; state-only forms bypass that path. Proposal diagnostics include
the opaque transition/configuration ids, changed axes, pending one-shot slots,
catalog schema/locale, categorical before/effective state, execution
mode/disposition, UTF-16 progress, proposal/target/transaction ids, state
receipt/epoch, stable failure code, bounded policy/guideline ids, text-part
roles/count, output length, and separate proposed/committed flags. Payload-free
quarantine rows expose entry, blocked admission, receipt
resolution/transition, and explicit reset without retaining dictated or
surrounding text.
The `mixed_text` row includes
`timeline=steps=[...]/segments=[...]`: every step records `leading` or
`inline`, entry and step indexes, token span, directive id, exact matched
phrase, and repairs; every segment records its token span, exact retained text,
literal escapes, effective-state fingerprint, and exact effective state. One
logical row is long and may wrap visually in the terminal.
On the same row, `number_decisions=[...]` appears immediately after
`text_transforms`, and `replacement_decisions=[...]` immediately after that. A
strict malformed target has `stage=render`, a
`text_render_malformed_number_phrase_<reason>` failure code, and a decision with
`source='numeral'` and `outcome='rejected'`. An upstream substitution or
`recognition_no_text` appears in recognition evidence instead and has no number
decision.

### Render decision coordinate spaces

Both developer-tool surfaces project number and hard-replacement decisions
through one shared serializer, `voice_muffin.devtools.render_evidence`, so the
fields are identical. `run_commands` prints the mappings with `repr`, which
renders spans as tuples; `inspect_rendering` encodes the same mappings as JSON,
which renders them as arrays.

A number decision's `token_span` and `character_span` stay in **recognition
source** coordinates: `character_span` selects the decision's exact `text` in
the positionally normalized payload. Its `rendered_span` is **final intrinsic**:
it selects the decision's output in the rendered payload after every lexical and
casing stage. A later replacement that consumes the number output maps
`rendered_span` to the enclosing written target, and an earlier replacement
shifts it without touching `character_span`. A rejected render prints
`rendered_span: None` because no final text exists.

A replacement decision reports `entry_id`, its `layer` (`shipped` or `user`),
the exact configured `form` selected, the exact `matched` post-built-in text,
the configured `written` target before casing, `capitalization`,
`join_left`/`join_right` as loaded, `outcome` (`substituted`, `unchanged`, or
`vetoed_by_literal`), the exact final `rendered` text, and a **final intrinsic**
`character_span` that always selects that `rendered` text. Entry ids are unique
only within a layer, so `layer` is part of the identity: a user entry may reuse
a shipped id, and its applied transform reads `replacement:user:<id>` rather
than `replacement:<id>`. Decisions are ordered by final position, then by layer,
then by entry id.

`literal_targets=` lists every literal veto this render applied, in stage order
and without repeating a kind; an empty list prints as `-`. One escaped token can
veto a number or punctuation candidate and then a replacement match, which
prints as `literal_targets=['number', 'hard_replacement']`. A vetoed lexicon
candidate adds `'lexicon'` between the two.

A lexicon decision (M128) is one candidate from the phonetic proposal and what
the render did with it. `heard` is the exact **recognition** text and
`character_span` its **source** span in the plan's intrinsic text; `stage_input`
is the same span after Whisper's positional-case normalization, so it can
differ from `heard` in case only. `rendered_span` and `expected_visible` are
**final intrinsic** and present only for an `applied` decision and for a
near-miss that still maps exactly onto final text (an offerable near-miss); a
near-miss that overlaps any length-changing replacement is
`near_miss_not_rebasable` and never placed. The winning pronunciation is named
in full (`matched_spelling`, `matched_source`, `matched_phones`), because an
entry with several pronunciations is not identified by its id and written text
alone. `matcher_disposition` is the matcher's own verdict; `disposition` adds
the two only rendering can reach, `vetoed` (with `vetoed_by` naming `number`,
`punctuation`, or `literal`: exact beats phonetic) and `near_miss_not_rebasable`.
Every score component and the final score are printed, rounded to six places.

`inspect_rendering` additionally reports each applied transform's
`character_index` and `target_kind`. Only a `hard_replacement` transform's
`character_index` is a final-intrinsic position (the written output's start);
every other transform keeps its established stage-local meaning. See the
[hard-replacements reference](hard-replacements.md) for the matching rules these
decisions report.
Plain handoffs propose an unchanged state. M14F
diagnostics retain payload-stage failure reason, handoff kind, ordered
persistent directive ids, discarded one-shot ids, and a proposal based only on
the retained persistent subset. Constrained command-bias tail text is never
printed as selected payload or used as fallback.

Directive program diagnostics include repair count, kind, directive id, token
span, and observed-to-canonical evidence. Arbitration diagnostics retain that
evidence per recognition source even when an equivalent exact candidate wins
deduplication.

Selected exact commands and program steps retain bounded structural
diagnostics. Recognition events continue to redact transcript-bearing slot
values, alternatives, and surrounding/document text in ordinary output.
Rendering diagnostics deliberately show exact final payload-segment text,
matched inline phrases, and literal escapes because this local evidence is
needed to diagnose recognition/rendering mismatches. Reviewed directive
homophone evidence remains visible for the same reason. A configured sensitive
diagnostic sink additionally exposes the recognition alternatives that remain
redacted from ordinary recognition events.

M17 also resolves the configured insertion policy and seven-layer
transcription guidelines inside the recording consumer. Observation
diagnostics distinguish exact required, advisory, obtained, and unavailable
leaves. The resolver binds its final context to either endpoint evidence or a
fresh post-effect observation; an unsafe or incomplete target is refused
before an M19 live effect, while its stronger typed reliability remains
visible. Evidence too incomplete to construct a coherent target is reported as
unavailable without a policy/guideline fallback.

Use the offline categorical inspector when a fast recognizer is unnecessary:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.inspect_formatting --context-json PATH [--config PATH]
```

The base fixture schema accepts categorical identity, role, language,
selection, safety, surrounding-availability, and directive flags. The shared
M18 fixture reader also accepts bounded adjacent/selected text and edge
provenance, but `inspect_formatting` neither renders nor prints that text.
Payload and document/URI content remain outside this inspector. Output includes
target provenance, policy rule/fallback,
guideline overlay order and per-property sources, exact observation-field
evidence, configuration generation, and explicit `rendered=false` and
`committed=false` markers.

Use the M18 inspector for deterministic payload compilation, rendering,
boundary/state proposals, and tagged failure cases:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.inspect_rendering --context-json PATH --payload TEXT [--before-directives no_space] [--directives all_caps_on,no_space] [--max-render-chars N] [--show-text] [--lexicon-data-dir PATH] [--punctuation-data-dir PATH] [--config PATH]
.\.venv\Scripts\python.exe -m voice_muffin.devtools.inspect_rendering --context-json PATH --form directive_only --directives no_space
```

The M18 fixture may additionally declare bounded before/selected/after text,
independent adjacent-edge statuses, and distant truncation flags. Ordinary
output includes lengths, roles, transform ids, boundary rules/provenance,
one-shot applicability, categorical successor state, exact structured
`number_decisions`, and explicit zero-effect/zero-commit markers. Rendered text
appears only with `--show-text` and the
local sensitive-text grant. Password state remains visible evidence but does
not change that grant. `--before-directives`
seeds already active persistent/pending state without changing the current
payload owner. `--lexicon-data-dir` selects the lexicon folder: its
`replacements.json` is laid over the shipped catalog and its `vocabulary.json`
is proposed phonetically. It defaults to `[lexicon] data_dir`, so an entry added
with `devtools.lexicon` is picked up without the flag; its replacement decisions
report `layer: "user"`. `--punctuation-data-dir` likewise selects the folder
holding `punctuation.json`, resolved over the base catalog; it defaults to
`[transcription] punctuation_user_dir`, and `run_commands` accepts it too. This
tool owns its compile-to-render seam, so it calls
the pure lexicon proposer **synchronously** and without a deadline, scoring
against the fixture's effective insertion context; the runtime always goes
through the bounded proposal worker instead. The output gains a `lexicon`
object (`status`, `generation`, `context_source`, `elapsed_ms`,
`phones_identity`, `detail`) and `render.lexicon_decisions`, the lexicon
decision fields described above. A vocabulary without phones matches by exact
spelling and never loads eSpeak, which the M128 fixture folder relies on:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.inspect_rendering --context-json tests/fixtures/m18-smart-context.json --payload "deploy it to kubernetes" --lexicon-data-dir tests/fixtures/m128-lexicon --show-text
```

The `timeline` output shows leading and inline chains,
matched phrases/repairs, exact retained segments, literal escapes, and each
segment's effective state/fingerprint. State-only forms bypass target/context
resolution entirely.

Recognition timing separates the audio path into `callback_gap_ms_max` (largest
interval between microphone callbacks), `capture_queue_delay_ms_max` (largest
callback-to-dequeue residence), `live_frame_delay_ms_max` (largest non-pre-roll
callback-to-recognizer-admission age), and `pre_roll_frame_age_ms_max`
(intentional buffered look-back age). The last value normally approximates the
configured endpointing pre-roll and is not by itself evidence of contention.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.run_commands [--config PATH] [--packs PATH] [--bias-vocabulary MODE] [--record-mixed-text] [--live] [--transcribe-only] [--lexicon-data-dir PATH] [--explain[=concise|detailed|gui] | --explain-only[=concise|detailed|gui]]
```

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--config PATH` | `config/default.toml` | TOML config path. |
| `--packs PATH` | `[commands].packs_dir` | Command packs directory override. |
| `--command-data-dir PATH` | `[commands].data_dir` | Folder of the user's `commands.json`; both overrides enter the configuration, so the tool sees the runtime's effective commands and identity. |
| `--bias-vocabulary MODE` | `command-plus-context` | Use `off`, `command`, or `command-plus-context`. |
| `--grammar` | off | Deprecated alias for `--bias-vocabulary command`. |
| `--context-grammar` | off | Deprecated alias for `--bias-vocabulary command-plus-context`. |
| `--live` | off | Execute through `WindowsBackend`; otherwise use the simulated dry-run backend. Installs the M19 production mixed-text consumer unless transcribe-only. |
| `--transcribe-only` | off | Print recognized transcripts only; skip matching and execution. |
| `--record-mixed-text` | off | Record directive transitions, policy/guidelines, and pure text/state proposals without inserting or applying directive state. Mutually exclusive with `--live`; the conflict exits before model/backend/session construction. |
| `--explain[=VIEW]` | off; bare flag uses `concise` | Append the finalized `concise`, `detailed`, or structured GUI-ready explanation after raw events. |
| `--explain-only[=VIEW]` | off; bare flag uses `concise` | Print finalized explanations instead of raw events. Supports `concise`, `detailed`, and `gui`; `json` remains available only from `explain_utterance`. |
| `--lexicon-data-dir PATH` | `[lexicon] data_dir` | Read the lexicon stores from this folder instead. Only the store folder changes: the configuration and its generation stay as loaded, and proposals still run on the bounded worker under `proposal_deadline_ms`, so the output shows exactly what was inserted. |

`run_commands` has no render path of its own: it runs the real runtime, so the
lexicon pass it prints is the one the session inserted. The raw `mixed_text`
line carries `lexicon_status` (`ok`, `disabled`, `empty`,
`provider_unavailable`, `deadline_exceeded`, `worker_busy`, `worker_stalled`,
or `store_invalid`), `lexicon_generation`, `lexicon_context_source`
(`captured`, `continuity`, or `none`), `lexicon_elapsed_ms`, `lexicon_detail`
(why a skipped pass was skipped, in exact words), and `lexicon_decisions` in the
shared serializer's form. After a continuity fallback they describe the
fallback variant, which is the one inserted. A proposal that finished after
its dictation stopped waiting prints separately as
`lexicon_proposal_discarded proposal=lexicon:<utterance>:<n> elapsed_ms=...`;
it is never applied to any render.

With `--explain=detailed`, the `formatting.mixed_text` entry lists the same pass
as `lexicon_<n>_heard`, `_written`, `_source`, `_entry`, `_score`,
`_similarity` (the phone similarity `p`), `_disposition`, `_vetoed_by`,
`_matched_spelling`, `_matched_source`, and `_matched_phones`, plus
`lexicon_joined`, and then prints a **Lexicon comparison** table: heard text and
phones, entry, written form, winning pronunciation and its phones, `p`, every
score component, the score, and the disposition. The same entry lists hard
replacements as `replacement_<n>_form`, `_matched`, `_written`, `_layer`, and
`_outcome`, plus `replacement_joined`. An empty or disabled lexicon adds no
field, so such an explanation reads exactly as before the lexicon.

Examples:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.run_commands
.\.venv\Scripts\python.exe -m voice_muffin.devtools.run_commands --bias-vocabulary command
.\.venv\Scripts\python.exe -m voice_muffin.devtools.run_commands --record-mixed-text --bias-vocabulary off
.\.venv\Scripts\python.exe -m voice_muffin.devtools.run_commands --bias-vocabulary off --transcribe-only
.\.venv\Scripts\python.exe -m voice_muffin.devtools.run_commands --live
.\.venv\Scripts\python.exe -m voice_muffin.devtools.run_commands --live --explain=gui
.\.venv\Scripts\python.exe -m voice_muffin.devtools.run_commands --live --explain-only=gui
.\.venv\Scripts\python.exe -m voice_muffin.devtools.explain_utterance --post-effect-dry-runs --view gui
```

For a mixed-text insertion, the GUI view prints a `Formatting` line before
`Text delivery`. It reports whether the policy was `smart` or `exact`, the
active persistent and pending next-token capitalization state with origins,
the sentence-capitalization guideline flags, and typed capitalization outcomes.
Each `capitalization_<n>_*` group names the operation, whether it changed text,
was already satisfied, or was skipped, the reason, count, and origin. This is
the relevant line for a lower-case result at `[DOC-START]`; recognition
`casing_repair_count` covers only word-intrinsic recognition repair.

Useful live test script:

```text
e c assert
left two
press control zed
score player count
go to sleep
e c assert
listen to me
e c assert
```

Expected behavior: ordinary commands execute while awake, are rejected with
`mic_asleep` while asleep, and resume after `listen to me` or `wake up`.

### M21 performance and live-bound calibration

`phase4_benchmark` compares the extracted M14F baseline with the selected
working tree using the same deterministic closed-command fixture. It uses at
least 1,000 post-warmup samples and five interleaved isolated batches by
default, retains raw samples and summary percentiles, and applies the
predeclared M21 median/p95/p99 regression budget:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.phase4_benchmark --baseline-revision 290b3f4 --candidate-root .
```

The default artifact is `debug_runs/phase4-m21-performance.json`. A run below
1,000 samples is explicitly ineligible for acceptance and does not gate p99.

`phase4_live_calibration` is Windows-only and sends substantial real input.
Use an empty unsaved VS Code or Visual Studio exact-policy scratch file, then
focus it during the countdown:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.phase4_live_calibration --live --confirm-harmless-scratch
```

It retains one real backend/session, uses a deterministic candidate only to
remove recognition variance, and runs five warmups plus 30 deliveries at the
configured 2,048-UTF-16-unit live cap. Acceptance requires every measured run
before the 3,000 ms deadline and p95 at or below 80 percent of it.

For each prepared live text attempt, `run_commands` ends the utterance
diagnostics with a standalone `dictation_continuity` line. Its `mode`,
`update`, `reason`, `chain_id`, and `target_match` fields explain whether real
context, exact boundaries, or inferred left context was selected. The
`counts_before`, `counts_after`, and `ignored_wheel_delta` fields prove the
native input lease, while `tail_before`, `effective_left`, `rendered`, and
`tail_after` show the exact local text used and retained.

### M25 previous-dictation and explanation acceptance

The normal command runner also exposes the complete Phase 5 diagnostic seam:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.run_commands --live --explain=concise
.\.venv\Scripts\python.exe -m voice_muffin.devtools.run_commands --live --explain=detailed
.\.venv\Scripts\python.exe -m voice_muffin.devtools.run_commands --live --explain-only=concise
```

For `select that`, `delete that`, and every built-in `... that` transform, the
raw standalone `last_dictation_resolved` line appears after `matched` and
before `executed`. It reports exact `verb`, target `source`, guard `stage`,
closed-registry `reason`, pre/post `classification`, `resolved`, expected text,
and readback attempts. For a refusal before any key is sent it also reports
`before_edge` and `before_tail`: the captured left edge status and the exact
last 16 characters of text before the caret, so an adjacency refusal shows
whether the capture held the expected text at all (an empty tail with
`before_edge=unknown` means the text before the caret was not captured, not
that it moved). A neighboring `last_dictation_recorded` line reports
the private record lifecycle and exact diagnostic `visible`/`intrinsic` text.
Immediately after the raw `utterance_outcome`, `--explain` appends the
finalized M24 projection. `--explain-only` prints that projection without the
raw stream. Collection and rendering are observational and cannot alter the
utterance outcome.

`phase5_benchmark` compares the final Phase 4 revision with the current tree
for three deterministic paths: closed-command admission, immediate
recognition finalization, and quality-recognition finalization. It interleaves
at least 1,000 post-warmup samples in five batches, applies the existing
median/p95/p99 budget, requires identical published results, and requires a
Phase 5 text trace on every candidate recognition result:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.phase5_benchmark --baseline-revision c6a5861 --candidate-root . --samples 1000 --batches 5 --warmup-per-batch 20
```

The default artifact is `debug_runs/phase5-m25-performance.json`. The final
terminal line reports both `acceptance_eligible` and `passed`; a run below
1,000 samples or five batches remains useful diagnostically but is not
acceptance-eligible.

### Sensitive debug output and audio persistence

`run_commands` prints the configured diagnostic event stream, so recognized
text is visible with the default
`debug.allow_sensitive_transcript_text = true`. `show_context` uses the same
setting for selection, focus-value, document, and surrounding text, including
`--json` and `--raw` output. Set it to `false` for a privacy-sensitive local
session. Ordinary runtime/state surfaces remain redacted. Password
classification is observe-only and never changes the configured diagnostic
grant.

The default debug configuration saves neither stream nor per-utterance WAV
files. `record_stream` requires both `debug.save_stream_wav = true` and
`debug.allow_sensitive_audio_persistence = true`. Per-utterance recording
likewise requires both `debug.save_utterance_wavs = true` and the independent
audio-persistence grant. Configuration loading rejects a save request without
that grant.

For example, a local, untracked UTF-8-without-BOM audio config may contain:

```toml
[debug]
save_stream_wav = true
save_utterance_wavs = true
allow_sensitive_audio_persistence = true
```

## Lexicon Tools

### `voice_muffin.devtools.lexicon`

Inspects and edits the per-user lexicon stores: the phonetic custom vocabulary
(`vocabulary.json`) and the user layer of the hard-replacement catalog
(`replacements.json`). Both live in the `lexicon` subfolder of the per-user
data directory, `%LOCALAPPDATA%\Voice Muffin\lexicon\`, unless `[lexicon]
data_dir` or `--data-dir` selects another folder.

The stores are program-written JSON: every edit validates first, then writes
the whole file atomically in UTF-8 without a BOM. A file that fails to load is
never written to: the store loads empty for that file, reports a typed error, and
refuses every save. Repair it and reload, or run `start-over --store NAME`, which
keeps the old file as `.bak` (`.bak2`, and so on; a backup is never overwritten)
and begins empty. It refuses a file that loads, and one that changed since it was
read. A write is also refused when another program changed the file after it was
read: reload, then save again.

A change to a built-in replacement this version does not have is skipped, reported
by `validate` and `list` and as `stale_builtins` on the `LexiconChanged` event, and
written back by every save. `remove-stale ID` forgets one.

A learned correction whose vocabulary entry is gone is kept and left out of
matching, reported as `withheld_orphans` on `LexiconChanged`. It returns with the
word. Only deleting the word itself, or the correction, deletes its history.

Each document declares its user categories (`categories`, id to label), and each
entry names its `category`: `general`, a declared category, or, for
replacements, a category of the selected shipped catalog. `replacements.json`
also holds the user's changes to built-in entries in `overrides`, `disabled`, and
`builtin_categories` (see [hard replacements](hard-replacements.md#changing-a-built-in-entry)).
Categories organize entries and change nothing about matching; a category-only edit leaves the
lexicon generation as it was.

Since M128 the vocabulary takes effect during dictation. A proposal worker
owned by the runtime environment matches each dictation phonetically under
`[lexicon] proposal_deadline_ms`, and an edit applies from the next utterance
without a restart. `run_commands` and `inspect_rendering` print the resulting
decisions (see "Render decision coordinate spaces" above).

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon COMMAND [OPTIONS]
```

Shared options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--config PATH` | `config/default.toml` | TOML config path; supplies the locale and `[lexicon] data_dir`. |
| `--data-dir PATH` | `[lexicon] data_dir` | Lexicon folder override. |
| `--store NAME` | `vocabulary` | `vocabulary` or `replacements`; not accepted by `validate`, `pronounce`, `preview`, or `corrections`. |

#### `validate`

Loads both stores and prints the data directory, locale, entry counts, the
lexicon generation, and each store's semantic digest. It also prints the shipped
replacement entry count and **Effective matchable forms**, the size of the
shipped-plus-user catalog the renderer actually matches against. The lexicon
generation identifies the store *contents*; it is deliberately separate from the
configuration generation, which a store that changes after every correction
must never invalidate. Exit code is `1` when either store reported a load
error; the error table names the store, the failure kind (`invalid` or
`unreadable`), the path, and the message.

**Vocabulary Categories** and **Replacement Categories** list every category an
entry may use, its source (`builtin`, `shipped`, or `user`), and its entry count.
A reference to a category that does not exist is an invalid document.

When a user form case-folds equal to a shipped one, a **Shadowed Shipped Forms**
table names the form, the shipped entry it displaced, and the user entry that
displaced it. Shadowing is how a user overrides a shipped replacement, so it is
reported, never refused, and it is per form: a shipped entry that loses one form
keeps matching on its others. The same list rides on the `LexiconChanged` event
as `shadowed_forms`.

When the user customized or disabled a built-in entry, a **Changed Built-in
Replacements** table gives its id, its state (`customized`, `disabled`, or both),
and the override's forms and written target. Render decisions from an override
keep `layer=shipped` and the built-in id, so this table, and the event's
`customized_builtins` and `disabled_builtins`, are what show that the text is not
the default. `list --store replacements` prints the same table.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon validate
```

#### `list`

Prints one store's entries exactly as stored. `--phones` adds each
pronunciation's cached phones and the provider identity that produced them.
`--category ID` keeps one category. For replacements, `--source` is `user` (the
default), `shipped` (the built-in defaults as authored), or `effective` (what
matching uses). The effective view applies the user's overrides, and leaves out
disabled entries and the shipped forms a user entry has taken over.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon list --category programming --phones
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon list --store replacements --source effective
```

#### `categories`

`list`, `create`, `rename`, `remove`, and `move` act on the store named by
`--store`. A category keeps its id when its label changes. `remove` needs
`--move-to` unless the category is empty: entries are never deleted with their
category. General and shipped categories are read-only. `move` changes nothing
but the entry's category, so its output ends `(unchanged)` beside the generation.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon categories create --store vocabulary --id programming --label Programming
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon categories move --store vocabulary --entry v_pytorch --to programming
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon categories remove --store vocabulary --id programming --move-to general
```

#### `preview`

Renders typed text through the real renderer with the hard replacements, as the
first words of an empty document. It types, saves, and learns nothing. Exit code
is `1` when nothing could be rendered.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon preview "three d period"
```

#### `add`

Inserts or replaces one entry by id. Ids are stable identifiers
(`^[a-z][a-z0-9_]*$`), not display strings.

| Option | Default | Meaning |
| --- | --- | --- |
| `--id TEXT` | required | Stable entry id, for example `v_kubernetes`. |
| `--written TEXT` | required | The written target. |
| `--sounds-like TEXT` | none | Vocabulary only; a respelling of how the word is heard. Repeatable. |
| `--form TEXT` | none | Replacements only; an exact spoken form. Repeatable and required for that store. |
| `--capitalization` | `normal` | `normal` or `literal`. |
| `--join-left`, `--join-right` | `policy` | `policy` or `join`. |
| `--boost FLOAT` | `0.0` | Vocabulary only; additive score term in logit units, bounded to +/-2.0. |
| `--no-auto-replace` | off | Vocabulary only; makes the entry offer-only whatever it scores. |
| `--no-pronounce` | off | Vocabulary only; skip filling the phone caches after saving. |
| `--category ID` | `general` for a new entry | An existing category. An edit that omits it keeps the entry's category. |

Unless `--no-pronounce` is given, a vocabulary edit then runs the live
pronunciation provider once for every stale spelling and stores the phones with
the provider identity. `manual_phones` pronunciations are never rewritten.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon add --id v_kubernetes --written Kubernetes --sounds-like "cooper netties"
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon add --store replacements --id ur_voice_muffin --written "Voice Muffin" --form "voice muffin"
```

#### `remove`

Deletes one entry by id. Exit code is `1` when the id is unknown, and nothing
is written.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon remove v_kubernetes
```

#### `pronounce`

Prints the phones the live provider produces for one spelling, plus its
identity. The text is pronounced as a single span, exactly as a stored
multi-word respelling is, so the output can be compared against a stored
pronunciation directly.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon pronounce "cooper netties"
```

```text
| Spelling          | cooper netties                       |
| Phones            | k uː p ɚ n ɛ ɾ ɪ z                   |
| Phone count       | 9                                    |
| Provider identity | phonemizer:3.3.0:espeak:1.52.0:en-us |
```

#### `match`

Scores one directive segment against the custom vocabulary and prints every
candidate the matcher produced, applied or not. This is the tool for answering
"why did that word change, or why did it not?".

| Option | Default | Meaning |
| --- | --- | --- |
| `--before TEXT` | empty | Text before the insertion point; fills the `sentence` and `far` context buckets. |
| `--after TEXT` | empty | Text after the insertion point. |
| `--context-source VALUE` | `captured` | `captured`, `continuity`, or `none`. With `none` the context term uses the `near` bucket only, and `--before`/`--after` must be empty. |
| `--utterance-before TEXT` | empty | Other segments of the same utterance, before this one. |
| `--utterance-after TEXT` | empty | Other segments of the same utterance, after this one. |

Three tables are printed. **Candidates** gives each span, what was heard, the
entry it matched, the written form it would produce, the phone similarity `p`,
the final score, and the disposition. **Score Components** breaks the score into
the terms the formula produced, so a surprising result can be attributed to one
of them. **Pronunciations** shows which stored pronunciation matched and the
phones on both sides; `(exact spelling)` in the heard column means the span
matched a spelling outright and needed no phones.

The dispositions are `applied`, `near_miss`, `below_offer`, `offer_only_entry`,
`offer_only_global`, `suppressed_by_learned_disable`, `common_word_guard`,
`fuzzy_too_short`, and `lost_overlap`. `common_word_guard` means the candidate
would have been applied but every word in the heard span is ordinary English,
so it is offered instead; raise the entry's `--boost` if that word is always
meant as the vocabulary entry. `fuzzy_too_short` applies only to an imperfect
phonetic match (`p < 1`) whose heard span has fewer than
`[lexicon.scoring] min_fuzzy_phones` phones, and at the shipped
`minimum_similarity` such a match cannot reach the cutoff anyway, so it is a
safety net for a lowered floor.

An exact match needs the spelling in full, punctuation included: a vocabulary
entry written `C++` matches the text `C++`, not a bare `c`. A spoken form that
drops the punctuation ("next js" for `Next.js`) is matched phonetically
instead, so it needs the pronunciation provider.

If the pronunciation provider is unavailable the command prints a warning and
continues: exact spellings still match, and only fuzzy matching is lost.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.lexicon match "deploy it to cooper netties today"
```

```text
| Span  | Heard          | Entry        | Written    |     p | Score | Disposition |
| 13:27 | cooper netties | v_kubernetes | Kubernetes | 1.000 | 0.982 | applied     |
```

#### `corrections promote` and `corrections sounds-like`

Both use the same validated service as the Vocabulary Manager. `promote KEY --id
ID [--written TEXT] [--form TEXT] [--category ID]` saves a hard replacement and
then disables the learned source; a failed save disables nothing, and a failed
disable is reported with exit code `1` and the command that finishes it.
`sounds-like KEY [--vocabulary-id ID]` adds the heard spelling to a vocabulary
entry and leaves the correction as it is. `corrections list` prints the derived
`category=` of every entry, and `show` prints its label.

### `voice_muffin.devtools.punctuation`

Inspects and edits the per-user spoken-punctuation layer, `punctuation.json` in
`%LOCALAPPDATA%\Voice Muffin\transcription\` unless `[transcription]
punctuation_user_dir` or `--data-dir` selects another folder. It reads the same
base directory (`[transcription] punctuation_dir`) as the runtime.

The document holds new entries, whole-entry overrides of base entries, and the
ids of suppressed base entries, which the manager calls disabled. An override
replaces the base entry's whole alias list; saving a base entry's default back
removes its override. The combined catalog
is validated before anything is written: aliases may not collide, it may not be
empty, and the version-1 ceilings of 32 entries and 128 spoken patterns cover
base and user entries together. An invalid document stops the runtime from
loading, is never partly used, and is never written to: repair it, or run
`start-over`, which keeps it as a backup. An override or suppression of a base
entry this version does not have is skipped, listed as **Unused changes** by
`validate`, and kept until `remove-stale ID`.

A save reaches a running application only through the manager's **Apply
changes** or a restart; nothing watches the file. Each edit prints the effective
digest and whether it changed, so a category-only edit reports `(unchanged)`.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.punctuation validate
.\.venv\Scripts\python.exe -m voice_muffin.devtools.punctuation list --category sentence --source effective
.\.venv\Scripts\python.exe -m voice_muffin.devtools.punctuation show comma
.\.venv\Scripts\python.exe -m voice_muffin.devtools.punctuation save --id comma --spoken comma --spoken "come mark"
.\.venv\Scripts\python.exe -m voice_muffin.devtools.punctuation save --id arrow --spoken "right arrow" --output "->" --join-left policy
.\.venv\Scripts\python.exe -m voice_muffin.devtools.punctuation suppress tilde
.\.venv\Scripts\python.exe -m voice_muffin.devtools.punctuation restore tilde
.\.venv\Scripts\python.exe -m voice_muffin.devtools.punctuation remove arrow
.\.venv\Scripts\python.exe -m voice_muffin.devtools.punctuation preview "hello come mark world"
.\.venv\Scripts\python.exe -m voice_muffin.devtools.punctuation categories create --id mine --label Mine
```

`--source` is `all`, `base`, `user`, `overridden`, `suppressed`, or `effective`.
`save` keeps every field it is not given; `--spoken` replaces the whole list.
`--output` accepts `\n` for a line break and `\s` for a space, which shells do not
pass reliably. Punctuation joins are `policy`, `preserve`, or `join`; the lexicon
tool's stay `policy` or `join`.

### `voice_muffin.devtools.applications`

Inspects the application entries and edits the user's application files,
`application-settings.json` and `switch-names.json` in
`%LOCALAPPDATA%\Voice Muffin\applications\` unless `[applications] data_dir` or
`--data-dir` selects another folder. Writes go through the same authoring
service as the Applications window. A running Voice Muffin reads a change made
here only after **Reload files** in that window or a restart, and refuses its
own next save of that file until then. No recognizer is loaded here, so a
renamed switch name is saved without checking its words.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.applications validate
.\.venv\Scripts\python.exe -m voice_muffin.devtools.applications list
.\.venv\Scripts\python.exe -m voice_muffin.devtools.applications match --app chrome --title "Plan - Google Docs - Google Chrome"
.\.venv\Scripts\python.exe -m voice_muffin.devtools.applications match --foreground
.\.venv\Scripts\python.exe -m voice_muffin.devtools.applications names list
.\.venv\Scripts\python.exe -m voice_muffin.devtools.applications names rename "fat g" "fat"
.\.venv\Scripts\python.exe -m voice_muffin.devtools.applications names delete "fat"
.\.venv\Scripts\python.exe -m voice_muffin.devtools.applications remove-stale windows_terminal
.\.venv\Scripts\python.exe -m voice_muffin.devtools.applications start-over settings
```

`validate` prints `ok:` or `invalid (<cause>):` per file, `stale:` for a kept
change to a built-in entry this version does not have, and exits `1` when a file
does not load. `match` prints the window and then
`applications: <id>[typing=... cell_entry docs_accessibility], ...; typing_from=<typing>@<id>`,
most specific entry first; `typing_from=-` means the rules and the configured
default decide.

### `voice_muffin.devtools.commands`

Inspects and edits the user's commands, `commands.json` in
`%LOCALAPPDATA%\Voice Muffin\commands\` unless `[commands] data_dir` or
`--data-dir` selects another folder. Writes go through the same authoring
service as the Commands window, with the same validation: a definition with an
error, or a phrase another command already uses, is rejected and nothing is
written. A saved change reaches a running Voice Muffin when its Commands window
applies changes (or closes) or it restarts; nothing watches the file. No
recognizer is loaded here, so words are not checked.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.commands validate
.\.venv\Scripts\python.exe -m voice_muffin.devtools.commands list --category editing --source customized
.\.venv\Scripts\python.exe -m voice_muffin.devtools.commands show core.editing.undo
.\.venv\Scripts\python.exe -m voice_muffin.devtools.commands save --file my-command.yaml --category my_macros
.\.venv\Scripts\python.exe -m voice_muffin.devtools.commands save --file undo.yaml --id core.editing.undo
.\.venv\Scripts\python.exe -m voice_muffin.devtools.commands disable core.editing.bold
.\.venv\Scripts\python.exe -m voice_muffin.devtools.commands restore core.editing.bold
.\.venv\Scripts\python.exe -m voice_muffin.devtools.commands preview -u "revert edit three"
.\.venv\Scripts\python.exe -m voice_muffin.devtools.commands categories create --id my_macros --label "My macros"
```

- `list --source` is `all`, `builtin`, `user`, `customized`, `disabled`, or
  `stale` (changes to built-ins this version does not have).
- `show` prints the state, source, editor notes (Grid/Show and correction-list
  availability, sticky navigation, overlaps, spelling), problems, and the
  definition as `commands.json` stores it: a pack's YAML fields as JSON.
- `save --file` reads one definition (`spoken`, `slots`, `when`, `do` or
  `variants`, and the advanced fields; a formatter has `style`). `--id` naming a
  built-in customizes it; a `user.` id or no `--id` saves your own (a new id is
  made from the first phrase). Saving a built-in back to its default removes the
  customization.
- `delete` removes one of your own; `disable`, `enable`, and `restore` act on
  built-ins; `remove-stale` and `start-over` repair the document.
- `preview` resolves typed text against the saved commands through
  `command_repl`'s dry run (`--app` and `--window-title` pretend a window); it
  never acts on the desktop.

Every change prints `digest <sha256> (unchanged)` or
`(changed: apply or restart to use it)`. Moving a command between categories
leaves the digest unchanged.

### `voice_muffin.devtools.build_word_frequencies`

Regenerates `config/transcription/word-frequencies.<locale>.txt`, the
per-locale list of spoken word counts. One file serves two purposes:
- **the common-word guard:** a word is common when its count reaches
  `[lexicon.scoring] common_word_min_count`;
- **homophone rarity:** the counts say which of two sound-alike words is the
  likelier one.

Run it by hand only when the list needs rebuilding. Nothing is downloaded or
generated at runtime, and the source file never enters the repository.

The source is a FrequencyWords list counted over OpenSubtitles 2018. Download
it first, for en-US:

```powershell
curl.exe -o $env:TEMP\en_50k.txt https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/en/en_50k.txt
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--locale VALUE` | `en-US` | Locale recorded in the file header and used for the default output name. |
| `--output PATH` | `config/transcription/word-frequencies.<locale>.txt` | Where to write the generated list. |

The generator folds every source word (lowercase, ASCII apostrophe), keeps it
only when it is a single word of letters, and sums the counts of words that
fold together. It drops the source's split suffixes (`'t`, `'re`), hyphenated
compounds, abbreviations with a period, and numbers. Entries are written by
count, largest first.

The header records what the source distorts, rather than correcting it:
- **Contractions are never counted.** The source splits every word at the
  apostrophe. The common-word lookup still derives `it's` and `doesn't` from
  their base word.
- **Split contractions inflate their base word** (`won` includes `won't`) and
  leave stems such as `don` and `didn` listed as words.
- **Names are lowercased,** so frequent names count as common words.

The generator validates the file it produced before writing it, so a bad
generation cannot reach the repository. FrequencyWords content is licensed
CC-BY-SA 4.0; the generated file carries the licence and attribution in its
header, and that licence applies to that file only.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.build_word_frequencies $env:TEMP\en_50k.txt
```

It prints the kept and dropped word counts, the smallest count, and the count
at ranks 1,000 through 40,000. Those rank counts are the cut points for
re-tuning `common_word_min_count` against the quality gate; see
`tests/fixtures/lexicon-corpus/README.md`.

### `voice_muffin.devtools.prepare_homophones`

Writes a homophone catalog **proposal** for review. It never writes the
shipped `config/transcription/homophones.<locale>.yaml`: it refuses that path
from any working directory, and it never overwrites an existing file.

It groups by identical eSpeak phones:
- every word of the locale's frequency list, whatever
  `common_word_min_count` is;
- the forms that list cannot supply, from
  `config/transcription/homophone-extra-words.<locale>.txt` (en-US: the
  contractions).

| Option | Default | Meaning |
| --- | --- | --- |
| `--output PATH` | required | New proposal file. |
| `--extra-words PATH` | the locale's shipped extra-words file, when it exists | Word list of forms the frequency list cannot supply. A given path must exist and carry the configured locale. |
| `--rare-ratio F` | `0.01` | File a set under `rare_member` when a member's count is below this fraction of the set's most common member. |
| `--config PATH` | `config/default.toml` | Configuration to read the locale, frequency list and provider from. |

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.prepare_homophones --output $env:TEMP\voice-muffin-homophone-proposal.en-US.yaml
```

**The proposal.** Members are folded to lowercase and ordered by count, and
each set line carries a comment with every member's count (`neutral` for a
contraction, which the list never counts). Sets are filed under a flag
comment, in this order:

| Flag | Meaning |
| --- | --- |
| `uncounted_member` | A member without an apostrophe is missing from the frequency list. |
| `rare_member` | A member's count is below `--rare-ratio` of the set's most common member. |
| `large_set` | More than three members. |
| `ok` | None of the above. |
| `uncommon_set` | No member reaches `common_word_min_count`. Written last, so review can judge the bucket as a class. |

**Review rules.** Review decides each set's verdict, then the shipped catalog is
written from the verdicts:
- **homophone**: different words that sound alike. The set goes under
  `sets`. Review may drop members (eSpeak artifacts, non-words, foreign words,
  letter names) and add ones the provider does not group (aisle/isle/I'll).
- **variant**: one word, two spellings (gray/grey). The group goes under
  `variants`. Only when the spellings are **interchangeable in every sense**:
  check/cheque, tire/tyre, curb/kerb and story/storey stay homophones, because
  a learned spelling preference applies without context and would rewrite
  "I tire easily".
- **A mixed group** (knight/night/nite) goes under `sets` whole, and each
  spelling subgroup (night/nite) also goes under `variants`. The kind is
  decided per pair: night→nite is a spelling row, knight→night a homophone
  row.
- **reject**: not alike for most speakers (halve/have, a/eh), or no real
  second member.
- **Capitals are restored in place** where the written form needs one (`I'll`,
  `Czech`). Lookups fold case, and the chooser writes the member as authored.

### `voice_muffin.devtools.prepare_sound_alikes`

Generates the shipped sound-alike lists (M200),
`config/transcription/sound-alikes.<locale>.txt`, and **rewrites that file in
place**: it is generated, never edited by hand. Every word of the frequency
list, plus the homophone extra words, gets its closest-sounding ordinary
words. A target is counted at least `common_word_min_count` times, is not in
`config/transcription/sound-alike-exclusions.<locale>.txt`, is at most two
phones away (insert, delete or replace), and sounds at least
`--min-similarity` alike under
`config/transcription/phone-distances.<locale>.yaml`. Identical phones are
left to the homophone catalog. It needs eSpeak and takes about a minute.

| Option | Default | Meaning |
| --- | --- | --- |
| `--output PATH` | the locale's shipped file | Where to write. |
| `--extra-words PATH` | the locale's homophone extra words, when present | Forms the frequency list cannot supply. |
| `--exclusions PATH` | the locale's shipped exclusions, when present | Words never offered as a sound-alike. |
| `--target-min-count N` | `[lexicon.scoring] common_word_min_count` | How common a target must be. |
| `--min-similarity F` | `0.65` | Lowest similarity kept, strictly between 0 and 1. |
| `--max-per-word N` | `20` | Longest list per heard word. |
| `--report N` | none | Also print the N targets in the most lists, for the exclusion review. |
| `--config PATH` | `config/default.toml` | Configuration to read the frequency list, table and provider from. |

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.prepare_sound_alikes --report 200
```

The header records the generation parameters and the SHA-256 of every input
(frequency list, distance table, extra words, exclusions) and of the body. A
test fails when any input changes and the file is not regenerated. The header
is read when configuration loads; the body is parsed on the first
`correct that`. A body that does not match its digest leaves the source
unavailable (`sound_alikes_unavailable`), and the chooser still opens. The file
carries the frequency list's CC-BY-SA-4.0 notice.

### `voice_muffin.devtools.benchmark_phonetics`

Times the phonetic paths and runs the lexicon quality gate. Three modes,
selected by flag.

| Option | Default | Meaning |
| --- | --- | --- |
| `--jobs N [N ...]` | `1 2 4` | Default mode: eSpeak worker counts to measure. |
| `--repeats N` | `5` | Rounds per measurement. |
| `--recognition-load` | off | Default mode: run a Vosk recognizer in the background to measure CPU contention. |
| `--lexicon` | off | Benchmark the lexicon matcher instead. |
| `--entries N` | `1000` | `--lexicon`: synthetic vocabulary size. |
| `--learned-entries N` | `1000` | `--lexicon`: synthetic learned-correction count, half linked and half homophone. |
| `--gate` | off | Run the quality gate. |
| `--chooser` | off | Report where `correct that` lists each corpus replacement and each homophone fixture's intended member, then the column-view report (M132D) and the sound-alike report (M200). Report only, no limits. |
| `--corpus PATH` | `tests/fixtures/lexicon-corpus` | Gate and chooser corpus folder. |
| `--max-false-change F` | `[lexicon.gate]` | Override one limit for this run. |
| `--min-precision F` | `[lexicon.gate]` | Override one limit for this run. |
| `--min-recall F` | `[lexicon.gate]` | Override one limit for this run. |
| `--output PATH` | none | Default mode: also write the JSON result here. |

#### Default mode

Measures a complete nearby-text lookup with cold, cached, and new-query phone
caches, optionally under recognizer load.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.benchmark_phonetics --repeats 5
```

#### `--lexicon`

Builds a synthetic index at the planned worst-case shape and times both index
construction and matching against a thirty-word utterance, cold and cached. The
cold figure includes pronouncing the utterance; the cached figure is the one to
compare against the per-utterance budget, since a real proposal runs against a
warm cache. Prints JSON.

`pronunciations_compared` is the number the cached figure really depends on:
every vocabulary pronunciation **and** every learned heard form is a string the
matcher may compare a span against. Almost all of the cached time is span
matching rather than scoring, which is why scoring an utterance under a second
context costs very little.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.benchmark_phonetics --lexicon
```

#### `--gate`

Runs the quality gate: the measurement that decides whether the phonetic
matcher is trusted to rewrite dictation without asking. It matches every corpus
sentence and reports three numbers against their limits.

* **false-change rate** — of the sentences that must come out unchanged, the
  share in which at least one replacement was applied.
* **precision** — of the replacements applied to the mixed sentences, the share
  that were the expected ones.
* **recall** — of the replacements that should have been made, the share found.
  A floor, so the gate cannot be passed by never replacing anything.

Exit code is `1` when any limit is missed or the corpus is smaller than
`[lexicon.gate] min_unchanged_sentences` / `min_mixed_sentences`, and `0`
otherwise. **A failing gate means `[lexicon] auto_replace` must ship `false`**:
matches are then retained for `correct that` but never applied during
dictation. See `tests/fixtures/lexicon-corpus/README.md` for what the shipped
corpus is and is not.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.benchmark_phonetics --gate
```

```text
lexicon quality gate
  unchanged sentences   68
  sentences changed     0
  false-change rate     0.0000 (limit 0.0050)
  mixed sentences       50
  expected replacements 50
  applied replacements  31
  correct replacements  31
  precision             1.0000 (limit 0.9500)
  recall                0.6200 (limit 0.5000)
  result                pass
```

#### Chooser report (`--chooser`)

Runs the `correct that` engine on every corpus sentence, as a standing
selection with no surrounding context. It reports:
- **for the mixed set, and for `near-miss.jsonl` when present:** how many
  expected replacements the chooser lists at row 1, in the first three rows,
  and at all;
- **for the unchanged set:** how many sentences get any vocabulary or learned
  row, which is noise the user has to read past;
- **for `homophones.jsonl` when present:** where the intended catalog member
  (homophone or spelling variant) is listed: row 1, the first three, and at
  all. It also reports how many cases `min_catalog_score` or the row limit
  cut, and the mean number of catalog rows per sentence.

Every near-miss case prints its best phone similarity `p` and its row, so a
sentence that is not actually one sound off is easy to spot. Every homophone
case prints its row. Every missed case prints the rows that were shown
instead; a missed homophone case also prints the exclusion that dropped it,
for example `below_min_catalog_score 'to'->'two' score=0.0428`. A catalog row
counts when it writes the intended member over the expected word and leaves
the rest of its span unchanged, so a row widened to a comma (`their,` →
`there,`) ranks. Neither mode writes to the corpus folder: the vocabulary is
pronounced in memory. `[lexicon.scoring] catalog_frequency_weight`,
`[lexicon.chooser] min_catalog_score` and `catalog_last` were tuned on the
homophone section (M132B). These figures are row positions in the numbered
list, so they are always computed with `column_view = false`.

Then the column-view report (M132D) runs twice, with an empty vocabulary and
with the corpus vocabulary, and no learned history either time. For
`unchanged.jsonl`, `homophones.jsonl` and `homophones-multi.jsonl` (when
present) it prints the columns and labels per sentence, the columns over
words that were not wrong, merged columns (spanning more than one word),
rows per column, rows the column cap cut and the engine time. For the two
homophone files it adds where each intended alternative is listed (its
place in its column), how many intended words share a column with another
(at most one of them can be picked), and per sentence whether every intended
alternative is listed, whether one pick per column can give the exact
expected text (*fixable*), and whether that needs a pick in every column
(the *fill share*: how often applying without "done" would fire). The
multi-mistake file prints every sentence with its columns; the others print
only sentences that are not fixable. A last line gives the columns over
`unchanged.jsonl` and `homophones.jsonl` together.

Both reports above pin `[lexicon.sound_alikes] enabled = false`, so their
figures stay comparable with earlier milestones. The sound-alike report (M200)
follows, in the column view with the source on, when
`sound-alikes.jsonl` is present:
- **narrow scope:** each fixture's wrong word alone as the target, empty
  vocabulary. Whether the intended word is listed, and its place in the deep
  column;
- **wide scope:** the whole sentence, empty vocabulary. The same, plus the
  sound-alike rows per sentence, how the kept rows spread over words, and the
  rows per word;
- **noise:** sound-alike and close-vocabulary rows per `unchanged.jsonl`
  sentence, with the empty and the corpus vocabulary;
- **close vocabulary:** for `vocabulary-close.jsonl`, whether the expected
  entry is listed and its place. A row counts only when it replaces exactly the
  expected span with the entry's written form;
- **displacement:** for the other fixtures with the corpus vocabulary, the
  intended rows lost or moved later when the source is switched on, and the
  columns and labels per sentence off → on.

Every miss prints its reason and the column shown instead. M200 tuned the
distance table, the generator's floor and every `[lexicon.sound_alikes]`
score setting on this report; the tables are in the M200 plan's As built
section.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.benchmark_phonetics --chooser
```

```text
lexicon chooser quality (report only); numbered list, vocabulary: corpus, learned history: none
  mixed replacements      50
    at row 1            50
    in the first three  50
    listed at all       50
  near-miss replacements  18
    at row 1            18
    in the first three  18
    listed at all       18
    nm000    v_jenkins          p=0.857 row=1  'the jankins build failed again last night'
    ...
    nm017    v_anaconda_env     p=0.875 row=1  'activate the anacanda environment first'
  unchanged sentences   68
    with matcher rows   1
    matcher rows each   0.01
  homophone alternatives  32
    at row 1            19
    in the first three  30
    listed at all       32
    cut: below_min_catalog_score:  0
    cut: choice_limit:             0
    catalog rows each   4.59
    hp000    there        row=1  'we should meet their at noon'
    ...
    hp031    colour       row=1  'my favorite color is blue'
lexicon chooser column view (report only); vocabulary: empty, learned history: none
  unchanged.jsonl         68 sentences
    with columns        60
    columns             134 (1.97 each)
    labels              202 (2.97 each)
    on words not wrong  134 (1.97 each)
    merged columns      0
    rows per column     1: 67  2: 66  3: 1
    cut by column cap   0
    engine ms           mean 0.27  max 0.55
  homophones.jsonl        32 sentences
    ...
    intended listed     32 of 32  (place 1: 28  2: 4)
    sharing a column    0
    every one listed    32 of 32
    fixable             32 of 32
    fill share          5 of 32
  homophones-multi.jsonl  23 sentences
    ...
    hm000    fixable      'I think there going to meet us their at noon'
             'I': C Eye | F Aye
             'there': H they're | J their
             ...
  unchanged.jsonl + homophones.jsonl columns  229
lexicon chooser column view (report only); vocabulary: corpus, learned history: none
  ...
lexicon sound-alikes (report only); column view, source on, learned history: none
  settings            narrow_max_words=2 narrow_column_max_choices=8 column_max_choices=3 wide_max_rows=6 wide_min_score=0.50 ...
  narrow scope (the wrong word alone)  65, vocabulary: empty
    intended listed     62 of 65  (place 1: 27  2: 16  3: 10  4: 5  7: 1  8: 3)
    sound-alike rows    7.54 each
    sa032    ball           not built  'bell'
             column: ['homophone:belle', 'sound_alike:bill', ...]
    ...
  wide scope (the whole sentence)      65, vocabulary: empty
    intended listed     47 of 65  (place 1: 26  2: 16  3: 5)
    sound-alike rows    4.83 each
    words with rows     0: 0  1: 0  2: 17  3: 34  4: 13  5: 1
    ...
  noise, unchanged.jsonl, vocabulary: corpus
    sound-alike rows    379 (5.57 each)
    close-vocab rows    2 (0.03 each)
    with either         68 of 68
  close vocabulary (vocabulary-close.jsonl), vocabulary: corpus
    expected listed     25 of 25  (place 1: 25)
  displacement, vocabulary: corpus, source off -> on
    unchanged.jsonl         68 sentences  columns 1.99 -> 5.26 each  labels 2.99 -> 8.59 each
    mixed.jsonl             50 sentences  columns 2.46 -> 4.30 each  labels 3.90 -> 8.22 each
      intended listed   50 -> 50 of 50  lost 0  moved later 0
    ...
```

## Recognition Tools

### Whisper foundation and benchmark setup

Whisper support is optional and is imported only by Whisper-specific tools. Install
the extra together with the development tools:

```powershell
.\.venv\Scripts\python.exe -m pip install -e .[whisper,dev]
```

No production or benchmark path downloads a model. Use the dedicated fetch tool to
put one of the reviewed model names under `models/whisper`:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.fetch_whisper_model base.en
.\.venv\Scripts\python.exe -m voice_muffin.devtools.fetch_whisper_model small.en
.\.venv\Scripts\python.exe -m voice_muffin.devtools.fetch_whisper_model distil-small.en
```

Base and Small use full Systran commits from `core/model_catalog.py`. The
fetcher checks all four names, byte counts and SHA-256 digests, including on
reuse. If the terminal reports a conflicting directory, move that tree aside
and repeat the same command. A successful fetch prints `Whisper model ready:`
and the absolute path. Distil remains a developer-only structural check.
All three require a local tokenizer to avoid a network request during loading.

### Verified models and mirror tooling

Run `voice_muffin.devtools.model_mirror` from the checkout.
The `audit` operation
compares two upstream reads with the catalog and a local tree. Only
Whisper Small supports `prepare`, private loopback `rehearse` and public
`verify --anonymous`. None of these operations publishes anything. Keep
work and prepared assets outside the checkout.

For a local integration, construct `core.model_download.Downloads` with
absolute profile and application roots. Pass the configured Small path
as `configured`. Call `inspect()` and `plan()` on a worker for read-only
evidence. The plan carries the asset terms and ordered sources. Its
`remaining_bytes` assumes a full restart until the server confirms an
offset. `resumable_bytes` shows the conditional savings. Only an explicit
`fetch()` can make requests. Call it again to retry. `install(source)` takes
a verified local tree and never uses HTTP. Keep the returned `lease` open
for the entire load, use and rollback window. A successful installation
leaves the running recognizer and settings alone.

Default Small lookup checks the managed marker first, then the two manual
trees. A custom path disables installation. When cached metadata changes,
availability reports `verification_pending` until a worker checks the full
inventory on use. The verification cache trusts file IDs, size and last-write
times. A change preserving all recorded metadata can escape detection.
Audits, import, installation and bundle verification always hash the bytes.

Use the `emit` callback for structured `model_download` events. During
`rehearse`, look in PowerShell for the per-file source and status followed
by `result=verified` or `action=retry_available`. The offline child prints
`result=cache_hit` and `hashed_bytes=0`. These records are separate from
recognition and startup evidence. The MODEL menu stays disabled in M141A.

For NVIDIA decoding in a source checkout, use the `whisper-cuda` extra.
The [GPU guide](whisper-gpu-cuda-setup.md) covers developer dependencies
and the packaged Windows controls separately.

### `voice_muffin.devtools.whisper_cuda_check`

Reports package versions, cuBLAS and optional library directories,
registration on `PATH`, the CUDA device count and supported compute types.
With `--model-dir` the tool loads a local model and decodes the fixed
English recording using production options. It checks the actual device
and the ordered words. A directory check alone cannot establish this.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.whisper_cuda_check --model-dir models\whisper\base.en --compute-type float16
```

In the terminal read `decode probe:` for the text, compute type and
timings, then `result: OK, GPU decoding works.` Exit codes are 0 for
success, 2 for unavailable CUDA or runtime, and 1 for decode failure.

### `voice_muffin.devtools.gpu_rehearsal`

`audit` makes two independent publisher reads of each pinned wheel.
`prove` consumes those files offline, builds the standalone decoder and
example client, checks PE imports, and
decodes known speech twice per model on the selected device. It requires
`nvidia-smi` on the development machine for sampled device memory.
Each command needs a new output directory. Keep the generated wheels,
reports, profile and client binary private.

### `voice_muffin.devtools.whisper_benchmark`

Decodes one 16 kHz mono s16le WAV file, or every WAV below a directory, without
touching the microphone or fast recognition stack. It prints every raw transcript,
the post-guard transcript and exact removed characters, and every timed decode.
The first decode after each model/compute-type load is reported as `warmup` and is
excluded from the p50, p90, and max summaries. Summaries are annotated against the
500 ms live and 1000 ms quality budget lines.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.whisper_benchmark --audio-dir PATH --model-dir models/whisper/base.en [--model-dir PATH] [--device cpu|cuda] [--compute-type TYPE] [--beam-size N] [--suppress MODE] [--hotwords-file PATH] [--initial-prompt TEXT] [--cpu-threads N] [--repeat N] [--json PATH]
```

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--audio-dir PATH` | required | One WAV or a directory recursively containing WAVs. |
| `--model-dir PATH` | required, repeatable | Complete local model directory. |
| `--device DEVICE` | `cpu` | `cpu` or `cuda`; applies to every model in the matrix. |
| `--compute-type TYPE` | `int8`, repeatable | CTranslate2 compute type; `float16` and `int8_float16` need `--device cuda`. |
| `--beam-size N` | `5`, repeatable | Decode beam size. |
| `--suppress MODE` | `punctuation`, repeatable | `none`, `punctuation`, or `punctuation-digits`. |
| `--hotwords-file PATH` | none | Join nonblank lines into one hotwords string. |
| `--initial-prompt TEXT` | none | Literal style exemplar passed to every decode. |
| `--cpu-threads N` | `0` | CPU threads; zero uses the library default. |
| `--repeat N` | `3` | Timed decodes per WAV and variant. |
| `--json PATH` | none | Write the full machine-readable result. |

File-name prefixes select cohorts: `command_`, `dictation_short_`, and
`dictation_long_`. Untagged WAVs appear in overall percentiles only. The JSON record
also retains faster-whisper and CTranslate2 versions, CPU identity, prompts,
hotwords, warm-up evidence, exact transcripts, and per-cohort summaries.

Before recording a benchmark corpus, copy `config/default.toml` to a local
`config/benchmark-recording.toml` and set these values in its `[debug]` section:

```toml
save_utterance_wavs = true
allow_sensitive_audio_persistence = true
```

Keep that TOML file UTF-8 without a BOM. Record each cohort separately so the new
file prefix labels both its WAV and JSON files at creation:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.record_utterances --config config/benchmark-recording.toml --file-prefix command_
.\.venv\Scripts\python.exe -m voice_muffin.devtools.record_utterances --config config/benchmark-recording.toml --file-prefix dictation_short_
.\.venv\Scripts\python.exe -m voice_muffin.devtools.record_utterances --config config/benchmark-recording.toml --file-prefix dictation_long_
```

Record at least three distinct short commands, five distinct 5-to-10-second
dictation sentences, and one 20-to-30-second passage. Across those recordings,
include `select all`, `show one hundred`, `upper that`, spoken `comma` and `period`,
`three point five`, `three million`, `minus three`, `three thirty`, a contraction
using `don't`, and the normally hyphenated compound `twenty one`.

Run the decision matrix with the candidate M117 style exemplar. The prompt is
optional for diagnostic runs but mandatory for evidence used to select the M117
default model:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.whisper_benchmark --audio-dir debug_runs\<recording-run>\utterances --model-dir models/whisper/base.en --model-dir models/whisper/small.en --compute-type int8 --suppress none --suppress punctuation --suppress punctuation-digits --initial-prompt "<candidate exemplar sentence>" --json debug_runs\m115-whisper-benchmark.json
```

The milestone evidence summary must name the model, compute type, package versions,
CPU, warm-up value, and overall plus per-cohort p50/p90/max for every variant. It
must retain suppression-variant transcripts (especially `three point five`) and,
for every control phrase above, state the expected wording and whether the
punctuation-suppressed decode matched it exactly.

### `voice_muffin.devtools.check_vosk_model`

Checks that the Vosk package imports, model path exists, required model
subdirectories exist, and the model loads.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.check_vosk_model [--config PATH]
```

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--config PATH` | `config/default.toml` | TOML config path. |

Example:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.check_vosk_model
```

### `voice_muffin.devtools.recognize_stream`

Runs live microphone recognition without command matching.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.recognize_stream [--seconds N] [--config PATH] [--partials/--no-partials] [--words] [--json]
```

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--seconds N` | run until Ctrl+C | Stop after N seconds. |
| `--config PATH` | `config/default.toml` | TOML config path. |
| `--partials`, `--no-partials` | partials on | Print partial hypotheses. |
| `--words` | off | Include word timing data in JSON output. |
| `--json` | off | Print raw JSONL-style results. |

Examples:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.recognize_stream
.\.venv\Scripts\python.exe -m voice_muffin.devtools.recognize_stream --seconds 30
.\.venv\Scripts\python.exe -m voice_muffin.devtools.recognize_stream --json --words
```

### `voice_muffin.devtools.recognize_file`

Runs Vosk recognition over a WAV file.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.recognize_file WAV_PATH [--config PATH] [--frame-ms N] [--partials] [--words] [--json]
```

Arguments:

| Argument | Meaning |
| --- | --- |
| `WAV_PATH` | Input WAV file. Must be readable and match project audio format. |

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--config PATH` | `config/default.toml` | TOML config path. |
| `--frame-ms N` | `20` | Recognition chunk size in milliseconds. |
| `--partials` | off | Print partial hypotheses. |
| `--words` | off | Include word timing data in JSON output. |
| `--json` | off | Print raw JSONL-style results. |

Examples:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.recognize_file debug_runs\...\utterances\utt_0001.wav
.\.venv\Scripts\python.exe -m voice_muffin.devtools.recognize_file debug_runs\...\utterances\utt_0001.wav --partials --json
```

## Audio And Endpointing Tools

### `voice_muffin.devtools.list_audio_devices`

Prints the default input/output device ids and all devices visible through
`sounddevice`.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.list_audio_devices
```

There are no options.

### `voice_muffin.devtools.record_stream`

Records raw microphone audio to one WAV file under `debug_runs`. The command
refuses to start unless the selected config explicitly sets both
`debug.save_stream_wav = true` and
`debug.allow_sensitive_audio_persistence = true`.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.record_stream [--seconds N] [--config PATH]
```

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--seconds N` | `10.0` | Recording duration. |
| `--config PATH` | `config/default.toml` | TOML config path. |

Outputs:

| File | Meaning |
| --- | --- |
| `debug_runs/<timestamp>_stream/stream.wav` | Captured audio. |
| `debug_runs/<timestamp>_stream/manifest.json` | Capture metadata. |

Example:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.record_stream --seconds 10 --config path\to\local-audio-debug.toml
```

### `voice_muffin.devtools.record_utterances`

Captures microphone audio and runs endpointing. With the default config it
writes bounded event and per-utterance metadata but no WAV. Writing one WAV per
detected utterance additionally requires both
`debug.save_utterance_wavs = true` and
`debug.allow_sensitive_audio_persistence = true`.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.record_utterances [--seconds N] [--vad N] [--end-silence-ms N] [--pre-roll-ms N] [--config PATH] [--file-prefix TEXT]
```

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--seconds N` | run until Ctrl+C | Optional recording duration. |
| `--vad N` | config value | WebRTC VAD aggressiveness, `0` to `3`. |
| `--end-silence-ms N` | config value | Trailing silence needed to end an utterance. |
| `--pre-roll-ms N` | config value | Audio retained before detected speech start. |
| `--config PATH` | `config/default.toml` | TOML config path. |
| `--file-prefix TEXT` | empty | Literal prefix prepended to saved WAV and JSON file names. |

Outputs:

| File | Meaning |
| --- | --- |
| `debug_runs/<timestamp>_utterances/manifest.json` | Run metadata. |
| `debug_runs/<timestamp>_utterances/events.jsonl` | Endpointing event log if enabled. |
| `debug_runs/<timestamp>_utterances/utterances/*.wav` | Detected utterance WAVs, only with both audio settings enabled. |
| `debug_runs/<timestamp>_utterances/utterances/*.json` | Per-utterance metadata. |

Examples:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.record_utterances --seconds 60
.\.venv\Scripts\python.exe -m voice_muffin.devtools.record_utterances --seconds 60 --vad 3
.\.venv\Scripts\python.exe -m voice_muffin.devtools.record_utterances --seconds 60 --end-silence-ms 500
.\.venv\Scripts\python.exe -m voice_muffin.devtools.record_utterances --config config\benchmark-recording.toml --file-prefix command_
```

### `voice_muffin.devtools.replay_file`

Replays an existing WAV through the endpoint detector offline. This does not run
STT or command matching.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.replay_file SOURCE_WAV [--vad N] [--end-silence-ms N] [--pre-roll-ms N] [--config PATH]
```

Arguments:

| Argument | Meaning |
| --- | --- |
| `SOURCE_WAV` | WAV file to endpoint offline. |

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--vad N` | config value | WebRTC VAD aggressiveness, `0` to `3`. |
| `--end-silence-ms N` | config value | Trailing silence needed to end an utterance. |
| `--pre-roll-ms N` | config value | Audio retained before detected speech start. |
| `--config PATH` | `config/default.toml` | TOML config path. |

Examples:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.replay_file debug_runs\...\stream.wav
.\.venv\Scripts\python.exe -m voice_muffin.devtools.replay_file debug_runs\...\stream.wav --vad 2
```

### `voice_muffin.devtools.replay_session`

Replays a recorded stream through the real `CommandSession` and prints each
utterance's timing ledger. Unlike `replay_file`, which only endpoints, this runs
the production endpoint detector, the configured immediate recognizers, the
quality (Whisper) manager, arbitration, rendering, and the lexicon pass. The
WAV is released at its recorded pace, each block stamped with the monotonic
clock as live capture does, so ledger waypoints mean the same as in live use.
It uses the dry-run backend and never sends input to any application; the
Windows backend, the GUI process, and live interaction timing are not part of
the measurement.

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.replay_session STREAM_WAV [--config PATH] [--speed X] [--tail-silence-ms N] [--fields]
```

Arguments:

| Argument | Meaning |
| --- | --- |
| `STREAM_WAV` | 16 kHz mono 16-bit PCM recording, for example a `record_stream` capture. |

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--config PATH` | `config/default.toml` | TOML config path; models, endpointing, and quality settings come from it. |
| `--speed X` | `1.0` | Replay pace; `1.0` is the recorded pace. |
| `--tail-silence-ms N` | `1000` | Silence appended so the last utterance ends on silence, not end of file. |
| `--fields` | off | Also print the full `timing_ledger` line under each summary. |

The tool first loads the models, then prints one header line, then for each
utterance its outcome followed by the ledger summary:

```text
Replaying debug_runs\...\stream.wav at 1x; quality=whisper
utt_0002 success "don't you believe me"
  endpoint→text 204 ms: handoff 0 · queue 0 · capture 0 (prefetch) · window vocabulary 0 · fast wait 26 (final at 16) · arbitration 1 · whisper wait 172 (pickup 0, decode 173, casing 0) · quality arbitration 1 · vocabulary/learning 1 (ok, 0 decisions) · render 1 · deliver 0 · commit 0 · emit 0 · unattributed 1
```

Read the parts as described in
[Reading the utterance timing ledger](#reading-the-utterance-timing-ledger).
Vosk grammar warnings from the native library may appear on stderr during
startup and are unrelated to the replay.

## Support Module

### `voice_muffin.devtools.vosk_eval`

This is a shared helper module, not a command-line tool. It provides:

| Helper | Purpose |
| --- | --- |
| `require_project_wav_format(...)` | Validates WAV format against config. |
| `load_model(config)` | Loads the Vosk model once. |
| `make_recognizer(model, sample_rate, grammar=None, words=False)` | Creates a recognizer from an already-loaded model. |
| `create_recognizer(config, sample_rate, words, grammar=None)` | Backward-compatible wrapper. |
| `decode_result(raw_json)` | Parses a Vosk JSON result. |
| `print_result(...)` | Prints recognition output in text or JSON style. |

## Live Execution Safety

`--live` sends real input through the Windows `SendInput` backend. Start with
single-utterance `command_repl --live --utterance ...` into Notepad before using
the live microphone loop.

Recommended first live commands:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.command_repl --live --utterance "e c assert"
.\.venv\Scripts\python.exe -m voice_muffin.devtools.command_repl --live --utterance "left two"
.\.venv\Scripts\python.exe -m voice_muffin.devtools.command_repl --live --utterance "press control zed"
```

Then test:

```powershell
.\.venv\Scripts\python.exe -m voice_muffin.devtools.run_commands --live
```
