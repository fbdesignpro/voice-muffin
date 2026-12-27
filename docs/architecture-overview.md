# Voice Muffin architecture overview

This document describes the current, as-built Voice Muffin system. Source,
configuration, and tests remain the executable authority. Historical plans are
linked where they explain a delivered design boundary, but their earlier
development sequencing is not part of this contract.

## Purpose and identity

Voice Muffin controls a computer from spoken input in the style of a desktop
dictation and command system. Its three names are intentionally distinct:

- **Voice Muffin** is the human and project name.
- **voice-muffin** is the repository and distribution name.
- **voice_muffin** is the Python package and import name.

One audio source feeds both recognition duties. The low-latency path produces
immediate command and general-language candidates, while the quality path can
perform longer-form recognition over the same canonical utterance audio.
Command interpretation, text rendering, and desktop effects are downstream of
that shared evidence; they do not open independent microphones.
Recognition adapters and the QualityRecognitionProvider protocol isolate
engine choice and placement from downstream transaction types.
PlatformBackend provides the equivalent abstraction seam for operating-system
context and effects.

The main transaction is:

1. capture and endpoint one utterance;
2. retain its canonical audio and sample-aligned timing evidence;
3. finalize immediate recognition and any applicable quality recognition;
4. capture an immutable endpoint context;
5. arbitrate, parse, resolve, plan, and validate the complete utterance;
6. capture fresh execution observations only where preceding effects require
   them;
7. execute guarded platform or internal operations;
8. publish state and diagnostic outcomes.

## Audio capture, endpointing, spans, and replay

### Capture and bounded buffering

AudioCaptureService owns the live PortAudio/sounddevice input stream. The
default format is 16 kHz, mono, signed 16-bit PCM in 20 ms blocks. Its callback
does bounded work and hands blocks to a bounded queue. If the consumer falls
behind, the oldest queued block is discarded and the resulting gap or delay is
reported diagnostically instead of allowing unbounded latency.

The package also contains a generic bounded RingBuffer utility. The live
capture path does not currently route blocks through that class: its producer
handoff is the bounded queue, and endpoint pre-roll is a bounded deque owned by
EndpointDetector. Keeping those mechanisms distinct is important when reading
diagnostics or changing buffer limits.

### Endpoint detector

EndpointDetector applies WebRTC VAD to the single block stream. A bounded
pre-roll preserves audio immediately before detected speech. Speech start,
speech frames, silence hangover, maximum-utterance duration, and manual end
requests lead to one immutable SpeechEnd containing the utterance PCM. Entering
hangover can trigger speculative context capture, but speculation never changes
endpoint audio or transaction authority.

The replay devtool sends 16 kHz mono PCM16 WAV data through the same endpoint
detector. That makes endpoint behavior reproducible without adding a second
runtime audio topology.

### Canonical sample axis

CanonicalUtteranceAudio gives each utterance one sample coordinate system.
SampleSpan values are immutable half-open ranges on that axis. Timed recognition
words can therefore identify an exact payload subrange without slicing by wall
clock estimates.

CanonicalAudioStore retains utterance audio under explicit retain, lease,
replay, and release ownership. It supplies replay for quality recognition and
reports ownership failures rather than silently extending audio lifetime.

## Recognition and arbitration

### Immediate sources

MultiSourceStreamingRecognitionManager feeds each captured frame to independent
immediate adapters and workers. The two source roles are:

- **general**, for unconstrained language and plain dictation;
- **command_bias**, for command vocabulary and command-shaped utterances.

Frame delivery is non-blocking. A slow or failed source is isolated and
reported; it does not take ownership of capture or stall the other source.
RecognitionCandidate records source, normalized tokens, confidence,
alternatives, optional word timing, and model options.

### Quality recognition

QualityRecognitionManager owns a resident QualityRecognitionProvider and
creates disposable recognition sessions for individual requests.

The configured quality provider may be Vosk or local faster-whisper. Vosk can
reuse the immediate model or retain a separate quality model. Whisper always
uses its own environment-owned resident model, loaded and warmed once during
bootstrap, while each runtime session receives a disposable provider wrapper.
Whisper buffers the same incremental Q0/Qpayload audio and performs its decode
at finalization; it does not replace any Vosk immediate lane.

- **Q0** has purpose whole_utterance. It starts speculatively during speech and
  supplies a timely whole-utterance candidate. If immediate arbitration selects
  eligible ordinary dictation, the session first tries the complete published
  Q0 phrase as a command or bounded program. An admitted interpretation becomes
  the selected command; otherwise the complete Q0 phrase becomes ordinary
  dictation. It also resolves disagreements about leading formatting directives
  and their payload boundary, as described below. An executable command already
  selected by immediate recognition does not wait for Q0 and retains its
  existing Q0 discard behavior.
- **Qpayload** has purpose explicit_payload. It recognizes the canonical
  SampleSpan belonging to a command or directive payload selected by immediate
  recognition. Replay first catches the disposable session up to the live
  cursor, after which live frames can continue it. A Q0-selected command uses
  its own published token range for arguments and never starts Qpayload.

Selection is deadline-bound. A timely quality result is preferred where the
program permits it; otherwise the manager uses the eligible general candidate.
A quality-required program is rejected when quality is unavailable. Timeout,
overflow, cancellation, unavailable-provider, fallback, and late-result
suppression are typed outcomes and remain visible in diagnostics.

`select_whole_utterance` uses the same one-shot Q0 finalization and absolute
deadline measured from `SpeechEnd` as `select_plain_payload`. Its successful
use is `whole_utterance_candidate`, which does not imply a command or dictation
decision. The session carries that outcome through final routing: it selects
and publishes Q0 once, retaining the provider trace and original purpose.
Disabled, unavailable, empty, failed, or late Q0 retains the existing fast-text
fallback. No additional model, recognition pass, or configuration switch is
needed; command fallback follows quality recognition being enabled.

### Text identity and arbitration

Recognition text is canonicalized by trimming and replacing runs of whitespace
with single spaces. Provider-owned transform stages retain exact
punctuation-guard evidence between the raw and canonical stages. The Whisper
quality provider suppresses literal punctuation during decoding, guards any
leaked punctuation afterward, and preserves its recognized capitalization in
the published result. For an ordinary initial Title Case token it attaches a
typed `RecognitionPositionalCaseCandidate` with the recognized and lowercase
continuation forms. Casing-lexicon forms such as `I` and `Monday`, multi-letter
acronyms, mixed-case tokens, lowercase tokens, and length-changing Unicode
lowercase mappings do not become candidates.

Only a candidate from the selected quality trace is threaded into `TextPlan`.
For a Q0 argument, `PayloadRecognition.quality_token_span` proves the exact
slice of the selected quality candidate and its utterance identity. Positional
casing evidence is rebased into the argument only when its token belongs to
that slice; command-prefix capitalization is omitted. Whole-phrase dictation
keeps the original general plain-program identity and the full Q0 trace.
Smart insertion owns its resolution: it preserves the recognized capital at a
document edge or after the nearest non-whitespace terminal punctuation/list
marker, and lowercases it after ordinary text, non-terminal punctuation, or
unknown/gapped context. The inverse decision and forward sentence
capitalization share one boundary classifier. Existing target whitespace is
examined but never rewritten. Exact insertion preserves recognition exactly;
persistent and one-shot casing directives take precedence. Applied inverse
changes are reported as
`lowercase_positional_initial:smart-insertion` under the implicit rule
`capitalization.smart_continuation`.

`RecognitionCasingRepair` still performs only configured, intrinsic case
repairs for caseless providers; a provider that declares cased output bypasses
it. Every published result can carry a `RecognitionTextTrace` with raw,
canonical, published, transform, repair, and positional-candidate evidence so
each responsibility remains distinguishable.

CandidateArbitrator uses the shared CommandResolver to classify complete
candidates before selecting one. Command-biased evidence is preferred for
closed commands and command-owned open-window programs. General evidence is
preferred for free text and ordinary plain payload. Equivalent actionable
programs are deduplicated. Incompatible actionable candidates produce the
typed recognition_ambiguous result. The session can recover a formatting-only
dispute through Q0; disagreements involving executable commands retain their
rejection with no effects. If neither candidate is actionable, eligible general
plain text is selected.

### Whole-utterance HQ for formatting disputes

When both general and command-bias candidates are eligible formatting/text
programs, different leading directives or disagreement about payload presence
go through whole-utterance Q0. This includes general hearing plain dictation
while bias hears directives. A candidate with an executable command, an exact
command match, or a terminal refusal cannot enter this recovery path.

For example, general `no space camp player abilities` declares only `no space`,
while bias `no space cap [unk]` declares both `no space` and `cap`. The session
keeps Q0 alive and parses its complete transcript with the shared resolver.
HQ supplies both the directive sequence and the payload token range; it can
choose either interpretation, a different formatting interpretation, a
directive-only program, or ordinary dictation. There is no cross-source text
splicing, borrowed word timing, prefix-biased audio cut, or Qpayload restart.
A plain HQ interpretation retains its own `quality` program identity and a
whole-phrase token projection.

The existing absolute Q0 deadline applies. Disabled, unavailable, empty, failed,
or late HQ uses the complete valid general interpretation, including its own
directive sequence and payload. A successful HQ interpretation that would
execute a command also falls back to general (`quality_not_formatting`). Late
results cannot revise the choice. Effects and directive state changes wait for
normal admission after selection, including cancellation and context freshness
checks. Agreement on leading directives keeps the existing payload route.

`FormattingDisputeResolved` records the decision before admission. Detailed
explanations expose it as `arbitration.formatting_dispute`; verbose events label
it `formatting_dispute`. Fields include `decision` (`quality`,
`general_fallback`, or `aborted`), `reason`, `immediate_reason`, exact
`general_text`, `bias_text`, `quality_text`, final `directive_ids`,
`payload_text`, and `payload_token_start`/`payload_token_end`. The GUI displays
the formatting decision and the HQ-selected payload. Password classification
does not change selection or diagnostic visibility.

### Command fallback after ordinary dictation

Only an eligible immediate plain selection may invoke the Q0 command fallback. The
quality candidate has source `quality`, its own candidate identity and tokens,
and no borrowed immediate word timing. It uses the existing exact resolver and
bounded parser, including their slot, precedence, and composition rules. It is
evaluated separately and cannot compete with a selected fast command.
Immediate profiles, workers, configuration lanes, and source-completion
accounting retain their existing `general`, `command_bias`, `show_number`,
and `grid_label` sources; none gains a quality worker.

The session binds text targets and prepares command/program admission without
execution or state publication before choosing the quality route. Ambiguous,
unmatched, or ineligible quality interpretations dictate the **complete** Q0
phrase through the original plain program, without command matching again.
Normal text rendering and dictation editability checks still apply. Fast
ambiguity/refusals, missing immediate candidates, transcription-only mode,
and sleeping-microphone routing do not enter the fallback. Every active overlay
route is hard-modal. Grid routes admit only `grid_label` recognition and Show
routes admit only `show_number`. The restricted lanes retain overlay and
microphone controls. When `commands.overlay_navigation_enabled` is enabled,
the sticky routes add a bounded vocabulary and exact command/sequence resolver
for navigation, copy, and paste. One-shot vocabularies are unchanged. The
overlay lane owns the complete interpretation; unrelated commands, dictation,
and quality fallback cannot execute through it. Show invalidates its target
mapping before an admitted navigation attempt and refreshes it once afterward.
An exact `show on` or `grid on` command promotes an already-visible one-shot
overlay to its sticky route in place, preserving its displayed target mapping;
repeating the command after promotion performs the normal sticky refresh.

Cancellation, stale context, and microphone changes abort the transaction;
freshness is checked again before execution. After a command attempt begins,
failure cannot trigger dictation or a second command attempt.
`QualityCommandFallbackResolved` records the attempted decision and reason,
followed by one final arbitration result with the actual selected source and
evaluated candidate count. Terminal explanations and GUI logs attribute
rescued commands to **High Accuracy**; a declined quality interpretation is a
routing decision rather than a terminal command failure.

## Context and authority

### Immutable endpoint snapshot

ContextSnapshot is the immutable input to matching and resolution. It carries
capture identifiers and timestamps, StateStore epoch, environment generation,
platform and window data, focus, selection, document and surrounding text,
syntax hints, Voice Muffin state, provider capabilities, per-field quality,
and consistency evidence.

ContextBuilder captures the snapshot at the utterance transaction barrier. A
prefetched result is accepted only when it is timely, was captured under the
right generation and requested capture groups, and still matches the
foreground. Otherwise the builder performs a fresh capture. Torn captures can
be retried within the deadline and then degrade with explicit quality evidence.
The immutable Voice Muffin state snapshot is merged into the platform capture
at this boundary.

ContextPrefetcher may begin work during endpoint hangover. It is only a latency
optimization: it cannot override the validation at the transaction barrier.

An advisory context status channel (M121-M123) runs beside these
authorities. One pure classifier turns each endpoint capture, execution
observation, or between-utterance status sample into four axes (target,
text, continuity, freshness) published as ContextStatusChanged for the home
card, tray, and verbose logs. The optional ContextStatusSampler takes
`status` captures only when no other capture worker is live, never during
speech, pending work, Show or Grid, sleep, or against Voice Muffin's own
window. A status sample is never an utterance's endpoint snapshot and never a
prefetch candidate.

EnvironmentGenerationCounter tracks external desktop invalidation separately
from the StateStore epoch. Foreground, keyboard, and mouse-button hooks can
increment it, and InteractionCoordinator advances it after every completed
utterance transaction. Provider capabilities are static CapabilityReport
facts; availability and success for a particular capture are dynamic
ContextQuality facts.

The living [context guide](context.md) is the field-level reference.

### Fresh execution observations

Resolution freezes the required and advisory context leaves before any effect.
When a later program step depends on the desktop after an earlier effect,
ExecutionObservationService captures fresh, non-prefetched evidence. It checks
environment generation, state epoch, foreground identity, target identity, and
the frozen request. The observation may authorize or refuse the already
resolved step; it cannot reinterpret the endpoint program.

The final target is therefore selected from exactly one authority:

- endpoint context when no preceding effect can have changed the target;
- a successful execution observation after such an effect.

Facts from those two authorities are never mixed into a synthetic target.
Known noneditable evidence remains an execution gate. Password classification
is retained as evidence but is not a gate.

## Commands, programs, and plans

### Data-defined command packs

YAML files under config/commands are loaded strictly into CommandSpec objects.
Each file starts with `schema_version: 1` and declares one display category
(`category: { id, label }`); categories are organizational only. A command has
a stable id, spoken patterns, typed slots, actions, conditions, variants, risk
metadata, listens_when policy, and composition metadata. Unknown fields,
repeated YAML keys and invalid cross-references fail loading.

The slot system supports integer, choice, dictation, key_chord, open_window,
document_text, and character_sequence values. Matching consumes a complete
normalized utterance and returns every eligible structural match. Deterministic
ranking uses lower repair cost, more literal tokens, higher configured
priority, and stable id order. Ranking does not turn an ambiguous target or
program into permission to execute.

The packs are the built-in layer. The user's `commands.json` (in
`[commands] data_dir`, written by the Commands window and
`devtools.commands`) holds their own commands and formatters, whole-definition
overrides of built-ins, disabled built-in ids, user categories and where
built-ins are listed (`commands/user_layer.py`). Loading reads the packs into
declarations, lays the document over them (an override in place, user entries
last) and compiles the result with the same loader, so both obey the same
rules; `compile_declarations` reports every problem at once, each with the
declared ids and field it concerns. `AppConfig.command_catalog` is that
compiled catalog, and `command_pack_digest` hashes exactly the bytes it was
built from: the packs and the document's behavior, never its categories, so
organizing never asks for an apply. Commands are configuration-scoped: a
saved change runs after Apply or a restart, and Apply rejects a catalog with
errors before stopping anything. A disabled command is absent everywhere,
its phrase is ordinary dictation, and an invalid document is a startup error
that the Commands window can still repair.

Grid and Show mode controls, the Show "off" phrases, microphone controls and
the "switch to" prefixes are the closed readings of the effective commands'
own patterns (`recognition/overlay_controls.py`), so a renamed or disabled
command changes the modal lanes too. The spelling commands keep their words:
the resolver reserves the prefixes of the enabled ones
(`commands/reserved.py`), and no other command may start with them.

### Bounded utterance programs

The program parser enumerates only bounded token segmentations, subject to
maximum steps, segmentations, states, and work. An UtteranceProgram covers the
whole candidate as one of these shapes:

- one or more closed commands;
- closed commands followed by one or more directives, with an optional final
  payload;
- one open-tail command with its command-owned payload;
- one or more directives with an optional final payload;
- plain payload.

ProgramExecutionIdentity binds utterance id, program id, candidate/source,
endpoint context identity, and environment generation. A later component
cannot silently substitute a different recognition or context authority.
CommandResolver evaluates conditions and resolves context-sensitive slots
against that identity.

Successful closed-command steps are separated by the configured cancellable
`actions.program_step_delay_ms` settle interval. The delay is omitted after the
final step and after failures; it gives the target application time to process
injected input without changing program order or authority.

### Planning, validation, and internal operations

The planner compiles resolved action steps into a typed ActionPlan of
ExecutionOp values, including required preconditions and automatic modifier
releases. validate_action_plan checks the entire plan before any operation is
separated or executed. Guarded text and semantic operations must have their
exact expected shapes; previous-dictation operations must be standalone.
Invalid or unsupported combinations fail before the first effect.

Most operations go to PlatformBackend. OpSetMicState is an internal operation:
CommandSession separates it from backend operations only after whole-plan
validation, executes it only after preceding backend work succeeds, publishes
MicStateChanged, and commits the state transition. Internal status does not
bypass validation or effect ordering.

## Directives, transcription, and insertion

### Catalog and ordered directive timeline

config/directives/en-US.yaml is the data-only authority loaded as a validated
DirectiveCatalog. It defines spoken forms, one-shot and persistent effects,
state axes, and constrained homophone repairs. DirectiveStateInterpreter
proposes a typed transition; it does not mutate StateStore while interpreting.

For final plain or directive-prefix text, inline matching scans left to right
and uses the longest registered phrase. The literal directive escapes the next
otherwise special phrase. DirectiveTimeline preserves a globally ordered
sequence of leading directive steps, PayloadTextSegment values, and
InlineDirectiveChain values, with complete payload token coverage. Inline
directives never become commands or platform effects, and a command-owned
open-tail slot is not rescanned.

### Insertion policy and seven guideline layers

The validated first-match insertion rules in
config/insertion/context-rules.yaml choose smart or exact mode. When no rule
matches, the final target window's application entries decide (the first
matching entry with a Smart or Exact preference; Visual Studio and Windows
Terminal are built-in Exact entries), and only then the configured default.
Exact mode adds no inferred formatting at the outer boundaries. Smart mode can
use bounded, proven surrounding evidence for spacing and capitalization.

### Application entries

Per-application behavior is data (`voice_muffin.applications`): built-in
entries in config/applications/applications.yaml, the user's own entries and
changes in application-settings.json. An entry is recognized by program names
and/or window-title texts and turns on a closed set of behaviors: dictation
typing, grid-cell entry, and (built in only) the Google Docs accessibility
check. The entries compile into the context rules that every capture reads, so
the detectors in `context/app_rules.py` hold no application list of their own.
A warning hint carries its entry's note for display beside it. See
[context.md](context.md#applications-m136).

TranscriptionGuidelineResolver applies exactly seven ordered layers and retains
per-property provenance:

1. locale baseline;
2. configured user defaults;
3. active profile;
4. endpoint-context overlays;
5. successful fresh-execution-observation overlays;
6. effective directive state;
7. an optional explicit current-operation overlay.

The SpokenPunctuationCatalog maps validated spoken token sequences to
punctuation. Its base is the category files in
config/transcription/punctuation/; the user's punctuation.json resolves over
them into one effective catalog, and that one immutable object is what both the
compiler and the renderer consume. It is configuration-scoped: its identity is
part of configuration_generation, so a saved change becomes active only when
the environment is rebuilt. Locale baselines and bounded overlays come from
config/transcription/base.en-US.yaml.

### Categories and authoring

Categories organize custom vocabulary, hard replacements, and punctuation for
the person editing them. Shipped catalogs declare one per YAML file
(`core/categories.py`); a user store declares its own inside the one JSON
document it writes atomically. A category never reaches a matcher, a score, a
semantic digest, or configuration_generation. `LexiconStore.authoring()` returns
the matching snapshot and its categories together, and
`publication_revision`, not the matching digest, tells an editor that something
changed. Learned corrections have no stored category: they are grouped by kind
or under their linked vocabulary entry's category each time they are listed.

`authoring/service.py` is the one validated path for edits. The Vocabulary
Manager and the developer tools both use it, so they share the same merge,
conflict, and persistence rules. A draft is merged field by field with the
current record; a field changed on both sides is a conflict shown to the user.
A store file rewritten by another program is never overwritten: the save is
refused until the file is reloaded.

The environment owns the lexicon store and the manager borrows it. Before an
environment exists, `gui/authoring_host.py` opens an authoring-only store and
closes it in a handoff just before composition adopts the same files, so two
writers of one file never exist. Every file, pronunciation, and preview
operation runs on one authoring worker thread.

The environment likewise owns the `ApplicationStore` (application settings and
remembered switch names). The Applications window borrows it through the same
host and worker (`AuthoringService.applications`), voice teaching writes
through it, and the session republishes switch names on its own worker thread
after an edit made elsewhere. The Commands window builds a fresh `CommandStore`
for each configuration instead (`AuthoringService.commands`): commands are
configuration-scoped, so no runtime holds that file. Its editor fields come
from `commands/forms.py`, which describes every action verb and parameter type
as data and converts definitions to drafts and back. The window lists macros,
built-in actions and formatters on separate tabs (`forms.entry_kind`): a
built-in action is a command whose one step is one of Voice Muffin's own
actions, and `forms.builtin_action_fields` gives it the parameter and settings
the loader requires, so its editor offers only the action and its options. All three managers derive
from the shared framework in `gui/manager/` (`ManagerWindowBase`,
`DraftManagerPresenter`, `FieldForm`), which also carries the Apply state for
the two whose edits wait for it (punctuation and commands).

A user file that failed to load is closed to writes in its store, so every
surface is protected alike: what it holds was never in memory, and a save would
replace all of it with one edit. `start_over` is the only way past it, and keeps a
backup. `gui/manager/problems.py` turns everything the stores report into the
manager's problem list: plain sentences and the actions that apply to each. The
manager window is modal: it disables the main window rather than taking a Tk grab,
because its own dialogs grab and would release it.

**Apply** (`GuiWorkers.apply_saved_configuration`) is the controlled boundary
for configuration-scoped edits: validate the saved files first, stop the session
(which closes its modes), flush learned persistence, rebuild with
`recompose_runtime_environment`, and resume the previous running or stopped
state, microphone state, and input device. Loaded models, the lexicon store, and
the proposal worker are kept while their configuration is unchanged. If it
fails, the previous environment is restored. A category-only edit changes no
digest and never asks for it, and Stop then Start does not apply. Closing the
Commands window with saved, unapplied command changes applies them, unless the
application is quitting.

The shared NumberCatalog in config/transcription/numbers.en-US.yaml supplies
the exact en-US semantic vocabulary used by both transcription and integer
command slots. Parser vocabulary is separate from hard recognition bias, so
automatic dictation does not globally bias every number word and parser-only
`oh` is omitted from the constrained Vosk grammar. The complete candidate,
cardinal, decimal, year, formatting, and directive rules are documented in the
[number-formatting reference](number-formatting.md).

### Pure render, then guarded live consumption

TextPlanCompiler turns payload and directive evidence into a TextPlan.
The pure renderer interprets directives, transactionally scans numeric
candidates, semantically parses and formats numbers, then applies spoken
punctuation, capitalization, literal handling, word joining, and bounded smart
boundary rules to produce a TextInsertionProposal. Successful proposals and
typed strict-number failures retain exact NumberRenderDecision evidence.
Rendering has no desktop or state side effects.

For a payload, LiveMixedTextConsumer selects the final target authority,
resolves policy and guidelines, applies dictation continuity when eligible,
compiles and renders, then issues one guarded text request. A directive-only or
persistent-payload-failure transition can instead prepare an eligible
state-only proposal with no desktop effect. Both paths prepare the successor
directive state against the endpoint epoch. A text path commits it only after
the backend reports complete canonical delivery; a state-only path commits it
directly through the same atomic state transaction. Partial, failed, cancelled,
or indeterminate text delivery is not retried as if it were safe and leaves
the prepared transition uncommitted. An invariant mismatch enters mixed-text
quarantine.

RecordingMixedTextConsumer runs the same pure interpretation and rendering
path without desktop effects or durable state commits. It is used for
deterministic inspection and dry-run-style evidence.

## Last dictation and continuity

### Session-private last-dictation ownership

After a complete committed text insertion, CommandSession records a
LastDictationRecord containing exact visible text, its intrinsic payload span,
UTF-16 length, window and element identities, insertion mode, source, and
timestamp. The record is session-private. StateStore receives only a text-free
LastDictationSummary.

A new successful insertion replaces the record. A successful transform updates
it, and delete clears it. Failure after an effect clears the record because
ownership can no longer be proved. Password evidence never suppresses,
redacts, or clears the record.

### Two-phase that commands

Selection, transformation, and deletion of “that” are split into two phases.

**Phase A: acquire and verify.** The resolver classifies either a standing
selection or the session record. A standing selection must be stable and
readable. Record acquisition requires the same window and element, exact
adjacency, and a target that can be tapped. It selects the record by its UTF-16
length and performs a fresh exact readback. The result is either VerifiedTarget
or a typed pre-effect refusal; no mutation has happened.

**Phase B: apply.** select that stops with the Phase A selection. A transform
or delete computes the replacement, prepares state, performs the guarded
replace/delete effect, and publishes the resulting record and state. A
transform_no_op is a pre-effect result. effect_failed and
state_publication_failed are post-effect results: they do not claim the
application remained unchanged. There is no speculative post-effect readback;
application rewriting is detected on the next request through adjacency and
readback proof.

### Dictation continuity is separate evidence

DictationContextChain is not the last-dictation record. It retains at most the
last 256 delivered characters plus target identity and native invalidation
counters. Captured surrounding context always wins. Only when smart insertion
lacks captured context, the feature is enabled, the monitor lease is intact,
and the current window/element still match may the chain provide inferred left
context.

An unknown selection state does not refuse continuity (M124). An intact lease
means no click, drag, or key press happened since the seed, so no user-made
selection can exist; the resolution and the DictationContinuity event record
`selection_unavailable` so counter-only evidence stays visible. Only a known
selection that the insertion would replace refuses, and it also blocks
seeding.

Foreground, keyboard, or mouse-button changes invalidate or reseed the chain;
wheel changes are ignored. It never invents right context. Exact, captured,
exact-seed, and inferred-left modes are reported explicitly, and failed or
uncertain delivery clears continuity.

## State, receipts, and quarantine

StateStore publishes immutable StateSnapshot roots. A caller prepares a
successor against one exact root and commits it with an atomic compare-and-swap;
a successful swap increments the epoch exactly once.

Each attempt yields a StateCommitReceipt with one of three dispositions:
rejected_before_swap, committed, or committed_with_diagnostic_error. Receipt
roles distinguish mixed_success, failure_bookkeeping, and isolated_simulation.
The bounded receipt registry retains the most recent 64 receipts so an
ambiguous caller-side diagnostic failure can be resolved against the actual
swap outcome.

MixedTextQuarantine is session-owned rather than stored inside StateStore. It
blocks later live mixed-text delivery after
canonical_effect_mismatch, post_effect_prepared_root_conflict, or
commit_receipt_unresolved. Processing resumes only after receipt resolution or
an explicit safe reset; continuing from unknown application/state agreement
would risk a duplicate write.

## Runtime ownership and diagnostics

### One-shot CommandSession

CommandSession has the lifecycle NEW, STARTING, RUNNING, STOPPING, STOPPED.
It is one-shot: calling start again raises SessionAlreadyStarted. Start, stop,
and join have bounded race and teardown behavior.

The session owns the audio producer and a bounded handoff to one serialized
utterance worker. The worker runs complete InteractionCoordinator
transactions, so effects and state publication from different utterances do
not interleave. When completed utterances outrun that worker, bounded overflow
is surfaced and superseded audio and quality tickets are released. Recognition
and quality workers remain isolated from the transaction worker.

### RuntimeEvent and diagnostic sink

The immutable RuntimeEvent union covers:

- ContextCaptured and ExecutionObservationCaptured;
- UtteranceRecognized, QualityRecognitionResolved,
  QualityRecognitionSuppressed, and RecognitionArbitrated;
- CommandMatched, CommandProgramResolved, CommandProgramAdmission,
  CommandProgramStepOutcome, and CommandProgramOutcome;
- MixedTextConsumed, MixedTextQuarantineChanged, LastDictationRecorded,
  DictationContinuity, and PreviousDictationCommandResolved;
- CommandRejected, PlanExecuted, MicStateChanged, and UtteranceOutcome.

The public event queue receives the configured ordinary projection. The
diagnostic sink receives the configured developer projection, including exact
recognized, rendered, retained, and read-back text when sensitive transcript
diagnostics are enabled. Sink failure is recorded as a worker diagnostic and
cannot alter the effect or state outcome.

### Utterance explanations

ExplanationCollector observes the same immutable events through a bounded,
non-blocking queue and retention ring. Entry limits, overflow gaps, and bounded
shutdown prevent explanation work from becoming transaction authority. It
projects an UtteranceExplanation across audio, context, recognition,
arbitration, routing, formatting, dictation, effects, state, and outcome
layers.

Each retained explanation has three views:

- concise human-readable rendering;
- detailed human-readable rendering;
- structured JSON.

Collection or rendering failures cannot change command execution. See the
living [developer-tools reference](developer-tools.md).

## Platform boundary

### PlatformBackend contract

PlatformBackend is the effect and context boundary. It exposes backend
identity and mode, supported capture groups, context capture, foreground
stamps, window comparison, invalidation sources, modifier state, general plan
execution, text insertion, selection replacement, and selection deletion.
BackendInfo reports live, simulated, or unsupported operation rather than
pretending every importable platform has live effects.

DryRunBackend supplies deterministic captures and simulated effects. Together
with FakeInvalidationSource it supports tests and non-live inspection without
special-casing the resolver or planner.

### Windows implementation

WindowsBackend combines several narrow providers:

- the Win32 window catalog supplies stable window identity, foreground, and
  z-order evidence;
- UI Automation supplies focus, selection, document, surrounding text,
  editability, and semantic selection/caret operations;
- SendInput supplies guarded keyboard, text, and modifier-recovery effects;
- native foreground, keyboard, mouse-button, and wheel hooks supply
  invalidation counters.

Live effects re-check foreground and target guards. Semantic selection uses
direct UIA when available, then a bounded marked-keyboard fallback only when
eligibility is proved before the effect. The IA2 code in devtools is a
diagnostic comparison and opt-in reversible inspection surface; it is not a
production PlatformBackend provider.

The package remains importable off Windows, but the current non-Windows effect
backend reports unsupported.

## Settled cross-cutting rules

### Password evidence is observe-only

focus.is_password and provider password classifications are captured, retained,
and shown in diagnostic evidence. No command, context, dictation, rendering,
record, or execution path may use true or indeterminate password state to
block, hide, redact, refuse, or suppress behavior. Both states behave exactly
like false. Known-noneditable gating is independent and remains active. This is
the repository-wide rule in [AGENTS.md](../AGENTS.md).

### Dictation writes by default

Live dictation is an effect, not a confirmation prompt. In the default
configuration, insertion.allow_unknown_editability is true: Voice Muffin
attempts the guarded write when UI Automation cannot prove editability, while
known-noneditable targets are refused. Setting the option false makes unknown
editability fail closed. Explicit dry-run, recording, and inspection surfaces
remain non-writing.

### Usability and diagnostics take precedence over local-text redaction

debug.allow_sensitive_transcript_text defaults to true, so local diagnostic
tools show exact recognized, canonical, rendered, retained, selected, and
read-back text needed to prove behavior. The setting can be disabled for a
privacy-sensitive run. Password classification never overrides it. Audio
persistence has a separate opt-in gate and is default-off.

### Pre-effect and post-effect wording is literal

A pre-effect rejection proves no requested desktop mutation began. A
post-effect failure means an effect may already be visible, even if state
publication or later diagnostics failed. Events and explanations must preserve
that distinction and must not describe the application as unchanged after an
effect boundary.

### Ambiguity fails closed

Ambiguity in recognition arbitration, program segmentation, command matching,
context authority, target identity, last-dictation verification, or plan
validation produces a typed result and zero new effects. Stable ordering makes
equivalent results reproducible; it is not permission to choose among
incompatible meanings.

## Optional Windows Whisper acceleration

The frozen GUI owns the microphone, endpointing, Vosk, command routing,
quality decisions, transcript mapping, casing and execution. The GUI keeps
the R1 CPU engine warm. The separate local decoder
takes bounded PCM over inherited pipes and returns raw Whisper text.
Both programs share the plain-value decoding functions in `muffin_whisper`.

The GUI checks the driver and the personal acceleration preference after
CPU startup. An approved transfer installs the publisher wheels as one
managed generation. Small uses its own generation. Each has independent
reader leases and verification records. Compatible cached assets can be
used offline. Discovery, checks and transfers run outside Tk.

The switch worker drains accepted speech and stops capture before a
modal test. It tests GPU Base, releases that process before Small and
retains the verified files for one Base restoration attempt. The next
session uses the tested provider. Failure of an active decoder redirects
new admissions to CPU or the explicit CUDA fallback. Tickets keep their
original provider metadata through arbitration. Shutdown requires confirmed
child exit before optional cleanup or installer handoff.
