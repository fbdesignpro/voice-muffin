# Voice Muffin Context Guide

Voice Muffin freezes one immutable `ContextSnapshot` for each utterance. Command
conditions, planning, execution preconditions, diagnostics, and committed
history all refer to that same snapshot; context is not silently refreshed in
the middle of a command.

## Snapshot contents

The snapshot contains:

- capture identity and timing: snapshot/utterance ids, capture time and duration;
- environment generation and Voice Muffin state epoch;
- platform identity and the top-level window catalog, including the captured
  active window when it was reliable;
- generic UI Automation focus, selection, bounded document text, and surrounding
  text when the application/provider exposes them;
- Voice Muffin state, the fixed `recognition_strategy="mixed"`, typed
  `DirectiveState`, and recent action history;
- capability, quality, and consistency reports.

`ElementRef` and document references are best-effort opaque identities. An
element reference is exact only when present and comparable only when both its
runtime id and reliable owning-window association were captured.

Requested and obtained capture groups are operation diagnostics, not fields on
the unified snapshot. Normal Windows sessions freeze their supported set at
construction. With UIA available that set is `windows`, `focus`, `selection`,
and `text`; a transient provider failure changes obtained groups and quality, not
the frozen request profile.

M15 projects those fields, foreground-consistency evidence, generation, and the
active-window reference into an immutable `ContextCaptureReceipt` for the
mixed-text handoff. This receipt comes from the already completed endpoint
capture; it cannot recapture context. Its snapshot/generation must agree with
the selected program identity and endpoint snapshot.

## Quality, consistency, and capture source

Quality distinguishes unavailable, approximate, permission-denied, truncated,
and errored fields. Missing rich fields do not make independent window-catalog
data unusable. Consistency reports whether the foreground remained stable across
capture; a torn result removes active-window-dependent fields rather than
presenting them as reliable.

Runtime diagnostics report one of these capture sources:

- `prefetch`: a completed speculative candidate passed age, foreground,
  generation, group, and hook-health validation;
- `fresh`: one bounded capture was made at the utterance barrier;
- `degraded`: capture was unavailable, timed out, inconsistent, or admission was
  closed/exhausted;
- `disabled`: context was disabled by configuration.

A valid partial speculative result is reused with its limitations visible. An
invalid, stale, incomplete-at-the-barrier, or unhealthy candidate causes one
fresh attempt for the same frozen group set.

## Windows invalidation hooks

On Windows, the optional `_hooks_native` extension owns one process-wide active
message pump per run. It counts foreground changes, key-down/system-key-down,
mouse button-down, and mouse wheel events. Each counted event increments the
same `EnvironmentGenerationCounter` observed by capture, prefetch validation,
the coordinator, and diagnostics.

Pure mouse movement, drag movement, and key-up do not invalidate. Hook generation
is deliberately heuristic: app-, timer-, network-, or accessibility-driven
same-window changes can evade it, and an individual hook can silently stop while
the pump thread remains alive. Longer-lived previous-dictation or revision work
therefore requires stronger document/version guards than generation equality.

Every `WindowsBackend` owns a random nonzero pointer-sized input marker. The same
marker is stamped into its keyboard, Unicode, modifier, and mouse `SendInput`
records and passed to its hook pump. Matching self-input is ignored by the
low-level callbacks; unmarked input from a physical device, AutoHotkey, an
on-screen keyboard, or another accessibility tool still invalidates. The
utterance transaction's unconditional exit increment independently invalidates
captures overlapping Voice Muffin execution.

The extension is optional. A missing binary, import failure, busy prior pump,
startup timeout, hook-install failure, or unexpected exit disables speculation
for that session but does not disable fresh capture or ordinary unconditioned
commands. `show_context --watch` and live `run_commands` expose startup status,
pump liveness, generation, and per-source counts.

## Exact text targets, selection, and caret placement (M14A-M14E)

The `document_text` slot now means an exact target resolved only inside the
immutable endpoint snapshot. The arbitrary phrase must come from unconstrained
recognition: timely Qpayload or the selected `general` candidate. General remains
the primary route and normal fallback. An exact `command_bias` open-tail prefix
with a nonempty timed tail may trigger Qpayload when general misses the command,
but constrained tail text is never resolved or executed; unavailable quality
rejects with `quality_payload_required`. Voice Muffin resolves one final phrase
and does not generally retry a hidden fallback after a quality phrase misses.
There is one context-proven reconciliation for a clipped-payload recognition
artifact: when the high-accuracy target is exactly one leading `to` plus the
otherwise identical fast-recognized target, the high-accuracy phrase is searched
first. Only if that exact phrase is absent and the fast target matches exactly is
the leading `to` ignored. Diagnostics retain the high-accuracy text and record
`matched_after_quality_leading_to_repair`; no other deletion or fuzzy matching is
allowed.

The same text-authority rule applies to an exact command-bias
`ClosedCommand* Directive+ Payload` trigger. General remains primary. For the
bias route, only timely Qpayload supplies text; the constrained tail never
becomes a context target. Once the matched leading chain fixes the payload
boundary, directive-looking constrained tail words and `[unk]` remain boundary
evidence; they do not reopen that chain. Inline directives are interpreted only
from the final selected Qpayload text. Closed commands execute without waiting
for quality.
Required-payload failure retains their exact completed effects, hands the
ordered persistent-directive subset to the mixed-text consumer once with no
payload, discards one-shot directives, and reports terminal stage `payload`.

Eligible search data is either a document proven complete by
`full_text_available=true` and `full_text_truncated=false`, or explicitly
known-contiguous text assembled from `surrounding_text.before`, `selected`, and
`after`. A collapsed caret joins before and after. A complete single selection
joins all three. An unavailable, approximate, truncated, or multi-range
selection creates an unknown gap: each represented side remains searchable,
but a match or relocation signature cannot cross the gap.

Matching uses Unicode casefolding and collapses each whitespace run to one
space. An index map retains the raw Python-string boundaries, including
casefold expansions, so returned targets preserve captured casing, whitespace,
and exact raw offsets. Punctuation is not removed, and there is no fuzzy,
phonetic, stemming, edit-distance, or semantic fallback.

The captured caret or selection is localized in a complete document only when
its bounded before/selected/after signature occurs exactly once. Otherwise the
search narrows to eligible surrounding segments instead of guessing a global
anchor. Among overlapping exact occurrences, the resolver minimizes raw
boundary distance in both directions; overlap has distance zero, and an equal
distance chooses forward before the stable raw offset.

Every result records document/surrounding source, segment and gap information,
raw target and anchor intervals, anchor edge, direction/distance, occurrence
index/count, bounded raw context, focused-element identity when available, and
an exact-normalized composite signature with explicit target boundaries.
Selection and caret plans also carry the endpoint's reliable active-window
identity regardless of the ordinary optional window-precondition setting.

M14B supplies the first strategy: a complete-document target is freshly
relocated through UIA, moved into cloned ranges, read back, and rejected on
owner, focus, completeness, movement, or target drift before `Select()`.
Password state is captured alongside that evidence but is observe-only. A
successful provider call is one `provider_acknowledged` operation.
A safely terminal exception after invocation is one `indeterminate` operation;
abandoning an effect-capable worker poisons the retained backend until process
exit.

M14C makes `actions.semantic_text_strategy = "best_available"` the default.
`uia_only` preserves the direct path and never prepares keyboard input;
`keyboard_only` skips direct mutation; `best_available` tries direct UIA first
and considers keyboard input only from a typed, proven pre-effect limitation
with zero direct effects. Surrounding targets, absent selection patterns,
incomplete live documents, pre-effect range limitations, and repeated global
signatures can be eligible. Generation, window, owner, focus, element-ref,
permission, anchor, target, cancellation, deadline, poison, and any possible
prior effect are not availability failures and never permit fallback.
Password classification neither gates the direct path nor changes fallback
eligibility.

The keyboard strategy builds both anchor-to-target-start/Shift+Right and
anchor-to-target-end/Shift+Left candidates, accounts for a one-tap collapse of
an existing selection, chooses the shorter recipe, and chooses forward on an
equal cost. Only Left, Right, and explicit Shift records are allowed. The
positive `semantic_keyboard_max_steps` cap defaults to 512 and counts every
caret movement tap, including selection-collapse and Shift-selection arrows.
Explicit unknown-gap edges restrict which selection edge may be collapsed, so a
recipe never crosses uncaptured text.

Fresh read-only preparation can revalidate the owner, focus, anchor, target, or
an already-satisfied exact selection. Provider-supplied character positions are
preferred when available; otherwise the shared estimator counts CRLF as one
stop, Python astral characters once, and recognized combining-mark,
variation-selector, and zero-width-joiner sequences with their base. The
estimator is deterministic but is not a promise about a particular editor's
caret model.

The retained backend authority owner sends one marked batch and never retries
after any nonzero insertion. Zero inserted records count zero effects. A partial
prefix counts one indeterminate effect; neutralizers are issued once for any
possibly held keys. Confirmed-neutral cleanup does not poison, while
unconfirmed Shift/input neutrality publishes `input_cleanup_uncertain` before
authority release and requires full process exit. A complete batch is
`input_delivered` unless a separate read-only observation proves the exact
selection/signature (`verified`). Because `SendInput` acknowledges queueing
rather than application processing, a selection-state mismatch receives one
read-only recheck after 40 ms. A matching recheck upgrades to `verified`; a
still-mismatched or unavailable selection remains honestly
`input_delivered/observation_inconclusive`. Window or focus contradiction is
still one indeterminate error. No observation sends corrective input.
Read-only timeout or abandonment cannot issue late input and does not poison.

M14D applies the same target, authority, strategy, cap, and fallback rules to
`cursor before <phrase>` and `cursor after <phrase>`. Direct UIA verifies the
relocated target/signature, collapses the exact range to the requested start or
end, verifies the degenerate boundary, repeats the final guards, and invokes
one `Select()`. The keyboard path chooses the least-cost route from the current
caret or either edge of an existing selection to that boundary. It accounts
for the selection-collapse tap and sends only plain Left/Right records—never
Shift, Home, search, clipboard, mouse, or typing.

A fresh read can prove that a collapsed caret is already at the requested raw
target boundary with the same bounded signature; only that proof yields a
verified zero-of-one no-op. After movement, an exact collapsed-boundary read is
`verified`; unavailable observation preserves `provider_acknowledged` for UIA
or `input_delivered` for complete keyboard delivery. A known persistent wrong
or noncollapsed boundary is one `indeterminate` operation and never triggers
corrective input. Provider and application character units can still differ
from the deterministic CRLF/Unicode estimator, and a later typing utterance is
a separate, non-atomic transaction.

The typed evidence values remain `not_applicable`, `verified`,
`provider_acknowledged`, `input_delivered`, and `indeterminate`.
M14E carries status, executed/total semantic-operation counts, evidence, and
bounded stable detail codes independently through execution events, committed
utterance and command state, bounded action history, dry-run fixtures, and
developer-tool output. Counts and evidence are never reconstructed from detail
strings. M15 redacts transcript-bearing target/slot/repair values from ordinary
events and durable history while preserving source/segment, occurrence, anchor
shape/direction/distance, context lengths and gap/truncation flags,
configured/chosen strategy, live versus endpoint target basis, provider versus
estimated movement, input-record/cleanup fields, and the typed result. Ordinary
surfaces do not include complete documents, hidden transcripts, deterministic
text hashes, PCM, or provider objects.

## M15-M21 mixed-text context, directive state, policy, rendering, and commit

> **Current password rule (2026-07-29): observe-only.** Password state is
> captured, recorded, and displayed, but it never gates capture, redaction,
> execution, or record retention; `True` and indeterminate behave exactly like
> `False`. Editability gating is unaffected.

Unmatched nonempty general recognition is now a first-class `PlainPayload`
program when the endpoint microphone state is `awake`. It retains the entire
canonical general candidate; command-looking or directive-looking substrings
are not removed. Accepted controls still have precedence, and a complete
condition/capability/risk refusal blocks plain fallback. Command bias can never
own a plain payload.

Before a plain handoff, the session verifies that the current microphone state
still matches the authoritative awake endpoint snapshot. An asleep endpoint or
awake-to-asleep change performs no Q0 selection, consumer call, command effect,
or insertion. The one widened handoff carries the exact selected
program/candidate/context identity plus the endpoint capture receipt. The
recording consumer marks delivery `consumed=true`, `committed=false`; it does
not mutate state or type.

M16 makes `VoiceMuffinContext.directive_state` non-optional and fully typed.
Its deterministic default is normal persistent capitalization with one
built-in origin; inactive one-shot slots have no origin. Persistent
capitalization, pending token capitalization, pending boundary suppression,
number style, and literal state are independent slots with at most one bounded
active origin each. M18 activated persistent capitalization and pending
boundary suppression. M20 activates pending token capitalization, number
style, and literal state without merging their lifetimes or provenance.

The data-only catalog at `config/directives/en-US.yaml` is loaded once with
its schema, locale, and semantic digest, then injected into pack validation,
matching, grammar export, the transition interpreter, developer tools, and the
session. Its reviewed `know -> no` directive homophone is a phrase-local
interpretation rule with immutable repair evidence; it is not a transcript
rewrite or a bias-grammar word. The interpreter applies already-selected steps
in spoken order. It
exposes state effective for future text plus a state-only successor only for
directive-only or M14F persistent-payload-failure handoffs. Preparing a
proposal never consumes a one-shot.

`StateStore` can prepare one complete immutable successor containing terminal
history, microphone state, and an identity/epoch-bound directive update. A
successful commit publishes one root and increments the epoch once; stale
identity, transition, configuration, fingerprint, epoch, or before-state
evidence rejects before the swap. Post-swap diagnostic failure remains a
truthful committed receipt. M16's recording path never supplies a directive
update, so proposals remain observable without changing directive state. M19's
live path supplies the validated update only in its prepared success root.

M17 adds a closed observation-leaf registry. A mixed-text consumer freezes its
required and advisory leaves before command effects; unsupported or missing
required leaves fail closed, while unavailable advisory leaves produce a typed
degraded result. Target-safety evidence is always explicit: active window,
focus owner, password state, and editability. Surrounding-text truncation and
left/right document adjacency are independent facts.

Final policy and guideline inputs come from one authoritative target view.
Programs without prior effects use the identity- and receipt-bound endpoint
snapshot. Programs with prior effects use the fresh execution observation and
do not borrow target application, document, or focus facts from the endpoint.
Missing evidence that prevents a coherent target produces an unavailable
target rather than a permissive formatting fallback. Known noneditable,
insufficient, or conflicting evidence retains its stronger typed reliability
category. M19 refuses that unsafe evidence before a text effect; password
classification remains literal diagnostic evidence without joining the
reliability gate.

The validated insertion rules are ordered, first-match, and resolve to `smart`
or `exact` with bounded provenance. When no rule matches, the final target
window's application entries decide (the first matching entry with a Smart or
Exact preference, source `application`), and only then the configured default;
see [Applications](#applications-m136). The validated transcription configuration
resolves the seven fixed layers: baseline, user defaults, active profile,
endpoint context, fresh observation context, exact directive transition state,
and the reserved explicit-operation layer. Every concrete property records its
winning source.

M18 derives a separate bounded `EffectiveInsertionContext` from that same final
target. It retains only adjacent before/after slices, independent
`document_edge`/`contiguous`/`gapped`/`unknown` status, selection-replacement
state, and the target evidence id. Distant capture truncation does not erase a
proven contiguous caret edge; an adjacent gap or approximate edge becomes
unknown. Empty adjacent text proves a document boundary only with explicit
`document_edge` evidence.

One pure compiler handles both plain and directive-prefix payloads. Its
intrinsic parts concatenate to the exact canonical selected recognition text;
it does not trim, collapse, spell-correct, or reinterpret directive-looking
payload content. M20 marks configured spoken-punctuation phrases as typed
parts without changing their intrinsic recognized words; the renderer then
performs the finite lexical conversion with the entry's join metadata. The
shared parser transactionally classifies signed en-US cardinals through
999,999,999, exact decimals, and configured year shapes. Automatic malformed
envelopes are preserved atomically with one skip decision; only a malformed
strict `numeral` target rejects the render. Released `point`, `oh`, signs,
scales, and `and` produce no candidate or decision. Exact policy adds
no inferred boundary or sentence capitalization. Smart policy applies finite
external punctuation/word rules independently on each side and can capitalize
only the first cased character at a proven sentence start. Persistent caps are
Unicode transforms. Pending `no_space` suppresses the left applicable inferred
boundary first, otherwise the right, and never removes an unrelated intrinsic
payload space.

M20 applies lexical operations in a fixed order: identify punctuation and
complete valid/malformed number phrases, let pending literal protect the
earliest eligible phrase, convert one pending `numeral` target, automatically
format remaining configured number candidates, convert configured punctuation,
apply persistent caps, and finally apply pending next-token case. `number` and
`numbers` have no directive or numeric significance. See the complete
[number-formatting reference](number-formatting.md).
The proposal reports exactly which independent one-shot slots were applicable.
Only complete successful insertion consumes those slots. A nonapplicable
one-shot remains pending; every render/preflight/partial/failed branch leaves
the complete prior directive state unchanged. M14F's required-payload failure
path continues to retain only persistent directives and discards all four
one-shot slots.

`TextInsertionProposal` retains the complete identity/target/policy/
transition/guideline/configuration basis, typed boundary decisions, transforms,
output length, proposed successful-text successor, and one-shot slots to
consume only after future success. Directive-only and persistent-payload-
failure handoffs bypass compilation/rendering and produce distinct state-only
variants. Tagged compiler/renderer/state-only failures contain bounded codes
and no partial plan, output, or successor. The M18 recording path creates these
proposals but performs no platform call, state-store update, or live retry.

M19 installs the production consumer in normal live and simulated sessions.
Payload-bearing admission requires generic text insertion, enforceable active
window validation, and exact retained-modifier reporting before any preceding
command effect. Final target evidence must prove one coherent
active/focus-owner window and an editable control unless the reviewed
unknown-editability opt-in is enabled. That opt-in cannot override a known
noneditable target. Password classification is carried through the evidence
without changing admission.

The consumer remains pure: it returns an identity-, target-, configuration-,
proposal-, transition-, and epoch-bound application. The session prepares the
complete terminal success root before submitting one generic `OpText` through
the same retained backend/effect authority used by commands. The plan always
carries the final active window as a mandatory precondition. Immediately
before submission, the session rechecks awake state and directive epoch; the
guarded service rechecks backend mode, poison state, the lower UTF-16 limit,
and an exact empty retained-modifier set. The Windows backend repeats that
modifier check after acquiring the retained effect authority, immediately
before active-window preflight and submission.

Complete live delivery canonicalizes to one `input_delivered` effect;
simulated delivery remains `not_applicable`, and recording has no platform
result. Only exact canonical completion permits the already prepared root to
swap. Directive state, prior utterance/command, bounded action history, and the
epoch therefore become visible together. Failed, cancelled, partial, or
indeterminate text discards that successor and commits only an ordinary
failure-history root, leaving directive state unchanged. Applicable one-shots
are consumed only in the successful successor.

Directive-only and M14F persistent-after-payload-failure applications bypass
text and can swap the state/history root with zero platform operations. The
M14F outer outcome remains `quality_payload_required`; only its ordered
persistent subset commits, while one-shots remain discarded. Recording and
dry-run events explicitly distinguish `recorded_no_effect` and `simulated`
from `live_applied`; neither claims a live production commit.

The M20 `text.spell` command is a separate exact-command path rather than a
mixed payload. Its `character_sequence` slot is closed, total-coverage, and
bounded to 64 parsed vocabulary items and 128 normalized tokens. It accepts letters
and NATO aliases, the reviewed `see` ASR alias for `c`, digit words, the documented
symbol set, and local `cap`.
Planning produces one exact `OpText` plus guarded intent metadata bound to the
candidate, endpoint capture, configuration generation, state epoch, and
directive fingerprint. Only persistent caps is opted in; local `cap` is the
final per-character override, while global pending one-shots are neither
applied nor consumed. The `text.acronym` aliases `acronym <characters>`,
`spell all caps <characters>`, and `all caps spell <characters>` use the same
parser and guarded path with an insertion-local uppercase override. They do
not change retained directive state. The shared M19 service requires a reliably
editable target and an exact empty retained-modifier set. Ordinary executors
reject guarded-intent plans, and simulated/recording execution never claims a
live effect. Password state remains observe-only. Exact leading `spell`,
`acronym`, `spell all caps`, and `all caps spell` prefixes are reserved: invalid,
unknown, `[unk]`, dangling/repeated-modifier, or bounded suffixes terminate as
`spell_malformed` and cannot fall through to plain text.

Windows delivery uses one absolute deadline and UTF-16-unit chunks with
cancellation checks before every submission. Confirmed progress ends only on
a Unicode scalar boundary. No failure is retried or compensated. A rare
post-effect prepared-root conflict cannot roll typed text back, so it reports
the effect, leaves directive state unchanged, and quarantines later mixed text
until explicit restart or reconciliation/reset. Payload-free lifecycle events
report quarantine entry, blocked admission, receipt resolution or reason
transition, and explicit reset. Terminal mixed-text evidence retains exact
matched and rendered number phrases when numeric scanning makes a decision;
it does not retain an otherwise complete copy of rendered or surrounding text
after finalization.

M21 gives all terminal surfaces one exact stage vocabulary: `admission`,
`commands`, `observation`, `payload`, `render`, `text_effect`, `state_commit`,
`consumer`, and `complete`. The utterance, command-program, and mixed-text
events carry the same state transaction id, typed disposition, receipt role,
and resulting epoch. Receipt role distinguishes `mixed_success`,
`failure_bookkeeping`, and `isolated_simulation`; recording/dry-run bookkeeping
therefore cannot look like a production text/state commit. The deterministic
configuration generation binds strict config values, command-pack digest, and
directive/insertion/guideline/punctuation/number/character authorities. Policy
rule, fallback, guideline overlay, and per-property source provenance survive
to the terminal event alongside any exact `NumberRenderDecision` evidence.

`VoiceMuffinContext.recognition_strategy` has the single value `mixed`. The
deprecated read-only `voice_mode` alias also returns `mixed` and cannot select a
different topology.

Transcript text is generally omitted when ordinary event and history DTOs are
constructed; exact numeric candidate text in `NumberRenderDecision` is the
deliberate diagnostic exception. Durable prior-utterance/command/action state
otherwise contains stable ids, statuses, lengths, and categorical character
classes rather than transcript text or hashes. Local diagnostic/devtool sinks
expose bounded transcript and context text by default under
`debug.allow_sensitive_transcript_text=true`; setting it to `false` locks those
surfaces back down. Ordinary runtime/state surfaces remain redacted. Password
classification does not override either surface's configured behavior. The
separate `allow_sensitive_audio_persistence` grant is required for raw WAV
output.

## Context status (M121)

A context status is an advisory answer to "what would the current target
support?" It is never attached to an utterance, never substitutes for the
endpoint capture, and never becomes a prefetch candidate. One pure classifier,
`runtime/context_status.py::classify_context_status`, produces every status;
no other module derives one.

Axes and representative reason codes:

- **target** `ok | noneditable | unknown_editability | no_target`, from
  `insertion/context_view.py::classify_target_reliability`, the same function
  final-target selection uses: `reliable -> ok`,
  `known_noneditable -> noneditable`, `insufficient -> unknown_editability`
  (only when `insertion.allow_unknown_editability` permits it), and
  `conflicting` or any unavailable reason (for example
  `focus_owner_unavailable`) `-> no_target` with that reason retained.
  `unknown_editability` is informational; dictation still writes by default.
- **text** `document | near_caret | none | unknown`, from
  `commands/slots.py::text_search_scope`, which shares
  `document_text_complete` and `surrounding_left_context_complete` with
  `adjudicate_text_target_evidence`'s definitive-miss checks. `document` means
  a complete, untruncated, reliable document (`document_complete`);
  `near_caret` means a reliably collapsed selection with reliable,
  untruncated left text reaching a `contiguous` or `document_edge` boundary
  (`surrounding_contiguous`, `surrounding_document_edge`). When the `text`
  capture group was not obtained the capture's own error codes name the
  cause: a provider with no text pattern is `none/text_capture_unsupported`
  (nothing to search), a timeout is `unknown/text_capture_timed_out`, a
  focus-safety block is `unknown/text_capture_blocked`, and otherwise
  `unknown/text_group_not_obtained`. For the remaining
  `none` cases the reason names the first missing piece of near-caret evidence:
  `surrounding_unavailable`, `before_unreliable`,
  `selection_not_reliably_collapsed`, `before_truncated`, or
  `before_edge_<edge>`.
- **continuity** `live | none`: would the next smart insertion infer its left
  boundary from the retained dictation chain? The session builds a
  `ChainState` from the chain, the sampled input counters, and one foreground
  stamp comparison (no chain means no platform calls). Precedence matches
  `resolve_dictation_context`: `no_chain`, `active_window_changed`, a monitor
  reason, a counter change (`external_keyboard_changed`, ...), and then
  `captured_context_available` when the renderer would take captured left
  text instead (the same `captured_left_context_available` predicate
  `derive_effective_insertion_context` uses). Only otherwise is it
  `live/chain_valid`. Since M124 an unknown selection state neither blocks
  seeding nor consumption, so controls without a text pattern (no
  `selection.state`, no surrounding text) report `live` between two
  dictations with no input in between.
- **freshness** `fresh | stale | sampling_off` is a presentation state
  owned by the GUI presenter (M122); it never changes the axes. The
  presenter re-evaluates it on the GUI pump tick: `stale` once the evidence
  is older than `[context_status] stale_after_s` while sampling is off, or
  after a `generation` notice until new evidence arrives; otherwise
  `sampling_off` (M122 default) or `fresh` (M123 sampling on). The **DEBUG**
  Context card and tray tooltip show this status. The tray speech bubble has a dark
  outline. Its fill is gray when off, yellow when asleep and green when awake.
  An awake mic with a `noneditable` target turns the fill red. Hover to see insertion
  and selection details or the blocked field message, with `(stale)` when
  applicable. No dot appears on the icon. Session stop clears the status.

`focus.is_password` is recorded on the status and displayed, but no axis
consults it: `True`, `None`, and `False` classify identically (AGENTS.md
observe-only rule).

`ContextStatusChanged` publishes a status with its `source`:

- `endpoint`: immediately after every utterance's `ContextCaptured` event;
- `execution_observation`: after a `captured` or `captured_degraded`
  post-effect observation, as a terminal event beside
  `ExecutionObservationCaptured`;
- `continuity`: once after an utterance's terminal events (and at session
  stop) when the dictation chain object changed since the last published
  status. Only the continuity axis is recomputed; the other axes and labels
  are copied from that status. Its `utterance_id` is empty, so it creates no
  explanation record. Input that only changes counters does not publish a
  notice; the next endpoint status reports it.

The event carries axes, reasons, generation, snapshot id, capture timing and
obtained groups, app name, window title, focus role, and app-rule hints
(status samples apply the same application rules as an utterance since M136,
so a Google Docs warning reaches the Home card between utterances). It
carries no document or surrounding text; titles and app names are ordinary
local diagnostics and are not redacted. Surfaces: the verbose
`<utterance_id> context_status ...` line in `run_commands`, a detail-level
`context.status` explanation entry rendered as the GUI log card's "Context
status" line (concise Copy text is unchanged), and
`show_context --status [--watch] [--json]`, which classifies each diagnostic
capture without a dictation chain.

Classification failures are recorded as worker errors and never affect the
utterance. `[context_status] enabled = false` disables classification and
events; `stale_after_s` is the M122 presenter stale rule. The table is
advisory and is excluded from the configuration generation.

### Between-utterance status sampler (M123)

With `[context_status] sampling = true`, `runtime/context_status_sampler.py`
refreshes the status between utterances. One daemon thread polls the
invalidation source's `foreground`, `keyboard`, and `mouse_button` counts
every `poll_interval_ms` (250). A change restarts a settle timer; when
`settle_ms` (500) passes with no further change, or `heartbeat_s` (15) has
passed since the last completed sample, the sampler requests one capture with
`CaptureRequest(reason="status")` under its own `capture_timeout_ms` (1200,
the endpoint budget; the UIA rich capture reserves `uia_call_timeout_ms` of
any deadline, so shorter deadlines lose the text group),
classifies it with `source="status_sample"`, and publishes it through the
session's ordinary `_emit` path. Mouse movement is never a trigger.

Admission (`context/capture_service.py`): a `status` request is rejected with
`status_slot_reserved` whenever any other worker is live, and a live `status`
worker counts as an ordinary live worker for the thread cap and the
speculative rule. A status sample therefore never delays a barrier capture,
never takes the reserved barrier slot, and is starved during bursts of
utterances; a rejected sample is retried at the next poll tick.

The sampler never runs while:

- `speech`: from `SpeechStart` until the `SpeechEnd` handoff (an explicit
  pause set by the audio producer);
- `pending`: the pending utterance counter is above zero;
- `show` / `grid`: Show mode is not `off` or a Grid admission is active;
- `asleep`: the microphone is not awake;
- `own_window`: the foreground process is Voice Muffin itself
  (`read_foreground_process_id`, two Win32 calls, before any capture).

The first four are read from live session state on every tick, so no Show,
Grid, or microphone transition path can drift from them. A pause or hold
discards a scheduled sample. Clearing a hold schedules nothing by itself:
the session calls `request_refresh()` only after an utterance with non-text
effects (the same condition that clears dictation continuity with
`preceding_voice_muffin_effect`), so a command such as switch, tab, or a
key press is followed by one sample about `settle_ms` after it commits,
while plain dictation is not (its own endpoint status and continuity update
already describe the target). An in-flight capture is never abandoned (COM
calls cannot be cancelled).

Per-window backoff: after a sample of a window exceeds `slow_window_ms` (600)
or times out, later samples of that window request only `{windows, focus}`
and report `text=unknown/slow_window_backoff`. The single backoff entry is
cleared when the foreground stamp leaves that window or after
`backoff_reset_s` (120). A timed-out sample publishes
`target=no_target/status_capture_timed_out`,
`text=unknown/status_capture_timed_out` and is not retried within the same
settle window. The endpoint capture is unaffected by any of this.

Freshness: on every tick where the environment generation is newer than the
last published status, the sampler emits one `source="generation"` notice
(at most once per settle window, also while held). The presenter keeps the
axes and marks the card and tray tooltip stale until the next sample or
utterance. A notice is never recorded as the session's last status.

The event's `sampler` field (`SamplerDiagnostics`) carries
`trigger=settle|heartbeat`, `settle_ms`, `backoff=none|slow_window`, and
`capture=captured|timed_out`; the verbose `context_status` line appends those
four fields for `source=status_sample`. `show_context --sample --seconds N`
runs the real sampler against the diagnostic inspector (which needs
`context.speculative = true` for hooks) and prints each emitted line.
Sampling ships on since 2026-09-16 with a 500 ms settle.

**Window changes are shown as "not sampled yet" immediately.** Two cheap
checks publish `ContextStatusChanged(source="foreground_change")` with
`target=no_target/not_sampled_yet` and `text=unknown/not_sampled_yet` and
the new foreground stamp as `active_window`, without any capture:

- after every utterance transaction the session compares the live
  foreground stamp with the window of its last status (switch, tab, and swap
  commands move the foreground after the endpoint capture);
- on every sampler tick where the `foreground` counter moved.

Both skip when the last status is already "not sampled yet". The card and
the log card word this state as "TBD: not sampled yet" because the new
target may be perfectly usable; the next settle sample or utterance replaces
it. The sampler's own samples and the session's endpoint and observation
statuses carry their evidence window in `active_window` for this comparison.

## Applications (M136)

Per-application behavior is data. Built-in entries live in
`config/applications/applications.yaml` (`[applications] catalog_dir`); the
user's own entries, their whole-record changes to built-in entries
(`overrides`), and the built-in entries they turned off (`disabled`) live in
`application-settings.json`, beside `switch-names.json`, in
`[applications] data_dir` (empty: `%LOCALAPPDATA%\Voice Muffin\applications`).
Both are edited in the Applications window or with
`voice_muffin.devtools.applications`.

An entry is recognized by `programs` (executable names without `.exe`, as
`chrome` or `devenv`) and/or `title_contains` (window-title texts compared
without case, kept exactly as written). Every given part must match. Its
behaviors are a closed set:

- `typing`: `default`, `smart`, or `exact`; see the insertion policy above.
- `cell_entry`: a selected grid cell (UIA role `data_item (50029)`) that
  reports itself read-only, in a consistent foreground window, is treated as
  editable, and dictation replaces it as a fresh entry
  (`focus_text_entry_mode_override="replace_entire_target"`). Google Sheets
  turns it on.
- `docs_accessibility`: built-in only. The Google Docs check below.

Precedence for one window: the most specific match first (program and title,
then title only, then program only), the user's entries before built-in ones,
then id. Typing comes from the first matching entry with a preference; an
on/off behavior is on when any matching entry turns it on, and its hints are
credited to the first such entry. An entry made only to hold a note therefore
never turns a behavior off.

Each behavior compiles to one context rule (`applications/rules.py`) that the
context builder, execution observation, and the status sampler read at every
capture, so an edit applies to the next capture without restart or Apply.
Each mixed-text utterance pins the entries once for its typing decision.

The Google Docs check keeps its own English `" - Google Docs"` title guard,
because it reads Docs' accessibility labels: editing the entry's match can
narrow where it runs, never widen it. It says nothing about a capture that
did not ask for text (a slow-window status sample). Its hints:
`docs_screen_reader_off` and `docs_braille_off_or_empty` (warnings; document
and surrounding text are dropped), `docs_a11y_ok`, and
`docs_a11y_unverified_empty` (info). The grid-cell hints are
`gridcell_keyboard_editable` and `gridcell_fresh_entry` (info).

A hint carries `application_id` and `application_label` of the entry it is
credited to; a warning also carries that entry's `application_note`, the
user's or author's own words, shown beside the warning on the log card (a
"Note" line, id `context.hint_note.*`), on the Debug Context card's Special row
("... (Note: ...)"), and in `run_commands` (`note[<id>]='...'`).

## Windows and UIA limitations

Windows identity is strongest when HWND, PID, and process creation time are all
known. If creation time is unavailable, comparison deliberately weakens to
HWND+PID. Generic UIA support varies by application; password classification
and text readability are provider-dependent, selections can be approximate,
and complete document text is bounded and not guaranteed. Password
classification itself never suppresses capture or execution. Rich-text limits
use UTF-16/OLECHAR units, and a
document exactly at the configured cap is conservatively treated as incomplete.
Direct selection and caret placement additionally require TextPattern
selection support and a unique live signature. Best-available text actions may
use the bounded keyboard strategy instead, but generic Left/Right behavior,
provider units, estimated units, and application caret stops can disagree.
Complete queue
delivery proves neither application interpretation nor cross-integrity access;
unobservable success therefore remains explicitly `input_delivered`.

The captured top-level catalog is also the Phase 3 semantic-activation boundary.
Cloaked windows are intentionally filtered, and modern Windows enumeration can
omit nonforeground packaged/UWP windows. An application absent from the catalog,
including some minimized packaged applications, is not promised as an activation
target.

See [Developer Tools](developer-tools.md) for the context diagnostics
commands.
