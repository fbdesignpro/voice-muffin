# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import sys
import textwrap
from collections.abc import Mapping
from dataclasses import asdict
from itertools import zip_longest
from pathlib import Path
from typing import Literal

import typer
from rich.console import Console

from voice_muffin.commands.model import (
    InterpretationRepair,
    ResolvedTextTarget,
    ResolvedWindowTarget,
)
from voice_muffin.context.model import CaretDiagnostics, ContextHint
from voice_muffin.core.config import DEFAULT_CONFIG_PATH
from voice_muffin.devtools.command_options import COMMAND_DATA_DIR_HELP, given
from voice_muffin.devtools.explain_utterance import (
    ExplanationView,
    configure_gui_stdout,
    normalize_explanation_view,
    print_explanation,
    render_late_entry,
)
from voice_muffin.devtools.render_evidence import (
    lexicon_decision_evidence,
    number_decision_evidence,
    replacement_decision_evidence,
)
from voice_muffin.platform.hotkeys import (
    HotkeyDiagnostics,
    HotkeyListener,
    create_hotkey_listener,
)
from voice_muffin.recognition.model import RecognitionTextTrace
from voice_muffin.runtime.bootstrap import (
    BiasVocabularyBootstrapError,
    BootstrapError,
    BootstrapProgress,
    EnvironmentOptions,
    ModelBootstrapError,
    ModelLoadBootstrapError,
    PackBootstrapError,
    SessionOptions,
    build_session,
    close_runtime_environment,
    load_runtime_environment,
)
from voice_muffin.runtime.context_diagnostics import capture_diagnostic_fields
from voice_muffin.runtime.events import (
    ApplicationInteractionEvent,
    ApplicationSwitchResolved,
    CommandMatched,
    CommandProgramAdmission,
    CommandProgramOutcome,
    CommandProgramResolved,
    CommandProgramStepOutcome,
    CommandRejected,
    ContextCaptured,
    ContextStatusChanged,
    CorrectionLearningUpdated,
    CorrectionNotice,
    CorrectionOffered,
    CorrectionPicksChanged,
    CorrectionRecognitionResolved,
    CorrectionResolved,
    DictationContinuity,
    DirectiveStateEvidence,
    EffectiveInsertionContextResolved,
    ExecutionObservationCaptured,
    FormattingDisputeResolved,
    GridEvent,
    LastDictationRecorded,
    LexiconChanged,
    LexiconPersistenceFailed,
    LexiconProposalDiscarded,
    MicStateChanged,
    MixedTextConsumed,
    MixedTextQuarantineChanged,
    PlanExecuted,
    PreviousDictationCommandResolved,
    QualityCommandFallbackResolved,
    QualityRecognitionResolved,
    QualityRecognitionSuppressed,
    RecognitionArbitrated,
    RuntimeEvent,
    ShowModeChanged,
    ShowRecognitionResolved,
    ShowTargetsChanged,
    ShowTransitionRefused,
    TextTargetResolutionObserved,
    UtteranceOutcome,
    UtteranceRecognized,
    UtteranceTimingLedger,
)
from voice_muffin.runtime.explanation_gui import (
    GuiExplanation,
    render_gui_delta,
)
from voice_muffin.runtime.text_target_diagnostics import (
    TEXT_TARGET_TEXT_FIELDS,
    text_target_diagnostic_fields,
)

_RECOGNIZED_COLUMN_WIDTHS = (76, 94, 103)
_RECOGNIZED_OUTPUT_WIDTH = 300


def main(
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="TOML config path."),
    packs_dir: Path | None = typer.Option(
        None,
        "--packs",
        help="Command packs directory (overrides commands.packs_dir).",
    ),
    grammar: bool = typer.Option(
        False,
        "--grammar",
        help="Deprecated alias for --bias-vocabulary command.",
    ),
    context_grammar: bool = typer.Option(
        False,
        "--context-grammar",
        help="Deprecated alias for --bias-vocabulary command-plus-context.",
    ),
    bias_vocabulary: str | None = typer.Option(
        None,
        "--bias-vocabulary",
        help="Immediate bias vocabulary: off, command, or command-plus-context.",
    ),
    live: bool = typer.Option(False, "--live", help="Execute commands through the Windows backend."),
    transcribe_only: bool = typer.Option(
        False,
        "--transcribe-only",
        help="Only print recognized transcripts.",
    ),
    hotkey: bool = typer.Option(
        True,
        "--hotkey/--no-hotkey",
        help="Register the configured global mic-toggle hotkey.",
    ),
    record_mixed_text: bool = typer.Option(
        False,
        "--record-mixed-text",
        help=(
            "Enable the non-live Phase 4 recording consumer; records typed "
            "directive, formatting, and pure text/state proposals without "
            "inserting text or committing directive state."
        ),
    ),
    explain: str | None = typer.Option(
        None,
        "--explain",
        metavar="[concise|detailed|gui]",
        help=(
            "Append one finalized utterance explanation after the raw events; "
            "the level defaults to concise."
        ),
    ),
    explain_only: str | None = typer.Option(
        None,
        "--explain-only",
        metavar="[concise|detailed|gui]",
        help=(
            "Print finalized utterance explanations instead of raw events; "
            "the level defaults to concise."
        ),
    ),
    lexicon_data_dir: Path | None = typer.Option(
        None,
        "--lexicon-data-dir",
        help=(
            "Lexicon folder to read instead of [lexicon] data_dir. The runtime "
            "uses it exactly as configured: proposals still run on the bounded "
            "worker under proposal_deadline_ms."
        ),
    ),
    punctuation_data_dir: Path | None = typer.Option(
        None,
        "--punctuation-data-dir",
        help=(
            "Folder holding punctuation.json, read instead of "
            "[transcription] punctuation_user_dir."
        ),
    ),
    command_data_dir: Path | None = typer.Option(
        None, "--command-data-dir", help=COMMAND_DATA_DIR_HELP
    ),
) -> None:
    # IPA is outside legacy Windows code pages, including redirected stdout.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")
    console = Console()
    live_enabled = live if isinstance(live, bool) else False
    recording_enabled = (
        record_mixed_text if isinstance(record_mixed_text, bool) else False
    )
    transcribe_only_enabled = (
        transcribe_only if isinstance(transcribe_only, bool) else False
    )
    hotkey_enabled = hotkey if isinstance(hotkey, bool) else False
    try:
        explanation_mode, explanation_view = _select_explanation_mode(
            explain if isinstance(explain, str) else None,
            explain_only if isinstance(explain_only, str) else None,
        )
    except ValueError as exc:
        console.print(f"startup failed: {exc}", markup=False)
        raise typer.Exit(2) from exc
    if explanation_view == "gui":
        configure_gui_stdout()
        console = Console()
    if live_enabled and recording_enabled:
        console.print(
            "startup failed: --live and --record-mixed-text are mutually exclusive",
            markup=False,
        )
        raise typer.Exit(2)

    environment_options = EnvironmentOptions(
        config_path=(
            config_path if isinstance(config_path, Path) else DEFAULT_CONFIG_PATH
        ),
        packs_dir=given(packs_dir),
        command_data_dir=given(command_data_dir),
        bias_vocabulary=(
            bias_vocabulary if isinstance(bias_vocabulary, str) else None
        ),
        legacy_grammar=grammar if isinstance(grammar, bool) else False,
        legacy_context_grammar=(
            context_grammar if isinstance(context_grammar, bool) else False
        ),
        lexicon_data_dir=(
            lexicon_data_dir if isinstance(lexicon_data_dir, Path) else None
        ),
        punctuation_data_dir=(
            punctuation_data_dir if isinstance(punctuation_data_dir, Path) else None
        ),
    )
    try:
        environment = load_runtime_environment(
            environment_options,
            lambda report: _render_bootstrap_progress(console, report),
        )
    except PackBootstrapError as exc:
        if not exc.diagnostics:
            raise exc.underlying_exception from None
        for diagnostic in exc.diagnostics:
            console.print(
                f"{diagnostic.severity}: {diagnostic.file}: {diagnostic.message}"
            )
        raise typer.Exit(1) from exc
    except BiasVocabularyBootstrapError as exc:
        console.print(
            f"recognizer startup failed: {exc.underlying_exception}",
            markup=False,
        )
        raise typer.Exit(2) from exc
    except ModelLoadBootstrapError as exc:
        underlying = exc.underlying_exception
        if not isinstance(underlying, FileNotFoundError | RuntimeError):
            raise underlying from None
        console.print(f"recognizer startup failed: {underlying}", markup=False)
        raise typer.Exit(1) from exc
    except ModelBootstrapError as exc:
        raise exc.underlying_exception from None
    except BootstrapError as exc:
        raise exc.underlying_exception from None

    diagnostic_events: queue.Queue[RuntimeEvent] = queue.Queue()
    try:
        bundle = build_session(
            environment,
            SessionOptions(
                live=live_enabled,
                transcribe_only=transcribe_only_enabled,
                record_mixed_text=recording_enabled,
                diagnostic_event_sink=diagnostic_events.put,
            ),
            lambda report: _render_bootstrap_progress(console, report),
        )
    except BootstrapError as exc:
        raise exc.underlying_exception from None

    config = environment.config
    session = bundle.session
    recognition_manager = bundle.recognition_manager
    quality_manager = bundle.quality_manager

    sources = ",".join(recognition_manager.configured_sources)
    quality_diagnostics = quality_manager.diagnostics()
    console.print(
        f"Listening. sources={sources} bias_vocabulary={environment.selected_bias} "
        f"quality={quality_diagnostics.provider_id or quality_diagnostics.policy_status} "
        f"quality_transport={quality_diagnostics.transport or '-'} "
        f"quality_eager={quality_diagnostics.eager_permitted}. "
        f"mixed_text={bundle.mixed_text_mode}. "
        "transcript_text="
        f"{'enabled' if config.debug.allow_sensitive_transcript_text else 'redacted'}. "
        f"semantic_strategy={config.actions.semantic_text_strategy} "
        f"semantic_keyboard_max_steps={config.actions.semantic_keyboard_max_steps}. "
        "Press Ctrl+C to stop."
    )
    previous_utterance_id: str | None = None
    rendered_entry_counts: dict[str, int] = {}
    rendered_gui_models: dict[str, GuiExplanation] = {}
    hotkey_listener: HotkeyListener | None = None
    try:
        session.start()
        for startup_diagnostic in getattr(session, "startup_diagnostics", ()):
            console.print(
                f"startup diagnostic: {startup_diagnostic}",
                markup=False,
            )
        binding = config.hotkeys.mic_toggle
        if not hotkey_enabled:
            console.print(
                "hotkey status=disabled "
                f"binding={binding or '-'} detail=disabled_by_cli",
                markup=False,
            )
        elif binding is None:
            console.print(
                "hotkey status=disabled binding=- "
                "detail=no_binding_configured",
                markup=False,
            )
        else:
            def request_hotkey_toggle() -> None:
                session.request_mic_change("toggle", origin="hotkey")

            try:
                hotkey_listener = create_hotkey_listener(
                    binding,
                    request_hotkey_toggle,
                )
                hotkey_listener.start()
                hotkey_diagnostics = hotkey_listener.diagnostics()
                console.print(
                    _format_hotkey_diagnostics(hotkey_diagnostics),
                    markup=False,
                )
            except Exception as exc:  # noqa: BLE001 -- optional frontend seam.
                detail = " ".join(str(exc).split()) or type(exc).__name__
                console.print(
                    "hotkey status=start_failed "
                    f"binding={binding} detail={detail}",
                    markup=False,
                )
        while True:
            event = _next_diagnostic_event(diagnostic_events, session.events)
            if event is None:
                continue
            if explanation_mode != "only":
                previous_utterance_id = _print_event(
                    console,
                    event,
                    previous_utterance_id=previous_utterance_id,
                )
            if explanation_mode is None:
                continue
            collector = session.explanation_collector
            if isinstance(event, UtteranceOutcome):
                explanation_record = collector.wait_for_finalized(
                    event.utterance_id,
                    timeout=0.5,
                )
                if explanation_record is None:
                    # Explain-only intentionally prints nothing for an
                    # unfinalized/collector-dropped utterance.
                    continue
                if explanation_mode == "append":
                    console.print()
                print_explanation(
                    console,
                    explanation_record,
                    view=explanation_view,
                )
                rendered_entry_counts[event.utterance_id] = len(
                    explanation_record.entries
                )
                if explanation_view == "gui":
                    rendered_gui_models[event.utterance_id] = (
                        explanation_record.to_gui()
                    )
                continue
            event_utterance_id = event.utterance_id
            if event_utterance_id is None:
                continue
            previous_count = rendered_entry_counts.get(event_utterance_id)
            if previous_count is None:
                continue
            if explanation_view == "gui":
                previous_model = rendered_gui_models.get(
                    event_utterance_id
                )
                if previous_model is None:
                    continue
                explanation_record = collector.wait_for_revision(
                    event_utterance_id,
                    previous_model.revision,
                    timeout=0.5,
                )
                if explanation_record is None:
                    continue
                current_model = explanation_record.to_gui()
                delta = render_gui_delta(previous_model, current_model)
                if delta:
                    console.print(delta, markup=False)
                rendered_gui_models[event_utterance_id] = current_model
                rendered_entry_counts[event_utterance_id] = len(
                    explanation_record.entries
                )
                continue
            collector.flush(timeout=0.5)
            explanation_record = collector.get(event_utterance_id)
            if explanation_record is None:
                continue
            new_entries = explanation_record.entries[previous_count:]
            for entry in new_entries:
                if entry.late:
                    console.print(
                        render_late_entry(
                            entry,
                            view=explanation_view,
                        ),
                        markup=False,
                    )
            rendered_entry_counts[event_utterance_id] = len(
                explanation_record.entries
            )
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if hotkey_listener is not None:
                hotkey_listener.stop()
        finally:
            try:
                session.stop()
            finally:
                close_runtime_environment(environment)


def _render_bootstrap_progress(
    console: Console,
    report: BootstrapProgress,
) -> None:
    if (
        report.stage == "quality"
        and report.status == "skipped"
        and report.detail not in {None, "disabled"}
    ):
        # The CLI historically prints only this degradation; other stage
        # progress is available to graphical callers without changing output.
        console.print(
            "quality recognition unavailable; general fallback remains active: "
            f"{report.detail}",
            markup=False,
        )


def _next_diagnostic_event(
    diagnostic_events: queue.Queue[RuntimeEvent],
    runtime_events: queue.Queue[RuntimeEvent],
) -> RuntimeEvent | None:
    """Return only diagnostic copies while keeping the public mirror drained."""
    try:
        event = diagnostic_events.get(timeout=0.1)
    except queue.Empty:
        try:
            runtime_events.get(timeout=0.1)
        except queue.Empty:
            pass
        return None

    try:
        runtime_events.get_nowait()
    except queue.Empty:
        pass
    return event


def _format_hotkey_diagnostics(diagnostics: HotkeyDiagnostics) -> str:
    return (
        f"hotkey status={diagnostics.status} binding={diagnostics.binding} "
        f"detail={diagnostics.detail or '-'}"
    )


def _format_caret_diagnostics(caret: CaretDiagnostics) -> str:
    def _optional(value: bool | None) -> str:
        return "-" if value is None else str(value)

    retry: str = caret.retry_disposition
    if retry == "not_attempted" and caret.retry_skip_reason:
        retry = f"{retry}({caret.retry_skip_reason})"
    return (
        f"caret_source={caret.source} "
        f"caret_active={_optional(caret.active)} "
        f"caret_contained={_optional(caret.contained)} "
        f"caret_repair={caret.repair} "
        f"caret_retry={retry} "
        f"caret_retry_yield_ms={caret.retry_yield_applied_ms}"
    )


def format_hint_ids(hints: tuple[ContextHint, ...]) -> str:
    """Hint ids, each with the application entry it is credited to."""

    return ",".join(
        f"{hint.id}@{hint.application_id}" if hint.application_id else hint.id
        for hint in hints
    ) or "-"


def format_hint_notes(hints: tuple[ContextHint, ...], indent: str = "  ") -> str:
    """One line per warning note, exactly as the user or author wrote it."""

    return "".join(
        f"\n{indent}note[{hint.application_id}]={hint.application_note!r}"
        for hint in hints
        if hint.application_note
    )


def format_context_status_event(event: ContextStatusChanged) -> str:
    """Render one advisory status as a single logical line (it may wrap)."""

    status = event.status
    groups = ",".join(sorted(group.value for group in event.capture_groups_obtained))
    capture_ms = (
        "-" if event.capture_duration_ms is None else f"{event.capture_duration_ms:.1f}"
    )
    rendered = (
        f"{event.utterance_id or '-'} context_status source={event.source} "
        f"snapshot={event.snapshot_id or '-'} "
        f"generation={status.environment_generation} "
        f"target={status.target}/{status.target_reason} "
        f"text={status.text}/{status.text_reason} "
        f"continuity={status.continuity}/{status.continuity_reason} "
        f"app={event.app_name or '-'} "
        f"title={'-' if event.window_title is None else repr(event.window_title)} "
        f"role={event.focus_role or '-'} "
        # Observe-only password evidence (AGENTS.md core design decision).
        f"is_password={'-' if status.is_password is None else status.is_password} "
        f"groups={groups or '-'} capture_ms={capture_ms} "
        f"hints={format_hint_ids(event.hints)}"
    )
    sampler = event.sampler
    if sampler is not None:
        # M123: why the sampler took this sample and whether it completed.
        rendered += (
            f" trigger={sampler.trigger} settle_ms={sampler.settle_ms} "
            f"backoff={sampler.backoff} capture={sampler.capture}"
        )
    return rendered + format_hint_notes(event.hints)


def _format_correction_learning(event: CorrectionLearningUpdated) -> str:
    """One line per resolved offer: the first key inline, any others bracketed."""

    rendered = (
        f"{event.owner_utterance_id} correction_learning offer={event.offer_id} "
        f"resolution={event.resolution} mutation_success={event.mutation_success} "
        f"learning={event.learning} reason={event.reason or '-'} "
        f"execution_id={event.execution_id} "
        f"chosen={','.join(str(index) for index in event.chosen_indices) or '-'}"
    )
    # The decisive key first (selected or reverted), then rejections, then the rest.
    order = {"selected": 0, "reverted": 1, "rejected": 2, "exposed": 3, "dismissed": 4}
    deltas = sorted(event.deltas, key=lambda value: (order.get(value.role, 5), value.key))
    for position, delta in enumerate(deltas):
        fields = (
            f"key={delta.key} heard={delta.heard!r} heard_source={delta.heard_source} "
            f"replacement={delta.replacement!r} role={delta.role} outcome={delta.outcome} "
            f"offered_delta={delta.offered} selected_delta={delta.selected} "
            f"rejected_delta={delta.rejected} dismissed_delta={delta.dismissed} "
            f"reverted_delta={delta.reverted} phones_filled={delta.phones_filled}"
        )
        rendered += f" {fields}" if position == 0 else f" [{fields}]"
    return rendered + (
        f" evicted={','.join(event.evicted) or '-'} "
        f"not_retained={','.join(event.not_retained) or '-'} "
        f"over_capacity={event.over_capacity} context={event.context_provenance or '-'} "
        f"basis={event.counting_basis or '-'} revision={event.persistence_revision} "
        f"generation={event.lexicon_generation or '-'}"
    )


def _format_event(event: RuntimeEvent) -> str:
    if isinstance(event, ApplicationSwitchResolved):
        return (f"{event.utterance_id} application_switch phrase={event.phrase!r} "
                f"stage={event.stage} candidates={event.candidates} reason={event.reason} "
                f"fallback={'ordinary' if event.ordinary_fallback else 'none'} "
                f"executable={event.executable!r} saved_title={event.saved_title!r} "
                f"selected_title={event.selected_title!r}")
    if isinstance(event, ApplicationInteractionEvent):
        return (f"application_preference reason={event.reason} phrase={event.phrase!r} "
                f"executable={event.executable!r} title={event.title!r} recognized={event.recognized!r}")
    if isinstance(event, TextTargetResolutionObserved):
        target_fields = text_target_diagnostic_fields(event)
        return f"{event.utterance_id} text_target_resolution " + " ".join(
            f"{name}={value!r}" if name in TEXT_TARGET_TEXT_FIELDS else f"{name}={value}"
            for name, value in target_fields.items()
        )
    if isinstance(event, ContextCaptured):
        requested = ",".join(sorted(group.value for group in event.requested_groups))
        obtained = ",".join(sorted(group.value for group in event.obtained_groups))
        counts = ",".join(f"{name}:{count}" for name, count in event.invalidation_counts)
        header_prefix = f"{event.utterance_id} context "
        indent = " " * len(header_prefix)
        rendered = (
            f"{header_prefix}source={event.source} "
            f"snapshot={event.snapshot_id} groups={obtained or '-'} "
            f"requested={requested or '-'} wait_ms={event.barrier_wait_ms:.1f} "
            f"capture_ms={event.capture_duration_ms:.1f} "
            f"generation={event.environment_generation} "
            f"state_epoch={event.voice_muffin_state_epoch} "
            f"recognition_strategy={event.recognition_strategy} "
            f"is_password={event.is_password if event.is_password is not None else '-'} "
            f"hooks={event.invalidation_status} "
            f"pump_running={event.invalidation_running} counts={counts or '-'} "
            f"\n{indent}consistency={event.consistency.status} "
            f"unavailable={event.unavailable_fields or '-'} "
            f"permission_denied={event.permission_denied_fields or '-'} "
            f"approximate={event.approximate_fields or '-'} "
            f"truncated={event.truncated_fields or '-'} errors={event.errors or '-'} "
            f"hints={format_hint_ids(event.hints)}"
            f"\n{indent}{_format_caret_diagnostics(event.caret)}"
        )
        rendered += format_hint_notes(event.hints, indent)
        if event.error_details:
            rendered += f"\n{indent}error_details={event.error_details}"
        return rendered
    if isinstance(event, ContextStatusChanged):
        return format_context_status_event(event)
    if isinstance(event, UtteranceRecognized):
        return _format_recognized_event(event)
    if isinstance(event, ExecutionObservationCaptured):
        groups = ",".join(sorted(group.value for group in event.requested_groups))
        fields = ",".join(event.requested_fields)
        required = ",".join(event.required_fields)
        advisory = ",".join(event.advisory_fields)
        obtained = ",".join(event.obtained_fields)
        unavailable_required = ",".join(
            event.unavailable_required_fields
        )
        unavailable_advisory = ",".join(
            event.unavailable_advisory_fields
        )
        hints = format_hint_ids(event.hints)
        return (
            f"{event.utterance_id} execution_observation "
            f"program={event.program_id} status={event.status} "
            f"parent_context={event.parent_context_id} "
            f"after_step={event.observed_after_step_index} "
            f"fields={fields or '-'} groups={groups or '-'} "
            f"required={required or '-'} advisory={advisory or '-'} "
            f"obtained={obtained or '-'} "
            f"unavailable_required={unavailable_required or '-'} "
            f"unavailable_advisory={unavailable_advisory or '-'} "
            f"hints={hints} "
            f"generation={event.environment_generation if event.environment_generation is not None else '-'} "
            f"directive_epoch={event.directive_epoch if event.directive_epoch is not None else '-'} "
            f"details={event.details or '-'}"
        ) + format_hint_notes(event.hints)
    if isinstance(event, EffectiveInsertionContextResolved):
        capture = " ".join(
            f"{name}={value}"
            for name, value in capture_diagnostic_fields(event.capture_diagnostics).items()
        )
        return (
            f"{event.utterance_id} effective_insertion_context "
            f"program={event.program_id} source={event.source} "
            f"evidence={event.final_target_evidence_id} "
            f"left={event.left_text!r} right={event.right_text!r} "
            f"left_quote_role={event.left_quote_role or '-'} "
            f"left_source={event.left_context_source} "
            f"right_source={event.right_context_source} "
            f"left_edge={event.left_edge} right_edge={event.right_edge} "
            f"left_barrier={event.left_object_barrier_applied} "
            f"right_barrier={event.right_object_barrier_applied} "
            f"left_doc_start={event.left_text_reaches_document_start} "
            f"right_doc_end={event.right_text_reaches_document_end} "
            f"left_truncated={event.left_text_truncated} "
            f"right_truncated={event.right_text_truncated} "
            f"replacing_selection={event.replacing_selection} "
            "is_password="
            f"{'-' if event.is_password is None else event.is_password} "
            f"editable={'-' if event.editable is None else event.editable} "
            f"reliability={event.target_reliability} "
            f"text_redacted={event.text_redacted} "
            f"resolution_mode={event.resolution_mode or '-'} "
            f"resolution_reason={event.resolution_reason or '-'} "
            f"continuity_unavailable_reason={event.continuity_unavailable_reason or '-'} "
            f"continuity_chain_id={event.continuity_chain_id or '-'} "
            f"continuity_source_utterance_id={event.continuity_source_utterance_id or '-'} "
            f"{capture}"
        )
    if isinstance(event, FormattingDisputeResolved):
        return (
            f"{event.utterance_id} formatting_dispute decision={event.decision} "
            f"reason={event.reason} immediate_reason={event.immediate_reason} "
            f"general_text={event.general_text!r} bias_text={event.bias_text!r} "
            f"quality_text={event.quality_text!r} "
            f"directives={','.join(event.directive_ids) or '-'} "
            f"payload_text={event.payload_text!r} "
            f"payload_tokens=[{event.payload_token_start},{event.payload_token_end})"
        )
    if isinstance(event, QualityCommandFallbackResolved):
        return (
            f"{event.utterance_id} quality_command_fallback decision={event.decision} "
            f"reason={event.reason} candidate={event.quality_candidate_id or '-'} "
            f"commands={','.join(event.command_ids) or '-'} "
            f"directives={','.join(event.directive_ids) or '-'} "
            f"fast_text={event.fast_text!r} quality_text={event.quality_text!r} "
            f"payload_text={event.payload_text!r} "
            f"payload_tokens=[{event.payload_token_start},{event.payload_token_end})"
        )
    if isinstance(event, QualityRecognitionResolved):
        provider_trace = event.provider_text_trace
        raw_text = (
            provider_trace.raw_text
            if provider_trace is not None and not provider_trace.redacted
            else event.text
        )
        span = (
            "-"
            if event.canonical_start_sample is None
            or event.canonical_end_sample is None
            else f"[{event.canonical_start_sample},{event.canonical_end_sample})"
        )
        decode_ms = (
            f"{event.decode_duration_ms:.1f}"
            if event.decode_duration_known
            else "unavailable"
        )
        real_time_factor = (
            f"{event.real_time_factor:.3f}"
            if event.decode_duration_known
            else "unavailable"
        )
        deadline_wait = (
            f" deadline_wait_ms={event.finalize_budget_ms:.1f}"
            if event.status == "deadline_exceeded"
            else ""
        )
        finish_requested = event.finish_requested_monotonic
        return (
            f"{event.utterance_id} quality provider={event.provider_id or '-'} "
            f"model={event.model_id or '-'} session={event.quality_session_id or '-'} "
            f"device={event.device or '-'} compute={event.compute_type or '-'} "
            f"purpose={event.purpose} status={event.status} use={event.use} "
            f"span={span} audio_ms={event.audio_duration_ms:.1f} "
            f"decode_ms={decode_ms} "
            f"casing_ms={_optional_ms(event.casing_repair_ms)} "
            "request_to_start_ms="
            f"{_optional_ms(_elapsed_between(finish_requested, event.finish_started_monotonic))} "
            "request_to_result_ms="
            f"{_optional_ms(_elapsed_between(finish_requested, event.completed_monotonic))} "
            f"rtf={real_time_factor}{deadline_wait} "
            f"queue_high_water={event.queue_high_water_mark} "
            f"admission_failures={event.frame_admission_failures} "
            f"producer_delay_ms_max={event.producer_delay_ms_max:.1f} "
            f"generation={event.generation} replayed={event.replayed_sample_count} "
            f"live={event.live_sample_count} "
            f"handoff={event.handoff_sample if event.handoff_sample is not None else '-'} "
            f"fallback={event.fallback_reason or '-'} "
            f"fallback_disposition={event.fallback_disposition or '-'} "
            f"raw_text={raw_text!r} text={event.text!r} "
            f"trace={_format_provider_transforms(provider_trace)} "
            f"text_length={event.text_length} "
            f"text_classes={event.text_character_classes or '-'} "
            f"detail={event.detail or '-'}"
        )
    if isinstance(event, QualityRecognitionSuppressed):
        return (
            f"{event.utterance_id} quality_late provider={event.provider_id or '-'} "
            f"model={event.model_id or '-'} session={event.quality_session_id or '-'} "
            f"purpose={event.purpose} status={event.status} suppressed=true "
            f"decode_ms={event.decode_duration_ms:.1f} "
            f"deadline_lateness_ms={event.deadline_lateness_ms:.1f} "
            f"text=- detail={event.detail or '-'}"
        )
    if isinstance(event, RecognitionArbitrated):
        candidate_repairs = ",".join(
            f"{source}:{len(repairs)}[{_format_directive_repairs(repairs)}]"
            for source, repairs in event.candidate_directive_repairs
        )
        if not event.candidate_directive_repairs:
            candidate_repairs = ",".join(
                f"{source}:{count}[]"
                for source, count in event.candidate_directive_repair_counts
            )
        return (
            f"{event.utterance_id} arbitration status={event.status} "
            f"source={event.selected_source or '-'} reason={event.reason} "
            f"shape={event.selected_shape or '-'} "
            f"candidates={event.candidate_count} deduplicated={event.deduplicated} "
            f"candidate_repairs={{{candidate_repairs}}} "
            f"endpoint_to_plan_ms={event.endpoint_to_selected_plan_ms:.1f}"
        )
    if isinstance(event, CommandMatched):
        alternatives = ", ".join(match.command_id for match in event.ranked_alternatives[:5])
        repairs = _format_repairs(event.repairs, event.slot_values)
        return (
            f"{event.utterance_id} matched route={event.route} "
            f"source={event.source or '-'} command={event.command_id} "
            f"slots={_format_slot_values(event.slot_values)} "
            f"repair_count={len(event.repairs)} "
            f"repairs=[{repairs}] alternatives=[{alternatives}]"
        )
    if isinstance(event, CommandProgramResolved):
        steps = ", ".join(
            f"{step.step_index}:{step.command_id}[{step.token_start},{step.token_end}) "
            f"repair_count={len(step.repairs)} "
            f"repairs=[{_format_repairs(step.repairs, step.slot_values)}]"
            for step in event.steps
        )
        directives = ", ".join(
            f"{step.step_index}:{step.directive_id}[{step.token_start},{step.token_end}) "
            f"repair_count={len(step.repairs)} "
            f"repairs=[{_format_directive_repairs(step.repairs)}]"
            for step in event.directives
        )
        payload = (
            "-"
            if event.payload_owner is None
            else (
                f"{event.payload_owner}"
                f"[{event.payload_token_start},{event.payload_token_end})"
                f" slot={event.payload_slot_name or '-'}"
                f" policy={event.payload_text_policy or '-'}"
                f" boundary={event.payload_boundary_status or '-'}"
                f" payload_audio=[{event.payload_word_start_sample},"
                f"{event.payload_word_end_sample})"
                f" input=[{event.recognizer_input_start_sample},"
                f"{event.recognizer_input_end_sample})"
            )
        )
        reserved_refusal = (
            "-"
            if event.reserved_refusal_command_id is None
            else (
                f"{event.reserved_refusal_command_id}:"
                f"{event.reserved_refusal_detail_code or '-'}"
                f"[tokens={event.reserved_refusal_token_count},"
                f"items={event.reserved_refusal_item_count},"
                f"output={event.reserved_refusal_output_count}]"
            )
        )
        return (
            f"{event.utterance_id} program status={event.status} "
            f"form={event.program_form or '-'} source={event.source} reason={event.reason} "
            f"program={event.program_id or '-'} commands=[{steps}] "
            f"directives=[{directives}] payload={payload} "
            f"consumer_required={event.mixed_text_consumer_required} "
            f"consumer_available={event.mixed_text_consumer_available} "
            f"full_coverage={event.full_coverage} "
            f"segmentations={event.complete_segmentations} "
            f"states={event.parser_states_explored} "
            f"path_high_water={event.parser_path_high_water} "
            f"work={event.parser_work_units} "
            f"reserved_refusal={reserved_refusal} "
            f"details={event.details or '-'}"
        )
    if isinstance(event, CommandProgramAdmission):
        return (
            f"{event.utterance_id} program_admission program={event.program_id} "
            f"status={event.status} reason={event.reason} steps={event.step_count} "
            f"effects={event.platform_effects_total} "
            f"consumer_required={event.mixed_text_consumer_required} "
            f"consumer_available={event.mixed_text_consumer_available} "
            f"failed_step={event.failed_step_index if event.failed_step_index is not None else '-'}"
        )
    if isinstance(event, CommandProgramStepOutcome):
        evidence = (
            "not_applicable"
            if event.plan is None
            else event.plan.effect_evidence.value
        )
        return (
            f"{event.utterance_id} program_step program={event.program_id} "
            f"step={event.step_index} command={event.command_id} "
            f"tokens=[{event.token_start},{event.token_end}) status={event.status} "
            f"effects={event.platform_ops_executed}/{event.platform_ops_total} "
            f"evidence={evidence} "
            f"details={event.details or '-'}"
        )
    if isinstance(event, CommandProgramOutcome):
        return (
            f"{event.utterance_id} program_outcome program={event.program_id} "
            f"status={event.status} completed={event.completed_steps} "
            f"failed_step={event.failed_step_index if event.failed_step_index is not None else '-'} "
            f"unstarted={event.unstarted_steps} "
            f"effects={event.platform_effects_executed}/{event.platform_effects_total} "
            f"evidence={event.effect_evidence.value} "
            f"stage={event.terminal_stage} reason={event.failure_reason or '-'} "
            f"secondary_reason={event.secondary_failure_reason or '-'} "
            f"observation={event.observation_status} "
            f"consumer={event.consumer_id or '-'} "
            f"consumed={event.mixed_text_consumed} "
            f"committed={event.mixed_text_committed} "
            f"execution_mode={event.execution_mode or '-'} "
            f"text_disposition={event.text_effect_disposition} "
            f"text_delivery={event.text_delivery_status} "
            f"text_utf16={event.text_utf16_units_confirmed}/"
            f"{event.text_utf16_units_total} "
            f"payload_source={event.payload_source or '-'} "
            f"payload_fallback={event.payload_fallback_reason or '-'} "
            f"fallback_disposition="
            f"{event.payload_fallback_disposition or '-'} "
            f"handoff_kind={event.handoff_kind or '-'} "
            f"persistent={list(event.persistent_directive_ids)!r} "
            f"discarded_one_shots="
            f"{list(event.discarded_one_shot_directive_ids)!r} "
            f"endpoint_to_terminal_ms={event.endpoint_to_terminal_ms:.1f} "
            f"details={event.details or '-'}"
        )
    if isinstance(event, MixedTextConsumed):
        return (
            f"{event.utterance_id} mixed_text program={event.program_id} "
            f"consumer={event.consumer_id} status={event.status} "
            f"directives={list(event.directive_ids)!r} "
            f"payload_present={event.payload_present} "
            f"payload_source={event.payload_source or '-'} "
            f"payload_owner={event.payload_owner or '-'} "
            f"payload_policy={event.payload_text_policy or '-'} "
            f"payload_length={event.payload_text_length} "
            f"quality_status={event.quality_status or '-'} "
            f"quality_use={event.quality_use or '-'} "
            f"payload_fallback={event.payload_fallback_reason or '-'} "
            f"fallback_disposition={event.payload_fallback_disposition or '-'} "
            f"handoff_kind={event.handoff_kind} "
            f"stage={event.terminal_stage} "
            f"transition_proposed={event.transition_proposed} "
            f"transition={event.transition_id or '-'} "
            f"timeline={_format_directive_timeline(event)} "
            f"changed_axes={list(event.changed_directive_axes)!r} "
            f"pending_one_shots={list(event.pending_one_shot_slots)!r} "
            f"applicable_one_shots={list(event.applicable_one_shot_slots)!r} "
            f"consumed_one_shots={list(event.consumed_one_shot_slots)!r} "
            f"catalog={event.catalog_schema_version or '-'}:"
            f"{event.catalog_locale or '-'} "
            f"configuration={event.configuration_generation or '-'} "
            f"state_before={_format_directive_state(event.directive_state_before)} "
            f"state_effective="
            f"{_format_directive_state(event.directive_state_effective)} "
            f"state_proposed="
            f"{_format_directive_state(event.directive_state_proposed)} "
            f"state_after={_format_directive_state(event.directive_state_after)} "
            f"discarded_one_shots="
            f"{list(event.discarded_one_shot_directive_ids)!r} "
            f"observation_present={event.execution_observation_present} "
            f"execution_mode={event.execution_mode or '-'} "
            f"text_disposition={event.text_effect_disposition} "
            f"text_delivery={event.text_delivery_status} "
            f"text_delivery_termination={event.text_delivery_termination or '-'} "
            f"text_delivery_details={event.text_delivery_details!r} "
            f"text_utf16={event.text_utf16_units_confirmed}/"
            f"{event.text_utf16_units_total} "
            f"proposal={event.proposal_id or '-'} "
            f"target_evidence={event.final_target_evidence_id or '-'} "
            f"insertion_policy="
            f"{event.insertion_policy_resolution_id or '-'} "
            f"policy_name={event.insertion_policy or '-'} "
            f"policy_source={event.insertion_policy_source or '-'} "
            f"policy_rule={event.insertion_policy_rule_id or '-'} "
            f"policy_application={event.insertion_policy_application_id or '-'} "
            f"policy_fallback={event.insertion_policy_fallback_reason or '-'} "
            f"guidelines={event.guideline_resolution_id or '-'} "
            f"guideline_overlays={list(event.guideline_applied_overlays)!r} "
            f"guideline_sources={list(event.guideline_property_sources)!r} "
            f"sentence_initial_caps="
            f"{event.guideline_sentence_initial_caps if event.guideline_sentence_initial_caps is not None else '-'} "
            f"after_terminal_punctuation="
            f"{event.guideline_after_terminal_punctuation if event.guideline_after_terminal_punctuation is not None else '-'} "
            f"render_status={event.render_status} "
            f"boundaries={list(event.boundary_decisions)!r} "
            f"space_adjustment={event.space_adjustment} "
            f"space_planned_left={event.space_adjustment_planned_left} "
            f"space_planned_right={event.space_adjustment_planned_right} "
            f"space_removed_left="
            f"{event.space_adjustment_removed_left if event.space_adjustment_removed_left is not None else '-'} "
            f"space_removed_right="
            f"{event.space_adjustment_removed_right if event.space_adjustment_removed_right is not None else '-'} "
            f"space_reason={event.space_adjustment_reason} "
            f"space_strategy={event.space_adjustment_strategy} "
            f"space_plan={list(event.space_adjustment_plan_details)!r} "
            f"text_transforms={list(event.text_transform_ids)!r} "
            f"capitalization={_format_capitalization_outcomes(event)} "
            f"number_decisions={_format_number_decisions(event)} "
            f"replacement_decisions={_format_replacement_decisions(event)} "
            f"lexicon_status={event.lexicon_status or '-'} "
            f"lexicon_generation={event.lexicon_generation or '-'} "
            f"lexicon_context_source={event.lexicon_context_source or '-'} "
            f"lexicon_elapsed_ms="
            f"{'-' if event.lexicon_elapsed_ms is None else f'{event.lexicon_elapsed_ms:.1f}'} "
            f"lexicon_detail={event.lexicon_detail or '-'} "
            f"lexicon_decisions={_format_lexicon_decisions(event)} "
            f"punctuation_joins={list(event.punctuation_join_decisions)!r} "
            f"literal_targets={_format_literal_targets(event)} "
            f"text_part_roles={list(event.text_plan_part_roles)!r} "
            f"text_part_count={event.text_plan_part_count} "
            f"text_output_length={event.text_output_length} "
            f"text_effects={event.platform_text_effects_executed}/"
            f"{event.platform_text_effects_total} "
            f"text_evidence={event.text_effect_evidence.value} "
            f"state_transaction={event.state_transaction_id or '-'} "
            f"state_receipt={event.state_commit_disposition or '-'} "
            f"state_receipt_role={event.state_commit_role or '-'} "
            f"state_epoch="
            f"{event.resulting_state_epoch if event.resulting_state_epoch is not None else '-'} "
            f"failure_code={event.failure_code or '-'} "
            f"primary_reason={event.primary_failure_reason or '-'} "
            f"secondary_reason={event.secondary_failure_reason or '-'} "
            f"consumed={event.consumed} committed={event.committed} "
            f"details={event.details or '-'}"
        )
    if isinstance(event, LexiconProposalDiscarded):
        # Session-scoped: the proposal id names the utterance it was made for.
        return (
            f"lexicon_proposal_discarded proposal={event.proposal_id} "
            f"elapsed_ms={event.elapsed_ms:.1f}"
        )
    if isinstance(event, LexiconChanged):
        errors = ",".join(f"{value.store}:{value.failure}" for value in event.load_errors)
        return (
            f"lexicon_changed reason={event.reason} generation={event.generation} "
            f"vocabulary={event.vocabulary_entries} replacements={event.replacement_entries} "
            f"corrections={event.corrections_entries} "
            f"corrections_status={event.corrections_status or '-'} "
            f"validity_revision={event.validity_revision} "
            f"reset_fields={','.join(event.corrections_reset_fields) or '-'} "
            f"withheld_orphans={','.join(event.withheld_orphans) or '-'} "
            f"withheld_linked={event.withheld_linked} "
            f"cascaded={','.join(event.cascaded_corrections) or '-'} "
            f"refreshed={event.refreshed_entries} "
            f"over_capacity={event.corrections_over_capacity} "
            f"load_errors={errors or '-'} detail={event.corrections_detail or '-'} "
            f"data_dir={event.data_dir or '-'}"
        )
    if isinstance(event, LexiconPersistenceFailed):
        return (
            f"lexicon_persistence_failed store={event.store} revision={event.revision} "
            f"path={event.path} error={event.error}"
        )
    if isinstance(event, MixedTextQuarantineChanged):
        return (
            "mixed_text_quarantine "
            f"utterance={event.utterance_id} "
            f"affected_utterance={event.affected_utterance_id} "
            f"transaction={event.transaction_id} "
            f"action={event.action} "
            f"reason={event.reason} "
            f"previous_reason={event.previous_reason or '-'}"
        )
    if isinstance(event, LastDictationRecorded):
        return (
            f"{event.utterance_id} last_dictation_recorded "
            f"program={event.source_program_id} "
            f"disposition={event.disposition} "
            f"present={event.record_present_after} "
            f"execution_mode={event.execution_mode} "
            f"visible={_format_proof_text(event.diagnostic_visible_text)} "
            f"intrinsic={_format_proof_text(event.diagnostic_intrinsic_text)}"
        )
    if isinstance(event, CorrectionOffered):
        candidates = " ".join(
            f"[{index}:{label} kind={candidate.kind} "
            f"span={candidate.final_span} "
            f"expected_visible={candidate.expected_visible!r} "
            f"applied_text={candidate.applied_text!r} "
            f"applied_text_source={candidate.applied_text_source} "
            f"resulting_text={candidate.resulting_text!r} "
            f"resulting_span={candidate.resulting_span} "
            f"score={candidate.score:.3f} components={candidate.components!r} "
            f"suppressed={candidate.suppressed!r} "
            f"undo_unit_kind={candidate.undo_unit_kind!r} "
            f"heard={[identity.heard for identity in candidate.learning]!r} "
            f"learning={candidate.learning!r}]"
            for index, (label, candidate) in enumerate(
                zip(event.labels, event.candidates, strict=True)
            )
        )
        columns = "".join(
            f" [column={number} span={column.span} text={column.text!r} "
            f"labels={','.join(event.labels[index] for index in column.rows)}]"
            for number, column in enumerate(event.columns)
        )
        return (
            f"{event.owner_utterance_id} correction_offered "
            f"offer={event.offer_id} view={event.view}{columns} "
            f"target_source={event.target_source} "
            f"visible={event.visible_text!r} intrinsic={event.intrinsic_text!r} "
            f"candidates={len(event.candidates)} epoch={event.renderer_epoch} "
            f"generation={event.routing_generation} anchor={event.anchor_source} "
            f"anchor_attempts={event.anchor_attempts!r} "
            f"config={event.configuration_generation} "
            f"pronunciation={event.pronunciation_status} "
            f"pronunciation_detail={event.pronunciation_detail!r} "
            f"replay_count={event.replay_count} "
            f"replay_ms={event.replay_ms:.1f} "
            f"preparation_ms={event.preparation_ms:.1f} "
            f"engine_ms={event.engine_ms:.1f} "
            f"presentation_ms={event.presentation_ms:.1f} {candidates}"
            f" exclusions={event.exclusions!r}"
        )
    if isinstance(event, CorrectionResolved):
        return (
            f"{event.owner_utterance_id} correction_resolved "
            f"offer={event.offer_id} resolution={event.resolution} "
            f"input={event.input} "
            f"chosen={','.join(str(index) for index in event.chosen_indices) or '-'} "
            f"labels={','.join(event.chosen_labels) or '-'} "
            f"choice_utterance_id={event.choice_utterance_id} "
            f"execution_id={event.execution_id} reason={event.reason or '-'} "
            f"mismatch_field={event.mismatch_field or '-'} correlation={event.correlation or '-'}"
        )
    if isinstance(event, CorrectionLearningUpdated):
        return _format_correction_learning(event)
    if isinstance(event, CorrectionNotice):
        popup = event.popup_rect
        popup_text = (
            "-" if popup is None else f"({popup.x},{popup.y},{popup.width},{popup.height})"
        )
        return (
            f"{event.utterance_id} correction_notice "
            f"status={event.status} text={event.text!r} "
            f"duration_s={event.duration_s:.2f} "
            f"anchor_status={event.anchor_status or '-'} "
            f"anchor={event.anchor_source or '-'} "
            f"anchor_attempts={event.anchor_attempts!r} "
            f"anchor_ms={event.anchor_ms:.1f} popup_rect={popup_text} "
            f"placement={event.placement or '-'} "
            f"presentation_ms={event.presentation_ms:.1f} detail={event.detail!r}"
        )
    if isinstance(event, CorrectionPicksChanged):
        return (
            f"{event.owner_utterance_id} correction_picks offer={event.offer_id} "
            f"input={event.input} choice_utterance_id={event.choice_utterance_id} "
            f"labels={','.join(event.labels)} picks={','.join(event.picks) or '-'} "
            f"epoch={event.renderer_epoch}"
        )
    if isinstance(event, CorrectionRecognitionResolved):
        return (
            f"{event.utterance_id} correction_recognition "
            f"route={event.route} generation={event.routing_generation} "
            f"disposition={event.disposition} "
            f"constrained_text={event.constrained_text!r} "
            f"contains_unknown={event.contains_unknown} "
            f"regular_fallback_allowed={event.regular_fallback_allowed} "
            f"reason={event.reason or '-'}"
        )
    if isinstance(event, DictationContinuity):
        return (
            f"{event.utterance_id} dictation_continuity "
            f"program={event.program_id or '-'} "
            f"mode={event.mode} update={event.update} "
            f"reason={event.reason} "
            f"selection={'unavailable' if event.selection_unavailable else 'known'} "
            f"resolution_reason={event.resolution_reason or '-'} "
            f"unavailable_reason={event.unavailable_reason or '-'} "
            f"source_utterance_id={event.source_utterance_id or '-'} "
            f"chain_id={event.chain_id or '-'} "
            f"target_match={event.target_match} "
            f"counts_before={list(event.counts_before)!r} "
            f"counts_after={list(event.counts_after)!r} "
            f"ignored_wheel_delta={event.ignored_wheel_delta} "
            f"tail_before={_format_proof_text(event.tail_before)} "
            f"effective_left={_format_proof_text(event.effective_left)} "
            f"rendered={_format_proof_text(event.rendered)} "
            f"tail_after={_format_proof_text(event.tail_after)}"
        )
    if isinstance(event, PreviousDictationCommandResolved):
        readbacks = ", ".join(
            f"{attempt}:{_format_proof_text(text)}"
            for attempt, text in enumerate(
                event.diagnostic_readback_texts,
                start=1,
            )
        )
        return (
            f"{event.utterance_id} last_dictation_resolved "
            f"program={event.program_id} verb={event.verb} "
            f"source={event.target_source} stage={event.stage} "
            f"reason={event.reason_code or '-'} "
            f"classification={event.reason_classification or '-'} "
            f"resolved={event.resolved} "
            f"expected={_format_proof_text(event.diagnostic_expected_text)} "
            f"readbacks=[{readbacks}] "
            f"before_edge={event.diagnostic_before_edge or '-'} "
            f"before_tail={_format_proof_text(event.diagnostic_before_tail)}"
        )
    if isinstance(event, CommandRejected):
        filtered = ""
        if event.filtered_command_ids:
            filtered = f" filtered={list(event.filtered_command_ids)!r}"
        details = f" details={event.details!r}" if event.details else ""
        rejection_evidence = ""
        if (
            event.command_id is not None
            or event.rejected_slot_name is not None
            or event.rejected_slot_value is not None
            or event.rejected_slot_value_length
        ):
            rejection_evidence = (
                f" command={event.command_id or '-'} "
                f"rejected_slot={event.rejected_slot_name or '-'} "
                f"rejected_value={event.rejected_slot_value!r} "
                f"rejected_value_length={event.rejected_slot_value_length}"
            )
        return (
            f"{event.utterance_id} rejected reason={event.reason} "
            f"text={event.text!r} text_length={event.text_length} "
            f"text_classes={event.text_character_classes or '-'}"
            f"{rejection_evidence}"
            f"{filtered}{details}"
        )
    if isinstance(event, PlanExecuted):
        return (
            f"{event.utterance_id} executed command={event.command_id} "
            f"status={event.status} plan_ms={event.plan_ms:.1f} "
            f"execute_ms={event.execute_ms:.1f} ops={event.ops_summary} "
            f"effects={event.platform_ops_executed}/{event.platform_ops_total} "
            f"evidence={event.effect_evidence.value} "
            f"details={event.details or '-'}"
        )
    if isinstance(event, MicStateChanged):
        return (
            f"utterance_id={event.utterance_id!r} mic_state "
            f"origin={event.origin} old_state={event.old_state} "
            f"new_state={event.new_state}"
        )
    if isinstance(event, ShowRecognitionResolved):
        mode = (
            event.mode
            or (
                "transient"
                if event.routing_mode == "show_transient"
                else "sticky"
            )
        )
        return (
            "show-recognition-resolved "
            f"utterance_id={event.utterance_id!r} mode={mode} "
            f"route={event.routing_mode} "
            f"routing_generation={event.routing_generation} "
            f"mode_epoch={event.mode_epoch} "
            f"target_epoch={event.target_epoch or '-'} "
            f"target_revision={event.target_revision or '-'} "
            f"disposition={event.disposition} reason={event.reason} "
            f"number={event.number if event.number is not None else '-'} "
            f"action={event.action or '-'} "
            f"modifiers={','.join(event.modifiers) or '-'} "
            f"preflight={event.preflight_status or '-'} "
            f"click_status={event.click_status or '-'} "
            f"click_x={event.click_x if event.click_x is not None else '-'} "
            f"click_y={event.click_y if event.click_y is not None else '-'} "
            f"constrained_text={event.constrained_text!r} "
            f"general_veto={str(event.general_veto).lower()}"
        )
    if isinstance(event, ShowTargetsChanged):
        return (
            f"show-targets-changed transition_id={event.transition_id!r} "
            f"utterance_id={event.utterance_id!r} action={event.action} "
            f"reason={event.reason} target_epoch={event.target_epoch or '-'} "
            f"target_revision={event.target_revision or '-'} "
            f"capture_stage={event.capture_stage or '-'} "
            f"target_count={event.target_count} "
            f"foreground_window={event.foreground_window or '-'} "
            f"omitted_occluded={event.omitted_occluded} "
            f"truncated={str(event.truncated).lower()} "
            f"capture_ms={event.capture_ms:.1f} "
            f"paint_ms={event.paint_ms:.1f} "
            f"ready_ms={event.ready_ms:.1f} "
            f"detail={event.detail or '-'}"
        )
    if isinstance(event, GridEvent):
        return (
            f"{event.utterance_id or '-'} grid_{event.stage} reason={event.reason} "
            f"mode={event.mode} epoch={event.epoch} text={event.recognized_text!r} "
            f"constrained={event.constrained_text!r} label={event.label or '-'} "
            f"action={event.action or '-'} modifiers={','.join(event.modifiers) or '-'} "
            f"click_x={event.click_x} click_y={event.click_y} monitor={event.monitor_id!r} "
            f"dpi={event.dpi} cell_size_px={event.cell_size_px} cells={event.cells} "
            f"direction={event.direction or '-'} step_px={event.step_px} "
            f"offset_x_px={event.offset_x_px} offset_y_px={event.offset_y_px} "
            f"sequence_index={event.sequence_index or '-'} "
            f"sequence_length={event.sequence_length or '-'} "
            f"cache={event.cache or '-'} cached_bytes={event.cached_bytes} "
            f"raster_ms={event.raster_ms:.1f} present_ms={event.present_ms:.1f} "
            f"ack_ms={event.ack_ms:.1f}"
        )
    if isinstance(event, ShowModeChanged):
        return (
            f"show-mode-changed transition_id={event.transition_id!r} "
            f"utterance_id={event.utterance_id!r} previous={event.previous} "
            f"mode={event.mode} reason={event.reason} mode_epoch={event.mode_epoch} "
            f"target_epoch={event.target_epoch or '-'} "
            f"target_revision={event.target_revision or '-'} "
            f"routing_generation={event.routing_generation}"
        )
    if isinstance(event, ShowTransitionRefused):
        return (
            f"show-transition-refused transition_id={event.transition_id!r} "
            f"utterance_id={event.utterance_id!r} requested={event.requested} "
            f"reason={event.reason}"
        )
    if isinstance(event, UtteranceTimingLedger):
        # Every ledger field on one line, in ledger order; '-' is never reached.
        return f"{event.utterance_id} timing_ledger " + " ".join(
            f"{name}={_ledger_value(getattr(event, name))}"
            for name in event.__dataclass_fields__
            if name != "utterance_id"
        )
    if isinstance(event, UtteranceOutcome):
        return (
            f"{event.utterance_id} utterance_outcome status={event.status} "
            f"stage={event.terminal_stage or '-'} "
            f"reason={event.primary_failure_reason or '-'} "
            f"secondary_reason={event.secondary_failure_reason or '-'} "
            f"snapshot={event.snapshot_id} "
            f"effects={event.executed_ops}/{event.total_ops} "
            f"evidence={event.effect_evidence.value} "
            f"state_transaction={event.state_transaction_id or '-'} "
            f"state_receipt={event.state_commit_disposition or '-'} "
            f"state_epoch="
            f"{event.resulting_state_epoch if event.resulting_state_epoch is not None else '-'} "
            f"text={event.text!r} text_length={event.text_length}"
        )
    return repr(asdict(event))


def _format_proof_text(text: str | None) -> str:
    return "<unavailable>" if text is None else repr(text)


def _optional_ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def _ledger_value(value: object) -> str:
    if value is None:
        return "-"
    return f"{value:.1f}" if isinstance(value, float) else str(value)


def _elapsed_between(start: float | None, end: float | None) -> float | None:
    return None if start is None or end is None else (end - start) * 1000.0


def _format_directive_state(state: DirectiveStateEvidence | None) -> str:
    if state is None:
        return "-"
    origin_text = ",".join(
        f"{origin.state_slot}:{origin.origin_id}"
        for origin in state.active_origins
    )
    return (
        f"v{state.schema_version}/caps={state.caps}/"
        f"next_case={state.next_token_case or '-'}/"
        f"join={state.word_join}/"
        f"suppress_boundary={state.suppress_next_boundary}/"
        f"next_number={state.next_number_style or '-'}/"
        f"literal_next={state.literal_next}/"
        f"origins=[{origin_text}]"
    )


def _format_directive_timeline(event: MixedTextConsumed) -> str:
    steps = ",".join(
        (
            f"{step.position}@"
            f"{step.entry_index if step.entry_index is not None else '-'}:"
            f"{step.step_index}:{step.directive_id}:"
            f"{step.token_start}-{step.token_end}:"
            f"phrase={step.matched_phrase!r}:"
            f"repairs={list(step.repairs)!r}"
        )
        for step in event.directive_timeline_steps
    )
    segments = ",".join(
        (
            f"{segment.entry_index}:"
            f"{segment.token_start}-{segment.token_end}:"
            f"text={segment.diagnostic_text!r}:"
            f"escapes={list(segment.escaped_tokens)!r}:"
            f"state_fingerprint={segment.effective_state_fingerprint}:"
            f"effective={_format_directive_state(segment.effective_state)}"
        )
        for segment in event.directive_timeline_segments
    )
    return f"steps=[{steps}]/segments=[{segments}]"


def _format_number_decisions(event: MixedTextConsumed) -> str:
    return repr(number_decision_evidence(event.number_decisions))


def _format_replacement_decisions(event: MixedTextConsumed) -> str:
    return repr(replacement_decision_evidence(event.replacement_decisions))


def _format_lexicon_decisions(event: MixedTextConsumed) -> str:
    return repr(lexicon_decision_evidence(event.lexicon_decisions))


def _format_literal_targets(event: MixedTextConsumed) -> str:
    kinds = list(event.literal_veto_target_kinds)
    return repr(kinds) if kinds else "-"


def _format_capitalization_outcomes(event: MixedTextConsumed) -> str:
    return repr(
        [
            {
                "operation": outcome.operation,
                "disposition": outcome.disposition,
                "reason": outcome.reason,
                "count": outcome.count,
                "origin": outcome.origin_id,
            }
            for outcome in event.capitalization_outcomes
        ]
    )


def _format_repairs(
    repairs: tuple[InterpretationRepair, ...],
    slot_values: Mapping[str, object],
) -> str:
    return "; ".join(
        f"slot={repair.slot_name} "
        f"tokens={repair.token_span.start}:{repair.token_span.end} "
        f"repair={' '.join(repair.observed_tokens)}->"
        f"{' '.join(repair.canonical_tokens)} "
        f"value={_format_slot_value(
            slot_values.get(repair.slot_name)
            if repair.slot_name is not None
            else None
        )}"
        for repair in repairs
    )


def _format_provider_transforms(trace: RecognitionTextTrace | None) -> str:
    """Render provider-owned text transforms without dropping exact stage text."""

    if trace is None or trace.redacted:
        return "-"
    entries = [
        f"{transform.stage}(before={transform.before!r},after={transform.after!r})"
        for transform in trace.transforms
    ]
    candidate = trace.positional_case_candidate
    if candidate is not None:
        entries.append(
            "positional_case_candidate("
            f"token={candidate.token_index},"
            f"before={_single_quoted(candidate.before)},"
            f"continuation={_single_quoted(candidate.continuation)})"
        )
    return "[" + "; ".join(entries) + "]" if entries else "-"


def _single_quoted(value: str) -> str:
    """Quote short diagnostic tokens without repr changing quote styles."""

    escaped = (
        value.replace("\\", "\\\\")
        .replace("'", "\\'")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
        .replace("\t", "\\t")
    )
    return f"'{escaped}'"


def _format_directive_repairs(
    repairs: tuple[InterpretationRepair, ...],
) -> str:
    return "; ".join(
        f"directive={repair.directive_id or '-'} "
        f"kind={repair.kind} "
        f"tokens={repair.token_span.start}:{repair.token_span.end} "
        f"repair={' '.join(repair.observed_tokens)}->"
        f"{' '.join(repair.canonical_tokens)}"
        for repair in repairs
    )


def _format_slot_values(slot_values: Mapping[str, object]) -> str:
    return (
        "{"
        + ", ".join(
            f"{name!r}: {_format_slot_value(value)}"
            for name, value in slot_values.items()
        )
        + "}"
    )


def _format_slot_value(value: object) -> str:
    if isinstance(value, ResolvedTextTarget):
        source_length = max(value.source_text_length, value.end_offset)
        signature = value.signature
        lease = value.continuity_lease
        return (
            "ResolvedTextTarget("
            f"text={_bounded_repr(value.text, 96)}, "
            f"source={value.source}:{value.source_segment}, "
            f"evidence={value.evidence}, overlap={value.overlap_status}, "
            f"target=[{value.start_offset},{value.end_offset}), "
            f"occurrence={value.occurrence_index}/{value.total_occurrences}, "
            f"anchor={value.anchor_edge}:{value.direction}:"
            f"{value.boundary_distance}, "
            f"context_chars={len(value.context_before)}/{len(value.context_after)}, "
            f"context_truncated="
            f"{str(value.start_offset > len(value.context_before)).lower()}/"
            f"{str(source_length - value.end_offset > len(value.context_after)).lower()}, "
            f"gaps={str(value.gap_before).lower()}/"
            f"{str(value.gap_after).lower()}, "
            "signature_complete="
            f"{None if signature is None else signature.left_complete}/"
            f"{None if signature is None else signature.right_complete}, "
            f"chain_id={None if lease is None else lease.chain_id}, "
            "source_utterance_id="
            f"{None if lease is None else lease.source_utterance_id})"
        )
    if isinstance(value, ResolvedWindowTarget):
        return (
            "ResolvedWindowTarget("
            f"app={_bounded_repr(value.app_name, 96)}, "
            f"title={_bounded_repr(value.title, 96)}, "
            f"score={value.score}, "
            f"ref={value.ref.backend}:{value.ref.opaque_id})"
        )
    return _bounded_repr(value, 160)


def _bounded_repr(value: object, limit: int) -> str:
    rendered = repr(value)
    if len(rendered) <= limit:
        return rendered
    return f"{rendered[: max(0, limit - 3)]}..."


def _format_recognized_event(event: UtteranceRecognized) -> str:
    header_prefix = f"{event.utterance_id} recognized  "
    indent = " " * len(header_prefix)
    header = (
        f"{header_prefix}source={event.source}  "
        f"status={event.status}  text={event.text!r}  "
        f"text_length={event.text_length}  "
        f"text_classes={event.text_character_classes or '-'}"
    )
    panels = (
        (
            "RECOGNITION",
            (
                f"frames={event.frame_count}",
                f"audio_ms={event.audio_duration_ms:.1f}",
                f"decode_ms={event.decode_duration_ms:.1f}",
                f"finalize_ms={event.finalize_duration_ms:.1f}",
                f"rtf={event.real_time_factor:.3f}",
                f"endpoint_to_final_ms={event.endpoint_to_final_ms:.1f}",
            ),
        ),
        (
            "CAPTURE / QUEUES",
            (
                f"queue_high_water={event.queue_high_water_mark}",
                f"admission_failures={event.frame_admission_failures}",
                f"callback_gap_ms_max={event.capture_callback_gap_ms_max:.1f}",
                f"capture_queue_delay_ms_max={event.capture_queue_delay_ms_max:.1f}",
                f"live_frame_delay_ms_max={event.producer_delay_ms_max:.1f}",
                f"pre_roll_frame_age_ms_max={event.pre_roll_frame_age_ms_max:.1f}",
                f"capture_drops={event.capture_dropped_chunks}",
                f"capture_status_frames={event.capture_status_frames}",
            ),
        ),
        (
            "BIAS VOCABULARY",
            (
                f"bias_mode={event.bias_vocabulary_mode or '-'}",
                (
                    "bias_version="
                    f"{event.bias_vocabulary_version if event.bias_vocabulary_version is not None else '-'}"
                ),
                f"bias_windows={event.bias_source_window_count}",
                f"bias_dynamic={event.bias_dynamic_word_count}",
                f"bias_literal={event.bias_literal_candidate_count}",
                f"bias_generated={event.bias_generated_candidate_count}",
                f"bias_oov={event.bias_omitted_oov_count}",
                f"bias_truncated={event.bias_truncated_count}",
                f"bias_cap_reached={event.bias_dynamic_cap_reached}",
                f"bias_age_ms={event.bias_vocabulary_age_ms:.1f}",
                f"bias_locale={event.bias_provider_locale or '-'}",
                f"bias_provenance={dict(event.bias_provenance_counts)!r}",
            ),
        ),
    )
    panel_lines = [
        [title, *_wrap_debug_fields(fields, width)]
        for (title, fields), width in zip(panels, _RECOGNIZED_COLUMN_WIDTHS, strict=True)
    ]
    grid = [
        indent
        + " | ".join(
            line.ljust(width)
            for line, width in zip(row, _RECOGNIZED_COLUMN_WIDTHS, strict=True)
        ).rstrip()
        for row in zip_longest(*panel_lines, fillvalue="")
    ]
    routing_fields = (
        ()
        if event.routing_mode == "normal"
        and event.routing_generation == 0
        and not event.safety_veto_only
        else (
            f"route={event.routing_mode}",
            f"routing_generation={event.routing_generation}",
            f"admitted_sources={','.join(event.admitted_sources) or '-'}",
            f"regular_fallback_allowed={event.regular_fallback_allowed}",
            f"safety_veto_only={str(event.safety_veto_only).lower()}",
        )
    )
    result_fields = (
        f"canonical_samples={event.canonical_sample_count}",
        f"timed_words={event.timed_word_count}",
        f"timing_complete={event.timing_complete}",
        f"timing_reason={event.timing_unavailable_reason or '-'}",
        f"timing_first={event.first_timed_sample if event.first_timed_sample is not None else '-'}",
        f"timing_last={event.last_timed_sample if event.last_timed_sample is not None else '-'}",
        f"contains_unknown={event.contains_unknown}",
        f"endpoint_reason={event.speech_end_reason or '-'}",
        f"detail={event.detail or '-'}",
        *routing_fields,
    )
    result_lines = _wrap_debug_fields(
        result_fields,
        _RECOGNIZED_OUTPUT_WIDTH - len(indent) - len("TIMING / RESULT  "),
    )
    timing = [
        f"{indent}TIMING / RESULT  {line}"
        if index == 0
        else f"{indent}                 {line}"
        for index, line in enumerate(result_lines)
    ]
    model_options: list[str] = []
    if event.model_options:
        model_options.append(
            f"{indent}MODEL OPTIONS    count={len(event.model_options)}"
        )
        option_indent = f"{indent}                 "
        for index, option in enumerate(event.model_options):
            weight = "-" if option.weight is None else repr(option.weight)
            model_options.extend(
                textwrap.wrap(
                    (
                        f"option[{index}] selected={str(index == 0).lower()} "
                        f"weight={weight} text={option.text!r}"
                    ),
                    width=_RECOGNIZED_OUTPUT_WIDTH,
                    initial_indent=option_indent,
                    subsequent_indent=f"{option_indent}  ",
                    break_long_words=True,
                    break_on_hyphens=False,
                )
            )
    return "\n".join(
        [
            *_wrap_debug_text(header, subsequent_indent=indent),
            *grid,
            *timing,
            *model_options,
        ]
    )


def _wrap_debug_fields(fields: tuple[str, ...], width: int) -> list[str]:
    return textwrap.wrap(
        "  ".join(fields),
        width=width,
        break_long_words=True,
        break_on_hyphens=False,
    ) or [""]


def _wrap_debug_text(value: str, *, subsequent_indent: str = "  ") -> list[str]:
    return textwrap.wrap(
        value,
        width=_RECOGNIZED_OUTPUT_WIDTH,
        subsequent_indent=subsequent_indent,
        break_long_words=True,
        break_on_hyphens=False,
    ) or [""]


def _print_event(
    console: Console,
    event: RuntimeEvent,
    *,
    previous_utterance_id: str | None = None,
) -> str | None:
    utterance_id = event.utterance_id
    if (
        previous_utterance_id is not None
        and utterance_id is not None
        and previous_utterance_id != utterance_id
    ):
        console.print()
    console.print(_format_event(event), markup=False)
    return previous_utterance_id if utterance_id is None else utterance_id


def _select_explanation_mode(
    explain: str | None,
    explain_only: str | None,
) -> tuple[
    Literal["append", "only"] | None,
    Literal["concise", "detailed", "gui"],
]:
    if explain is not None and explain_only is not None:
        raise ValueError("--explain and --explain-only are mutually exclusive")
    selected = explain_only if explain_only is not None else explain
    if selected is None:
        return None, "concise"
    view: ExplanationView = normalize_explanation_view(selected)
    if view == "json":
        raise ValueError(
            "run-commands explanation view must be concise, detailed, or gui"
        )
    return ("only" if explain_only is not None else "append"), view


def _normalize_optional_explanation_args(args: list[str]) -> list[str]:
    """Give Click's value options the documented bare-flag default."""

    normalized: list[str] = []
    for index, value in enumerate(args):
        if value not in {"--explain", "--explain-only"}:
            normalized.append(value)
            continue
        following = args[index + 1] if index + 1 < len(args) else None
        if following is None or following.startswith("-"):
            normalized.append(f"{value}=concise")
        else:
            normalized.append(value)
    return normalized


if __name__ == "__main__":
    sys.argv[1:] = _normalize_optional_explanation_args(sys.argv[1:])
    typer.run(main)
