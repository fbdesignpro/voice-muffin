# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

from voice_muffin.audio.spans import SampleSpan
from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.model import (
    ActionPlan,
    CommandSpec,
    OpSelectText,
    ResolvedTextTarget,
)
from voice_muffin.commands.slots import SlotResolutionFailure, TextSlotResolver
from voice_muffin.context.model import (
    CapabilityReport,
    ContextSnapshot,
    SelectionContext,
    SurroundingTextContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.core.config import (
    AppConfig,
    AudioConfig,
    DebugConfig,
    EndpointingConfig,
)
from voice_muffin.core.events import (
    AudioChunk,
    AudioFormat,
    SpeechEnd,
    SpeechFrame,
    SpeechStart,
)
from voice_muffin.platform.base import (
    EffectEvidence,
    ExecutionResult,
    PlatformContextSnapshot,
)
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.recognition.model import (
    CandidateTiming,
    RecognitionTicket,
    RecognizerProfile,
    TimedWord,
    completed_recognition_ticket,
    successful_recognition_outcome,
)
from voice_muffin.recognition.quality import (
    QualityAdapterResult,
    QualityProviderInfo,
    QualityPurpose,
)
from voice_muffin.recognition.quality_manager import QualityRecognitionManager
from voice_muffin.runtime.events import (
    CommandMatched,
    CommandProgramResolved,
    CommandRejected,
    PlanExecuted,
    PlanOutcome,
    QualityRecognitionResolved,
    RuntimeEvent,
)
from voice_muffin.runtime.session import CommandSession

ACTIVE_REF = WindowRef("dryrun", "active-window")


def test_session_resolves_general_fallback_once_and_preserves_typed_evidence() -> None:
    counting = _CountingTextResolver()
    backend = _EvidenceDryRun(platform_context=_platform_context("left target right"))
    session = CommandSession(
        _config(),
        (_active_selection_spec(),),
        backend,
        context_slot_resolver=counting,
    )
    event = _speech_end("fallback")

    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, "select target"),
    )

    assert outcome.status == "success"
    assert outcome.total_ops == 1
    assert outcome.executed_ops == 1
    assert outcome.effect_evidence is EffectEvidence.VERIFIED
    assert counting.calls == [("target",)]
    assert len(backend.plans) == 1
    assert len(backend.plans[0].ops) == 1
    assert isinstance(backend.plans[0].ops[0], OpSelectText)
    assert backend.plans[0].preconditions.expected_active_window == ACTIVE_REF
    executed = next(
        value for value in _drain(session) if isinstance(value, PlanExecuted)
    )
    assert executed.effect_evidence is EffectEvidence.VERIFIED
    state = session.state_store.snapshot().voice_muffin
    assert state.prior_utterance.utterance_id == outcome.utterance_id
    assert state.prior_utterance.status == outcome.status
    assert state.prior_utterance.text == ""
    assert state.prior_utterance.text_length == len(outcome.text)
    assert state.prior_command.total_ops == 1
    assert state.prior_command.executed_ops == 1
    assert state.prior_command.effect_evidence is EffectEvidence.VERIFIED
    history = state.recent_actions
    assert len(history) == 1
    assert isinstance(history[0], PlanOutcome)
    assert history[0].effect_evidence is EffectEvidence.VERIFIED


def test_session_final_phrase_failure_is_structured_and_never_calls_backend() -> None:
    counting = _CountingTextResolver()
    backend = DryRunBackend(platform_context=_platform_context("left fallback right"))
    diagnostic_events: list[RuntimeEvent] = []
    session = CommandSession(
        _config(),
        (_active_selection_spec(),),
        backend,
        context_slot_resolver=counting,
        diagnostic_event_sink=diagnostic_events.append,
    )
    event = _speech_end("missing")

    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, "select missing"),
    )
    events = _drain(session)

    assert outcome.status == "rejected"
    assert counting.calls == [("missing",)]
    assert backend.plans == []
    rejected = next(value for value in events if isinstance(value, CommandRejected))
    debug_rejected = next(
        value
        for value in diagnostic_events
        if isinstance(value, CommandRejected)
    )
    assert rejected.reason == "text_not_found"
    assert rejected.details == "text was not found in captured context"
    assert rejected.command_id == "edit.select_text"
    assert rejected.rejected_slot_name == "phrase"
    assert rejected.rejected_slot_value == debug_rejected.rejected_slot_value
    assert rejected.rejected_slot_value_length == len("missing")
    assert debug_rejected.rejected_slot_value == "missing"
    assert debug_rejected.details == "text was not found in captured context"


def test_session_resolves_only_the_timely_quality_phrase() -> None:
    event = _timed_speech_end("quality-target")
    manager, provider = _quality_manager(
        event,
        QualityAdapterResult("success", "quality target"),
    )
    counting = _CountingTextResolver()
    backend = DryRunBackend(
        platform_context=_platform_context("left fallback and quality target right")
    )
    session = CommandSession(
        _config(),
        (_active_selection_spec(),),
        backend,
        context_slot_resolver=counting,
        quality_manager=manager,
    )

    outcome = session.process_speech_end(
        event,
        _timed_ticket(event, "select fallback"),
    )
    events = _drain(session)

    assert outcome.status == "success"
    assert counting.calls == [("quality", "target")]
    assert len(backend.plans) == 1
    op = backend.plans[0].ops[0]
    assert isinstance(op, OpSelectText)
    assert op.target.text == "quality target"
    quality = [
        value for value in events if isinstance(value, QualityRecognitionResolved)
    ]
    assert [(value.purpose, value.use) for value in quality] == [
        ("whole_utterance", "discarded_because_payload"),
        ("explicit_payload", "timely_quality_payload"),
    ]
    program = next(
        value for value in events if isinstance(value, CommandProgramResolved)
    )
    matched = next(value for value in events if isinstance(value, CommandMatched))
    assert program.candidate_id == f"{event.utterance_id}:general:top"
    assert program.payload_boundary_status == "validated"
    program_target = program.steps[0].slot_values["phrase"]
    matched_target = matched.slot_values["phrase"]
    assert program_target["kind"] == "resolved_text_target"
    assert matched_target["kind"] == "resolved_text_target"
    assert program_target["target_text_length"] == len("quality target")
    assert matched_target["target_text_length"] == len("quality target")
    assert program_target["target_text"] == "quality target"
    assert matched_target["target_text"] == "quality target"
    assert [purpose for _, purpose, _ in provider.starts] == [
        "whole_utterance",
        "explicit_payload",
    ]
    assert manager.stop(time.monotonic() + 1)


def test_missing_timely_quality_phrase_never_retries_general_fallback() -> None:
    event = _timed_speech_end("quality-missing")
    manager, _ = _quality_manager(
        event,
        QualityAdapterResult("success", "missing quality phrase"),
    )
    counting = _CountingTextResolver()
    backend = DryRunBackend(platform_context=_platform_context("left fallback right"))
    diagnostic_events: list[RuntimeEvent] = []
    session = CommandSession(
        _config(),
        (_active_selection_spec(),),
        backend,
        context_slot_resolver=counting,
        quality_manager=manager,
        diagnostic_event_sink=diagnostic_events.append,
    )

    outcome = session.process_speech_end(
        event,
        _timed_ticket(event, "select fallback"),
    )
    events = _drain(session)

    assert outcome.status == "rejected"
    assert counting.calls == [("missing", "quality", "phrase")]
    assert backend.plans == []
    quality = [
        value for value in events if isinstance(value, QualityRecognitionResolved)
    ]
    assert quality[-1].use == "timely_quality_payload"
    rejected = next(value for value in events if isinstance(value, CommandRejected))
    debug_rejected = next(
        value
        for value in diagnostic_events
        if isinstance(value, CommandRejected)
    )
    assert rejected.reason == "text_not_found"
    assert rejected.details == "text was not found in captured context"
    assert rejected.command_id == "edit.select_text"
    assert rejected.rejected_slot_name == "phrase"
    assert rejected.rejected_slot_value == debug_rejected.rejected_slot_value
    assert rejected.rejected_slot_value_length == len("missing quality phrase")
    assert debug_rejected.rejected_slot_value == "missing quality phrase"
    assert manager.stop(time.monotonic() + 1)


class _CountingTextResolver:
    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []
        self.delegate = TextSlotResolver()

    def resolve(
        self,
        tokens: tuple[str, ...],
        snapshot: ContextSnapshot,
    ) -> ResolvedTextTarget | SlotResolutionFailure:
        self.calls.append(tokens)
        return self.delegate.resolve(tokens, snapshot)


class _EvidenceDryRun(DryRunBackend):
    def execute(
        self,
        plan: ActionPlan,
        cancel: threading.Event | None = None,
    ) -> ExecutionResult:
        result = super().execute(plan, cancel)
        return replace(result, effect_evidence=EffectEvidence.VERIFIED)


def _active_selection_spec() -> CommandSpec:
    loaded = load_command_packs(Path("config/commands"))
    spec = next(value for value in loaded.specs if value.id == "edit.select_text")
    assert spec.active
    assert spec.inactive_reason is None
    return spec


def _platform_context(text: str) -> PlatformContextSnapshot:
    info = WindowInfo(
        ACTIVE_REF,
        title="Editor",
        app_name="Code",
        is_active=True,
        is_visible=True,
    )
    return PlatformContextSnapshot(
        windows=WindowCatalog(active_window=ACTIVE_REF, windows=(info,)),
        selection=SelectionContext(text="", is_collapsed=True),
        surrounding_text=SurroundingTextContext(before=text, after=""),
        capabilities=CapabilityReport(
            can_list_windows=True,
            can_get_selection_text=True,
            can_get_surrounding_text=True,
        ),
    )


def _config() -> AppConfig:
    return AppConfig(
        audio=AudioConfig(),
        endpointing=EndpointingConfig(),
        debug=DebugConfig(),
    )


def _speech_end(utterance_id: str) -> SpeechEnd:
    now = time.monotonic()
    return SpeechEnd(
        utterance_id=utterance_id,
        started_at_monotonic=now,
        ended_at_monotonic=now + 0.1,
        pcm=b"\0" * 320,
        format=AudioFormat(16000, 1, 2),
        reason="end_silence",
    )


def _timed_speech_end(utterance_id: str) -> SpeechEnd:
    now = time.monotonic()
    return SpeechEnd(
        utterance_id=utterance_id,
        started_at_monotonic=now,
        ended_at_monotonic=now + 0.001,
        pcm=b"\0\0" * 1000,
        format=AudioFormat(16000, 1, 2),
        reason="end_silence",
    )


def _timed_ticket(event: SpeechEnd, text: str) -> RecognitionTicket:
    tokens = tuple(text.split())
    timing = CandidateTiming(
        event.utterance_id,
        "general",
        event.format.sample_rate,
        tuple(
            TimedWord(
                token,
                token.casefold(),
                SampleSpan(index * 300, index * 300 + 100),
            )
            for index, token in enumerate(tokens)
        ),
        True,
    )
    profile = RecognizerProfile()
    ticket = RecognitionTicket(event.utterance_id, (profile,))
    ticket.complete(
        successful_recognition_outcome(
            event.utterance_id,
            profile,
            text,
            timing=timing,
        )
    )
    return ticket


def _quality_manager(
    event: SpeechEnd,
    payload_result: QualityAdapterResult,
) -> tuple[QualityRecognitionManager, _RestartQualityProvider]:
    provider = _RestartQualityProvider(
        (
            QualityAdapterResult("success", "discarded whole utterance"),
            payload_result,
        )
    )
    manager = QualityRecognitionManager(provider, RecognizerProfile())
    manager.start()
    manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    assert manager.accept_frame(
        SpeechFrame(
            event.utterance_id,
            AudioChunk(event.pcm, event.format, event.started_at_monotonic, 0),
            True,
        )
    )
    manager.finalize_utterance(event)
    return manager, provider


def _drain(session: CommandSession) -> list[RuntimeEvent]:
    values: list[RuntimeEvent] = []
    while True:
        try:
            values.append(session.events.get_nowait())
        except queue.Empty:
            return values


class _RestartQualityProvider:
    def __init__(self, results: tuple[QualityAdapterResult, ...]) -> None:
        self.info = QualityProviderInfo(
            "m14a-test",
            "one-resident-model",
            "local",
            True,
            True,
            True,
            emits_cased_text=False,
        )
        self._results = deque(results)
        self.starts: list[tuple[str, QualityPurpose, int]] = []

    def start_session(
        self,
        *,
        utterance_id: str,
        purpose: QualityPurpose,
        profile: RecognizerProfile,
        origin_sample: int,
    ) -> _RestartQualitySession:
        del profile
        self.starts.append((utterance_id, purpose, origin_sample))
        return _RestartQualitySession(
            f"{utterance_id}:{purpose}",
            self._results.popleft(),
        )

    def close(self) -> None:
        pass


class _RestartQualitySession:
    def __init__(self, session_id: str, result: QualityAdapterResult) -> None:
        self.session_id = session_id
        self._result = result

    def accept_audio(self, pcm: bytes) -> None:
        del pcm

    def finish(self) -> QualityAdapterResult:
        return self._result

    def cancel(self) -> None:
        pass

    def close(self) -> None:
        pass
