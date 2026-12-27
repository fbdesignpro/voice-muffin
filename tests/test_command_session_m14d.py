# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.model import ActionPlan, OpMoveCaretToText
from voice_muffin.context.model import (
    CapabilityReport,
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
from voice_muffin.core.events import AudioFormat, SpeechEnd
from voice_muffin.platform.base import (
    EffectEvidence,
    ExecutionResult,
    PlatformContextSnapshot,
)
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.recognition.model import completed_recognition_ticket
from voice_muffin.runtime.events import PlanExecuted, PlanOutcome, RuntimeEvent
from voice_muffin.runtime.session import CommandSession

ACTIVE_REF = WindowRef("dryrun", "active-window")


@pytest.mark.parametrize(
    ("command_id", "utterance", "edge"),
    [
        ("edit.cursor_before_text", "cursor before target", "before"),
        ("edit.cursor_after_text", "cursor after target", "after"),
    ],
)
def test_session_executes_each_caret_edge_once_and_preserves_evidence(
    command_id: str,
    utterance: str,
    edge: str,
) -> None:
    loaded = load_command_packs(Path("config/commands"))
    spec = next(value for value in loaded.specs if value.id == command_id)
    backend = _EvidenceDryRun(
        platform_context=_platform_context("left target right")
    )
    session = CommandSession(_config(), (spec,), backend)
    event = _speech_end(edge)

    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, utterance),
    )

    assert outcome.status == "success"
    assert outcome.total_ops == 1
    assert outcome.executed_ops == 1
    assert outcome.effect_evidence is EffectEvidence.VERIFIED
    assert len(backend.plans) == 1
    assert len(backend.plans[0].ops) == 1
    op = backend.plans[0].ops[0]
    assert isinstance(op, OpMoveCaretToText)
    assert op.edge == edge
    assert op.target.text == "target"
    assert backend.plans[0].preconditions.expected_active_window == ACTIVE_REF
    executed = next(
        value for value in _drain(session) if isinstance(value, PlanExecuted)
    )
    assert executed.platform_ops_executed == executed.platform_ops_total == 1
    assert executed.effect_evidence is EffectEvidence.VERIFIED
    assert "operation=move_caret_to_text" in executed.details
    assert f"requested_edge={edge}" in executed.details
    state = session.state_store.snapshot().voice_muffin
    assert state.prior_utterance.utterance_id == outcome.utterance_id
    assert state.prior_utterance.text == ""
    assert state.prior_utterance.text_length == len(outcome.text)
    assert state.prior_command.total_ops == 1
    assert state.prior_command.executed_ops == 1
    assert state.prior_command.effect_evidence is EffectEvidence.VERIFIED
    history = state.recent_actions
    assert len(history) == 1
    assert isinstance(history[0], PlanOutcome)
    assert history[0].effect_evidence is EffectEvidence.VERIFIED
    assert history[0].details == "success"


class _EvidenceDryRun(DryRunBackend):
    def execute(
        self,
        plan: ActionPlan,
        cancel: threading.Event | None = None,
    ) -> ExecutionResult:
        result = super().execute(plan, cancel)
        return replace(result, effect_evidence=EffectEvidence.VERIFIED)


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
            can_move_caret_to_text=True,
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


def _drain(session: CommandSession) -> list[RuntimeEvent]:
    values: list[RuntimeEvent] = []
    while True:
        try:
            values.append(session.events.get_nowait())
        except queue.Empty:
            return values
