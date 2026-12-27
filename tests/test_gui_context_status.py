# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M122: the presenter owns the home Context card state and its freshness."""

from __future__ import annotations

from dataclasses import replace

import pytest

from voice_muffin.context.model import ContextHint
from voice_muffin.gui.presenter import (
    BootstrapStageMsg,
    Presenter,
    RuntimeEventMsg,
    SessionDisplayInfo,
    SessionReadyMsg,
    SessionStoppedMsg,
)
from voice_muffin.gui.tray import TrayPresentation, TrayState
from voice_muffin.runtime.bootstrap import BootstrapProgress
from voice_muffin.runtime.context_status import (
    ContextStatus,
    StatusSource,
    tray_dot_state,
)
from voice_muffin.runtime.events import ContextStatusChanged


def _status(**changes: object) -> ContextStatus:
    base = ContextStatus(
        target="ok",
        target_reason="reliable",
        text="document",
        text_reason="document_complete",
        continuity="none",
        continuity_reason="no_chain",
        environment_generation=4,
        is_password=False,
        captured_left_context=True,
    )
    return replace(base, **changes)  # type: ignore[arg-type]


def _event(
    status: ContextStatus | None = None,
    *,
    source: StatusSource = "endpoint",
    captured_monotonic: float | None = 100.0,
    utterance_id: str = "u1",
    hints: tuple[ContextHint, ...] = (),
) -> ContextStatusChanged:
    return ContextStatusChanged(
        utterance_id=utterance_id,
        source=source,
        status=_status() if status is None else status,
        snapshot_id="snap-1",
        captured_monotonic=captured_monotonic,
        capture_duration_ms=12.5,
        app_name="notepad",
        window_title="Untitled - Notepad",
        focus_role="document",
        hints=hints,
    )


def _display(**changes: object) -> SessionDisplayInfo:
    base = SessionDisplayInfo(
        recognition_sources=("general",),
        bias_vocabulary="command_plus_context",
        mixed_text_mode="live",
        quality_status="vosk",
    )
    return replace(base, **changes)  # type: ignore[arg-type]


def _running(clock: list[float], **display_changes: object) -> Presenter:
    presenter = Presenter(clock=lambda: clock[0])
    assert presenter.begin_loading()
    presenter.apply(BootstrapStageMsg(BootstrapProgress("model", "completed", "ok")))
    presenter.apply(SessionReadyMsg(_display(**display_changes)))
    assert presenter.start_intent()
    presenter.apply(SessionReadyMsg(_display(**display_changes)))
    assert presenter.state.phase == "running"
    return presenter


def test_context_status_event_projects_the_card_and_activity_line() -> None:
    clock = [100.0]
    presenter = _running(clock)

    presenter.apply(
        RuntimeEventMsg(_event(hints=(ContextHint(id="docs_braille_off_or_empty"),)))
    )

    view = presenter.state.context_status
    assert view is not None
    # Card rows are prose; the codes stay on the activity line below.
    assert view.target_text == "Yes"
    assert view.text_text == "Complete document"
    assert view.source_text == "last utterance, 0 s ago"
    assert view.hint_text == "Google Docs document text is unavailable; turn on braille support for best support"
    assert view.insertion_mode_line == "Smart, left boundary from captured text"
    assert view.selection_line == "Anywhere in the document"
    assert (view.continuity, view.continuity_reason) == ("none", "no_chain")
    assert view.environment_generation == 4
    assert not view.stale
    assert view.freshness == "sampling_off"
    assert presenter.state.activity[-1] == (
        "context_status source=endpoint target=ok/reliable "
        "text=document/document_complete continuity=none/no_chain "
        "app=notepad utterance_id='u1'"
    )
    assert view.dot == "smart_select"
    assert presenter.state.tray_presentation == TrayPresentation(
        TrayState.AWAKE, dot="smart_select"
    )


@pytest.mark.parametrize(
    ("status", "target_text", "text_text", "insertion_mode"),
    [
        (
            _status(target="noneditable", target_reason="known_noneditable"),
            "No: the focused control reports it is read-only",
            "Complete document",
            "Refused: the target is not editable",
        ),
        (
            _status(
                target="unknown_editability",
                target_reason="insufficient",
                text="near_caret",
                text_reason="surrounding_contiguous",
                is_password=True,
            ),
            (
                "Unknown: the focused control did not report whether it is editable, "
                "password field"
            ),
            "Near the caret",
            "Smart, left boundary from captured text (editability unknown)",
        ),
        (
            _status(
                target="no_target",
                target_reason="focus_owner_unavailable",
                text="unknown",
                text_reason="text_group_not_obtained",
                captured_left_context=False,
            ),
            "No target: the focused control's window could not be resolved",
            "Unknown: the text capture group was not obtained",
            (
                "Unavailable: no reliable target, the focused control's window "
                "could not be resolved"
            ),
        ),
        (
            _status(
                target="no_target",
                target_reason="not_sampled_yet",
                text="unknown",
                text_reason="not_sampled_yet",
                captured_left_context=False,
            ),
            "TBD: not sampled yet",
            "TBD: not sampled yet",
            "TBD: not sampled yet, the window changed",
        ),
        (
            _status(
                text="none",
                text_reason="before_truncated",
                continuity="live",
                continuity_reason="chain_valid",
                captured_left_context=False,
            ),
            "Yes",
            "None: the text before the caret was truncated",
            "Smart, left boundary from the last dictation",
        ),
    ],
)
def test_card_wording_follows_every_axis_value(
    status: ContextStatus,
    target_text: str,
    text_text: str,
    insertion_mode: str,
) -> None:
    presenter = _running([100.0])
    presenter.apply(RuntimeEventMsg(_event(status)))

    view = presenter.state.context_status
    assert view is not None
    assert view.target_text == target_text
    assert view.text_text == text_text
    assert view.insertion_mode_line == insertion_mode
    assert presenter.state.tray_presentation == TrayPresentation(
        TrayState.AWAKE,
        target_blocked=status.target == "noneditable",
        dot=tray_dot_state(status),
    )


def test_tick_marks_the_status_stale_after_the_configured_delay() -> None:
    clock = [100.0]
    presenter = _running(clock, context_status_stale_after_s=5)
    presenter.apply(RuntimeEventMsg(_event(captured_monotonic=100.0)))

    assert not presenter.tick()
    clock[0] = 100.4
    assert not presenter.tick()
    clock[0] = 101.0
    assert presenter.tick()
    view = presenter.state.context_status
    assert view is not None
    assert view.age_s == 1
    assert not view.stale
    assert view.source_text == "last utterance, 1 s ago"

    clock[0] = 105.0
    assert presenter.tick()
    assert presenter.state.context_status is not None
    assert not presenter.state.context_status.stale
    clock[0] = 105.5
    assert presenter.tick()
    view = presenter.state.context_status
    assert view is not None
    assert view.stale
    assert view.freshness == "stale"
    assert view.source_text == "last utterance (stale, 5 s ago)"
    assert presenter.state.tray_presentation == TrayPresentation(
        TrayState.AWAKE, dot="smart_select", stale=True
    )
    assert not presenter.tick()

    # New evidence returns to fresh without waiting for the next tick.
    presenter.apply(RuntimeEventMsg(_event(captured_monotonic=105.5)))
    view = presenter.state.context_status
    assert view is not None
    assert not view.stale
    assert view.age_s == 0


def test_continuity_notice_keeps_the_evidence_age_and_flips_only_continuity() -> None:
    clock = [100.0]
    presenter = _running(clock)
    presenter.apply(RuntimeEventMsg(_event(captured_monotonic=100.0)))
    clock[0] = 103.0

    presenter.apply(
        RuntimeEventMsg(
            _event(
                _status(
                    continuity="live",
                    continuity_reason="chain_valid",
                    captured_left_context=False,
                ),
                source="continuity",
                captured_monotonic=100.0,
                utterance_id="",
            )
        )
    )

    view = presenter.state.context_status
    assert view is not None
    assert view.source == "continuity"
    assert (view.continuity, view.continuity_reason) == ("live", "chain_valid")
    assert view.source_text == "continuity update, 3 s ago"
    assert view.age_s == 3
    assert view.insertion_mode_line == "Smart, left boundary from the last dictation"


def test_generation_notice_marks_stale_without_changing_axes() -> None:
    clock = [100.0]
    presenter = _running(clock)
    presenter.apply(RuntimeEventMsg(_event()))
    before = presenter.state.context_status
    assert before is not None

    presenter.apply(
        RuntimeEventMsg(
            _event(
                _status(target="noneditable", target_reason="known_noneditable"),
                source="generation",
                utterance_id="",
            )
        )
    )

    view = presenter.state.context_status
    assert view is not None
    assert view.stale
    assert view.generation_advanced
    assert view.target_text == before.target_text
    assert view.source == "endpoint"
    assert presenter.state.tray_presentation == TrayPresentation(
        TrayState.AWAKE, dot="smart_select", stale=True
    )

    presenter.apply(RuntimeEventMsg(_event(source="execution_observation")))
    view = presenter.state.context_status
    assert view is not None
    assert not view.stale
    assert view.source == "execution_observation"


def test_sampling_disables_age_staleness_and_reports_fresh() -> None:
    clock = [100.0]
    presenter = _running(clock, context_status_stale_after_s=1, context_status_sampling=True)
    presenter.apply(RuntimeEventMsg(_event()))
    clock[0] = 200.0

    assert presenter.tick()
    view = presenter.state.context_status
    assert view is not None
    assert not view.stale
    assert view.freshness == "fresh"
    assert view.age_s == 100


def test_missing_capture_time_counts_from_receipt() -> None:
    clock = [50.0]
    presenter = _running(clock)
    presenter.apply(RuntimeEventMsg(_event(captured_monotonic=None)))
    clock[0] = 52.2

    assert presenter.tick()
    view = presenter.state.context_status
    assert view is not None
    assert view.age_s == 2


def test_session_stop_and_reload_clear_the_status() -> None:
    presenter = _running([100.0])
    presenter.apply(RuntimeEventMsg(_event()))
    assert presenter.state.context_status is not None

    assert presenter.stop_intent()
    presenter.apply(SessionStoppedMsg("Session stopped."))

    assert presenter.state.context_status is None
    assert presenter.state.tray_presentation == TrayPresentation(TrayState.OFF)
    assert not presenter.tick()

    presenter = _running([100.0])
    presenter.apply(RuntimeEventMsg(_event()))
    assert presenter.quality_model_reload_intent("whisper-small")
    assert presenter.state.context_status is None


def test_status_before_session_ready_uses_the_shipped_stale_default() -> None:
    clock = [0.0]
    presenter = Presenter(clock=lambda: clock[0])
    presenter.apply(RuntimeEventMsg(_event(captured_monotonic=0.0)))
    default = presenter.state.context_status_stale_after_s

    clock[0] = default
    assert presenter.tick()
    assert presenter.state.context_status is not None
    assert not presenter.state.context_status.stale
    clock[0] = default + 0.5
    assert presenter.tick()
    assert presenter.state.context_status.stale


def test_a_warning_on_the_card_carries_its_applications_note() -> None:
    clock = [100.0]
    presenter = _running(clock)
    warning = ContextHint(
        id="docs_braille_off_or_empty", application_id="google_docs",
        application_label="Google Docs", application_note="Turn on braille support.",
    )
    info = ContextHint(
        id="gridcell_fresh_entry", severity="info", application_id="google_sheets",
        application_label="Google Sheets",
    )

    presenter.apply(RuntimeEventMsg(_event(hints=(warning, info))))

    view = presenter.state.context_status
    assert view is not None
    assert view.hint_text == (
        "Google Docs document text is unavailable; turn on braille support for best "
        "support (Note: Turn on braille support.); "
        "Google Sheets: Text entry will replace the focused cell"
    )
