# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import time
import tomllib
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from tests.test_session import drain_events, make_config, speech_end
from voice_muffin.commands.loader import load_pack_file
from voice_muffin.commands.matcher import CommandMatcher
from voice_muffin.commands.model import (
    ActionPlan,
    ActionPreconditions,
    OpSetMicState,
    OpSetShowMode,
    OpText,
    SetShowModeStep,
)
from voice_muffin.commands.plan_validation import (
    INVALID_SEMANTIC_PLAN,
    validate_action_plan,
)
from voice_muffin.commands.planner import build_plan
from voice_muffin.context.model import ShowMode, VoiceMuffinContext, WindowRef
from voice_muffin.context.state_store import (
    StateSnapshot,
    StateStore,
    UtteranceStateTransaction,
)
from voice_muffin.core.config import (
    SHOW_MAX_TARGETS_LIMIT,
    ShowConfig,
    load_config,
    locate_default_config,
)
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.recognition.model import (
    AdapterFinalResult,
    RecognizerProfile,
    completed_recognition_ticket,
)
from voice_muffin.recognition.streaming import StreamingRecognitionManager
from voice_muffin.runtime.events import (
    PlanExecuted,
    RuntimeEvent,
    ShowModeChanged,
    ShowTransitionRefused,
)
from voice_muffin.runtime.explanation import (
    ExplanationCollector,
    project_runtime_event,
)
from voice_muffin.runtime.session import CommandSession
from voice_muffin.runtime.show_controller import (
    ShowTransitionRequest,
    ShowTransitionResult,
    resolve_show_transition,
)

SHOW_PACK = Path("config/commands/core.grid_show.yaml")


def test_shipped_show_configuration_is_bounded_and_bom_free() -> None:
    config = load_config()
    with locate_default_config().open("rb") as handle:
        authored_show = tomllib.load(handle).get("show", {})

    assert config.show == ShowConfig(**authored_show)
    assert config.show.max_targets <= SHOW_MAX_TARGETS_LIMIT
    assert Path(config.show.badge_background_path).is_file()
    assert not locate_default_config().read_bytes().startswith(b"\xef\xbb\xbf")


def test_show_omitted_settings_use_fallbacks(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("", encoding="utf-8")

    assert load_config(path).show == ShowConfig()


def test_legacy_show_overlap_threshold_migrates_to_equal_axes(tmp_path: Path) -> None:
    path = tmp_path / "legacy-show.toml"
    path.write_text(
        "[show]\nbadge_overlap_threshold_px = 17\n",
        encoding="utf-8",
    )

    configured = load_config(path).show

    assert configured.badge_overlap_threshold_x_px == 17
    assert configured.badge_overlap_threshold_y_px == 17


def test_legacy_show_font_dip_migrates_to_source_pixel_size(tmp_path: Path) -> None:
    path = tmp_path / "legacy-show-font.toml"
    path.write_text("[show]\nbadge_font_dip = 24\n", encoding="utf-8")

    assert load_config(path).show.font_size_px == 24


def test_show_and_grid_share_the_source_pixel_size_contract(tmp_path: Path) -> None:
    path = tmp_path / "overlay-font-size.toml"
    path.write_text(
        "[show]\nfont_size_px = 24\n[grid]\nfont_size_px = 24\n",
        encoding="utf-8",
    )

    configured = load_config(path)

    assert configured.show.font_size_px == configured.grid.font_size_px == 24


@pytest.mark.parametrize(
    "path", (locate_default_config(), Path("config/benchmark-recording.toml")),
)
def test_sticky_refresh_delay_uses_authored_configuration(path: Path) -> None:
    with path.open("rb") as handle:
        authored_show = tomllib.load(handle)["show"]

    assert (
        load_config(path).show.sticky_refresh_delay_ms
        == authored_show["sticky_refresh_delay_ms"]
    )


def test_sticky_refresh_delay_allows_overrides(
    tmp_path: Path,
) -> None:
    path = tmp_path / "show-refresh-delay.toml"
    path.write_text("[show]\nsticky_refresh_delay_ms = 37\n", encoding="utf-8")

    assert load_config(path).show.sticky_refresh_delay_ms == 37


@pytest.mark.parametrize(
    "field",
    (
        "max_targets",
        "capture_timeout_ms",
        "background_discovery_grace_ms",
        "bulk_fetch_timeout_ms",
        "min_target_px",
        "sticky_refresh_delay_ms",
        "font_size_px",
        "badge_overlap_threshold_x_px",
        "badge_overlap_threshold_y_px",
    ),
)
def test_show_configuration_rejects_booleans_and_nonpositive_integers(
    field: str,
) -> None:
    with pytest.raises(TypeError, match=rf"show\.{field} must be an integer"):
        ShowConfig(**{field: True})
    with pytest.raises(ValueError, match=rf"show\.{field} must be positive"):
        ShowConfig(**{field: 0})


def test_show_configuration_rejects_invalid_enabled_and_target_bound() -> None:
    with pytest.raises(TypeError, match="show.enabled must be a boolean"):
        ShowConfig(enabled=cast(Any, 1))
    with pytest.raises(TypeError, match="show.verify_targets must be a boolean"):
        ShowConfig(verify_targets=cast(Any, 0))
    with pytest.raises(ValueError, match="reviewed maximum"):
        ShowConfig(max_targets=SHOW_MAX_TARGETS_LIMIT + 1)


def test_show_configuration_rejects_invalid_badge_skin_settings() -> None:
    with pytest.raises(ValueError, match="badge_background_path"):
        ShowConfig(badge_background_path="  ")
    with pytest.raises(TypeError, match="x/y coordinate"):
        ShowConfig(badge_hotspot=cast(Any, (1,)))
    with pytest.raises(TypeError, match="coordinates must be integers"):
        ShowConfig(badge_hotspot=cast(Any, (True, 2)))
    with pytest.raises(ValueError, match="coordinates must be non-negative"):
        ShowConfig(badge_hotspot=(-1, 2))


def test_config_loader_rejects_an_unknown_root_section(tmp_path: Path) -> None:
    path = tmp_path / "unknown.toml"
    path.write_text("[unknown_show]\nenabled = true\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown top-level config key"):
        load_config(path)


def test_context_and_state_store_publish_show_mode_with_one_root_epoch() -> None:
    initial_context = VoiceMuffinContext(
        prior_utterance="prior",
        prior_command="command",
        recent_actions=("history",),
    )
    store = StateStore(initial_state=StateSnapshot(voice_muffin=initial_context))
    transaction = UtteranceStateTransaction(
        state_transaction_id="show-control:transition",
        utterance_id="show-control:transition",
        program_identity=None,
        configuration_generation=None,
    )

    receipt = store.commit_utterance_result(
        transaction=transaction,
        prior_utterance="prior",
        prior_command="command",
        show_mode="sticky",
    )

    assert receipt.committed
    assert receipt.previous_epoch == 0
    assert receipt.resulting_epoch == 1
    state = store.snapshot()
    assert state.voice_muffin.show_mode == "sticky"
    assert state.voice_muffin.prior_utterance == "prior"
    assert state.voice_muffin.prior_command == "command"
    assert state.voice_muffin.recent_actions == ("history",)
    assert state.voice_muffin.recognition_strategy == "mixed"
    assert state.voice_muffin.mic_state == "awake"


def test_context_rejects_an_unsupported_show_mode_without_widening_recognition() -> None:
    with pytest.raises(ValueError, match="unsupported Show mode"):
        VoiceMuffinContext(show_mode=cast(ShowMode, "mixed"))
    with pytest.raises(ValueError, match="single supported value"):
        VoiceMuffinContext(recognition_strategy=cast(Any, "show"))


def test_show_command_pack_loads_and_plans_exactly_one_internal_operation() -> None:
    loaded = load_pack_file(SHOW_PACK)
    assert not loaded.has_errors
    specs = {spec.id: spec for spec in loaded.specs}
    expected = {
        "show": ("show.mode.transient", "transient"),
        "show on": ("show.mode.sticky", "sticky"),
        "show off": ("show.mode.off", "off"),
    }
    matcher = CommandMatcher(loaded.specs)

    for spoken, (command_id, mode) in expected.items():
        matches = matcher.match(spoken)
        assert [match.command_id for match in matches] == [command_id]
        spec = specs[command_id]
        assert spec.listens_when == "awake"
        assert spec.composition.sequence_policy == "single_only"
        assert not spec.window_precondition
        assert spec.steps == (SetShowModeStep(cast(ShowMode, mode)),)
        plan = build_plan(matches[0], spec, f"utterance:{mode}")
        assert plan.ops == (OpSetShowMode(cast(ShowMode, mode)),)
        assert plan.preconditions == ActionPreconditions()
        assert validate_action_plan(plan) is None

    assert specs["show.mode.sticky"].priority > specs["show.mode.transient"].priority
    assert specs["show.mode.off"].priority > specs["show.mode.transient"].priority


def test_loader_rejects_show_combined_with_another_action(tmp_path: Path) -> None:
    pack = tmp_path / "invalid-show.yaml"
    pack.write_text(
        """\
schema_version: 1
category:
  id: test_1
  label: Test 1
commands:
  invalid.show:
    spoken: ["invalid show"]
    window_precondition: false
    do: [{set_show_mode: sticky}, {set_mic_state: asleep}]
""",
        encoding="utf-8",
    )

    result = load_pack_file(pack)

    assert result.has_errors
    assert "set_show_mode must be the only step" in "\n".join(
        diagnostic.message for diagnostic in result.diagnostics
    )


@pytest.mark.parametrize(
    "ops,preconditions",
    (
        (
            (OpSetShowMode("sticky"), OpSetMicState("asleep")),
            ActionPreconditions(),
        ),
        ((OpSetShowMode("sticky"), OpText("x")), ActionPreconditions()),
        (
            (OpSetShowMode("sticky"),),
            ActionPreconditions(expected_active_window=WindowRef("test", "window")),
        ),
    ),
)
def test_show_plan_validation_rejects_mixed_or_preconditioned_plans(
    ops: tuple[object, ...],
    preconditions: ActionPreconditions,
) -> None:
    plan = ActionPlan(
        "invalid-show",
        cast(Any, ops),
        "utterance",
        "low",
        preconditions=preconditions,
    )

    assert validate_action_plan(plan) == INVALID_SEMANTIC_PLAN


@pytest.mark.parametrize(
    (
        "current",
        "lifecycle",
        "requested",
        "action",
        "mode",
        "reason",
        "refusal",
    ),
    (
        ("off", "off", "transient", "activate", "transient", "command", None),
        ("off", "off", "sticky", "activate", "sticky", "command", None),
        ("off", "off", "off", "deactivate", "off", "show_off", None),
        (
            "transient",
            "active",
            "transient",
            "deactivate",
            "off",
            "transient_unknown",
            None,
        ),
        (
            "transient",
            "active",
            "sticky",
            "promote",
            "sticky",
            "command",
            None,
        ),
        ("transient", "active", "off", "deactivate", "off", "show_off", None),
        (
            "sticky",
            "active",
            "transient",
            "deactivate",
            "off",
            "command",
            None,
        ),
        ("sticky", "active", "sticky", "refresh", "sticky", "command", None),
        ("sticky", "active", "off", "deactivate", "off", "show_off", None),
        ("off", "arming", "transient", "refuse", None, None, "transition_busy"),
        ("off", "arming", "sticky", "refuse", None, None, "transition_busy"),
        ("off", "arming", "off", "cancel", "off", "show_off", None),
        (
            "sticky",
            "refreshing",
            "transient",
            "refuse",
            None,
            None,
            "transition_busy",
        ),
        (
            "sticky",
            "refreshing",
            "sticky",
            "refuse",
            None,
            None,
            "transition_busy",
        ),
        ("sticky", "refreshing", "off", "cancel", "off", "show_off", None),
        (
            "sticky",
            "stopping",
            "transient",
            "refuse",
            None,
            None,
            "transition_busy",
        ),
        (
            "sticky",
            "stopping",
            "sticky",
            "refuse",
            None,
            None,
            "transition_busy",
        ),
        ("sticky", "stopping", "off", "continue_cleanup", None, None, None),
    ),
)
def test_settled_show_reentry_matrix(
    current: ShowMode,
    lifecycle: Any,
    requested: ShowMode,
    action: str,
    mode: ShowMode | None,
    reason: str | None,
    refusal: str | None,
) -> None:
    decision = resolve_show_transition(
        current,
        requested,
        lifecycle=lifecycle,
    )

    assert decision.action == action
    assert decision.mode == mode
    assert decision.reason == reason
    assert decision.refusal_reason == refusal


@pytest.mark.parametrize("spoken", ("show", "show on"))
def test_unavailable_session_refuses_activation_with_zero_effects(spoken: str) -> None:
    loaded = load_pack_file(SHOW_PACK)
    backend = DryRunBackend()
    diagnostics: list[RuntimeEvent] = []
    session = CommandSession(
        make_config(),
        loaded.specs,
        backend,
        diagnostic_event_sink=diagnostics.append,
    )
    event = speech_end(f"unavailable:{spoken}")

    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, spoken),
    )

    events = drain_events(session)
    refusal = _one(events, ShowTransitionRefused)
    executed = _one(events, PlanExecuted)
    assert outcome.status == "unsupported"
    assert outcome.details == "show_unavailable"
    assert refusal.utterance_id == event.utterance_id
    assert refusal.requested == ("transient" if spoken == "show" else "sticky")
    assert refusal.reason == "show_unavailable"
    assert refusal.transition_id
    assert _one(diagnostics, ShowTransitionRefused) == refusal
    assert "reason=show_unavailable" in _format_event(refusal)
    assert executed.platform_ops_total == 0
    assert executed.platform_ops_executed == 0
    assert backend.ops == []
    assert backend.plans == []
    assert session.show_mode == "off"
    assert session.show_mode_epoch == 0


def test_disabled_session_reports_show_disabled_before_controller_work() -> None:
    loaded = load_pack_file(SHOW_PACK)
    config = replace(make_config(), show=ShowConfig(enabled=False))
    session = CommandSession(config, loaded.specs, DryRunBackend())
    event = speech_end("disabled-show")

    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, "show"),
    )

    refusal = _one(drain_events(session), ShowTransitionRefused)
    assert outcome.status == "unsupported"
    assert refusal.reason == "show_disabled"
    assert session.show_mode == "off"
    assert session.show_mode_epoch == 0


def test_explicit_off_and_sticky_refresh_each_advance_mode_epoch_once() -> None:
    loaded = load_pack_file(SHOW_PACK)
    controller = _AcceptingShowController()
    backend = DryRunBackend()
    session = CommandSession(
        make_config(),
        loaded.specs,
        backend,
        show_controller=controller,
    )

    first_off = _process(session, "show off", "off-one")
    second_off = _process(session, "show off", "off-two")
    first_sticky = _process(session, "show on", "sticky-one")
    refreshed = _process(session, "show on", "sticky-two")

    assert (first_off.previous, first_off.mode, first_off.mode_epoch) == (
        "off",
        "off",
        1,
    )
    assert (second_off.previous, second_off.mode, second_off.mode_epoch) == (
        "off",
        "off",
        2,
    )
    assert (first_sticky.previous, first_sticky.mode, first_sticky.mode_epoch) == (
        "off",
        "sticky",
        3,
    )
    assert (refreshed.previous, refreshed.mode, refreshed.mode_epoch) == (
        "sticky",
        "sticky",
        4,
    )
    assert len(
        {
            first_off.transition_id,
            second_off.transition_id,
            first_sticky.transition_id,
            refreshed.transition_id,
        }
    ) == 4
    assert session.show_mode == "sticky"
    assert session.show_mode_epoch == 4
    assert backend.ops == []
    assert backend.plans == []


def test_worker_show_control_uses_synthetic_transaction_and_skips_explanation() -> None:
    source = _IdleSource()
    recognizer = _IdleRecognizer()
    manager = StreamingRecognitionManager(
        recognizer,
        RecognizerProfile(source="general"),
    )
    initial = VoiceMuffinContext(
        prior_utterance="retained utterance",
        prior_command="retained command",
        recent_actions=("retained action",),
    )
    store = StateStore(initial_state=StateSnapshot(voice_muffin=initial))
    session = CommandSession(
        make_config(),
        (),
        DryRunBackend(),
        audio_source=source,
        recognition_manager=manager,
        state_store=store,
    )

    session.start()
    try:
        transition_id = session.request_show_transition("off", reason="escape")
        assert transition_id is not None
        event = _wait_for_event(session, ShowModeChanged)
    finally:
        session.stop()

    assert event.transition_id == transition_id
    assert event.utterance_id is None
    assert event.previous == event.mode == "off"
    assert event.reason == "escape"
    assert event.mode_epoch == 1
    state = store.snapshot()
    assert state.voice_muffin_state_epoch == 1
    assert state.voice_muffin.prior_utterance == "retained utterance"
    assert state.voice_muffin.prior_command == "retained command"
    assert state.voice_muffin.recent_actions == ("retained action",)
    synthetic_receipt = store.receipt_for(f"show-control:{transition_id}")
    assert synthetic_receipt is not None and synthetic_receipt.committed
    assert session.explanation_collector.diagnostics().projection_errors == 0
    assert session.explanation_collector.diagnostics().empty_utterance_id_drops == 0


def test_show_events_validate_identity_and_project_typed_evidence() -> None:
    changed = ShowModeChanged(
        "transition",
        "utterance",
        "off",
        "sticky",
        "command",
        1,
    )
    refused = ShowTransitionRefused(
        "refusal",
        None,
        "transient",
        "show_unavailable",
    )

    changed_entry = project_runtime_event(changed)[0]
    refused_entry = project_runtime_event(refused)[0]
    assert changed_entry.code == "state.show_mode_changed"
    assert changed_entry.field("transition_id") == "transition"
    assert changed_entry.field("mode_epoch") == "1"
    assert refused_entry.code == "state.show_transition_refused"
    assert refused_entry.reason == "show_unavailable"

    collector = ExplanationCollector()
    assert not collector.submit(refused)
    diagnostics = collector.diagnostics()
    assert diagnostics.projection_errors == 0
    assert diagnostics.empty_utterance_id_drops == 1

    with pytest.raises(ValueError, match="transition id"):
        ShowModeChanged("", "utterance", "off", "sticky", "command", 1)
    with pytest.raises(ValueError, match="utterance id"):
        ShowTransitionRefused("transition", "", "sticky", "show_unavailable")
    with pytest.raises(ValueError, match="mode epoch"):
        ShowModeChanged("transition", None, "off", "off", "show_off", 0)


class _AcceptingShowController:
    def __init__(self) -> None:
        self.requests: list[ShowTransitionRequest] = []

    def request_transition(
        self,
        request: ShowTransitionRequest,
    ) -> ShowTransitionResult:
        self.requests.append(request)
        decision = resolve_show_transition(
            request.current_mode,
            request.requested,
            lifecycle=request.lifecycle,
            cause=request.cause,
        )
        if decision.action == "refuse":
            assert decision.refusal_reason is not None
            return ShowTransitionResult.refused(decision.refusal_reason)
        if decision.action == "continue_cleanup":
            return ShowTransitionResult.silent()
        assert decision.mode is not None
        assert decision.reason is not None
        return ShowTransitionResult.changed(decision.mode, decision.reason)


class _IdleSource:
    def __init__(self) -> None:
        self._events: queue.Queue[None] = queue.Queue()

    def start(self) -> None:
        return

    def stop(self) -> None:
        self._events.put(None)

    def __iter__(self) -> Iterator[Any]:
        self._events.get()
        return
        yield  # pragma: no cover - keeps this a generator for the protocol.


class _IdleRecognizer:
    def start_utterance(self, profile: RecognizerProfile) -> None:
        del profile

    def accept_audio(self, pcm: bytes) -> None:
        del pcm

    def finish_utterance(self) -> AdapterFinalResult:
        return AdapterFinalResult("no_result")

    def abort_utterance(self) -> None:
        return

    def close(self) -> None:
        return


def _process(
    session: CommandSession,
    spoken: str,
    utterance_id: str,
) -> ShowModeChanged:
    event = speech_end(utterance_id)
    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, spoken),
    )
    events = drain_events(session)
    assert outcome.status == "success"
    return _one(events, ShowModeChanged)


def _wait_for_event(
    session: CommandSession,
    event_type: type[Any],
    *,
    timeout: float = 2.0,
) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            event = session.events.get(timeout=min(0.05, deadline - time.monotonic()))
        except queue.Empty:
            continue
        if isinstance(event, event_type):
            return event
    raise AssertionError(f"timed out waiting for {event_type.__name__}")


def _one(events: list[RuntimeEvent], event_type: type[Any]) -> Any:
    selected = [event for event in events if isinstance(event, event_type)]
    assert len(selected) == 1
    return selected[0]
