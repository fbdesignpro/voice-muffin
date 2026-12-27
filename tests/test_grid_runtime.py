# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, replace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from tests.test_explanation_m24 import _explanation_from_events
from tests.test_mic_control_m102 import _collect_until, _ControllableSource, _QueuedRecognizer
from tests.test_session import drain_events, make_config, speech_end
from tests.test_show_controller import _capture, _Enumerator, _Renderer
from tests.test_show_session import _modal_ticket
from voice_muffin.commands.loader import load_pack_file
from voice_muffin.commands.model import (
    OpKeyTap,
    OpMouseClick,
    OpMouseClickAt,
    OpMouseMoveAt,
    OpMouseWheel,
)
from voice_muffin.context.model import Rect
from voice_muffin.core.config import GridConfig, load_config_text
from voice_muffin.core.grid import GridDisplay
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.gui import log_card
from voice_muffin.gui.log_card import card_layout
from voice_muffin.gui.logs import build_gui_log_record, curate_log_card
from voice_muffin.platform.base import ExecutionResult
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.platform.grid import GridFrameCache, GridRenderer, GridStyle
from voice_muffin.recognition.grid import GridAction
from voice_muffin.recognition.model import (
    RecognitionTicket,
    RecognizerProfile,
    StreamingRecognitionOutcome,
    completed_recognition_ticket,
    failed_recognition_outcome,
    successful_recognition_outcome,
)
from voice_muffin.recognition.streaming import StreamingRecognitionManager
from voice_muffin.runtime.events import (
    CommandMatched,
    CommandProgramResolved,
    GridEvent,
    MicStateChanged,
    ShowModeChanged,
    ShowTargetsChanged,
    UtteranceRecognized,
)
from voice_muffin.runtime.grid_controller import GridController, GridShiftResult
from voice_muffin.runtime.session import CommandSession
from voice_muffin.runtime.show_controller import ShowController


class Bindings:
    def __init__(self):
        self.monitors = [GridDisplay("left", Rect(-1920, -100, 1920, 1080), 96),
                         GridDisplay("right", Rect(0, 0, 2560, 1440), 144)]
        self.foreground = "left"
        self.measures = self.rasters = self.uploads = self.shows = self.hides = 0
        self.released = []
        self.destroyed = False
        self.fail = False

    def initialize(self):
        pass

    def displays(self):
        return tuple(self.monitors)

    def foreground_monitor_id(self):
        return self.foreground

    def measure(self, display, style):
        self.measures += 1
        return (24 * display.dpi // 96, 16 * display.dpi // 96)

    def rasterize(self, layout, style):
        self.rasters += 1
        return object()

    def present(self, frame, display, *, upload, visible):
        if self.fail:
            raise OSError("native present failed")
        self.uploads += int(upload)
        self.shows += int(visible)

    def release(self, frame):
        assert frame not in self.released
        self.released.append(frame)

    def hide(self):
        self.hides += 1

    def pump_messages(self):
        return True

    def destroy(self):
        self.destroyed = True


@pytest.fixture
def controller():
    bindings = Bindings()
    controller = GridController(GridConfig(cell_size_dip=32, font_size_px=6), GridRenderer(bindings))
    yield controller, bindings
    assert controller.stop(time.monotonic() + 3)
    assert bindings.destroyed
    assert bindings.rasters == len(bindings.released)


def test_cache_resident_hit_has_zero_layout_measure_raster_allocation_or_upload(controller):
    grid, native = controller
    cold = grid.transition("sticky")
    grid.transition("off")
    warm = grid.transition("transient")
    assert (native.measures, native.rasters, native.uploads) == (1, 1, 1)
    assert cold.render.stats.cache == "miss"
    assert warm.render.stats.cache == "resident_hit"
    assert warm.render.stats.raster_ms == 0
    assert warm.render.snapshot.epoch != cold.render.snapshot.epoch
    assert warm.render.snapshot.layout is cold.render.snapshot.layout
    assert grid.renderer.validate(cold.render.snapshot) == "grid_snapshot_stale"
    assert grid.renderer.validate(warm.render.snapshot) is None


def test_grid_on_promotes_transient_without_reacquiring_or_resetting_frame(controller):
    grid, native = controller
    grid.transition("transient")
    first_shift = grid.shift(grid.admission(), "right")
    before = grid.admission()
    assert before is not None and before.snapshot is not None
    native_work = (native.measures, native.rasters, native.uploads, native.shows, native.hides)

    promoted = grid.transition("sticky")
    after = grid.admission()

    assert after is not None
    assert (promoted.mode, promoted.epoch, promoted.render, promoted.success) == (
        "sticky",
        before.epoch,
        None,
        True,
    )
    assert (after.mode, after.routing_mode) == ("sticky", "grid_sticky")
    assert after.epoch == before.epoch
    assert after.snapshot is before.snapshot
    assert after.snapshot.layout.offset_x_px == first_shift.step_px
    assert (native.measures, native.rasters, native.uploads, native.shows, native.hides) == native_work
    assert grid.renderer.validate(after.snapshot) is None

    second_shift = grid.shift(after, "right")
    assert second_shift.step_px == first_shift.step_px // 2
    assert grid.mode == "sticky"


def test_origin_only_rebind_reuses_pixels_but_not_old_coordinates(controller):
    grid, native = controller
    first = grid.transition("sticky").render.snapshot
    old = grid.admission()
    native.monitors[0] = replace(native.monitors[0], bounds=Rect(-1900, 50, 1920, 1080))
    refreshed = grid.poll()
    assert refreshed.reason == "grid_display_changed"
    assert refreshed.render.stats.cache == "resident_hit"
    assert refreshed.render.snapshot.point("CCC") == (-1884, 66)
    assert refreshed.render.snapshot.layout is first.layout
    backend = DryRunBackend()
    assert grid.perform(old, GridAction("CCC"), "old", backend.execute).reason == "grid_snapshot_stale"
    assert backend.ops == []


@pytest.mark.parametrize("changes", [
    {"font_file": "fonts/other.ttf"}, {"font_family": "other font"},
    {"font_size_px": 13}, {"background_alpha": 100}, {"hotspot": 0xFF00FF},
])
def test_font_and_transparency_changes_invalidate_cached_pixels(controller, changes):
    grid, native = controller
    original = grid.transition("sticky").render.snapshot
    grid.renderer.style = replace(grid.renderer.style, **changes)
    changed = grid.transition("sticky").render
    assert changed.stats.cache == "miss"
    assert changed.snapshot.point("CCC") == original.point("CCC")
    assert native.rasters == native.uploads == 2


def test_foreground_focus_changes_do_not_retarget_active_grid(controller):
    grid, native = controller
    grid.transition("sticky")
    native.foreground = "right"
    backend = DryRunBackend()
    result = grid.perform(grid.admission(), GridAction("CCC"), "click", backend.execute)
    assert result.execution.status == "success"
    assert backend.ops == [OpMouseClickAt(-1904, -84)]
    assert grid.mode == "sticky"
    assert grid.poll() is None
    refreshed = grid.transition("sticky")
    assert refreshed.render.snapshot.display.monitor_id == "right"
    assert refreshed.render.stats.cache == "miss"
    native.foreground = "left"
    assert grid.transition("sticky").render.stats.cache == "bitmap_hit"
    assert native.rasters == 2


@pytest.mark.parametrize("change", ["dpi", "resolution", "density", "style"])
def test_every_pixel_key_dimension_invalidates_cache(controller, change):
    grid, native = controller
    grid.transition("sticky")
    if change == "dpi":
        native.monitors[0] = replace(native.monitors[0], dpi=120)
    elif change == "resolution":
        native.monitors[0] = replace(native.monitors[0], bounds=Rect(-1920, 0, 1921, 1080))
    elif change == "density":
        grid.config = GridConfig(cell_size_dip=40)
    else:
        grid.renderer.style = replace(grid.renderer.style, foreground=0xFFFF88)
    result = grid.transition("sticky")
    assert result.render.stats.cache == "miss"
    assert native.rasters == 2


def test_lru_budget_and_oversized_visible_frame():
    native = Bindings()
    cache = GridFrameCache(native, budget=1920 * 1080 * 4)
    left, right = native.monitors
    cache.prepare(left, 32, GridStyle(), visible=True)
    assert cache.byte_count <= cache.budget
    cache.prepare(right, 32, GridStyle(), visible=True)
    assert cache.byte_count == 2560 * 1440 * 4
    assert len(native.released) == 1
    cache.hide()
    assert cache.byte_count == 0
    assert cache.resident is None
    assert len(native.released) == 2


def test_prewarm_is_hidden_and_same_key_concurrent_requests_build_once(controller):
    grid, native = controller
    grid.start()
    # The queued display read is an owner-thread barrier after asynchronous prewarm.
    assert grid.renderer.display("left") is not None
    assert native.shows == 0
    assert grid.admission() is None
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(grid.transition, "sticky") for _ in range(2)]
        results = [future.result(3) for future in futures]
    assert results[0].epoch != results[1].epoch
    assert (native.rasters, native.uploads, native.measures) == (1, 1, 1)
    assert all(result.render.stats.cache == "resident_hit" for result in results)


@pytest.mark.parametrize("font_size_px", [6, 8, 12, 18])
@pytest.mark.parametrize("prewarm", [False, True])
def test_configured_font_size_reaches_first_render_prewarm_and_cached_reuse(font_size_px, prewarm):
    native = Bindings()
    native.measure = Mock(wraps=native.measure)
    native.rasterize = Mock(wraps=native.rasterize)
    grid = GridController(GridConfig(font_size_px=font_size_px), GridRenderer(native))
    try:
        if prewarm:
            grid.start()
            # Reading a display waits for the queued hidden render to finish.
            assert grid.renderer.display("left") is not None
            assert native.shows == 0 and grid.admission() is None
            assert native.rasterize.call_args.args[1].font_size_px == font_size_px
        first = grid.transition("sticky")
        assert first.success
        assert first.render.stats.cache == ("resident_hit" if prewarm else "miss")
        grid.transition("off")
        assert grid.transition("transient").render.stats.cache == "resident_hit"
        native.measure.assert_called_once()
        native.rasterize.assert_called_once()
        assert native.measure.call_args.args[1].font_size_px == font_size_px
        assert native.rasterize.call_args.args[1].font_size_px == font_size_px
        assert native.uploads == 1
    finally:
        assert grid.stop(time.monotonic() + 3)
    assert native.destroyed and native.rasters == len(native.released)


def test_configured_integer_font_scale_thresholds_reach_grid_style():
    multipliers = ((100, 1), (175, 2))
    renderer = GridRenderer(None)

    GridController(
        GridConfig(),
        renderer,
        font_scale_multipliers=multipliers,
    )

    assert renderer.style.font_scale_multipliers == multipliers


@pytest.mark.parametrize(
    ("text_color", "background_color", "alpha"),
    [
        (0xFFFFFF, 0x000000, 0),
        (0xFEDCBA, 0x123ABC, 87),
        (0x000000, 0xFFFFFF, 255),
    ],
)
def test_configured_label_colors_reach_grid_style(
    text_color, background_color, alpha,
):
    renderer = GridRenderer(None)

    GridController(
        GridConfig(
            label_text_color=text_color,
            label_background_color=background_color,
            label_background_alpha=alpha,
        ),
        renderer,
    )

    assert renderer.style.foreground == text_color
    assert renderer.style.background == background_color
    assert renderer.style.background_alpha == alpha


def test_speech_start_during_cold_render_is_nonblocking_and_cannot_retroactively_click(controller):
    grid, native = controller
    entered, release = threading.Event(), threading.Event()
    original = native.rasterize
    def delayed(layout, style):
        entered.set()
        assert release.wait(2)
        return original(layout, style)
    native.rasterize = delayed
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(grid.transition, "transient")
        try:
            assert entered.wait(1)
            started = time.perf_counter()
            admission = grid.admission()
            assert time.perf_counter() - started < 0.1
            assert admission is not None and admission.snapshot is None
        finally:
            release.set()
        assert future.result(2).success
    backend = DryRunBackend()
    result = grid.perform(admission, GridAction("CCC"), "too-early", backend.execute)
    assert result.reason == "grid_snapshot_stale"
    assert backend.ops == []
    assert grid.mode == "transient"


def test_monitor_removed_or_native_failure_closes_and_does_not_click(controller):
    grid, native = controller
    grid.transition("sticky")
    old = grid.admission()
    native.monitors = native.monitors[1:]
    backend = DryRunBackend()
    result = grid.perform(old, GridAction("CCC"), "gone", backend.execute)
    assert result.reason == "grid_monitor_removed"
    assert grid.mode == "off"
    assert not backend.ops
    native.foreground = "right"
    native.fail = True
    assert not grid.transition("sticky").success
    assert grid.mode == "off"


def _ticket(utterance_id, admission, general, constrained):
    _ = general
    sources = (
        successful_recognition_outcome(
            utterance_id,
            RecognizerProfile(source="grid_label"),
            constrained,
        ),
    )
    ticket = RecognitionTicket(
        utterance_id,
        (RecognizerProfile(source="grid_label"),),
        routing_mode=admission.routing_mode,
        routing_generation=admission.epoch,
        regular_fallback_allowed=False,
    )
    ticket.complete(StreamingRecognitionOutcome(utterance_id, tuple(s.sources[0] for s in sources),
                                                 tuple(s.candidates[0] for s in sources)))
    return ticket


@pytest.fixture
def session(controller):
    grid, native = controller
    show = ShowController(make_config().show, _Enumerator((_capture(2), _capture(2))), _Renderer())
    specs = tuple(spec for path in ("core.grid_show.yaml", "core.meta.yaml")
                  for spec in load_pack_file("config/commands/" + path).specs)
    app_config = make_config()
    # Match the GUI's local transcript policy so logs contain exact recognition text.
    session = CommandSession(
        app_config, specs, DryRunBackend(), grid_controller=grid, show_controller=show,
        public_event_policy=app_config.debug.sensitive_policy,
    )
    yield session, grid, native
    show.stop(time.monotonic() + 2)


def _speak(session, text, constrained=None):
    event = speech_end("grid-test-" + uuid4().hex)
    admission = session._grid_controller.admission()
    ticket = (completed_recognition_ticket(event.utterance_id, text) if admission is None else
              _ticket(event.utterance_id, admission, None,
                      constrained if constrained is not None else text))
    return session.process_speech_end(event, ticket, grid_admission=admission)


@pytest.fixture
def navigation_session(controller):
    grid, _native = controller
    grid.start()
    specs = tuple(
        spec for pack in ("grid_show", "meta", "navigation", "editing")
        for spec in load_pack_file(f"config/commands/core.{pack}.yaml").specs
    )
    shows = []

    def create(*, enabled=True, renderer=None, target_count=2):
        config = make_config()
        config = replace(
            config, commands=replace(config.commands, overlay_navigation_enabled=enabled),
        )
        renderer = renderer or _Renderer()
        enumerator = _Enumerator(tuple(_capture(target_count) for _ in range(6)))
        show = ShowController(
            config.show, enumerator, renderer, settle_wait=lambda cancel, _delay: cancel.is_set(),
        )
        shows.append(show)
        session = CommandSession(
            config, specs, DryRunBackend(), grid_controller=grid, show_controller=show,
        )
        session._candidate_arbitrator.resolve = Mock(
            wraps=session._candidate_arbitrator.resolve,
        )
        return session, show, renderer, enumerator

    yield create
    for show in shows:
        show.stop(time.monotonic() + 2)


def _speak_show(session, show, phrase, admission=None):
    admission = admission or show.current_admission()
    event = speech_end("show-nav-" + uuid4().hex)
    ticket = _modal_ticket(
        event.utterance_id, routing_mode=admission.routing_mode,
        routing_generation=admission.routing_generation,
        general_text=None, constrained_text=phrase,
    )
    return session.process_speech_end(event, ticket, show_admission=admission)


@pytest.mark.parametrize(("source", "expected"), [("", True), ("true", True), ("false", False)])
def test_overlay_navigation_option_loads_and_serializes(source, expected):
    raw = f"[commands]\noverlay_navigation_enabled = {source}\n" if source else ""
    config = load_config_text(raw)
    assert config.commands.overlay_navigation_enabled is expected
    assert asdict(config.commands)["overlay_navigation_enabled"] is expected


@pytest.mark.parametrize("value", ["1", '"true"'])
def test_overlay_navigation_option_rejects_non_boolean_values(value):
    with pytest.raises(TypeError, match="commands.overlay_navigation_enabled must be a boolean"):
        load_config_text(f"[commands]\noverlay_navigation_enabled = {value}\n")


@pytest.mark.parametrize(("phrase", "keys"), [
    ("copy", (("c", ("ctrl",), 1),)),
    ("paste", (("v", ("ctrl",), 1),)),
    ("copy tab two paste", (("c", ("ctrl",), 1), ("tab", (), 2), ("v", ("ctrl",), 1))),
    ("switch two", (("tab", ("alt",), 2),)),
    ("swap re swap shift tab", (("tab", ("ctrl",), 1), ("tab", ("ctrl", "shift"), 1), ("tab", ("shift",), 1))),
    ("press up press down two press left press right", (
        ("up", (), 1), ("down", (), 2), ("left", (), 1), ("right", (), 1),
    )),
    ("home end page up page down two", (
        ("home", (), 1), ("end", (), 1), ("pgup", (), 1), ("pgdown", (), 2),
    )),
])
def test_grid_sticky_navigation_reuses_key_plans_without_moving_grid(navigation_session, phrase, keys):
    session, _show, _renderer, _enumerator = navigation_session()
    grid = session._grid_controller
    assert _speak(session, "grid on").status == "success"
    before = grid.admission()
    assert _speak(session, "up down").status == "success"
    shifted = grid.admission()
    assert shifted.snapshot is not before.snapshot
    outcome = _speak(session, phrase)
    assert outcome.status == "success", outcome.details
    taps = [op for op in session.backend.ops if isinstance(op, OpKeyTap)]
    assert [(op.chord.key, op.chord.mods, op.repeat) for op in taps] == [
        (key, frozenset(mods), count) for key, mods, count in keys
    ]
    assert grid.admission().snapshot is shifted.snapshot
    assert session._candidate_arbitrator.resolve.call_count == 1  # Only activation uses it.


@pytest.mark.parametrize(("phrase", "op"), [
    ("wheel up two", OpMouseWheel("up", 2)),
    ("scroll down two", OpMouseWheel("down", 2, "active_window_center")),
])
def test_grid_sticky_wheel_and_scroll_use_authored_pointer_targets(navigation_session, phrase, op):
    session, *_ = navigation_session()
    assert _speak(session, "grid on").status == "success"
    assert _speak(session, phrase).status == "success"
    assert session.backend.ops == [op]


@pytest.mark.parametrize("phrase", [
    "cut", "paste text only", "copy tab cut", "copy tab potato", "tab grid off",
    "tab up", "press right zero", "press right one hundred", "tab wheel up", "tab c c c",
])
def test_grid_sticky_mixed_or_invalid_navigation_has_no_effect(navigation_session, phrase):
    session, *_ = navigation_session()
    assert _speak(session, "grid on").status == "success"
    _speak(session, phrase)
    assert session.backend.ops == []
    assert session.recognition_routing_mode == "grid_sticky"


@pytest.mark.parametrize(("activation", "enabled"), [
    ("grid", True), ("show", True), ("grid on", False), ("show on", False),
])
def test_navigation_is_disabled_in_one_shot_and_when_opted_out(navigation_session, activation, enabled):
    session, show, _renderer, _enumerator = navigation_session(enabled=enabled)
    assert _speak(session, activation).status == "success"
    if activation.startswith("grid"):
        _speak(session, "copy tab paste")
    else:
        _speak_show(session, show, "copy tab paste")
    assert session.backend.ops == []
    if activation == "show on":
        assert _speak_show(session, show, "right two").status == "success"
        assert session.backend.ops[-1].button == "right"


def test_show_navigation_conflicts_and_sequences(navigation_session):
    session, show, renderer, enumerator = navigation_session()
    assert _speak(session, "show on").status == "success"
    old = show.current_admission()
    drain_events(session)
    assert _speak_show(session, show, "right two").status == "success"
    (op,) = session.backend.ops
    assert isinstance(op, OpKeyTap)
    assert (op.chord.key, op.chord.mods, op.repeat) == ("right", frozenset(), 2)
    matched = next(event for event in drain_events(session) if isinstance(event, CommandMatched))
    assert matched.source == "show_number"
    _speak_show(session, show, "copy", old)
    _speak_show(session, show, "two", old)
    assert len(session.backend.ops) == 1
    for phrase in ("right zero", "write one hundred", "shift right two", "tab paste potato"):
        _speak_show(session, show, phrase)
    assert len(session.backend.ops) == 1
    assert enumerator._index == 2

    execute = session.backend.execute
    during = []

    def observe_hidden(plan, cancel=None):
        assert not renderer.diagnostics().visible
        during.append(show.current_admission())
        return execute(plan, cancel)

    session.backend.execute = Mock(side_effect=observe_hidden)
    assert _speak_show(session, show, "copy tab paste").status == "success"
    assert [op.chord.key for op in session.backend.ops if isinstance(op, OpKeyTap)] == [
        "right", "c", "tab", "v",
    ]
    assert len(during) == 3
    assert all(value.lifecycle == "refreshing" and value.target_epoch is None for value in during)
    assert enumerator._index == 3  # Refresh after the sequence, not after each key.
    events = drain_events(session)
    assert [(e.action, e.reason) for e in events if isinstance(e, ShowTargetsChanged)] == [
        ("hidden", "navigation"), ("refreshed", "navigation"),
    ]
    program = next(e for e in events if isinstance(e, CommandProgramResolved))
    assert (program.source, program.program_form, program.step_count) == (
        "show_number", "closed_commands", 3,
    )
    _speak_show(session, show, "two", during[0])
    assert not any(isinstance(op, OpMouseClickAt) for op in session.backend.ops)
    session.backend.execute = execute
    assert _speak_show(session, show, "right click two").status == "success"
    assert session.backend.ops[-1].button == "right"
    assert session.show_mode == "sticky"


def test_show_invalid_arrow_count_cannot_select_a_displayed_target(navigation_session):
    session, show, _renderer, _enumerator = navigation_session(target_count=100)
    assert _speak(session, "show on").status == "success"
    for phrase in ("right one hundred eleven", "write one hundred eleven", "left one hundred eleven"):
        _speak_show(session, show, phrase)
    assert session.backend.ops == []
    assert _speak_show(session, show, "write click one hundred eleven").status == "success"
    assert session.backend.ops[-1].button == "right"
    assert _speak_show(session, show, "left two").status == "success"
    assert session.backend.ops[-1].chord.key == "left"
    assert session.backend.ops[-1].repeat == 2


def test_grid_navigation_refuses_an_admission_from_before_a_shift(navigation_session):
    session, *_ = navigation_session()
    assert _speak(session, "grid on").status == "success"
    old = session._grid_controller.admission()
    event = speech_end("grid-nav-stale")
    ticket = _ticket(event.utterance_id, old, None, "copy")
    assert _speak(session, "right").status == "success"
    assert session.process_speech_end(event, ticket, grid_admission=old).status == "rejected"
    assert session.backend.ops == []


@pytest.mark.parametrize("failure", ["partial", "refresh", "stop"])
def test_show_navigation_refresh_and_command_results_are_separate(navigation_session, failure):
    renderer = _Renderer(fail_epoch=2 if failure == "refresh" else None)
    session, show, _renderer, enumerator = navigation_session(renderer=renderer)
    assert _speak(session, "show on").status == "success"
    drain_events(session)
    execute = session.backend.execute

    def simulate_failure(plan, cancel=None):
        if failure == "partial" and any(
            isinstance(op, OpKeyTap) and op.chord.key == "v" for op in plan.ops
        ):
            return ExecutionResult("error", "test failure", executed_ops=0, total_ops=len(plan.ops))
        result = execute(plan, cancel)
        if failure == "stop":
            session._stop_requested.set()
        return result

    session.backend.execute = Mock(side_effect=simulate_failure)
    outcome = _speak_show(session, show, "copy paste")
    events = drain_events(session)
    if failure == "partial":
        assert outcome.status == "partial_failure"
        assert session.show_mode == "sticky"
        assert enumerator._index == 2
    else:
        assert outcome.status == ("success" if failure == "refresh" else "cancelled")
        assert session.show_mode == "off"
        assert not renderer.diagnostics().visible
        assert any(e.reason == "refresh_failed" for e in events if isinstance(e, ShowModeChanged))
        assert enumerator._index == (2 if failure == "refresh" else 1)


@pytest.mark.parametrize("spoken,op", [
    ("c c c", OpMouseClickAt(-1904, -84)),
    ("double click c c c", OpMouseClickAt(-1904, -84, click_count=2)),
    ("right click c c c", OpMouseClickAt(-1904, -84, "right")),
    ("middle click c c c", OpMouseClickAt(-1904, -84, "middle")),
    ("move c c c", OpMouseMoveAt(-1904, -84)),
    ("shift control click c c c", OpMouseClickAt(-1904, -84, modifiers=("ctrl", "shift"))),
])
def test_session_click_variants_are_one_atomic_op_and_one_shot_closes(session, spoken, op):
    session, grid, _native = session
    assert _speak(session, "grid").status == "success"
    assert session.recognition_routing_mode == "grid_transient"
    assert _speak(session, spoken).status == "success"
    assert session.backend.ops == [op]
    assert grid.mode == "off"
    assert session._state_store.snapshot().voice_muffin.grid_mode == "off"
    assert session.recognition_routing_mode == "normal"
    events = [event for event in drain_events(session) if isinstance(event, GridEvent)]
    assert "cache=miss" in _format_event(next(event for event in events if event.stage == "render"))
    assert any(event.stage == "action" and event.reason == "grid_action_success" for event in events)


@pytest.mark.parametrize("constrained,label", [
    ("k c nine", "KC9"), ("k c to", "KC2"), ("kay see too", "KC2"), ("k c for", "KC4"),
])
def test_one_shot_grid_click_and_log_need_no_general_transcript(session, constrained, label):
    session, grid, _native = session
    _speak(session, "grid")
    session._candidate_arbitrator.resolve = Mock(side_effect=AssertionError("one-shot arbitration"))
    point = grid.admission().snapshot.point(label)
    assert point is not None
    outcome = _speak(session, "kc nine", constrained)
    assert outcome.status == "success"
    assert outcome.text == constrained
    assert session.backend.ops == [OpMouseClickAt(*point)]
    assert grid.mode == "off"
    record = _grid_log_record(session, outcome.utterance_id)
    card = curate_log_card(record)
    assert card.title == f'"{constrained}"'
    lines = [line for section in card.sections for line in section.lines]
    assert not any(line.line_id == "recognition.general" for line in lines)
    assert next(line for line in lines if line.line_id == "recognition.grid_label").sentence == (
        f'"{constrained}" → {label} → Valid cell'
    )
    assert not any("terminal evidence" in message for message in record.explanation.integrity_messages)


@pytest.mark.parametrize(
    ("activation_text", "expected_mode", "source_names"),
    (
        ("grid", "transient", ("grid_label",)),
        ("grid on", "sticky", ("grid_label",)),
    ),
)
@pytest.mark.parametrize("empty_status", ("no_speech", "no_text"))
def test_empty_grid_utterance_leaves_the_overlay_armed(
    session,
    activation_text,
    expected_mode,
    source_names,
    empty_status,
):
    session, grid, _native = session
    _speak(session, activation_text)
    drain_events(session)
    admission = grid.admission()
    assert admission is not None
    event = speech_end("empty-grid-utterance")
    profiles = tuple(RecognizerProfile(source=source) for source in source_names)
    empty = failed_recognition_outcome(
        event.utterance_id,
        profiles,
        empty_status,
    )
    ticket = RecognitionTicket(
        event.utterance_id,
        profiles,
        routing_mode=admission.routing_mode,
        routing_generation=admission.epoch,
    )
    ticket.complete(empty)

    outcome = session.process_speech_end(event, ticket, grid_admission=admission)
    events = drain_events(session)

    assert outcome.status == "rejected"
    assert outcome.details == empty_status
    assert [
        (value.source, value.status)
        for value in events
        if isinstance(value, UtteranceRecognized)
    ] == [(source, empty_status) for source in source_names]
    assert not any(isinstance(value, GridEvent) for value in events)
    assert grid.mode == expected_mode
    assert grid.admission() == admission
    assert session._state_store.snapshot().voice_muffin.grid_mode == expected_mode
    assert session.backend.ops == []


def test_sticky_grid_click_uses_restricted_result_without_general_agreement(session):
    session, grid, _native = session
    _speak(session, "grid on")
    session._candidate_arbitrator.resolve = Mock(side_effect=AssertionError("sticky grid arbitration"))
    point = grid.admission().snapshot.point("UC9")
    assert point is not None

    outcome = _speak(session, "uc nine", "u c nine")

    assert outcome.status == "success"
    assert session.backend.ops == [OpMouseClickAt(*point)]
    assert grid.mode == "sticky"
    card = curate_log_card(_grid_log_record(session, outcome.utterance_id))
    line = next(line for section in card.sections for line in section.lines
                if line.line_id == "recognition.grid_label")
    assert line.sentence == '"u c nine" → UC9 → Valid cell'


@pytest.mark.parametrize("control,grid_mode,show_mode,mic_state", [
    ("grid", "off", "off", "awake"),
    ("grid off", "off", "off", "awake"),
    ("grid on", "sticky", "off", "awake"),
    ("show", "off", "transient", "awake"),
    ("show on", "off", "sticky", "awake"),
    ("microphone off", "off", "off", "asleep"),
    ("go to sleep", "off", "off", "asleep"),
    ("stop listening", "off", "off", "asleep"),
])
def test_one_shot_grid_keeps_exact_controls_without_general(session, control, grid_mode, show_mode, mic_state):
    session, grid, _native = session
    _speak(session, "grid")
    session._candidate_arbitrator.resolve = Mock(side_effect=AssertionError("one-shot arbitration"))
    outcome = _speak(session, control)
    assert outcome.status == "success"
    assert (grid.mode, session.show_mode, session._state_store.snapshot().voice_muffin.mic_state) == (
        grid_mode, show_mode, mic_state,
    )
    assert session.backend.ops == []


@pytest.mark.parametrize("control,grid_mode,show_mode,mic_state", [
    ("show", "off", "off", "awake"),
    ("show off", "off", "off", "awake"),
    ("show on", "off", "sticky", "awake"),
    ("grid", "transient", "off", "awake"),
    ("grid on", "sticky", "off", "awake"),
    ("microphone off", "off", "off", "asleep"),
    ("go to sleep", "off", "off", "asleep"),
    ("stop listening", "off", "off", "asleep"),
])
def test_one_shot_show_keeps_exact_controls_without_general(session, control, grid_mode, show_mode, mic_state):
    session, grid, _native = session
    # The shared fixture verifies renderer shutdown even when only Show is used.
    grid.start()
    _speak(session, "show")
    session._candidate_arbitrator.resolve = Mock(side_effect=AssertionError("one-shot arbitration"))
    admission = session._show_controller.current_admission()
    event = speech_end("show-constrained-control")
    outcome = session.process_speech_end(event, _modal_ticket(
        event.utterance_id, routing_generation=admission.routing_generation,
        routing_mode=admission.routing_mode, general_text=None, constrained_text=control,
    ), show_admission=admission)
    assert outcome.status == "success"
    assert (grid.mode, session.show_mode, session._state_store.snapshot().voice_muffin.mic_state) == (
        grid_mode, show_mode, mic_state,
    )
    assert session.backend.ops == []


@pytest.mark.parametrize("control,grid_mode,show_mode,mic_state", [
    ("show", "off", "off", "awake"),
    ("show off", "off", "off", "awake"),
    ("show on", "off", "sticky", "awake"),
    ("grid", "transient", "off", "awake"),
    ("grid on", "sticky", "off", "awake"),
    ("microphone off", "off", "off", "asleep"),
    ("go to sleep", "off", "off", "asleep"),
    ("stop listening", "off", "off", "asleep"),
])
def test_sticky_show_keeps_exact_controls_without_general(
    session, control, grid_mode, show_mode, mic_state,
):
    session, grid, _native = session
    grid.start()
    _speak(session, "show on")
    drain_events(session)
    session._candidate_arbitrator.resolve = Mock(
        side_effect=AssertionError("sticky Show arbitration")
    )
    admission = session._show_controller.current_admission()
    event = speech_end("sticky-show-constrained-control")
    ticket = _modal_ticket(
        event.utterance_id,
        routing_generation=admission.routing_generation,
        routing_mode=admission.routing_mode,
        general_text=None,
        constrained_text=control,
    )
    assert not ticket.regular_fallback_allowed

    outcome = session.process_speech_end(
        event,
        ticket,
        show_admission=admission,
    )

    assert outcome.status == "success"
    assert (
        grid.mode,
        session.show_mode,
        session._state_store.snapshot().voice_muffin.mic_state,
    ) == (grid_mode, show_mode, mic_state)
    recognized_sources = [
        value.source
        for value in drain_events(session)
        if isinstance(value, UtteranceRecognized)
    ]
    assert recognized_sources == ["show_number"]
    assert session.backend.ops == []


@pytest.mark.parametrize("activation", ["grid", "show"])
def test_delayed_constrained_control_cannot_change_a_new_overlay(session, activation):
    session, grid, _native = session
    _speak(session, activation)
    event = speech_end("stale-constrained-control")
    grid_admission = grid.admission()
    show_admission = session._show_controller.current_admission()
    ticket = (
        _ticket(event.utterance_id, grid_admission, None, "microphone off")
        if grid_admission is not None else _modal_ticket(
            event.utterance_id, routing_generation=show_admission.routing_generation,
            routing_mode=show_admission.routing_mode, general_text=None,
            constrained_text="microphone off",
        )
    )
    _speak(session, "grid on")
    outcome = session.process_speech_end(
        event, ticket, grid_admission=grid_admission, show_admission=show_admission,
    )
    assert outcome.details in {"grid_snapshot_stale", "routing_changed"}
    assert grid.mode == "sticky"
    assert session.show_mode == "off"
    assert session._state_store.snapshot().voice_muffin.mic_state == "awake"
    assert session.backend.ops == []


@pytest.mark.parametrize(
    "constrained",
    [
        "[unk]",
        "c one",
        "c one two please",
        "press a",
        "scroll down",
        "grid off please",
        "microphone off please",
    ],
)
def test_one_shot_grid_rejects_incomplete_or_nonmodal_text_without_dictation(session, constrained):
    session, grid, _native = session
    _speak(session, "grid")
    session._candidate_arbitrator.resolve = Mock(side_effect=AssertionError("one-shot arbitration"))
    outcome = _speak(session, constrained)
    assert outcome.text == constrained
    assert outcome.details in {"unknown_or_unbounded", "invalid_code"}
    assert grid.mode == "off"
    assert session._state_store.snapshot().voice_muffin.mic_state == "awake"
    assert session.backend.ops == []


def test_sticky_invalid_attempts_and_overlay_controls(session):
    session, grid, _native = session
    _speak(session, "grid on")
    _speak(session, "c c c")
    assert grid.mode == "sticky"
    _speak(session, "c c c please", "c c c please")
    _speak(session, "c c c", "[unk]")
    _speak(session, "nine nine nine")
    assert len(session.backend.ops) == 1
    assert grid.mode == "sticky"
    _speak(session, "grid off")
    assert grid.mode == "off"
    _speak(session, "grid")
    _speak(session, "ordinary dictation", "[unk]")
    assert grid.mode == "off"
    assert len(session.backend.ops) == 1


@pytest.mark.parametrize("activation", ["grid", "grid on"])
def test_plain_grid_toggles_either_visible_mode_off_then_reopens(session, activation):
    session, grid, native = session
    assert _speak(session, activation).status == "success"
    old = grid.admission()
    assert old is not None
    assert _speak(session, "grid").status == "success"
    assert grid.mode == "off"
    assert grid.admission() is None
    assert session.recognition_routing_mode == "normal"
    assert session._state_store.snapshot().voice_muffin.grid_mode == "off"
    assert native.rasters == native.uploads == 1
    assert session.backend.ops == []
    assert _speak(session, "grid").status == "success"
    assert grid.mode == "transient"
    assert grid.admission().epoch > old.epoch
    assert native.rasters == native.uploads == 1
    # Neither reopening nor a retained bitmap can revive an old utterance's input.
    assert grid.perform(old, GridAction("CCC"), "stale", session.backend.execute).reason == "grid_snapshot_stale"
    assert session.backend.ops == []


def test_explicit_grid_on_stays_sticky_and_refreshes_instead_of_toggling(session):
    session, grid, native = session
    _speak(session, "grid on")
    epoch = grid.epoch
    native.foreground = "right"
    assert _speak(session, "grid on").status == "success"
    assert grid.mode == "sticky"
    assert grid.epoch > epoch
    assert grid.admission().snapshot.display.monitor_id == "right"
    assert session._state_store.snapshot().voice_muffin.grid_mode == "sticky"
    assert session.backend.ops == []


def test_show_grid_switching_and_microphone_cleanup(session):
    session, grid, _native = session
    _speak(session, "show on")
    assert session.show_mode == "sticky"
    admission = session._show_controller.current_admission()
    event = speech_end("switch-real-show-route")
    session.process_speech_end(event, _modal_ticket(event.utterance_id,
        routing_generation=admission.routing_generation, general_text=None,
        constrained_text="grid on"), show_admission=admission)
    assert grid.mode == "sticky"
    assert session.show_mode == "off"
    _speak(session, "show on")
    assert session.show_mode == "sticky"
    assert grid.mode == "off"
    _speak(session, "grid")
    _speak(session, "microphone off")
    assert grid.mode == "off"
    assert session._state_store.snapshot().voice_muffin.mic_state == "asleep"


@pytest.mark.parametrize("activation", ["grid", "grid on", "show", "show on"])
@pytest.mark.parametrize("pause", ["microphone off", "go to sleep", "stop listening"])
def test_spoken_pause_dismisses_overlay_in_the_microphone_transaction(session, activation, pause):
    session, grid, native = session
    grid.start()
    _speak(session, activation)
    drain_events(session)
    before = session.state_store.snapshot()
    hides_before = native.hides

    outcome = (_speak(session, pause) if activation.startswith("grid") else
               _speak_show(session, session.show_controller, pause))

    assert outcome.status == "success"
    after = session.state_store.snapshot()
    assert after.voice_muffin_state_epoch == before.voice_muffin_state_epoch + 1
    assert (after.voice_muffin.mic_state, after.voice_muffin.show_mode,
            after.voice_muffin.grid_mode) == ("asleep", "off", "off")
    assert grid.admission() is None
    assert session.show_controller.snapshot is None
    assert not session.show_controller.diagnostics().renderer.visible
    assert session.recognition_routing_mode == "normal"
    events = drain_events(session)
    mic = next(event for event in events if isinstance(event, MicStateChanged))
    if activation.startswith("grid"):
        assert native.hides > hides_before
        cleanup = next(event for event in events if isinstance(event, GridEvent)
                       and event.stage == "mode")
        assert (cleanup.mode, cleanup.reason) == ("off", "grid_microphone_off")
    else:
        hidden = next(event for event in events if isinstance(event, ShowTargetsChanged))
        cleanup = next(event for event in events if isinstance(event, ShowModeChanged))
        assert (hidden.action, hidden.reason) == ("hidden", "microphone_off")
        assert (cleanup.mode, cleanup.reason) == ("off", "microphone_off")
        assert events.index(hidden) < events.index(cleanup)
    assert events.index(cleanup) < events.index(mic)

    assert _speak(session, "wake up").status == "success"
    assert (session.mic_state, session.show_mode, grid.mode) == ("awake", "off", "off")
    assert session.backend.ops == []


@pytest.mark.parametrize("activation", ["grid", "grid on", "show", "show on"])
def test_hotkey_pause_dismisses_overlay_before_acknowledgement_and_keeps_it_off(session, activation):
    template, grid, native = session
    session = CommandSession(
        template.config, template.specs, template.backend,
        grid_controller=grid, show_controller=template.show_controller,
        audio_source=_ControllableSource(),
        recognition_manager=StreamingRecognitionManager(
            _QueuedRecognizer(), RecognizerProfile(source="general"),
        ),
    )
    session.start()
    try:
        assert _speak(session, activation).status == "success"
        drain_events(session)
        before = session.state_store.snapshot()
        hides_before = native.hides
        assert session.request_mic_change("toggle", origin="hotkey")
        events = _collect_until(
            session, lambda values: any(isinstance(event, MicStateChanged) for event in values),
        )

        after = session.state_store.snapshot()
        assert after.voice_muffin_state_epoch == before.voice_muffin_state_epoch + 1
        assert after.voice_muffin.prior_utterance == before.voice_muffin.prior_utterance
        assert after.voice_muffin.prior_command == before.voice_muffin.prior_command
        assert (after.voice_muffin.mic_state, after.voice_muffin.show_mode,
                after.voice_muffin.grid_mode) == ("asleep", "off", "off")
        assert grid.admission() is None
        assert session.show_controller.snapshot is None
        assert not session.show_controller.diagnostics().renderer.visible
        assert session.recognition_routing_mode == "normal"
        assert events[-1] == MicStateChanged("awake", "asleep", "", origin="hotkey")
        if activation.startswith("grid"):
            assert native.hides > hides_before
            assert any(isinstance(event, GridEvent) and event.reason == "grid_microphone_off"
                       and event.mode == "off" for event in events)
        else:
            assert any(isinstance(event, ShowModeChanged) and event.reason == "microphone_off"
                       and event.mode == "off" for event in events)
            assert any(isinstance(event, ShowTargetsChanged) and event.reason == "microphone_off"
                       and event.action == "hidden" for event in events)

        assert session.request_mic_change("toggle", origin="hotkey")
        _collect_until(
            session, lambda values: any(isinstance(event, MicStateChanged) for event in values),
        )
        assert (session.mic_state, session.show_mode, grid.mode) == ("awake", "off", "off")
        assert session.backend.ops == []
    finally:
        session.stop()


def test_sticky_consumes_unrelated_commands_scrolling_and_dictation(session):
    session, grid, _native = session
    _speak(session, "grid on")
    session._candidate_arbitrator.resolve = Mock(
        side_effect=AssertionError("sticky Grid ordinary arbitration")
    )
    for phrase in ("press a", "scroll down", "for example"):
        outcome = _speak(session, phrase, "[unk]")
        assert outcome.details == "unknown_or_unbounded"
        assert grid.mode == "sticky"
    assert session.backend.ops == []


def test_failed_modal_source_closes_sticky_instead_of_leaving_unclickable_overlay(session):
    session, grid, _native = session
    _speak(session, "grid on")
    admission = grid.admission()
    event = speech_end("failed-grid-source")
    ticket = RecognitionTicket(event.utterance_id,
        (RecognizerProfile(source="grid_label"),),
        routing_mode="grid_sticky", routing_generation=admission.epoch)
    ticket.fail("recognizer_error", detail="fake decoder failure")
    session.process_speech_end(event, ticket, grid_admission=admission)
    assert grid.mode == "off"
    assert session.recognition_routing_mode == "normal"
    assert session.backend.ops == []


@pytest.mark.parametrize("cell_size,spoken,constrained,sentence,error", [
    (32, "c seven j", None, '"c seven j" → C7J → Valid cell', None),
    (640, "c seven j", None, '"c seven j" → C7J → Error: No such cell',
     "Error: No such cell"),
    (32, "c seven", None, '"c seven" → Error: Invalid grid coordinate',
     "Error: Invalid grid coordinate"),
    (32, "c seven j", "c seven k", '"c seven k" → C7K → Valid cell', None),
    (32, "uc nine", "u c nine", '"u c nine" → UC9 → Valid cell', None),
    (32, "ordinary dictation", "[unk]",
     '"[unk]" → Error: Could not recognize a complete grid coordinate',
     "Error: Could not recognize a complete grid coordinate"),
    (32, "grid off", "[unk]",
     '"[unk]" → Error: Could not recognize a complete grid coordinate',
     "Error: Could not recognize a complete grid coordinate"),
])
def test_grid_log_row_explains_the_actual_resolution(
    session, cell_size, spoken, constrained, sentence, error,
):
    session, grid, _native = session
    grid.config = replace(grid.config, cell_size_dip=cell_size)
    _speak(session, "grid on")
    outcome = _speak(session, spoken, constrained)

    card = curate_log_card(_grid_log_record(session, outcome.utterance_id))
    line = next(line for section in card.sections for line in section.lines
                if line.line_id == "recognition.grid_label")

    assert line.label == "Fast-Grid Label"
    assert line.sentence == sentence
    assert line.error_text == error
    assert line.success_text == ("Valid cell" if sentence.endswith(" → Valid cell") else None)
    if error is not None:
        assert line.tone == "error"
        assert session.backend.ops == []


def test_empty_grid_lane_is_recorded_but_hidden_from_the_compact_card(session):
    session, grid, _native = session
    _speak(session, "grid on")
    admission = grid.admission()
    event = speech_end("empty-grid-log")
    empty = failed_recognition_outcome(
        event.utterance_id, (RecognizerProfile(source="grid_label"),), "no_text",
    )
    ticket = RecognitionTicket(
        event.utterance_id,
        (RecognizerProfile(source="grid_label"),),
        routing_mode=admission.routing_mode, routing_generation=admission.epoch,
    )
    ticket.complete(empty)
    outcome = session.process_speech_end(event, ticket, grid_admission=admission)

    record = _grid_log_record(session, outcome.utterance_id)
    full_line = next(
        line
        for section in record.explanation.sections
        for line in section.lines
        if line.line_id == "recognition.grid_label"
    )
    assert full_line.sentence == "speech produced no text"
    assert not any(
        line.line_id == "recognition.grid_label"
        for section in curate_log_card(record).sections
        for line in section.lines
    )
    assert grid.mode == "sticky"
    assert session.backend.ops == []


@pytest.mark.parametrize("cell_size,result_text,tone", [
    (32, "Valid cell", "success"),
    (640, "Error: No such cell", "error"),
])
def test_grid_log_renders_only_the_result_suffix_in_color(
    session, cell_size, result_text, tone,
):
    session, grid, _native = session
    grid.config = replace(grid.config, cell_size_dip=cell_size)
    _speak(session, "grid on")
    outcome = _speak(session, "c seven j")
    record = _grid_log_record(session, outcome.utterance_id)

    rows = [row for row in card_layout(curate_log_card(record)).rows if row is not None]
    value = next(
        row.value for row in rows
        if any(run.text == '"c seven j" → C7J →' for run in row.value)
    )
    texts = [run.text for run in value]
    prefix = value[texts.index('"c seven j" → C7J →')]
    result = value[texts.index(result_text)]
    # The neutral trace and its colored outcome share one row, outcome last.
    assert prefix.style.color == log_card._STRONG_COLOR
    assert result.style.color == log_card.TONE_COLORS[tone]
    assert texts.index(result_text) == texts.index(prefix.text) + 1 == len(texts) - 1


def _grid_log_record(session, utterance_id):
    """Keep earlier overlay-control events out of the completed attempt's card."""
    explanation = _explanation_from_events(*(
        event for event in drain_events(session) if event.utterance_id == utterance_id
    ))
    return build_gui_log_record(explanation, session_generation=1, ordinal=1)


@pytest.mark.parametrize("mode", ["transient", "sticky"])
def test_directional_refinement_is_independent_by_axis_and_preserves_codes(controller, mode):
    grid, _native = controller
    base = grid.transition(mode).render.snapshot
    original = base.point("CCC")
    for direction, step, offsets in (
        ("right", 16, (16, 0)), ("right", 8, (24, 0)),
        ("down", 16, (24, 16)), ("left", 4, (20, 16)),
        ("up", 8, (20, 8)), ("left", 2, (18, 8)),
    ):
        admitted = grid.admission()
        result = grid.shift(admitted, direction)
        assert result.reason == "grid_shift_success"
        assert result.step_px == step
        assert result.mode == mode
        assert result.snapshot.epoch > admitted.epoch
        assert result.snapshot.layout.cells is base.layout.cells
        assert result.snapshot.point("CCC") == (original[0] + offsets[0], original[1] + offsets[1])
        assert grid.renderer.validate(result.snapshot) is None
        assert grid.renderer.validate(admitted.snapshot) == "grid_snapshot_stale"


@pytest.mark.parametrize("direction", ["up", "down", "left", "right"])
@pytest.mark.parametrize("dip,monitor", [(1, "left"), (33, "left"), (32, "right")])
def test_refinement_uses_effective_physical_pitch_and_keeps_one_pixel_steps(controller, direction, dip, monitor):
    grid, _native = controller
    grid.config = replace(grid.config, cell_size_dip=dip)
    snapshot = grid.transition("sticky", monitor_id=monitor).render.snapshot
    step = max(1, snapshot.layout.cell_size_px // 2)
    for _ in range(9):
        result = grid.shift(grid.admission(), direction)
        assert result.reason == "grid_shift_success"
        assert result.step_px == step
        step = max(1, step // 2)
    assert result.step_px == 1


def test_moving_the_last_visible_point_off_screen_is_a_non_destructive_limit(controller):
    grid, native = controller
    native.monitors[0] = GridDisplay("left", Rect(-64, 0, 64, 64), 96)
    grid.transition("transient")
    for _ in range(64):
        before = grid.admission()
        result = grid.shift(before, "right")
        if result.reason == "grid_shift_limit":
            break
    else:
        pytest.fail("grid must stop before its last column leaves the display")
    assert result.step_px == 0
    assert grid.admission() == before
    assert grid.mode == "transient"
    assert {cell.center[0] for cell in result.snapshot.layout.visible_cells} == {63}
    assert grid.shift(grid.admission(), "left").step_px == 1


@pytest.mark.parametrize("mode", ["transient", "sticky"])
def test_clipped_codes_cannot_click_and_remaining_codes_keep_their_mapping(controller, mode):
    grid, _native = controller
    grid.transition(mode)
    grid.shift(grid.admission(), "up")
    shifted = grid.shift(grid.admission(), "up").snapshot
    assert shifted.point("CCC") is None
    visible = shifted.layout.visible_cells[0]
    assert visible.label != "CCC"
    assert shifted.point(visible.label) is not None
    backend = DryRunBackend()
    result = grid.perform(grid.admission(), GridAction("CCC"), "hidden-code", backend.execute)
    assert result.reason == "grid_label_not_displayed"
    assert backend.ops == []
    assert grid.mode == ("off" if mode == "transient" else "sticky")


def test_shifted_frames_have_distinct_cache_keys_and_reuse_the_base_geometry(controller):
    grid, native = controller
    original = grid.transition("sticky").render.snapshot
    shifted = grid.shift(grid.admission(), "right")
    assert shifted.transition.render.stats.cache == "miss"
    assert shifted.snapshot.layout.cells is original.layout.cells
    assert (native.measures, native.rasters, native.uploads) == (1, 2, 2)
    reset = grid.transition("sticky")
    assert reset.render.snapshot.layout is original.layout
    assert reset.render.stats.cache == "bitmap_hit"
    repeated = grid.shift(grid.admission(), "right")
    assert repeated.step_px == 16
    assert repeated.snapshot.layout is shifted.snapshot.layout
    assert repeated.transition.render.stats.cache == "bitmap_hit"
    assert repeated.transition.render.stats.raster_ms == 0
    assert (native.measures, native.rasters) == (1, 2)
    assert {(key.offset_x_px, key.offset_y_px) for key in grid.renderer.cache.frames} == {(0, 0), (16, 0)}


def test_shifted_frames_stay_within_the_existing_cache_budget():
    native = Bindings()
    budget = 1920 * 1080 * 4
    grid = GridController(GridConfig(cell_size_dip=32, font_size_px=6), GridRenderer(native, budget=budget))
    try:
        grid.transition("sticky")
        for direction in ("right", "down", "right", "up", "left", "down"):
            assert grid.shift(grid.admission(), direction).reason == "grid_shift_success"
            assert grid.renderer.cache.byte_count == budget
            assert len(grid.renderer.cache.frames) == 1
        assert len(native.released) == native.rasters - 1
    finally:
        assert grid.stop(time.monotonic() + 3)
    assert len(native.released) == native.rasters


@pytest.mark.parametrize("change", ["origin", "dpi", "resolution"])
def test_display_rebind_preserves_only_compatible_refinement(controller, change):
    grid, native = controller
    grid.transition("sticky")
    grid.shift(grid.admission(), "right")
    grid.shift(grid.admission(), "down")
    old = grid.admission()
    native.monitors[0] = (
        GridDisplay("left", Rect(-1800, 20, 1920, 1080), 96) if change == "origin" else
        replace(native.monitors[0], dpi=144) if change == "dpi" else
        GridDisplay("left", Rect(-1920, -100, 1921, 1081), 96)
    )
    transition = grid.poll()
    assert transition.reason == "grid_display_changed"
    layout = transition.render.snapshot.layout
    assert (layout.offset_x_px, layout.offset_y_px) == ((16, 16) if change == "origin" else (0, 0))
    if change == "origin":
        assert transition.render.stats.cache == "resident_hit"
        assert transition.render.snapshot.point("CCC") == (-1768, 52)
    assert grid.shift(old, "left").reason == "grid_snapshot_stale"
    assert grid.shift(grid.admission(), "left").step_px == (8 if change == "origin" else layout.cell_size_px // 2)
    assert grid.shift(grid.admission(), "up").step_px == (8 if change == "origin" else layout.cell_size_px // 2)


def test_redraw_rechecks_display_changes_after_initial_validation(controller, monkeypatch):
    grid, native = controller
    grid.transition("sticky")
    old = grid.admission()
    validate = grid.renderer.validate
    def change_after_validation(snapshot):
        reason = validate(snapshot)
        native.monitors[0] = replace(native.monitors[0], dpi=144)
        return reason
    monkeypatch.setattr(grid.renderer, "validate", change_after_validation)
    result = grid.shift(old, "right")
    assert result.reason == "grid_display_changed"
    assert result.step_px == 0
    assert result.snapshot.display.dpi == 144
    assert result.snapshot.layout.offset_x_px == 0
    assert result.snapshot.epoch > old.epoch
    assert grid.renderer.available
    assert grid.shift(grid.admission(), "right").step_px == 24


@pytest.mark.parametrize("failure", ["monitor_removed", "native_present"])
def test_failed_grid_shift_closes_without_advancing_refinement(controller, failure):
    grid, native = controller
    grid.transition("sticky")
    admitted = grid.admission()
    if failure == "monitor_removed":
        native.monitors = native.monitors[1:]
    else:
        native.fail = True
    result = grid.shift(admitted, "right")
    assert result.reason.startswith("grid_monitor_removed" if failure == "monitor_removed" else "grid_render_failed")
    assert result.step_px == 0
    assert grid.mode == "off"
    assert grid.admission() is None


@pytest.mark.concurrency
def test_speech_before_or_during_a_shift_cannot_act_on_the_new_frame(controller):
    grid, native = controller
    grid.transition("transient")
    old = grid.admission()
    entered, release = threading.Event(), threading.Event()
    rasterize = native.rasterize
    def delayed(layout, style):
        entered.set()
        assert release.wait(10)
        return rasterize(layout, style)
    native.rasterize = delayed
    future: Future[GridShiftResult] = Future()
    def shift() -> None:
        try:
            future.set_result(grid.shift(old, "right"))
        except Exception as exc:  # noqa: BLE001 - relay worker failures to the test thread.
            future.set_exception(exc)
    # Bound failure cleanup explicitly; executor shutdown can otherwise hide the original timeout.
    worker = threading.Thread(target=shift, name="grid-shift-test", daemon=True)
    worker.start()
    entered_in_time = False
    during = None
    try:
        entered_in_time = entered.wait(5)
        if entered_in_time:
            started = time.perf_counter()
            during = grid.admission()
            assert time.perf_counter() - started < 0.1
            assert during.snapshot is None
    finally:
        release.set()
        worker.join(timeout=5)
    assert entered_in_time, "shift worker did not reach rasterization"
    assert not worker.is_alive(), "shift worker did not finish after rasterization was released"
    assert during is not None
    assert future.result(timeout=0).reason == "grid_shift_success"
    backend = DryRunBackend()
    for admission in (old, during):
        assert grid.shift(admission, "down").reason == "grid_snapshot_stale"
        assert grid.perform(admission, GridAction("CCC"), "stale", backend.execute).reason == "grid_snapshot_stale"
    assert grid.admission().snapshot.layout.offset_y_px == 0
    assert grid.mode == "transient"
    assert backend.ops == []


@pytest.mark.parametrize("activation", ["grid", "grid on"])
def test_session_shifts_keep_the_overlay_open_and_never_send_input(session, activation):
    session, grid, _native = session
    _speak(session, activation)
    initial = grid.admission().snapshot.point("CCC")
    session._candidate_arbitrator.resolve = Mock(side_effect=AssertionError("modal shift arbitration"))
    for direction, step, offsets in (
        ("right", 16, (16, 0)), ("right", 8, (24, 0)),
        ("down", 16, (24, 16)), ("left", 4, (20, 16)),
    ):
        outcome = _speak(session, direction)
        assert outcome.status == "success"
        assert outcome.details == "grid_shift_success"
        assert outcome.total_ops == outcome.executed_ops == 0
        assert grid.mode == ("transient" if activation == "grid" else "sticky")
        assert session.backend.ops == []
        events = [event for event in drain_events(session) if event.utterance_id == outcome.utterance_id]
        shifted = next(event for event in events if isinstance(event, GridEvent) and event.stage == "shift")
        rendered = next(event for event in events if isinstance(event, GridEvent) and event.stage == "render")
        assert shifted.direction == direction and shifted.step_px == step
        assert (shifted.offset_x_px, shifted.offset_y_px) == offsets
        assert shifted.epoch == rendered.epoch == grid.epoch
        assert shifted.click_x is shifted.click_y is None
        assert shifted.label is shifted.action is None
        line = _format_event(shifted)
        assert f"direction={direction} step_px={step}" in line
        assert f"offset_x_px={offsets[0]} offset_y_px={offsets[1]}" in line
    clicked = _speak(session, "right click c c c")
    assert clicked.status == "success"
    assert session.backend.ops == [OpMouseClickAt(initial[0] + 20, initial[1] + 16, "right")]
    if activation == "grid":
        assert grid.mode == "off"
    else:
        assert _speak(session, "down").status == "success"
        assert grid.admission().snapshot.layout.offset_y_px == 24


@pytest.mark.parametrize("activation", ["grid", "grid on"])
def test_chained_directions_apply_in_order_before_an_implicit_cell_click(session, activation):
    session, grid, _native = session
    _speak(session, activation)
    initial = grid.admission().snapshot.point("CCC")

    outcome = _speak(session, "left up c c c")

    assert outcome.status == "success"
    assert session.backend.ops == [OpMouseClickAt(initial[0] - 16, initial[1] - 16)]
    events = [
        event for event in drain_events(session)
        if isinstance(event, GridEvent) and event.utterance_id == outcome.utterance_id
        and event.stage in {"shift", "action"}
    ]
    assert [(event.stage, event.direction) for event in events] == [
        ("shift", "left"),
        ("shift", "up"),
        ("action", None),
    ]
    assert [(event.sequence_index, event.sequence_length) for event in events] == [
        (1, 3),
        (2, 3),
        (3, 3),
    ]
    for index, event in enumerate(events, start=1):
        formatted = _format_event(event)
        assert f"sequence_index={index} sequence_length=3" in formatted
    assert grid.mode == ("off" if activation == "grid" else "sticky")


def test_opposite_directions_use_successive_refinement_in_one_utterance(session):
    session, grid, _native = session
    _speak(session, "grid on")

    outcome = _speak(session, "left right")

    assert outcome.status == "success"
    assert grid.admission().snapshot.layout.offset_x_px == -8
    shifts = [
        event for event in drain_events(session)
        if isinstance(event, GridEvent) and event.utterance_id == outcome.utterance_id
        and event.stage == "shift"
    ]
    assert [(event.direction, event.step_px) for event in shifts] == [
        ("left", 16),
        ("right", 8),
    ]
    assert session.backend.ops == []


@pytest.mark.parametrize("activation", ["grid", "grid on"])
def test_standalone_grid_click_uses_the_current_pointer_and_normal_lifetime(session, activation):
    session, grid, _native = session
    _speak(session, activation)

    outcome = _speak(session, "right click")

    assert outcome.status == "success"
    assert session.backend.ops == [OpMouseClick("right")]
    action = next(
        event for event in drain_events(session)
        if isinstance(event, GridEvent) and event.utterance_id == outcome.utterance_id
        and event.stage == "action"
    )
    assert (action.label, action.action, action.click_x, action.click_y) == (
        None, "right:1", None, None,
    )
    assert grid.mode == ("off" if activation == "grid" else "sticky")


def test_chained_directions_can_end_in_a_current_pointer_click(session):
    session, grid, _native = session
    _speak(session, "grid on")

    outcome = _speak(session, "left up right click")

    assert outcome.status == "success"
    assert session.backend.ops == [OpMouseClick("right")]
    assert (
        grid.admission().snapshot.layout.offset_x_px,
        grid.admission().snapshot.layout.offset_y_px,
    ) == (-16, -16)
    events = [
        event
        for event in drain_events(session)
        if isinstance(event, GridEvent)
        and event.utterance_id == outcome.utterance_id
        and event.stage in {"shift", "action"}
    ]
    assert [(event.direction, event.action) for event in events] == [
        ("left", None),
        ("up", None),
        (None, "right:1"),
    ]
    assert [(event.sequence_index, event.sequence_length) for event in events] == [
        (1, 3),
        (2, 3),
        (3, 3),
    ]
    assert grid.mode == "sticky"


def test_invalid_chained_grid_text_never_applies_its_direction_prefix(session):
    session, grid, _native = session
    _speak(session, "grid on")
    before = grid.admission()

    outcome = _speak(session, "left up please")

    assert outcome.status == "success"
    assert outcome.details == "invalid_code"
    assert grid.admission() == before
    assert session.backend.ops == []


def test_failed_first_shift_prevents_the_rest_of_the_sequence_and_click(session):
    session, grid, native = session
    _speak(session, "grid on")
    native.fail = True

    outcome = _speak(session, "left up c c c")

    assert outcome.status == "error"
    assert session.backend.ops == []
    shifts = [
        event for event in drain_events(session)
        if isinstance(event, GridEvent) and event.utterance_id == outcome.utterance_id
        and event.stage == "shift"
    ]
    assert len(shifts) == 1
    assert shifts[0].direction == "left"
    assert grid.mode == "off"


def test_grid_shift_gui_log_describes_movement_instead_of_a_cell_click(session):
    session, _grid, _native = session
    _speak(session, "grid")
    outcome = _speak(session, "left")
    record = _grid_log_record(session, outcome.utterance_id)
    card = curate_log_card(record)
    line = next(line for section in card.sections for line in section.lines
                if line.line_id == "recognition.grid_label")
    assert line.sentence == '"left" → Shifted left 16 px'
    assert line.success_text == "Shifted left 16 px"
    assert line.error_text is None
    assert not record.explanation.integrity_messages


@pytest.mark.parametrize("activation", ["grid", "grid on"])
@pytest.mark.parametrize("phrase", ["up", "c c c"])
def test_delayed_speech_cannot_reuse_pre_shift_coordinates(session, activation, phrase):
    session, grid, _native = session
    _speak(session, activation)
    old = grid.admission()
    event = speech_end("delayed-grid-shift")
    ticket = _ticket(event.utterance_id, old, phrase if old.mode == "sticky" else None, phrase)
    assert _speak(session, "right").status == "success"
    current = grid.admission()
    outcome = session.process_speech_end(event, ticket, grid_admission=old)
    assert outcome.details == "grid_snapshot_stale"
    assert grid.admission() == current
    assert session.backend.ops == []


def test_sticky_direction_uses_only_the_restricted_result(session):
    session, grid, _native = session
    _speak(session, "grid on")
    old = grid.admission()
    assert _speak(session, "left").details == "grid_shift_success"
    assert grid.admission().epoch > old.epoch
    assert grid.admission().snapshot.layout.offset_x_px == -16
    assert session.backend.ops == []
    assert _speak(session, "right").status == "success"
    assert grid.admission().snapshot.layout.offset_x_px == -8


def test_reactivating_grid_resets_both_axes_and_position(session):
    session, grid, _native = session
    _speak(session, "grid on")
    original = grid.admission().snapshot.point("CCC")
    _speak(session, "right")
    _speak(session, "down")
    _speak(session, "grid on")
    assert grid.admission().snapshot.point("CCC") == original
    _speak(session, "left")
    _speak(session, "up")
    assert grid.admission().snapshot.point("CCC") == (original[0] - 16, original[1] - 16)
    _speak(session, "grid off")
    _speak(session, "grid")
    assert grid.admission().snapshot.point("CCC") == original
    _speak(session, "right")
    assert grid.admission().snapshot.layout.offset_x_px == 16


@pytest.mark.parametrize("direction", ["up", "down", "left", "right"])
def test_grid_off_preserves_normal_arrow_commands(controller, direction):
    grid, _native = controller
    grid.start()
    specs = load_pack_file("config/commands/core.navigation.yaml").specs
    session = CommandSession(make_config(), specs, DryRunBackend(), grid_controller=grid)
    outcome = _speak(session, direction)
    assert outcome.status == "success"
    assert [op.chord.key for op in session.backend.ops if isinstance(op, OpKeyTap)] == [direction]
    assert grid.mode == "off"
