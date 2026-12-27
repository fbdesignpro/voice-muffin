# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from concurrent.futures import CancelledError
from dataclasses import dataclass

import pytest

from voice_muffin.context.model import Rect
from voice_muffin.core.config import ContextConfig, ShowConfig
from voice_muffin.platform.show_targets import (
    InputEvidenceSampler,
    PhysicalPoint,
    UnavailableShowTargetEnumerator,
    create_show_target_enumerator,
    intersect_rect,
    point_in_rect,
    sample_rect_points,
    subtract_rect,
    subtract_rects,
)
from voice_muffin.platform.windows.show_targets import (
    UiaShowCandidate,
    WindowsShowTargetEnumerator,
)
from voice_muffin.platform.windows.uia import decode_element_ref, encode_element_ref
from voice_muffin.platform.windows.window_catalog import ProcessMetadata

_VIRTUAL_SCREEN = Rect(-500, -300, 2000, 1200)


@dataclass(frozen=True)
class _Window:
    pid: int
    bounds: Rect
    title: str = "Window"
    visible: bool = True
    cloaked: bool = False
    tool: bool = False
    minimized: bool = False
    create_time: int = 1


class _WindowApi:
    def __init__(
        self,
        windows: dict[int, _Window],
        order: tuple[int, ...],
        *,
        foreground: int | None = None,
        virtual_screen: Rect = _VIRTUAL_SCREEN,
    ) -> None:
        self.windows = windows
        self.order = order
        self.foreground = order[0] if foreground is None and order else (foreground or 0)
        self.virtual_screen = virtual_screen
        self.forced_hit: int | None = None
        self.hit_calls = 0

    def foreground_window(self) -> int:
        return self.foreground

    def enumerate_windows(self) -> tuple[int, ...]:
        return self.order

    def window_process_id(self, hwnd: int) -> int:
        return self.windows[hwnd].pid

    def window_title(self, hwnd: int, pid: int) -> str:
        assert pid == self.windows[hwnd].pid
        return self.windows[hwnd].title

    def is_window_visible(self, hwnd: int) -> bool:
        return self.windows[hwnd].visible

    def is_window_cloaked(self, hwnd: int) -> bool:
        return self.windows[hwnd].cloaked

    def is_tool_window(self, hwnd: int) -> bool:
        return self.windows[hwnd].tool

    def is_window_minimized(self, hwnd: int) -> bool:
        return self.windows[hwnd].minimized

    def window_bounds(self, hwnd: int) -> Rect | None:
        return self.windows[hwnd].bounds

    def virtual_screen_bounds(self) -> Rect | None:
        return self.virtual_screen

    def root_window(self, hwnd: int) -> int:
        return hwnd

    def window_from_point(self, x: int, y: int) -> int:
        self.hit_calls += 1
        if self.forced_hit is not None:
            return self.forced_hit
        point = PhysicalPoint(x, y)
        return next(
            (
                hwnd
                for hwnd in self.order
                if self.windows[hwnd].visible
                and not self.windows[hwnd].minimized
                and point_in_rect(point, self.windows[hwnd].bounds)
            ),
            0,
        )

    def monitor_id(self, hwnd: int) -> str | None:
        del hwnd
        return "DISPLAY"

    def process_metadata(self, pid: int) -> ProcessMetadata:
        window = next(window for window in self.windows.values() if window.pid == pid)
        return ProcessMetadata(create_time=window.create_time)

    def process_create_time(self, pid: int) -> int:
        return self.process_metadata(pid).create_time


class _Session:
    def __init__(
        self,
        candidates: dict[int, tuple[UiaShowCandidate, ...]],
        *,
        match: bool = True,
        block_hwnd: int | None = None,
        blocker: threading.Event | None = None,
    ) -> None:
        self.candidates = candidates
        self.match = match
        self.block_hwnd = block_hwnd
        self.blocker = blocker
        self.closed = False

    @property
    def diagnostics(self) -> tuple[str, ...]:
        return ()

    @property
    def truncated(self) -> bool:
        return False

    def iter_candidates(
        self,
        hwnd: int,
        deadline_monotonic: float,
    ):  # type: ignore[no-untyped-def]
        del deadline_monotonic
        if hwnd == self.block_hwnd and self.blocker is not None:
            self.blocker.wait(1.0)
        yield from self.candidates.get(hwnd, ())

    def element_matches_point(
        self,
        runtime_id: tuple[int, ...],
        point: PhysicalPoint,
        deadline_monotonic: float,
    ) -> bool:
        del runtime_id, point, deadline_monotonic
        return self.match

    def close(self) -> None:
        self.closed = True


class _Provider:
    available = True
    preload_diagnostic = ""

    def __init__(self, session_factory):  # type: ignore[no-untyped-def]
        self.session_factory = session_factory
        self.sessions: list[_Session] = []

    def open(self, deadline_monotonic: float) -> _Session:
        del deadline_monotonic
        session = self.session_factory()
        self.sessions.append(session)
        return session


class _Ole32:
    def __init__(self) -> None:
        self.initialized = 0
        self.uninitialized = 0

    def co_initialize_mta(self) -> int:
        self.initialized += 1
        return 0

    def co_uninitialize(self) -> None:
        self.uninitialized += 1


class _Dpi:
    def __init__(self) -> None:
        self.entered = 0
        self.restored = 0

    def enter_per_monitor_v2(self) -> object:
        self.entered += 1
        return 42

    def restore(self, previous: object) -> None:
        assert previous == 42
        self.restored += 1


class _InputSource:
    def __init__(self) -> None:
        self.running = True
        self.value = 7
        self.input_counts = {"keyboard": 2, "mouse": 3}

    def generation(self) -> int:
        return self.value

    def counts(self) -> dict[str, int]:
        return dict(self.input_counts)

    def is_running(self) -> bool:
        return self.running


def _candidate(
    runtime: int,
    rect: Rect,
    *,
    preorder: int = 0,
    control_type: int = 50000,
    enabled: bool | None = True,
    offscreen: bool | None = False,
    control_element: bool | None = True,
    focusable: bool | None = True,
    pattern: bool | None = False,
    clickable_point: PhysicalPoint | None = None,
) -> UiaShowCandidate:
    return UiaShowCandidate(
        runtime_id=(runtime,),
        control_type_id=control_type,
        rect=rect,
        is_enabled=enabled,
        is_offscreen=offscreen,
        is_control_element=control_element,
        is_keyboard_focusable=focusable,
        has_actionable_pattern=pattern,
        uia_preorder_index=preorder,
        clickable_point=clickable_point,
    )


def _enumerator(
    api: _WindowApi,
    candidates: dict[int, tuple[UiaShowCandidate, ...]],
    *,
    match: bool = True,
    verify_targets: bool = True,
    input_source: _InputSource | None = None,
    block_hwnd: int | None = None,
    blocker: threading.Event | None = None,
) -> tuple[WindowsShowTargetEnumerator, _Provider, _Ole32, _Dpi]:
    provider = _Provider(
        lambda: _Session(
            candidates,
            match=match,
            block_hwnd=block_hwnd,
            blocker=blocker,
        )
    )
    ole32 = _Ole32()
    dpi = _Dpi()
    enumerator = WindowsShowTargetEnumerator(
        api,
        provider,
        ole32,
        dpi,
        min_target_px=6,
        validation_timeout_ms=100,
        verify_targets=verify_targets,
        generation_sampler=(input_source.generation if input_source else lambda: 0),
        input_source=input_source,
    )
    return enumerator, provider, ole32, dpi


def test_geometry_handles_negative_origins_edges_and_multiple_occluders() -> None:
    source = Rect(-100, -50, 200, 100)
    assert intersect_rect(source, Rect(-50, -100, 100, 200)) == Rect(-50, -50, 100, 100)
    assert intersect_rect(source, Rect(100, -50, 10, 10)) is None

    fragments = subtract_rect(Rect(0, 0, 10, 10), Rect(2, 2, 6, 6))
    assert sum(fragment.width * fragment.height for fragment in fragments) == 64
    assert not any(
        intersect_rect(fragment, Rect(2, 2, 6, 6)) for fragment in fragments
    )

    remaining = subtract_rects(
        Rect(0, 0, 10, 10),
        (Rect(0, 0, 5, 10), Rect(5, 0, 5, 5)),
    )
    assert remaining == (Rect(5, 5, 5, 5),)
    assert all(
        point_in_rect(point, Rect(-3, -2, 1, 7))
        for point in sample_rect_points(Rect(-3, -2, 1, 7))
    )


def test_element_identity_round_trips_owner_and_signed_runtime_values() -> None:
    encoded = encode_element_ref("10:20:30", (-2, 0, 7))
    assert encoded is not None
    assert decode_element_ref(encoded) == ("10:20:30", (-2, 0, 7))
    assert decode_element_ref("v1:not-valid-base64!") is None


def test_foreground_grouping_is_independent_from_real_occlusion_z_order() -> None:
    api = _WindowApi(
        {
            10: _Window(110, Rect(0, 0, 150, 120)),
            20: _Window(120, Rect(200, 0, 150, 120)),
        },
        (10, 20),
        foreground=20,
    )
    source = _InputSource()
    enumerator, _provider, ole32, dpi = _enumerator(
        api,
        {
            10: (_candidate(1, Rect(20, 5, 20, 20)),),
            20: (
                _candidate(2, Rect(220, 50, 20, 20), preorder=0),
                _candidate(3, Rect(230, 10, 20, 20), preorder=1),
            ),
        },
        input_source=source,
    )

    capture = enumerator.enumerate(10, time.monotonic() + 1.0)

    assert [target.window_ref.opaque_id.split(":", 1)[0] for target in capture.targets] == [
        "20",
        "20",
        "10",
    ]
    assert [target.rect.y for target in capture.targets] == [10, 50, 5]
    assert [target.window_rank for target in capture.targets] == [0, 0, 1]
    assert [target.number for target in capture.targets] == [1, 2, 3]
    assert capture.input_observation_status == "ready"
    assert capture.environment_generation == 7
    assert capture.input_counts == (("keyboard", 2), ("mouse", 3))
    assert capture.foreground_window is not None
    assert capture.foreground_window.opaque_id.startswith("20:")
    assert ole32.initialized == ole32.uninitialized == 5
    # One coordinator plus two discovery and three hit-test workers own DPI state.
    assert dpi.entered == dpi.restored == 6


def test_full_coverage_is_omitted_and_partial_coverage_gets_exposed_point() -> None:
    api = _WindowApi(
        {
            10: _Window(110, Rect(0, 0, 60, 100)),
            20: _Window(120, Rect(0, 0, 100, 100)),
        },
        (10, 20),
        foreground=20,
    )
    enumerator, _provider, _ole32, _dpi = _enumerator(
        api,
        {
            10: (),
            20: (
                _candidate(1, Rect(10, 10, 40, 20)),
                _candidate(2, Rect(40, 50, 40, 20), preorder=1),
            ),
        },
    )

    capture = enumerator.enumerate(10, time.monotonic() + 1.0)

    assert len(capture.targets) == 1
    target = capture.targets[0]
    assert target.visible_rect == Rect(60, 50, 20, 20)
    assert target.click_point.x >= 60
    assert capture.omitted_occluded == 1


def test_failed_provider_clickable_point_is_not_retried_with_generic_samples() -> None:
    api = _WindowApi({10: _Window(110, Rect(0, 0, 100, 100))}, (10,))
    preferred = PhysicalPoint(12, 12)
    probed: list[PhysicalPoint] = []
    candidates = {
        10: (
            _candidate(
                1,
                Rect(10, 10, 40, 40),
                clickable_point=preferred,
            ),
        )
    }

    class _PreferredPointSession(_Session):
        def element_matches_point(
            self,
            runtime_id: tuple[int, ...],
            point: PhysicalPoint,
            deadline_monotonic: float,
        ) -> bool:
            del runtime_id, deadline_monotonic
            probed.append(point)
            return point != preferred

    provider = _Provider(lambda: _PreferredPointSession(candidates))
    enumerator = WindowsShowTargetEnumerator(
        api,
        provider,
        _Ole32(),
        _Dpi(),
        min_target_px=6,
        validation_timeout_ms=100,
        generation_sampler=lambda: 0,
    )

    capture = enumerator.enumerate(10, time.monotonic() + 1.0)

    assert capture.targets == ()
    assert capture.omitted_hit_test == 1
    assert probed == [preferred]


def test_disabled_capture_verification_skips_owner_and_uia_identity_proofs() -> None:
    api = _WindowApi({10: _Window(110, Rect(0, 0, 100, 100))}, (10,))
    api.forced_hit = 999
    preferred = PhysicalPoint(12, 12)
    enumerator, provider, ole32, _dpi = _enumerator(
        api,
        {
            10: (
                _candidate(
                    1,
                    Rect(10, 10, 40, 40),
                    clickable_point=preferred,
                ),
            )
        },
        match=False,
        verify_targets=False,
    )

    capture = enumerator.enumerate(10, time.monotonic() + 1.0)

    assert len(capture.targets) == 1
    assert capture.targets[0].click_point == preferred
    assert capture.omitted_hit_test == 0
    assert api.hit_calls == 0
    assert len(provider.sessions) == 1  # Discovery only; no hit-test UIA sessions.
    assert ole32.initialized == ole32.uninitialized == 1
    assert (
        "show_target_capture_verification:"
        "enabled=false:ownership=false:uia_identity=false"
    ) in capture.diagnostics
    assert any(
        "show_target_parallel_hit_testing:" in value
        and "verification_enabled=false" in value
        for value in capture.diagnostics
    )
    assert any(
        "show_target_owner_profile:" in value
        and "point_jobs=1:hit_tests=0" in value
        and "hit_test_ms=0" in value
        for value in capture.diagnostics
    )
    assert enumerator.validate(capture.targets[0]) == "owner_mismatch"
    assert api.hit_calls == 1


def test_filtering_duplicate_runtime_ids_hit_mismatch_and_max_cap() -> None:
    api = _WindowApi({10: _Window(110, Rect(0, 0, 200, 200))}, (10,))
    candidates: dict[int, tuple[UiaShowCandidate, ...]] = {
        10: (
            _candidate(1, Rect(10, 10, 20, 20), enabled=False),
            _candidate(2, Rect(10, 40, 20, 20), offscreen=True),
            _candidate(3, Rect(10, 70, 3, 20)),
            _candidate(4, Rect(10, 100, 20, 20), control_type=50020),
            _candidate(5, Rect(10, 130, 20, 20)),
            _candidate(5, Rect(40, 130, 20, 20), preorder=5),
            _candidate(6, Rect(70, 130, 20, 20), preorder=6),
            _candidate(
                7,
                Rect(100, 130, 20, 20),
                preorder=7,
                control_type=50025,
                pattern=True,
            ),
            _candidate(
                8,
                Rect(130, 130, 20, 20),
                preorder=8,
                control_type=50033,
                pattern=True,
            ),
        )
    }
    enumerator, _provider, _ole32, _dpi = _enumerator(api, candidates)
    capture = enumerator.enumerate(10, time.monotonic() + 1.0)

    assert len(capture.targets) == 3
    assert capture.truncated is False
    assert capture.omitted_disabled == 1
    assert capture.omitted_geometry == 2
    assert any("duplicate_runtime_id" in value for value in capture.diagnostics)

    capped = enumerator.enumerate(1, time.monotonic() + 1.0)
    assert len(capped.targets) == 1
    assert capped.candidates_seen == len(candidates[10])
    assert capped.truncated is True
    assert any("max_targets_reached" in value for value in capped.diagnostics)

    mismatch, _provider, _ole32, _dpi = _enumerator(api, {10: (_candidate(7, Rect(10, 10, 20, 20)),)}, match=False)
    mismatch_capture = mismatch.enumerate(10, time.monotonic() + 1.0)
    assert not mismatch_capture.targets
    assert mismatch_capture.omitted_hit_test == 1


@pytest.mark.parametrize("max_targets,last_label", ((10, 11), (100, 121), (999, 1329)))
def test_zero_free_numbering_preserves_target_order_and_capacity(
    max_targets: int,
    last_label: int,
) -> None:
    api = _WindowApi({10: _Window(110, Rect(0, 0, 1000, 600))}, (10,))
    candidates = tuple(
        _candidate(
            index + 1,
            Rect(10 + index % 40 * 20, 10 + index // 40 * 20, 10, 10),
            preorder=index,
        )
        for index in range(max_targets + 1)
    )
    enumerator, _provider, _ole32, _dpi = _enumerator(
        api,
        {10: candidates},
        verify_targets=False,
    )

    capture = enumerator.enumerate(max_targets, time.monotonic() + 5.0)
    numbers = tuple(target.number for target in capture.targets)

    assert len(capture.targets) == max_targets
    assert numbers[:10] == (1, 2, 3, 4, 5, 6, 7, 8, 9, 11)
    assert numbers[-1] == last_label
    assert all("0" not in str(number) for number in numbers)
    assert numbers == tuple(sorted(set(numbers)))
    assert tuple(target.rect for target in capture.targets) == tuple(
        candidate.rect for candidate in candidates[:max_targets]
    )
    assert capture.candidates_seen == max_targets + 1
    assert capture.truncated
    assert f"show_target_max_targets_reached:limit={max_targets}" in capture.diagnostics


def test_excluded_tool_window_neither_occludes_nor_validates_target() -> None:
    api = _WindowApi(
        {
            5: _Window(105, Rect(0, 0, 100, 100), title="", tool=True),
            10: _Window(110, Rect(0, 0, 100, 100)),
        },
        (5, 10),
        foreground=10,
    )
    enumerator, _provider, _ole32, _dpi = _enumerator(
        api,
        {10: (_candidate(1, Rect(10, 10, 30, 30)),)},
    )

    covered = enumerator.enumerate(10, time.monotonic() + 1.0)
    exposed = enumerator.enumerate(10, time.monotonic() + 1.0, excluded_windows=(5,))

    assert not covered.targets
    assert covered.omitted_occluded == 1
    assert len(exposed.targets) == 1
    assert exposed.targets[0].window_ref.opaque_id.startswith("10:")


@pytest.mark.timeout(2)
def test_deadline_retains_foreground_results_and_late_worker_cannot_leak() -> None:
    api = _WindowApi(
        {
            10: _Window(110, Rect(0, 0, 100, 100)),
            20: _Window(120, Rect(150, 0, 100, 100)),
        },
        (10, 20),
        foreground=10,
    )
    blocker = threading.Event()
    enumerator, _provider, _ole32, _dpi = _enumerator(
        api,
        {
            10: (_candidate(1, Rect(10, 10, 20, 20)),),
            20: (_candidate(2, Rect(160, 10, 20, 20)),),
        },
        block_hwnd=20,
        blocker=blocker,
    )

    first = enumerator.enumerate(10, time.monotonic() + 0.04)
    assert [target.element_ref for target in first.targets]
    assert len(first.targets) == 1
    assert first.truncated is True
    assert first.captured_window_count == 1

    blocker.set()
    time.sleep(0.02)
    second = enumerator.enumerate(10, time.monotonic() + 1.0)
    assert len(first.targets) == 1
    assert len(second.targets) == 2


@pytest.mark.timeout(2)
def test_progressive_capture_publishes_complete_foreground_before_blocked_background() -> None:
    api = _WindowApi(
        {
            10: _Window(110, Rect(0, 0, 100, 100)),
            20: _Window(120, Rect(150, 0, 100, 100)),
        },
        (10, 20),
        foreground=10,
    )
    blocker = threading.Event()
    enumerator, _provider, _ole32, _dpi = _enumerator(
        api,
        {
            10: (
                _candidate(2, Rect(50, 10, 20, 20), preorder=1),
                _candidate(1, Rect(10, 10, 20, 20), preorder=0),
            ),
            20: (_candidate(3, Rect(160, 10, 20, 20)),),
        },
        block_hwnd=20,
        blocker=blocker,
    )

    operation = enumerator.begin_enumeration(10, time.monotonic() + 1.0)
    foreground = operation.wait_foreground()

    assert foreground is not None
    assert foreground.capture_stage == "foreground"
    assert [target.number for target in foreground.targets] == [1, 2]
    assert [target.uia_preorder_index for target in foreground.targets] == [0, 1]
    assert not operation.final_done

    blocker.set()
    final = operation.final_result()
    assert final.capture_stage == "final"
    assert final.targets[: len(foreground.targets)] == foreground.targets
    assert [target.number for target in final.targets] == [1, 2, 3]


@pytest.mark.timeout(2)
def test_progressive_capture_cancellation_suppresses_callback_and_late_result() -> None:
    api = _WindowApi(
        {
            10: _Window(110, Rect(0, 0, 100, 100)),
            20: _Window(120, Rect(150, 0, 100, 100)),
        },
        (10, 20),
        foreground=10,
    )
    blocker = threading.Event()
    enumerator, _provider, _ole32, _dpi = _enumerator(
        api,
        {
            10: (_candidate(1, Rect(10, 10, 20, 20)),),
            20: (_candidate(2, Rect(160, 10, 20, 20)),),
        },
        block_hwnd=20,
        blocker=blocker,
    )
    callback = threading.Event()
    operation = enumerator.begin_enumeration(10, time.monotonic() + 1.0)
    assert operation.wait_foreground() is not None
    operation.add_done_callback(callback.set)

    operation.cancel()
    operation.cancel()
    blocker.set()

    with pytest.raises(CancelledError):
        operation.final_result()
    assert not callback.is_set()


@pytest.mark.timeout(2)
def test_progressive_empty_foreground_waits_for_background_final_result() -> None:
    api = _WindowApi(
        {
            10: _Window(110, Rect(0, 0, 100, 100)),
            20: _Window(120, Rect(150, 0, 100, 100)),
        },
        (10, 20),
        foreground=10,
    )
    enumerator, _provider, _ole32, _dpi = _enumerator(
        api,
        {20: (_candidate(2, Rect(160, 10, 20, 20)),)},
    )

    operation = enumerator.begin_enumeration(10, time.monotonic() + 1.0)
    foreground = operation.wait_foreground()
    final = operation.final_result()

    assert foreground is not None
    assert foreground.targets == ()
    assert len(final.targets) == 1
    assert final.targets[0].window_rank == 1


@pytest.mark.timeout(2)
def test_background_session_opens_after_foreground_discovery_finishes() -> None:
    api = _WindowApi(
        {
            10: _Window(110, Rect(0, 0, 100, 100)),
            20: _Window(120, Rect(150, 0, 100, 100)),
        },
        (10, 20),
        foreground=10,
    )
    candidates = {
        10: (_candidate(1, Rect(10, 10, 20, 20)),),
        20: (_candidate(2, Rect(160, 10, 20, 20)),),
    }
    foreground_finished = threading.Event()

    class _TimedSession(_Session):
        def iter_candidates(
            self,
            hwnd: int,
            deadline_monotonic: float,
        ):  # type: ignore[no-untyped-def]
            del deadline_monotonic
            if hwnd == 10:
                try:
                    yield from self.candidates.get(hwnd, ())
                finally:
                    foreground_finished.set()
                return
            yield from self.candidates.get(hwnd, ())

    background_opened_after_foreground: list[bool] = []

    class _OrderingProvider(_Provider):
        def open(self, deadline_monotonic: float) -> _Session:
            if self.sessions:
                background_opened_after_foreground.append(
                    foreground_finished.is_set()
                )
            return super().open(deadline_monotonic)

    provider = _OrderingProvider(lambda: _TimedSession(candidates))
    enumerator = WindowsShowTargetEnumerator(
        api,
        provider,
        _Ole32(),
        _Dpi(),
        min_target_px=6,
        validation_timeout_ms=100,
        verify_targets=False,
        generation_sampler=lambda: 0,
    )

    capture = enumerator.enumerate(10, time.monotonic() + 1.0)

    assert len(capture.targets) == 2
    assert background_opened_after_foreground == [True]


@pytest.mark.timeout(2)
def test_blocked_foreground_owner_does_not_delay_independent_window_discovery() -> None:
    api = _WindowApi(
        {
            10: _Window(110, Rect(0, 0, 100, 100)),
            20: _Window(120, Rect(150, 0, 100, 100)),
        },
        (10, 20),
        foreground=10,
    )
    blocker = threading.Event()
    enumerator, _provider, _ole32, _dpi = _enumerator(
        api,
        {
            10: (_candidate(1, Rect(10, 10, 20, 20)),),
            20: (_candidate(2, Rect(160, 10, 20, 20)),),
        },
        block_hwnd=10,
        blocker=blocker,
    )

    capture = enumerator.enumerate(10, time.monotonic() + 0.04)

    assert len(capture.targets) == 1
    assert capture.targets[0].window_ref.opaque_id.startswith("20:")
    assert capture.captured_window_count == 1
    assert capture.truncated is True
    blocker.set()


@pytest.mark.timeout(2)
def test_blocked_hit_test_does_not_serialize_independent_candidates() -> None:
    api = _WindowApi({10: _Window(110, Rect(0, 0, 120, 100))}, (10,))
    blocker = threading.Event()
    second_started = threading.Event()
    candidates: dict[int, tuple[UiaShowCandidate, ...]] = {
        10: (
            _candidate(1, Rect(10, 10, 20, 20)),
            _candidate(2, Rect(60, 10, 20, 20), preorder=1),
        )
    }

    class _BlockingHitSession(_Session):
        def element_matches_point(
            self,
            runtime_id: tuple[int, ...],
            point: PhysicalPoint,
            deadline_monotonic: float,
        ) -> bool:
            del point, deadline_monotonic
            if runtime_id == (1,):
                blocker.wait(1.0)
            else:
                second_started.set()
            return True

    provider = _Provider(lambda: _BlockingHitSession(candidates))
    enumerator = WindowsShowTargetEnumerator(
        api,
        provider,
        _Ole32(),
        _Dpi(),
        min_target_px=6,
        validation_timeout_ms=100,
        generation_sampler=lambda: 0,
    )

    capture = enumerator.enumerate(10, time.monotonic() + 0.06)

    assert second_started.is_set()
    assert [target.rect for target in capture.targets] == [Rect(60, 10, 20, 20)]
    assert capture.truncated is True
    blocker.set()


def test_validator_distinguishes_owner_and_element_mismatch() -> None:
    api = _WindowApi({10: _Window(110, Rect(0, 0, 100, 100))}, (10,))
    enumerator, provider, _ole32, _dpi = _enumerator(
        api,
        {10: (_candidate(1, Rect(10, 10, 20, 20)),)},
    )
    target = enumerator.enumerate(10, time.monotonic() + 1.0).targets[0]
    assert enumerator.validate(target) == "valid"

    api.forced_hit = 999
    assert enumerator.validate(target) == "owner_mismatch"
    api.forced_hit = None
    provider.session_factory = lambda: _Session({}, match=False)
    assert enumerator.validate(target) == "element_mismatch"


def test_non_windows_factory_is_lazy_and_reports_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("voice_muffin.platform.show_targets.sys.platform", "linux")
    enumerator = create_show_target_enumerator(ShowConfig(), ContextConfig())
    assert isinstance(enumerator, UnavailableShowTargetEnumerator)
    capture = enumerator.enumerate(10, time.monotonic() + 1.0)
    assert not capture.targets
    assert capture.input_observation_status == "unavailable"
    assert any("platform=linux" in value for value in capture.diagnostics)


def test_input_evidence_distinguishes_absent_stopped_and_failed_sources() -> None:
    absent = InputEvidenceSampler(lambda: 4, None).before_capture()
    assert absent.status == "unavailable"
    assert absent.environment_generation == 4
    assert absent.counts == ()

    stopped_source = _InputSource()
    stopped_source.running = False
    stopped = InputEvidenceSampler(
        stopped_source.generation,
        stopped_source,
    ).before_capture()
    assert stopped.status == "stopped"
    assert stopped.counts == ()

    class FailedCounts(_InputSource):
        def counts(self) -> dict[str, int]:
            raise RuntimeError("count failure")

    failed_source = FailedCounts()
    failed = InputEvidenceSampler(
        failed_source.generation,
        failed_source,
    ).before_capture()
    assert failed.status == "failed"
    assert failed.counts == ()
    assert any("count failure" in value for value in failed.diagnostics)
