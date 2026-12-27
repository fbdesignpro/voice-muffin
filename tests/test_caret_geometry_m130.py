# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from collections import deque

import pytest

from voice_muffin.context.model import Rect, WindowRef
from voice_muffin.platform.caret_geometry import (
    CARET_ANCHOR_SOURCES,
    AnchorAttempt,
    CaretAnchor,
    CaretAnchorObservation,
    UnavailableCaretAnchorProvider,
    create_caret_anchor_provider,
    explicit_caret_observation,
)
from voice_muffin.platform.windows.caret_geometry import (
    NativeForeground,
    NativeGuiThreadInfo,
    UiaAnchorResult,
    WindowsCaretAnchorProvider,
    parse_uia_bounding_rect,
    parse_uia_rectangles,
)

_WINDOW = WindowRef("windows", "hwnd=100;pid=20;created=30")
_FOREGROUND = NativeForeground(100, _WINDOW, Rect(-120, 40, 900, 700))


class _Native:
    def __init__(self) -> None:
        self.foregrounds: deque[NativeForeground | None] = deque([_FOREGROUND])
        self.gui = NativeGuiThreadInfo()
        self.converted: Rect | None = None
        self.rects: dict[int, Rect] = {100: _FOREGROUND.rect}
        self.roots: dict[int, int] = {100: 100}
        self.valid: set[int] = {100}
        self.visible: set[int] = {100}

    def capture_foreground(self) -> NativeForeground | None:
        if len(self.foregrounds) > 1:
            return self.foregrounds.popleft()
        return self.foregrounds[0]

    def gui_thread_info(self, _foreground_hwnd: int) -> NativeGuiThreadInfo | None:
        return self.gui

    def caret_rect_to_physical(self, _hwnd: int, _rect: Rect) -> Rect | None:
        return self.converted

    def window_rect(self, hwnd: int) -> Rect | None:
        return self.rects.get(hwnd)

    def root_window(self, hwnd: int) -> int:
        return self.roots.get(hwnd, hwnd)

    def is_window(self, hwnd: int) -> bool:
        return hwnd in self.valid

    def is_window_visible(self, hwnd: int) -> bool:
        return hwnd in self.visible

    def virtual_screen(self) -> Rect:
        return Rect(-1920, -1080, 3840, 2160)


class _Session:
    def __init__(self, results: dict[str, UiaAnchorResult]) -> None:
        self.results = results
        self.calls: list[str] = []
        self.closed = False

    def attempt(
        self,
        source: str,
        _foreground: NativeForeground,
        _deadline_monotonic: float,
    ) -> UiaAnchorResult:
        self.calls.append(source)
        return self.results.get(source, UiaAnchorResult("unavailable", "not_supported"))

    def close(self) -> None:
        self.closed = True


def _provider(
    native: _Native,
    results: dict[str, UiaAnchorResult],
) -> WindowsCaretAnchorProvider:
    return WindowsCaretAnchorProvider(
        attempt_timeout_ms=100,
        native=native,
        uia_session_factory=lambda _generation: _Session(results),  # type: ignore[arg-type]
    )


@pytest.mark.parametrize("winning_source", CARET_ANCHOR_SOURCES)
def test_every_anchor_source_wins_in_the_documented_order(winning_source: str) -> None:
    native = _Native()
    results: dict[str, UiaAnchorResult] = {}
    expected = Rect(25, 30, 2, 18)
    if winning_source in {"text_pattern2", "text_selection", "focused_element"}:
        results[winning_source] = UiaAnchorResult("available", "fixture", expected)
    if winning_source == "gui_thread":
        native.gui = NativeGuiThreadInfo(200, 201, Rect(1, 2, 0, 18))
        native.roots[201] = 100
        native.converted = expected
    elif winning_source == "focused_window":
        native.gui = NativeGuiThreadInfo(200, 0, None)
        native.rects[200] = Rect(10, 20, 400, 300)
        native.roots[200] = 100
        native.valid.add(200)
        native.visible.add(200)
        expected = Rect(11, 318, 1, 1)
    elif winning_source == "foreground_window":
        expected = Rect(330, 390, 1, 1)
    provider = _provider(native, results)

    try:
        observation = provider.observe()
    finally:
        assert provider.stop(time.monotonic() + 1.0)

    assert observation.status == "available"
    assert observation.anchor == CaretAnchor(expected, winning_source)  # type: ignore[arg-type]
    accepted = CARET_ANCHOR_SOURCES.index(winning_source)  # type: ignore[arg-type]
    assert tuple(attempt.source for attempt in observation.attempts) == CARET_ANCHOR_SOURCES
    assert observation.attempts[accepted].status == "accepted"
    assert all(
        attempt.status == "skipped"
        for attempt in observation.attempts[accepted + 1 :]
    )


def test_foreground_change_and_expected_window_mismatch_discard_geometry() -> None:
    changed = NativeForeground(
        101,
        WindowRef("windows", "hwnd=101;pid=21;created=31"),
        Rect(0, 0, 400, 300),
    )
    native = _Native()
    native.foregrounds = deque([_FOREGROUND, changed])
    provider = _provider(
        native,
        {"text_pattern2": UiaAnchorResult("available", "fixture", Rect(3, 4, 1, 9))},
    )
    try:
        assert provider.observe().status == "target_changed"
    finally:
        provider.stop(time.monotonic() + 1.0)

    mismatch_provider = _provider(_Native(), {})
    try:
        mismatch = mismatch_provider.observe(WindowRef("windows", "different"))
    finally:
        mismatch_provider.stop(time.monotonic() + 1.0)
    assert mismatch.status == "target_changed"
    assert mismatch.anchor is None
    assert {attempt.reason for attempt in mismatch.attempts} == {
        "expected_window_mismatch"
    }


def test_one_stalled_worker_is_replaced_once_and_late_result_is_discarded() -> None:
    entered = threading.Event()
    release = threading.Event()

    class BlockingSession(_Session):
        def __init__(self, generation: int) -> None:
            super().__init__({})
            self.generation = generation

        def attempt(
            self,
            source: str,
            foreground: NativeForeground,
            deadline_monotonic: float,
        ) -> UiaAnchorResult:
            if self.generation == 1 and source == "text_pattern2":
                entered.set()
                release.wait(1.0)
                return UiaAnchorResult("unavailable", "released_late")
            return UiaAnchorResult(
                "available",
                "replacement_caret",
                Rect(8, 9, 1, 12),
            )

    provider = WindowsCaretAnchorProvider(
        attempt_timeout_ms=10,
        native=_Native(),
        uia_session_factory=BlockingSession,  # type: ignore[arg-type]
    )
    first = provider.observe()
    assert entered.is_set()
    assert first.anchor is not None and first.anchor.source == "foreground_window"
    assert first.attempts[0].status == "timeout"
    assert first.attempts[1].reason == "provider_busy"

    second = provider.observe()
    assert second.anchor == CaretAnchor(Rect(8, 9, 1, 12), "text_pattern2")
    assert provider.diagnostics().worker_replacements == 1

    release.set()
    deadline = time.monotonic() + 1.0
    while provider.diagnostics().late_results_discarded == 0 and time.monotonic() < deadline:
        provider.observe()
        time.sleep(0.005)
    diagnostics = provider.diagnostics()
    assert diagnostics.worker_generation == 2
    assert diagnostics.worker_replacements == 1
    assert diagnostics.late_results_discarded == 1
    assert provider.stop(time.monotonic() + 1.0)


def test_rectangle_parsing_preserves_negative_coordinates_and_width_semantics() -> None:
    assert parse_uia_rectangles((-10.2, 2.2, 0.0, 14.1)) == (
        Rect(-11, 2, 1, 15),
    )
    assert parse_uia_rectangles((1, 2, 3)) == ()
    assert parse_uia_rectangles((1, 2, float("nan"), 4)) == ()
    # Sequence-shaped bounding values are x/y/width/height, not edge coordinates.
    assert parse_uia_bounding_rect((100, 100, 20, 10)) == Rect(100, 100, 20, 10)


def test_neutral_contracts_are_immutable_and_unavailable_fallback_is_truthful() -> None:
    observation = explicit_caret_observation(Rect(-20, 30, 2, 18), monotonic=lambda: 4.0)
    assert observation.anchor == CaretAnchor(Rect(-20, 30, 2, 18), "explicit")
    with pytest.raises(ValueError):
        CaretAnchorObservation("available", None, None, None, (), 0.0, 0.0)
    with pytest.raises(ValueError):
        AnchorAttempt("explicit", "accepted", "invalid")  # type: ignore[arg-type]
    fallback = UnavailableCaretAnchorProvider("fixture", monotonic=lambda: 5.0)
    unavailable = fallback.observe()
    assert unavailable.status == "unavailable"
    assert all(attempt.status == "skipped" for attempt in unavailable.attempts)
    assert fallback.stop(6.0)
    assert fallback.stop(6.0)
    assert not create_caret_anchor_provider(live=False).diagnostics().available
