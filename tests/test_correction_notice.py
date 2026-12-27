# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Transient "no correction alternatives" notice after an empty `correct that`."""

from __future__ import annotations

import ctypes
import time
from collections import deque
from dataclasses import replace

import pytest

from tests.test_command_session_m23b import _run
from tests.test_correction_chooser_m130 import _Bindings, _renderer, _snapshot
from tests.test_correction_m131 import _live_selection_session
from tests.test_mixed_programs import config
from voice_muffin.context.model import Rect
from voice_muffin.core.config import LexiconChooserConfig, load_config_text
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.platform.caret_geometry import (
    AnchorAttempt,
    CaretAnchor,
    CaretAnchorDiagnostics,
    CaretAnchorObservation,
)
from voice_muffin.platform.correction_chooser import (
    NO_CORRECTION_CANDIDATES_NOTICE,
    CorrectionChooserAck,
    CorrectionChooserChoice,
    UnavailableCorrectionChooserRenderer,
)
from voice_muffin.platform.windows.correction_chooser import (
    CtypesCorrectionChooserBindings,
    NativeChooserEvent,
    WindowsCorrectionChooserRenderer,
    _NativeFrame,
)
from voice_muffin.runtime.events import (
    CorrectionNotice,
    CorrectionOffered,
    PlanExecuted,
    PreviousDictationCommandResolved,
)

_ANCHOR = CaretAnchor(Rect(40, 60, 2, 18), "explicit")
_WM_LBUTTONDOWN = 0x0201
_WM_LBUTTONUP = 0x0202
_WM_MOUSEWHEEL = 0x020A


def _with_notice(seconds: float):
    app_config = config()
    chooser = replace(app_config.lexicon.chooser, no_candidates_notice_s=seconds)
    return replace(app_config, lexicon=replace(app_config.lexicon, chooser=chooser))


def _wait_for(predicate, timeout_s: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def _notice(events) -> CorrectionNotice:
    notices = [event for event in events if isinstance(event, CorrectionNotice)]
    assert len(notices) == 1
    return notices[0]


class _NoAnchor:
    def diagnostics(self) -> CaretAnchorDiagnostics:
        return CaretAnchorDiagnostics(True)

    def observe(self, _window) -> CaretAnchorObservation:
        attempt = AnchorAttempt("text_pattern2", "unavailable", "no_caret_range")
        return CaretAnchorObservation(
            "unavailable", None, None, None, (attempt,), time.monotonic(), 2.5,
        )

    def stop(self, _deadline: float) -> bool:
        return True


def _timed_out_notice(_anchor, _text, _seconds) -> CorrectionChooserAck:
    return CorrectionChooserAck(
        "notice", "timeout", detail="correction_chooser_notice_ack_timeout",
    )


def _broken_notice(_anchor, _text, _seconds) -> CorrectionChooserAck:
    raise RuntimeError("notice paint failed")


def test_notice_duration_config_accepts_zero_and_rejects_invalid() -> None:
    loaded = load_config_text("[lexicon.chooser]\nno_candidates_notice_s = 0.25\n")
    assert loaded.lexicon.chooser.no_candidates_notice_s == 0.25
    assert LexiconChooserConfig(no_candidates_notice_s=0).no_candidates_notice_s == 0.0
    with pytest.raises(ValueError, match="no_candidates_notice_s"):
        LexiconChooserConfig(no_candidates_notice_s=-1)
    with pytest.raises(TypeError, match="no_candidates_notice_s"):
        LexiconChooserConfig(no_candidates_notice_s=True)


def test_empty_correction_flashes_notice_without_changing_refusal(tmp_path) -> None:
    session, backend, chooser, _pointer = _live_selection_session(
        tmp_path, selected="qzxv", app_config=_with_notice(0.75),
    )
    outcome, events = _run(session, "opening", "correct that")
    assert outcome.details == "no_correction_candidates"
    assert not any(isinstance(event, CorrectionOffered) for event in events)
    assert chooser.snapshot is None
    assert [(text, seconds) for _anchor, text, seconds in chooser.notices] == [
        (NO_CORRECTION_CANDIDATES_NOTICE, 0.75),
    ]
    notice = _notice(events)
    assert (notice.status, notice.text, notice.duration_s) == (
        "shown", NO_CORRECTION_CANDIDATES_NOTICE, 0.75,
    )
    assert (notice.anchor_status, notice.anchor_source) == ("available", "gui_thread")
    # The renderer's painted geometry reaches the diagnostic event.
    assert notice.popup_rect == Rect(100, 121, 260, 27) and notice.placement == "below"
    kinds = [type(event) for event in events]
    assert (
        kinds.index(PreviousDictationCommandResolved)
        < kinds.index(CorrectionNotice)
        < kinds.index(PlanExecuted)
    )
    assert session._correction_controller.admission() is None
    assert backend.selection_mutations == []
    assert not session._worker_errors


def test_zero_duration_disables_notice_but_keeps_evidence(tmp_path) -> None:
    session, _backend, chooser, _pointer = _live_selection_session(
        tmp_path, selected="qzxv", app_config=_with_notice(0),
    )
    outcome, events = _run(session, "opening", "correct that")
    assert outcome.details == "no_correction_candidates"
    assert chooser.notices == []
    notice = _notice(events)
    assert (notice.status, notice.popup_rect) == ("disabled", None)


def test_offer_with_candidates_shows_no_notice(tmp_path) -> None:
    session, _backend, chooser, _pointer = _live_selection_session(tmp_path)
    outcome, events = _run(session, "opening", "correct that")
    assert outcome.status == "success"
    assert chooser.snapshot is not None
    assert chooser.notices == []
    assert not any(isinstance(event, CorrectionNotice) for event in events)


def test_missing_lexicon_store_also_flashes_notice(tmp_path) -> None:
    session, _backend, chooser, _pointer = _live_selection_session(
        tmp_path, app_config=_with_notice(0.75),
    )
    session._lexicon_store = None  # refuses before any candidate search
    outcome, events = _run(session, "opening", "correct that")
    assert outcome.details == "no_correction_candidates"
    assert [text for _anchor, text, _seconds in chooser.notices] == [
        NO_CORRECTION_CANDIDATES_NOTICE,
    ]
    assert _notice(events).status == "shown"


def test_missing_caret_anchor_skips_notice_with_evidence(tmp_path) -> None:
    session, _backend, chooser, _pointer = _live_selection_session(
        tmp_path, selected="qzxv", app_config=_with_notice(0.75),
    )
    session._caret_anchor_provider = _NoAnchor()
    outcome, events = _run(session, "opening", "correct that")
    assert outcome.details == "no_correction_candidates"
    assert chooser.notices == []
    notice = _notice(events)
    assert (notice.status, notice.anchor_status, notice.anchor_ms) == (
        "anchor_unavailable", "unavailable", 2.5,
    )
    assert notice.anchor_attempts == ("text_pattern2:unavailable:no_caret_range",)
    assert not session._worker_errors  # a skipped notice is not a failure


@pytest.mark.parametrize(
    ("show_notice", "status", "detail"),
    [
        (_timed_out_notice, "timeout", "correction_chooser_notice_ack_timeout"),
        (_broken_notice, "error", "notice paint failed"),
    ],
)
def test_notice_failure_is_reported_without_changing_the_refusal(
    tmp_path, show_notice, status, detail,
) -> None:
    session, _backend, chooser, _pointer = _live_selection_session(
        tmp_path, selected="qzxv", app_config=_with_notice(0.75),
    )
    chooser.show_notice = show_notice
    outcome, events = _run(session, "opening", "correct that")
    assert outcome.details == "no_correction_candidates"
    notice = _notice(events)
    assert notice.status == status and detail in notice.detail
    assert len(session._worker_errors) == 1
    assert detail in session._worker_errors[0]


def test_terminal_line_reports_notice_status_anchor_and_geometry() -> None:
    shown = _format_event(CorrectionNotice(
        "utt-7", "shown", NO_CORRECTION_CANDIDATES_NOTICE, 1.5,
        anchor_status="available", anchor_source="text_pattern2",
        anchor_attempts=("text_pattern2:accepted:caret_range",), anchor_ms=3.0,
        popup_rect=Rect(100, 121, 260, 27), placement="below", presentation_ms=4.0,
    ))
    assert shown.startswith("utt-7 correction_notice status=shown ")
    for token in (
        f"text={NO_CORRECTION_CANDIDATES_NOTICE!r}", "duration_s=1.50",
        "anchor_status=available", "anchor=text_pattern2",
        "anchor_attempts=('text_pattern2:accepted:caret_range',)", "anchor_ms=3.0",
        "popup_rect=(100,121,260,27)", "placement=below", "presentation_ms=4.0",
        "detail=''",
    ):
        assert token in shown
    disabled = _format_event(
        CorrectionNotice("utt-7", "disabled", NO_CORRECTION_CANDIDATES_NOTICE, 0.0)
    )
    for token in ("status=disabled", "anchor_status=-", "popup_rect=-", "placement=-"):
        assert token in disabled


def test_renderer_notice_hides_itself_and_never_becomes_an_offer() -> None:
    bindings = _Bindings()
    renderer = _renderer(bindings)
    try:
        ack = renderer.show_notice(_ANCHOR, NO_CORRECTION_CANDIDATES_NOTICE, 0.05)
        assert ack.action == "notice" and ack.status == "shown"
        # Painted geometry is acknowledged for diagnostics...
        assert ack.popup_rect == Rect(40, 84, 300, 28) and ack.placement == "below"
        assert f"notice:{NO_CORRECTION_CANDIDATES_NOTICE}" in bindings.calls
        diagnostics = renderer.diagnostics()
        # ...but a notice never becomes the chooser's visible offer layout.
        assert not diagnostics.visible and diagnostics.current_epoch is None
        assert diagnostics.popup_rect is None
        assert _wait_for(lambda: "hide" in bindings.calls)
    finally:
        assert renderer.stop(time.monotonic() + 1.0)


def test_offer_after_notice_cancels_the_notice_timer() -> None:
    bindings = _Bindings()
    renderer = _renderer(bindings)
    try:
        renderer.show_notice(_ANCHOR, NO_CORRECTION_CANDIDATES_NOTICE, 0.05)
        assert renderer.show(_snapshot()).status == "shown"
        hides_after_offer = bindings.calls.count("hide")
        time.sleep(0.15)
        # The expired notice deadline must not hide the replacement offer.
        assert bindings.calls.count("hide") == hides_after_offer
        assert renderer.diagnostics().visible
    finally:
        assert renderer.stop(time.monotonic() + 1.0)


def test_choice_events_during_a_notice_are_rejected() -> None:
    bindings = _Bindings()
    renderer = _renderer(bindings)
    try:
        renderer.show_notice(_ANCHOR, NO_CORRECTION_CANDIDATES_NOTICE, 5.0)
        bindings.events.append(NativeChooserEvent(
            "choice", CorrectionChooserChoice(1, 0, "1", 812, (50, 90), 10),
        ))
        assert _wait_for(lambda: renderer.diagnostics().rejected_stale_clicks == 1)
        assert renderer.drain_choices() == ()
    finally:
        assert renderer.stop(time.monotonic() + 1.0)


def test_direct_click_dismisses_notice_and_cancels_its_timer() -> None:
    now = [100.0]
    bindings = _Bindings()
    renderer = WindowsCorrectionChooserRenderer(
        font_size_px=16, font_scale_multipliers=((100, 1),), max_choices=9,
        acknowledgement_timeout_ms=300, bindings=bindings, monotonic=lambda: now[0],
    )
    try:
        renderer.show_notice(_ANCHOR, NO_CORRECTION_CANDIDATES_NOTICE, 1.0)
        bindings.events.append(NativeChooserEvent("notice_dismissed"))
        # The frozen clock never reaches the deadline, so only the click can hide it.
        assert _wait_for(lambda: bindings.calls.count("hide") == 1)
        now[0] = 200.0
        bindings.events.append(NativeChooserEvent("notice_dismissed"))
        time.sleep(0.05)
        # Neither the cancelled deadline nor a stray late click hides anything again.
        assert bindings.calls.count("hide") == 1
        # Control: an undismissed notice still expires on this clock.
        renderer.show_notice(_ANCHOR, NO_CORRECTION_CANDIDATES_NOTICE, 1.0)
        now[0] = 300.0
        assert _wait_for(lambda: bindings.calls.count("hide") == 2)
    finally:
        assert renderer.stop(now[0] + 1.0)


def _notice_click_bindings() -> tuple[CtypesCorrectionChooserBindings, list[int]]:
    message_time = [5_000]

    class User32:
        def GetMessageTime(self) -> int:
            return message_time[0]

    bindings = object.__new__(CtypesCorrectionChooserBindings)
    bindings._user32 = User32()
    bindings._surface = None  # the host's hide is a no-op without a window
    bindings._events = deque(maxlen=128)
    bindings._presented_input_timestamp_ms = 4_000
    bindings._press = None
    bindings._pointer = None
    bindings._hovered_choice = None
    bindings._tracking_leave = False
    bindings._shown = False
    bindings._snapshot = None
    bindings._paint_result = None
    bindings._rows = []
    bindings._column = None
    bindings._scroll_captions = {}
    bindings._scroll_up_rect = None
    bindings._scroll_down_rect = None
    bindings._notice_visible = True
    bindings._notice_press = False
    return bindings, message_time


def test_notice_eats_clicks_and_a_full_click_on_it_dismisses_it() -> None:
    bindings, message_time = _notice_click_bindings()

    def send(message: int, wparam: int = 0) -> None:
        assert bindings._handle_input_message(812, message, wparam, (20 << 16) | 30) == 0

    send(_WM_LBUTTONUP)  # a release whose press landed elsewhere
    send(_WM_MOUSEWHEEL, 120 << 16)  # eaten without a chooser scroll event
    assert bindings.drain_events() == ()
    message_time[0] = 3_000  # input queued before the notice was presented
    send(_WM_LBUTTONDOWN)
    send(_WM_LBUTTONUP)
    assert bindings.drain_events() == ()
    message_time[0] = 5_000
    send(_WM_LBUTTONDOWN)
    assert bindings.drain_events() == ()  # dismissal waits for the release
    send(_WM_LBUTTONUP)
    assert [event.kind for event in bindings.drain_events()] == ["notice_dismissed"]
    bindings.hide()
    send(_WM_LBUTTONDOWN)
    send(_WM_LBUTTONUP)
    assert bindings.drain_events() == ()  # a hidden notice cannot be dismissed again
    bindings._notice_visible = True
    bindings._layout_and_paint = lambda snapshot: None
    bindings.paint(_snapshot())
    assert not bindings._notice_visible  # a real offer replaces notice mode


def test_paint_notice_window_is_exactly_the_notice() -> None:
    presented: list[tuple[int, int, Rect]] = []
    drawn: list[str] = []
    buffers: list[ctypes.Array[ctypes.c_ubyte]] = []

    class Gdi:
        def SelectObject(self, _dc: int, _handle: int) -> int:
            return 99

        def GetTextExtentPoint32W(self, _dc: int, _text: str, _length: int, size) -> int:
            size._obj.cx, size._obj.cy = 180, 19
            return 1

        def SetBkMode(self, _dc: int, _mode: int) -> int:
            return 1

        def SetTextColor(self, _dc: int, _color: int) -> int:
            return 0

        def GdiFlush(self) -> int:
            return 1

    class User32:
        def DrawTextW(self, _dc: int, text: str, _count: int, _rect, _flags: int) -> int:
            drawn.append(text)
            return 19

    def ensure_frame(width: int, height: int) -> None:
        buffer = (ctypes.c_ubyte * (width * height * 4))()
        buffers.append(buffer)
        bindings._frame = _NativeFrame(
            22, 0, 0, ctypes.addressof(buffer), width, height, width * 4,
        )

    def present(frame: _NativeFrame, bounds: Rect, **_options: object) -> None:
        presented.append((frame.width, frame.height, bounds))

    bindings, _message_time = _notice_click_bindings()
    bindings._notice_visible = False
    bindings._gdi32 = Gdi()
    bindings._user32 = User32()
    bindings._measure_dc = 7
    bindings._font_size_px = 14
    bindings._font_scale_multipliers = ((100, 1),)
    bindings._monotonic = time.monotonic
    bindings._frame = None
    bindings._monitor_geometry = lambda _rect: (1, Rect(0, 0, 1920, 1040), 96)
    bindings._font = lambda _dpi, _size: 55
    bindings._ensure_frame = ensure_frame
    bindings._fill = lambda _dc, _rect, _color: None
    bindings._present = present

    result = bindings.paint_notice(_ANCHOR, NO_CORRECTION_CANDIDATES_NOTICE)

    popup = result.popup_rect
    # The window is the notice itself, so no invisible margin catches clicks beside it.
    assert presented == [(popup.width, popup.height, popup)]
    alpha = bytes(buffers[-1])[3::4]
    rows = [alpha[y * popup.width:(y + 1) * popup.width] for y in range(popup.height)]
    # Opaque but for its round corners, whose clicks also reach the app below.
    assert all(set(row[popup.height // 2:-(popup.height // 2)]) == {255} for row in rows)
    assert set(rows[popup.height // 2]) == {255}
    assert rows[0][0] == rows[0][-1] == rows[-1][0] == 0
    assert popup.width >= 180 and popup.height >= 19  # the measured text fits
    assert result.placement == "below"
    assert popup.y >= _ANCHOR.rect.y + _ANCHOR.rect.height  # the caret line stays visible
    assert result.row_rects == () and result.layouts == ()
    assert drawn == [NO_CORRECTION_CANDIDATES_NOTICE]
    assert bindings._notice_visible  # a direct click can now dismiss it


def test_unavailable_renderer_reports_notice_truthfully() -> None:
    renderer = UnavailableCorrectionChooserRenderer()
    ack = renderer.show_notice(_ANCHOR, NO_CORRECTION_CANDIDATES_NOTICE, 1.5)
    assert ack.action == "notice" and ack.status == "unavailable"
    with pytest.raises(ValueError, match="one nonempty line"):
        renderer.show_notice(_ANCHOR, "two\nlines", 1.5)
    with pytest.raises(ValueError, match="duration"):
        renderer.show_notice(_ANCHOR, NO_CORRECTION_CANDIDATES_NOTICE, 0)
