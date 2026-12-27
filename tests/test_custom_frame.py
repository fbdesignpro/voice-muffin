# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The main window's custom caption: frame calculation and hit-test routing."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from ctypes import wintypes
from typing import Any
from unittest.mock import Mock

import pytest

from voice_muffin.platform.windows.custom_frame import (
    _LIVE_FRAMES,
    HTCAPTION,
    HTCLIENT,
    HTTOP,
    HTTOPLEFT,
    HTTOPRIGHT,
    HTTRANSPARENT,
    WM_MOUSEMOVE,
    WM_NCCALCSIZE,
    WM_NCDESTROY,
    WM_NCHITTEST,
    WM_NCMOUSEMOVE,
    CustomFrame,
)

WRAPPER, ROOT, STRIP = 100, 200, 300
APPLY = 0xC123
HTLEFT = 10
# Physical pixels: the strip's screen rectangle, Windows' frame thickness, the buttons.
STRIP_RECT = (10, 20, 610, 65)
THICKNESS = 11
BUTTONS = 138


class _Api:
    """Fake user32, comctl32 and dwmapi around one window state."""

    def __init__(self, *, strip: tuple[int, int, int, int] = STRIP_RECT) -> None:
        self.strip = strip
        self.zoomed = False
        self.default = HTCLIENT
        user32 = self.user32 = Mock()
        user32.GetAncestor.return_value = WRAPPER
        user32.RegisterWindowMessageW.return_value = APPLY
        user32.IsZoomed.side_effect = lambda _hwnd: self.zoomed
        user32.GetWindowLongW.return_value = 0x00040000  # WS_THICKFRAME
        user32.GetDpiForWindow.return_value = 144
        user32.GetSystemMetricsForDpi.side_effect = lambda index, _dpi: {33: 6, 92: 5}[index]
        user32.GetWindowRect.side_effect = self._window_rect
        user32.ScreenToClient.side_effect = self._to_client
        user32.PostMessageW.return_value = 1
        comctl32 = self.comctl32 = Mock()
        comctl32.SetWindowSubclass.return_value = 1
        comctl32.RemoveWindowSubclass.return_value = 1
        comctl32.DefSubclassProc.side_effect = lambda *_args: self.default
        self.dwmapi = Mock()

    def _window_rect(self, hwnd: int, pointer: Any) -> int:
        assert hwnd == STRIP
        rect = pointer._obj
        rect.left, rect.top, rect.right, rect.bottom = self.strip
        return 1

    def _to_client(self, hwnd: int, pointer: Any) -> int:
        assert hwnd == STRIP
        point = pointer._obj
        point.x -= self.strip[0]
        point.y -= self.strip[1]
        return 1

    def frame(self) -> CustomFrame:
        return CustomFrame(user32=self.user32, comctl32=self.comctl32, dwmapi=self.dwmapi)

    def subclass_ids(self) -> dict[int, int]:
        return {call.args[0]: call.args[2] for call in self.comctl32.SetWindowSubclass.call_args_list}


def _attached(api: _Api) -> tuple[CustomFrame, dict[int, int]]:
    frame = api.frame()
    frame.buttons_width = BUTTONS
    assert frame.attach(ROOT, STRIP)
    return frame, api.subclass_ids()


def _send(frame: CustomFrame, ids: dict[int, int], hwnd: int, message: int,
          wp: int = 0, lp: int = 0) -> int:
    # As Windows calls a subclass procedure: the window and its subclass id.
    return frame._dispatch(hwnd, message, wp, lp, ids[hwnd], 0)


def _point(x: int, y: int) -> int:
    return (y & 0xFFFF) << 16 | (x & 0xFFFF)


@pytest.fixture(autouse=True)
def _forget_live_frames() -> Any:
    yield
    _LIVE_FRAMES.clear()


def test_attach_waits_until_tk_has_created_the_decorated_window() -> None:
    api = _Api()
    api.user32.GetAncestor.return_value = ROOT
    frame = api.frame()

    assert not frame.attach(ROOT, STRIP)
    api.comctl32.SetWindowSubclass.assert_not_called()
    api.user32.PostMessageW.assert_not_called()


def test_attach_subclasses_the_three_windows_once_and_posts_the_frame_change() -> None:
    api = _Api()
    frame, ids = _attached(api)

    assert set(ids) == {WRAPPER, ROOT, STRIP}
    assert len(set(ids.values())) == 3
    api.user32.PostMessageW.assert_called_once_with(WRAPPER, APPLY, 0, 0)
    corners = api.dwmapi.DwmSetWindowAttribute.call_args.args
    assert corners[0] == WRAPPER and corners[2]._obj.value != 0
    assert frame in _LIVE_FRAMES

    assert frame.attach(ROOT, STRIP)
    assert api.comctl32.SetWindowSubclass.call_count == 3
    assert api.user32.PostMessageW.call_count == 1


def test_a_recreated_tk_window_moves_the_subclass() -> None:
    api = _Api()
    frame, ids = _attached(api)

    frame.attach(201, STRIP)

    api.comctl32.RemoveWindowSubclass.assert_called_once_with(ROOT, frame._callback, ids[ROOT])
    assert api.subclass_ids()[201] == ids[ROOT]
    assert frame.root == 201


def test_the_posted_frame_change_runs_inside_the_window_procedure() -> None:
    api = _Api()
    frame, ids = _attached(api)
    assert not frame.applied  # Posted, not made yet.

    assert _send(frame, ids, WRAPPER, APPLY) == 0

    assert frame.applied
    flags = api.user32.SetWindowPos.call_args.args[-1]
    assert flags & 0x0020  # SWP_FRAMECHANGED
    api.comctl32.DefSubclassProc.assert_not_called()


def _default_client_area(rect: wintypes.RECT) -> Any:
    # Windows' own answer: borders on every side and the caption on top.
    def compute(*_args: object) -> int:
        rect.left += THICKNESS
        rect.right -= THICKNESS
        rect.bottom -= THICKNESS
        rect.top += THICKNESS + 34
        return 0
    return compute


@pytest.mark.parametrize("zoomed", [False, True])
def test_the_caption_rows_join_the_client_area(zoomed: bool) -> None:
    api = _Api()
    frame, ids = _attached(api)
    api.zoomed = zoomed
    rect = wintypes.RECT(0, 0, 1000, 700)
    api.comctl32.DefSubclassProc.side_effect = _default_client_area(rect)

    _send(frame, ids, WRAPPER, WM_NCCALCSIZE, 1, ctypes.addressof(rect))

    assert (rect.left, rect.right, rect.bottom) == (THICKNESS, 1000 - THICKNESS, 700 - THICKNESS)
    # A maximized window hangs its frame off screen; its strip starts below that overhang.
    assert rect.top == (THICKNESS if zoomed else 0)


def test_a_disabled_frame_leaves_the_native_caption() -> None:
    api = _Api()
    frame, ids = _attached(api)

    frame.disable()

    assert not frame.enabled
    assert api.user32.PostMessageW.call_count == 2
    assert api.dwmapi.DwmSetWindowAttribute.call_args.args[2]._obj.value == 0
    rect = wintypes.RECT(0, 0, 1000, 700)
    api.comctl32.DefSubclassProc.side_effect = _default_client_area(rect)
    _send(frame, ids, WRAPPER, WM_NCCALCSIZE, 1, ctypes.addressof(rect))
    assert rect.top == THICKNESS + 34
    api.comctl32.DefSubclassProc.side_effect = lambda *_args: HTCLIENT
    assert _send(frame, ids, ROOT, WM_NCHITTEST, lp=_point(100, 40)) == HTCLIENT


def test_tk_windows_under_the_strip_pass_hit_tests_to_the_frame() -> None:
    api = _Api()
    frame, ids = _attached(api)
    left, top, right, bottom = STRIP_RECT
    drag = _point(left + 90, top + 20)
    button = _point(right - BUTTONS + 20, top + 20)
    button_top_edge = _point(right - BUTTONS + 20, top + 2)

    assert _send(frame, ids, ROOT, WM_NCHITTEST, lp=drag) == HTTRANSPARENT
    assert _send(frame, ids, ROOT, WM_NCHITTEST, lp=_point(left + 90, bottom + 50)) == HTCLIENT
    assert _send(frame, ids, STRIP, WM_NCHITTEST, lp=drag) == HTTRANSPARENT
    # Tk keeps the caption buttons, except their top rows, which resize like any top edge.
    assert _send(frame, ids, STRIP, WM_NCHITTEST, lp=button) == HTCLIENT
    assert _send(frame, ids, STRIP, WM_NCHITTEST, lp=button_top_edge) == HTTRANSPARENT

    api.zoomed = True
    assert _send(frame, ids, STRIP, WM_NCHITTEST, lp=button_top_edge) == HTCLIENT


def test_the_frame_answers_caption_and_top_edge_for_the_strip() -> None:
    api = _Api()
    frame, ids = _attached(api)
    left, top, right, bottom = STRIP_RECT

    def hit(x: int, y: int) -> int:
        return _send(frame, ids, WRAPPER, WM_NCHITTEST, lp=_point(x, y))

    assert hit(left + 90, top + 20) == HTCAPTION
    assert hit(left + 90, top + 2) == HTTOP
    assert hit(left + 2, top + 2) == HTTOPLEFT
    assert hit(right - 2, top + 2) == HTTOPRIGHT
    assert hit(left + 90, bottom + 50) == HTCLIENT
    api.user32.GetWindowLongW.return_value = 0
    assert hit(left + 90, top + 2) == HTCAPTION
    api.user32.GetWindowLongW.return_value = 0x00040000
    api.zoomed = True
    assert hit(left + 90, top + 2) == HTCAPTION
    # Windows' own borders keep their answers.
    api.default = HTLEFT
    assert hit(left + 90, top + 20) == HTLEFT


def test_hit_tests_read_negative_screen_coordinates() -> None:
    # A monitor left of or above the primary one has negative coordinates.
    api = _Api(strip=(-1500, -300, -900, -255))
    frame, ids = _attached(api)

    assert _send(frame, ids, WRAPPER, WM_NCHITTEST, lp=_point(-1400, -280)) == HTCAPTION


def test_pointer_motion_over_the_caption_is_reported_to_the_strip() -> None:
    api = _Api()
    frame, ids = _attached(api)
    left, top, _, bottom = STRIP_RECT
    api.user32.PostMessageW.reset_mock()

    _send(frame, ids, WRAPPER, WM_NCMOUSEMOVE, HTCAPTION, _point(left + 90, top + 20))
    _send(frame, ids, WRAPPER, WM_NCMOUSEMOVE, HTLEFT, _point(left - 5, bottom + 50))

    api.user32.PostMessageW.assert_called_once_with(STRIP, WM_MOUSEMOVE, 0, _point(90, 20))


def test_callback_failures_are_recorded_and_the_message_still_forwarded() -> None:
    api = _Api()
    frame, ids = _attached(api)
    api.user32.GetWindowRect.side_effect = RuntimeError("rect failed")

    assert _send(frame, ids, ROOT, WM_NCHITTEST, lp=_point(100, 40)) == HTCLIENT
    assert isinstance(frame.error, RuntimeError)


def test_destroyed_windows_drop_their_subclasses_and_the_frame_reference() -> None:
    api = _Api()
    frame, ids = _attached(api)

    for hwnd in (STRIP, ROOT, WRAPPER):
        _send(frame, ids, hwnd, WM_NCDESTROY)

    removed = {call.args[0]: call.args[2] for call in api.comctl32.RemoveWindowSubclass.call_args_list}
    assert removed == ids
    assert not frame.enabled
    assert frame not in _LIVE_FRAMES


@pytest.mark.skipif(sys.platform != "win32", reason="the custom caption exists on Windows only")
def test_real_window_in_subprocess() -> None:
    # Real windows run isolated, as in test_gui_swiss_layout.
    result = subprocess.run(
        [sys.executable, "-c",
         ("import pytest; from tests import test_custom_frame as checks\n"
          "try:\n    checks._check_real_window()\n"
          "except pytest.skip.Exception as exc:\n    print('TK_SKIP:', exc)\n")],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if result.stdout.startswith("TK_SKIP:"):
        pytest.skip(result.stdout)


def _check_real_window() -> None:
    import tkinter
    from tkinter import TclError

    import customtkinter as ctk

    from voice_muffin.gui.title_bar import TitleBar

    try:
        root = ctk.CTk()
    except TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    root.geometry("600x400")
    root.grid_columnconfigure(0, weight=1)
    root.grid_rowconfigure(1, weight=1)
    bar = TitleBar(
        root, title="Voice Muffin", on_close=lambda: None,
        close_tooltip=lambda: ("Closes window ONLY", "Voice Muffin keeps running."),
    )
    bar.grid(row=0, column=0, sticky="ew")
    body = tkinter.Frame(root)
    body.grid(row=1, column=0, sticky="nsew")
    root.update()
    frame = CustomFrame()
    frame.buttons_width = bar.buttons_width
    assert frame.attach(root.winfo_id(), bar.winfo_id())
    # Topmost keeps the point tests below on this window wherever the tests run.
    root.attributes("-topmost", True)
    root.deiconify()
    root.update()

    user32 = ctypes.WinDLL("user32")
    user32.WindowFromPoint.argtypes = (wintypes.POINT,)
    user32.WindowFromPoint.restype = wintypes.HWND

    def window_at(x: int, y: int) -> int:
        point = wintypes.POINT(bar.winfo_rootx() + x, bar.winfo_rooty() + y)
        return int(user32.WindowFromPoint(point) or 0)

    window, client = wintypes.RECT(), wintypes.RECT()
    user32.GetWindowRect(wintypes.HWND(frame.wrapper), ctypes.byref(window))
    user32.GetClientRect(wintypes.HWND(frame.wrapper), ctypes.byref(client))
    assert frame.error is None
    # The caption's rows are client rows now: the strip starts at the window's top edge.
    assert bar.winfo_rooty() == window.top
    assert (client.right, client.bottom) == (root.winfo_width(), root.winfo_height())
    middle = bar.winfo_height() // 2
    assert window_at(60, middle) == frame.wrapper
    assert window_at(bar.winfo_width() - 5, middle) == bar.winfo_id()
    assert window_at(60, bar.winfo_height() + 20) == body.winfo_id()

    def check_tooltip() -> None:
        # Test the displayed overlay on the real custom frame, including z-order
        # over its own body window, rather than just verifying a hover callback.
        bar.event_generate("<Motion>", x=bar.winfo_width() - 5, y=bar.winfo_height() // 2)
        label = bar._tooltip
        assert label is not None
        root.event_generate("<Configure>", width=root.winfo_width(), height=root.winfo_height())
        root.update()
        assert bar._tooltip is label and label.winfo_viewable()
        x = label.winfo_rootx() - bar.winfo_rootx() + label.winfo_width() // 2
        y = label.winfo_rooty() - bar.winfo_rooty() + label.winfo_height() // 2
        # The tip's middle is its frame or one of its two lines, never the body beneath.
        tip_windows = {label.winfo_id(), *(line.winfo_id() for line in bar._tooltip_lines)}
        assert window_at(x, y) in tip_windows
        assert window_at(bar.winfo_width() - 5, bar.winfo_height() // 2) == bar.winfo_id()
        bar.event_generate("<Leave>")
        assert bar._tooltip is None

    check_tooltip()
    root.state("zoomed")
    root.update()

    class MonitorInfo(ctypes.Structure):
        _fields_ = (("size", wintypes.DWORD), ("monitor", wintypes.RECT),
                    ("work", wintypes.RECT), ("flags", wintypes.DWORD))

    info = MonitorInfo()
    info.size = ctypes.sizeof(MonitorInfo)
    user32.MonitorFromWindow.restype = wintypes.HANDLE
    monitor = user32.MonitorFromWindow(wintypes.HWND(frame.wrapper), 2)
    assert user32.GetMonitorInfoW(wintypes.HANDLE(monitor), ctypes.byref(info))
    # Maximized, the strip starts exactly at the work area's top, and the
    # buttons reach the screen edge with no resize band above them.
    assert bar.winfo_rooty() == info.work.top
    assert window_at(bar.winfo_width() - 5, 0) == bar.winfo_id()
    check_tooltip()
    assert frame.error is None
    root.destroy()
