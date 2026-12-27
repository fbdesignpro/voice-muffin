# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Resize gates coalesce work without hiding failures or losing updates."""

from __future__ import annotations

import gc
import subprocess
import sys
import threading
from dataclasses import replace
from tkinter import TclError
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from voice_muffin.gui.layout import (
    GuiLayout,
    IslandScrollableFrame,
    LayoutOptionMenu,
    LayoutScrollableFrame,
    LayoutScrollbar,
    _without_idle_flush,
)
from voice_muffin.gui.log_card import LogCardView
from voice_muffin.gui.microphone import MicrophoneView
from voice_muffin.gui.preferences import GuiPreferences
from voice_muffin.gui.presenter import Presenter
from voice_muffin.gui.shell import VoiceMuffinShell
from voice_muffin.platform.windows.window_resize import (
    _LIVE_OBSERVERS,
    WM_ENTERSIZEMOVE,
    WM_EXITSIZEMOVE,
    WM_NCDESTROY,
    WindowResizeObserver,
)


class Scheduler:
    def __init__(self):
        self.now = 0.0
        self.jobs = {}
        self.sequence = 0

    def after(self, ms, callback):
        self.sequence += 1
        key = str(self.sequence)
        self.jobs[key] = (self.now + ms / 1000, callback)
        return key

    def after_idle(self, callback):
        return self.after(0, callback)

    def after_cancel(self, key):
        del self.jobs[key]

    def advance(self, ms=0):
        self.now += ms / 1000
        for _ in range(100):
            ready = next((k for k, (due, _) in self.jobs.items() if due <= self.now), None)
            if ready is None:
                return
            _, callback = self.jobs.pop(ready)
            callback()
        pytest.fail("layout callback spun without yielding")


def test_drag_holds_latest_work_even_during_a_long_pause():
    scheduler = Scheduler()
    layout = GuiLayout(scheduler, clock=lambda: scheduler.now)
    applied = []
    layout.request("width", lambda: applied.append(1))
    layout.begin_resize()
    scheduler.advance(5000)
    for width in range(30):
        layout.request("width", lambda w=width: applied.append(w))
    scheduler.advance(5000)
    assert applied == []
    layout.end_resize()
    # Native callbacks may only touch Python state, not call Tk's scheduler.
    assert not scheduler.jobs
    layout.pump()
    scheduler.advance()
    assert applied == [29]
    assert not scheduler.jobs


def test_fallback_debounce_does_not_delay_unrelated_ready_work():
    scheduler = Scheduler()
    layout = GuiLayout(scheduler, clock=lambda: scheduler.now)
    applied = []
    layout.request("width", lambda: applied.append("old"), delay_ms=400)
    scheduler.advance(300)
    layout.request("width", lambda: applied.append("latest"), delay_ms=400)
    layout.request("status", lambda: applied.append("status"))
    scheduler.advance()
    assert applied == ["status"]
    scheduler.advance(399)
    assert applied == ["status"]
    scheduler.advance(2)
    assert applied == ["status", "latest"]


def test_batches_cancel_and_close_leave_no_orphaned_callbacks():
    scheduler = Scheduler()
    layout = GuiLayout(scheduler, clock=lambda: scheduler.now)
    callback = Mock()
    with layout.batch():
        for _ in range(20):
            layout.request("region", callback)
        assert not scheduler.jobs
    assert len(scheduler.jobs) == 1
    layout.cancel("region")
    assert not scheduler.jobs
    layout.request("region", callback)
    layout.close()
    layout.request("region", callback)
    scheduler.advance(1000)
    callback.assert_not_called()


def test_failure_retains_other_jobs_and_retries_with_backoff():
    scheduler = Scheduler()
    layout = GuiLayout(scheduler, clock=lambda: scheduler.now)
    first = Mock(side_effect=[RuntimeError("paint failed"), None])
    second = Mock()
    layout.request("first", first)
    layout.request("second", second)
    with pytest.raises(RuntimeError, match="paint failed"):
        scheduler.advance()
    second.assert_not_called()
    scheduler.advance(999)
    assert first.call_count == 1
    scheduler.advance(1)
    assert first.call_count == 2
    second.assert_called_once()


def test_committed_width_precedes_deferred_page_content():
    scheduler = Scheduler()
    layout = GuiLayout(scheduler, clock=lambda: scheduler.now)
    applied = []
    layout.begin_resize()
    layout.request("render", lambda: applied.append("render"))
    layout.request("width", lambda: applied.append("width"), priority=0)
    layout.end_resize()
    layout.pump()
    scheduler.advance()
    assert applied == ["width", "render"]


def bare_shell():
    shell = object.__new__(VoiceMuffinShell)
    shell._tk_thread_id = threading.get_ident()
    shell._presenter = Presenter()
    scheduler = Scheduler()
    shell._layout = GuiLayout(scheduler, clock=lambda: scheduler.now)
    shell._resize_observer = None
    shell._resize_observer_failed = False
    shell._report_gui_exception = Mock()
    shell._render_splash = Mock()
    shell._sync_tray = Mock()
    return shell, scheduler


@pytest.mark.parametrize("old_scale, new_scale", [(1.5, 1.0), (1.0, 1.5), (1.0, 1.25)])
def test_monitor_move_preserves_logical_dimensions_until_dpi_catches_up(
    monkeypatch, old_scale, new_scale,
):
    import tkinter

    import customtkinter as ctk

    shell, _ = bare_shell()
    # Windows can report the destination bounds before CTk polls the new DPI.
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctk.ScalingTracker, "get_window_dpi_scaling", lambda window: new_scale)
    monkeypatch.setattr(ctk.ScalingTracker, "window_scaling", 1.0)
    shell._get_window_scaling = lambda: old_scale
    shell._block_update_dimensions_event = False
    shell._current_width, shell._current_height = 1179, 683
    physical = [round(1179 * new_scale), round(683 * new_scale)]
    monkeypatch.setattr(tkinter.Misc, "winfo_width", lambda self: physical[0])
    monkeypatch.setattr(tkinter.Misc, "winfo_height", lambda self: physical[1])
    event = SimpleNamespace(widget=shell)
    shell._update_dimensions_event(event)
    assert (shell._current_width, shell._current_height) == (1179, 683)

    # An odd width and height expose cumulative truncation on repeated moves.
    shell._get_window_scaling = lambda: new_scale
    physical[:] = [shell._apply_window_scaling(n) for n in (1179, 683)]
    shell._update_dimensions_event(event)
    assert (shell._current_width, shell._current_height) == (1179, 683)
    physical[:] = [round(800 * new_scale), round(600 * new_scale)]
    shell._update_dimensions_event(event)
    assert (shell._current_width, shell._current_height) == (800, 600)


def test_only_debug_can_resize_and_home_fits_the_current_monitor(monkeypatch):
    from voice_muffin.gui import shell as gui
    from voice_muffin.gui.monitor import WorkArea, minimum_size

    shell, scheduler = bare_shell()
    large = WorkArea(0, 0, 3840, 2160, scaling=1.5)
    small = WorkArea(0, 0, 1200, 900, scaling=1.5)
    monitor = Mock(return_value=large)
    monkeypatch.setattr(gui, "work_area", monitor)
    shell._render = Mock()
    shell._caption = Mock()
    shell.resizable = Mock()
    shell.geometry = Mock()
    shell.minsize = Mock()
    shell.state = Mock(return_value="zoomed")
    shell.winfo_x = shell.winfo_y = lambda: 0
    shell.winfo_width = shell.winfo_height = lambda: 900
    shell._get_window_scaling = lambda: large.scaling
    shell._on_navigate("debug")
    shell.resizable.assert_called_once_with(True, True)
    assert "maximize" in shell._caption.title_bar.set_buttons.call_args.args[0]
    # Reselecting Debug leaves any user sizing alone.
    shell._on_navigate("debug")
    shell.geometry.assert_called_once()

    monitor.return_value = small
    shell._on_navigate("home")
    shell.state.assert_called_with("normal")
    shell.resizable.assert_called_with(False, False)
    assert "maximize" not in shell._caption.title_bar.set_buttons.call_args.args[0]
    width, height = minimum_size(gui._HOME_SIZE, small)
    assert shell.geometry.call_args.args[0] == f"{width}x{height}+0+0"

    # A move back to a larger display restores Home without enabling resize.
    monitor.return_value = large
    shell._request_monitor_fit(SimpleNamespace(widget=shell))
    scheduler.advance(1000)
    width, height = gui._HOME_SIZE
    assert shell.geometry.call_args.args[0] == f"{width}x{height}+0+0"
    shell.resizable.assert_called_with(False, False)


def test_home_waits_for_the_destination_viewport_before_switching_columns():
    shell, scheduler = bare_shell()
    canvas = Mock()
    canvas.winfo_width.return_value = 1200
    shell._home_page = SimpleNamespace(
        layout=shell._layout, ready=True, _parent_canvas=canvas,
        content=SimpleNamespace(_get_widget_scaling=lambda: 1.5),
    )
    shell._home_stacked = False
    shell._place_home_islands = Mock()
    shell._monitor_scale_pending = Mock(return_value=False)
    shell._layout.begin_resize()
    shell._request_home_layout(SimpleNamespace(width=1200))
    scheduler.advance()
    shell._place_home_islands.assert_not_called()
    canvas.winfo_width.return_value = 1800
    shell._layout.end_resize()
    shell._layout.pump()
    scheduler.advance()
    shell._place_home_islands.assert_not_called()

    # An instant monitor move has no native drag loop to defer the layout.
    shell._monitor_scale_pending.return_value = True
    canvas.winfo_width.return_value = 1200
    shell._request_home_layout(SimpleNamespace(width=1200))
    scheduler.advance()
    shell._place_home_islands.assert_not_called()

    shell._monitor_scale_pending.return_value = False
    shell._request_home_layout(SimpleNamespace(width=1200))
    scheduler.advance()
    shell._place_home_islands.assert_called_once_with(stacked=True)


def test_deferred_logs_show_latest_revision_and_copy_stays_current():
    shell, scheduler = bare_shell()
    shell._apply_log_records = Mock()
    shell._copy_controller = Mock()
    shell._logs_scroll = Mock(ready=True)
    shell._presenter.navigate_intent("debug")
    first = SimpleNamespace(stable_key=(1, "record"), revision=1)
    latest = SimpleNamespace(stable_key=(1, "record"), revision=2)
    shell._layout.begin_resize()
    shell._render_log_records((first,), ())
    shell._render_log_records((latest,), ())
    after_queueing = SimpleNamespace(stable_key=(1, "record"), revision=3)
    shell._presenter.state.log_records = (after_queueing,)
    shell._copy_log_record(after_queueing.stable_key)
    shell._copy_controller.copy.assert_called_once_with(after_queueing)
    shell._apply_log_records.assert_not_called()
    shell._layout.end_resize()
    shell._pump_layout()
    scheduler.advance()
    shell._apply_log_records.assert_called_once_with((after_queueing,), ())


def test_microphone_state_is_processed_but_only_latest_view_is_painted():
    shell, scheduler = bare_shell()
    shell._preferences = GuiPreferences()
    shell._microphone = Mock(view=MicrophoneView(revision=1))
    shell._microphone_card = Mock()
    shell._meter_checkbox = Mock()
    shell._applied_options = {}
    shell._main_visible = True
    shell._closing = False
    shell.state = lambda: "normal"
    shell._input_transition = False
    shell._microphone_revision = -1
    shell._rendered_microphone_key = None
    shell._microphone_save_after = None
    shell._layout.begin_resize()
    shell._pump_microphone()
    latest = MicrophoneView(revision=2, peak=0.5)
    shell._microphone.view = latest
    shell._pump_microphone()
    assert shell._microphone_revision == 2
    assert shell._rendered_microphone_key is None
    shell._microphone_card.render.assert_not_called()
    shell._layout.end_resize()
    shell._pump_layout()
    scheduler.advance()
    shell._microphone_card.render.assert_called_once_with(latest, running=False, busy=True)
    # The Settings meter toggle follows the Audio controls: disabled while busy.
    shell._meter_checkbox.configure.assert_called_once_with(state="disabled")


def test_copy_feedback_expiry_waits_for_release_or_remapping():
    shell, scheduler = bare_shell()
    shell._presenter.navigate_intent("debug")
    key = (1, "record")
    view = Mock()
    shell._log_cards = {key: view}
    shell._log_feedback = {key: "Copied"}
    shell._rendered_log_revisions = {key: 1}
    shell._rendered_log_rows = {key: 0}
    shell._logs_warning_label = Mock()
    shell._logs_empty_label = Mock()
    shell._apply_options = Mock()
    shell._set_gridded = Mock()
    record = SimpleNamespace(stable_key=key, revision=1)
    shell._render = lambda: shell._apply_log_records((record,), ())
    shell._layout.begin_resize()
    shell._set_copy_feedback(key, None)
    scheduler.advance(5000)
    view.set_feedback.assert_not_called()
    shell._layout.end_resize()
    shell._pump_layout()
    scheduler.advance()
    view.set_feedback.assert_called_once_with("")
    view.reset_mock()
    shell._layout_unmapped(SimpleNamespace(widget=shell))
    shell._set_copy_feedback(key, "Copy failed: clipboard unavailable")
    view.set_feedback.assert_not_called()
    shell._resize_observer_failed = True
    shell._verify_resize_observer(SimpleNamespace(widget=shell))
    assert shell._render_pending
    shell._render()
    view.set_feedback.assert_called_once_with("Copy failed: clipboard unavailable")


def test_main_render_and_age_labels_are_gated_and_hidden_work_is_cancelled():
    shell, scheduler = bare_shell()
    shell._presenter.navigate_intent("debug")
    shell._log_cards = {}
    shell._layout.begin_resize()
    # These methods must return before accessing widgets this bare shell lacks.
    shell._render()
    shell._render_context_status()
    assert len(shell._layout._jobs) == 2
    shell._layout_unmapped(SimpleNamespace(widget=shell))
    assert not shell._layout._jobs
    shell._render()
    shell._render_context_status()
    assert not shell._layout._jobs
    scheduler.advance()
    assert shell._layout_hidden_dirty
    shell._resize_observer_failed = True
    shell._verify_resize_observer(SimpleNamespace(widget=shell))
    assert not shell._layout_hidden
    assert shell._render_pending


def test_deferred_debug_paints_do_not_run_after_returning_home():
    shell, scheduler = bare_shell()
    shell._presenter.navigate_intent("debug")
    shell._layout.begin_resize()
    shell._render_context_status()
    shell._render_log_records((), ())
    assert len(shell._layout._jobs) == 2
    shell._presenter.navigate_intent("home")
    shell._layout.end_resize()
    shell._pump_layout()
    # No Context or log widgets exist on this bare shell; neither callback
    # may access them once Home is selected.
    scheduler.advance()
    assert not shell._layout._jobs


@pytest.mark.skipif(sys.platform != "win32", reason="Windows native adapter")
def test_attach_failure_reports_fallback_without_freezing_the_gui():
    shell, _ = bare_shell()
    shell._resize_observer = Mock(attach=Mock(side_effect=OSError("unavailable")))
    shell.winfo_id = lambda: 42
    shell._layout.begin_resize()
    shell._verify_resize_observer(SimpleNamespace(widget=shell))
    assert not shell._layout.native_available
    assert not shell._layout.resizing
    assert shell._resize_observer_failed
    assert shell._report_gui_exception.call_args.kwargs["context"] == (
        "resize_observer fallback=debounce"
    )


@pytest.mark.parametrize("override", [False, True])
def test_canvas_flush_is_scoped_and_restored_after_failure(override):
    class Canvas:
        def update_idletasks(self):
            pytest.fail("nested idle loop")

    canvas = Canvas()
    original = Mock()
    if override:
        canvas.update_idletasks = original
    with pytest.raises(RuntimeError), _without_idle_flush(canvas):
        canvas.update_idletasks()
        raise RuntimeError("renderer failed")
    assert ("update_idletasks" in canvas.__dict__) == override
    if override:
        assert canvas.update_idletasks is original
    original.assert_not_called()


def test_scrollbar_does_not_redraw_identical_positions(monkeypatch):
    bar = object.__new__(LayoutScrollbar)
    bar.get = lambda: (0.0, 0.5)
    setter = Mock()
    monkeypatch.setattr("customtkinter.CTkScrollbar.set", setter)
    bar.set("0.0", "0.5")
    setter.assert_not_called()
    bar.set(0.1, 0.6)
    setter.assert_called_once_with(0.1, 0.6)


def native_adapter(begin=None, end=None):
    user32 = SimpleNamespace(GetAncestor=Mock(return_value=42))
    comctl32 = SimpleNamespace(
        SetWindowSubclass=Mock(return_value=True),
        RemoveWindowSubclass=Mock(return_value=True),
        DefSubclassProc=Mock(return_value=123),
    )
    observer = WindowResizeObserver(begin or Mock(), end or Mock(),
                                    user32=user32, comctl32=comctl32)
    return observer, user32, comctl32


def test_native_adapter_attaches_to_outer_window_and_forwards_every_message():
    begin, end = Mock(), Mock()
    observer, user32, api = native_adapter(begin, end)
    try:
        observer.attach(7)
        observer.attach(7)
        user32.GetAncestor.assert_called_with(7, 2)
        api.SetWindowSubclass.assert_called_once()
        end.reset_mock()
        for msg in (WM_ENTERSIZEMOVE, 1234, WM_EXITSIZEMOVE):
            assert observer._dispatch(42, msg, 0, 0, 0, 0) == 123
        begin.assert_called_once()
        end.assert_called_once()
        assert api.DefSubclassProc.call_count == 3
        user32.GetAncestor.return_value = 43
        observer.attach(7)
        assert observer.hwnd == 43
        assert api.RemoveWindowSubclass.call_count == 1
    finally:
        observer.close()
    assert observer not in _LIVE_OBSERVERS


def test_native_failures_never_unwind_or_free_a_live_callback():
    begin = Mock(side_effect=RuntimeError("callback failed"))
    observer, _, api = native_adapter(begin)
    observer.attach(7)
    assert observer._dispatch(42, WM_ENTERSIZEMOVE, 0, 0, 0, 0) == 123
    assert str(observer.error) == "callback failed"
    api.RemoveWindowSubclass.return_value = False
    with pytest.raises(OSError, match="RemoveWindowSubclass"):
        observer.close()
    assert observer in _LIVE_OBSERVERS
    observer._dispatch(42, WM_NCDESTROY, 0, 0, 0, 0)
    assert observer.hwnd == 0
    observer.close()
    assert observer not in _LIVE_OBSERVERS


def test_native_install_failure_is_reported_without_retaining_callback():
    observer, _, api = native_adapter()
    api.SetWindowSubclass.return_value = False
    with pytest.raises(OSError, match="SetWindowSubclass"):
        observer.attach(7)
    assert observer.hwnd == 0
    assert observer not in _LIVE_OBSERVERS


@pytest.mark.parametrize(
    "check", ["_check_real_scroll_frame", "_check_real_card", "_check_island_scroll_frame",
              "_check_home_scaling", "_check_fixed_menu"]
)
def test_real_gui_in_subprocess(check):
    # Tk/CTk retain native interpreter/font state. Isolate real windows so later
    # GUI tests cannot encounter handles belonging to a destroyed interpreter.
    result = subprocess.run(
        [sys.executable, "-c",
         ("import sys, pytest; from tests import test_gui_layout as checks\n"
         "try:\n    getattr(checks, sys.argv[1])()\n"
         "except pytest.skip.Exception as exc:\n    print('TK_SKIP:', exc)\n"), check],
        capture_output=True, text=True, timeout=45, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if result.stdout.startswith("TK_SKIP:"):
        pytest.skip(result.stdout)


def _check_fixed_menu():
    import customtkinter as ctk

    try:
        root = ctk.CTk()
    except TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    try:
        root.wm_attributes("-alpha", 0)
        # CTk briefly locks the window size during a DPI change. Leave room
        # for the menu to expand independently of the window from the start.
        root.maxsize(4000, 4000)
        root.geometry("760x100")
        name = "Microphone (Wireless USB Headset with Noise Cancellation) — default"
        selected = []
        menu = LayoutOptionMenu(root, values=["USB", name], command=selected.append,
                                width=240, dynamic_resizing=False)
        menu.pack()
        root.update()
        menu._dropdown_callback(name)
        root.update()
        assert selected == [name] and menu.get() == name
        assert menu.cget("values") == ["USB", name]
        label = menu._text_label
        assert "…" in label.cget("text") and label.cget("text").endswith(" — default")
        assert label.winfo_reqwidth() <= label.winfo_width()

        # Scale and state changes must leave a single visible arrow with room for the text.
        tracker = ctk.ScalingTracker
        tracker.window_dpi_scaling_dict[root] = 1.5
        tracker.update_scaling_callbacks_for_window(root)
        menu.configure(state="disabled")
        root.update()
        canvas = menu._canvas
        assert canvas.itemcget("dropdown_arrow", "state") == "hidden"
        assert [i for i in canvas.find_all() if canvas.type(i) == "image"] == [menu._arrow_item]
        left, top, right, bottom = canvas.bbox(menu._arrow_item)
        assert label.winfo_x() + label.winfo_width() <= left < right <= canvas.winfo_width()
        assert 0 <= top < bottom <= canvas.winfo_height()
        assert label.winfo_reqwidth() <= label.winfo_width()
        menu.set("USB")
        assert label.cget("text") == "USB"
        menu.set(name)
        assert "…" in label.cget("text")
        menu.configure(width=720)
        root.update()
        assert label.cget("text") == name
    finally:
        root.destroy()
        gc.collect()


def _check_home_scaling():
    import customtkinter as ctk

    from voice_muffin.gui import shell as shell_module
    from voice_muffin.gui.assets import application_icon_path
    from voice_muffin.gui.presenter import AccelerationMsg
    from voice_muffin.gui.update_panel import UpdatePanel

    shell = object.__new__(VoiceMuffinShell)
    try:
        ctk.CTk.__init__(shell)
    except TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    try:
        shell.withdraw()
        shell._preferences = GuiPreferences(show_input_level=False)
        shell._presenter = Presenter()
        shell._applied_options = {}
        shell._show_home_diagnostics = False
        shell._workers = SimpleNamespace(acceleration=SimpleNamespace(operation=1, shutdown=False),
                                         accelerate=Mock())
        shell._updates = UpdatePanel(shell, Mock())
        shell._acceleration_enabled = True
        # Exercise the packaged controls without launching the app or its workers.
        with pytest.MonkeyPatch.context() as patch:
            # The portable layout places the executable beside the header artwork.
            patch.setattr(sys, "executable", str(application_icon_path().with_name("VoiceMuffin.exe")))
            patch.setattr(sys, "frozen", True, raising=False)
            patch.setattr(shell_module, "window_caption", lambda *args, **kwargs: None)
            patch.setattr(shell_module, "display_version", lambda: "test")
            patch.setattr(shell_module, "packaged_build_date", lambda: None)
            shell._build_controls()
        panel = shell._acceleration_panel
        panel.apply(AccelerationMsg(1, "active", "Ready", active="small.en",
                                    scope="automatic", enabled=True))
        tracker = ctk.ScalingTracker
        tracker.window_dpi_scaling_dict[shell] = 1.25
        tracker.update_scaling_callbacks_for_window(shell)
        assert shell._quality_model_menu.get() == "Whisper Small — GPU"
        for hidden in (shell._gui_error_label, shell._settings_warning_label,
                       shell._microphone_card.level, shell._updates.indicator, panel.action):
            assert not hidden.winfo_manager()
        # Running on the GPU: the box is ticked, and unticking it turns acceleration off.
        assert panel.toggle.get() and panel.toggle.cget("state") == "normal"
        panel.toggle.toggle()
        shell._workers.accelerate.assert_called_once_with("disable")
        assert not panel.toggle.get() and panel.toggle.cget("state") == "disabled"

        panel.apply(AccelerationMsg(1, "idle", "Off", scope="automatic"))
        assert not panel.toggle.get() and panel.toggle.cget("state") == "normal"
        # A first download: no "turn off" while nothing runs yet, only Cancel download.
        panel.apply(AccelerationMsg(1, "busy", "Downloading", scope="automatic",
                                    enabled=True, downloading=True))
        shell._microphone_card.show_level(True)
        shell._settings_warning_label.configure(text="Settings ignored")
        shell._set_gridded(shell._settings_warning_label, True)
        tracker.window_dpi_scaling_dict[shell] = 1.0
        tracker.update_scaling_callbacks_for_window(shell)
        assert panel.toggle.get() and panel.toggle.cget("state") == "disabled"
        assert panel.action.winfo_manager() == "grid"
        assert panel.action.cget("text") == "Cancel download"
        assert shell._microphone_card.level.winfo_manager() == "grid"
        assert shell._settings_warning_label.winfo_manager() == "grid"
        assert not shell._gui_error_label.winfo_manager()
        panel.action.invoke()
        shell._workers.accelerate.assert_called_with("disable")
        assert not panel.toggle.get()

        panel.apply(AccelerationMsg(1, "idle", "Off", scope="automatic"))
        assert not panel.action.winfo_manager()
        panel.toggle.toggle()
        shell._workers.accelerate.assert_called_with("review")
    finally:
        shell.destroy()


def _check_real_scroll_frame():
    import customtkinter as ctk

    try:
        root = ctk.CTk()
    except TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    observer = None
    original_scaling = ctk.ScalingTracker.widget_scaling
    try:
        root.withdraw()
        root.wm_attributes("-alpha", 0)
        layout = GuiLayout(root)
        layout.native_available = True
        scroll = LayoutScrollableFrame(root, layout=layout)
        scroll.pack(fill="both", expand=True)
        ctk.CTkLabel(scroll, text="wrapped diagnostic " * 12, wraplength=250).pack()
        root.geometry("800x500")
        root.deiconify()
        root.update()
        root._set_scaled_min_max()
        assert scroll.ready
        original = scroll.winfo_width()
        commits = scroll.width_commits

        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            observer = WindowResizeObserver(layout.begin_resize, layout.end_resize)
            observer.attach(root.winfo_id())
            post = ctypes.windll.user32.PostMessageW
            post.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
            post.restype = wintypes.BOOL
            # Dispatch through Tk's event loop; a synchronous call from Python can
            # reenter Tcl's window procedure without Tkinter's saved thread state.
            assert post(observer.hwnd, WM_ENTERSIZEMOVE, 0, 0)
            root.update()
        else:
            layout.begin_resize()
        assert layout.resizing
        for width in (750, 700, 650):
            root.geometry(f"{width}x500")
            root.update()
        assert scroll.winfo_width() == original
        assert scroll.width_commits == commits
        if observer is not None:
            assert post(observer.hwnd, WM_EXITSIZEMOVE, 0, 0)
            root.update()
        else:
            layout.end_resize()
        layout.pump()
        root.update()
        assert scroll.width_commits == commits + 1
        assert scroll.winfo_width() == scroll._parent_canvas.winfo_width() < original

        # Height-only resizing and a move loop with no width change do no reflow.
        commits = scroll.width_commits
        root.geometry("650x550")
        root.update()
        layout.begin_resize()
        layout.end_resize()
        layout.pump()
        root.update()
        assert scroll.width_commits == commits

        # Escape restores the original width before exit; no intermediate
        # width should be committed and the restored width needs no repaint.
        layout.begin_resize()
        root.geometry("700x550")
        root.update()
        root.geometry("650x550")
        root.update()
        layout.end_resize()
        layout.pump()
        root.update()
        assert scroll.width_commits == commits

        if sys.platform == "win32":
            root.state("zoomed")
            root.update()
            assert scroll.winfo_width() == scroll._parent_canvas.winfo_width()
            root.state("normal")
            root.update()
            assert scroll.winfo_width() == scroll._parent_canvas.winfo_width()
            commits = scroll.width_commits

        # A pending request must not outlive unmapping; remapping remeasures.
        layout.begin_resize()
        root.geometry("720x550")
        root.update()
        scroll.pack_forget()
        root.update()
        layout.end_resize()
        layout.pump()
        root.update()
        assert scroll.width_commits == commits
        scroll.pack(fill="both", expand=True)
        root.update()
        assert scroll.ready
        assert scroll.winfo_width() == scroll._parent_canvas.winfo_width()

        # Scaling updates the actual viewport and commits its physical width once.
        ctk.set_widget_scaling(original_scaling * 1.25)
        root.update()
        assert scroll.winfo_width() == scroll._parent_canvas.winfo_width()
        layout.request("destroyed", Mock())
        layout.close()
        assert not layout._jobs
    finally:
        if observer is not None:
            observer.close()
        ctk.set_widget_scaling(original_scaling)
        root.destroy()
        gc.collect()


def _check_island_scroll_frame():
    import customtkinter as ctk

    from voice_muffin.gui.theme import SURFACE, scrollbar_options

    try:
        root = ctk.CTk()
    except TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    try:
        # Laid out but never mapped: nothing shows on the desktop.
        root.withdraw()
        root.geometry("400x300")
        root.grid_columnconfigure(0, weight=1)
        root.grid_rowconfigure(0, weight=1)
        bar_options = scrollbar_options(SURFACE, 14)
        island = IslandScrollableFrame(root, pad=14, scrollbar=bar_options, border_width=1)
        island.grid(row=0, column=0, sticky="nsew")
        ctk.CTkLabel(island, text="content").grid()
        root.update()
        frame, canvas, bar = island._parent_frame, island._parent_canvas, island._scrollbar
        assert isinstance(bar, LayoutScrollbar) and bar.autohide
        assert bar.cget("width") == bar_options["width"]
        # Content is inset from the frame's edge, which a square one does not do.
        pad = island._apply_widget_scaling(14)
        assert canvas.winfo_x() == pad and canvas.winfo_y() == pad
        # The thumb's column stays clear of the border CTk draws a pixel inside the edge.
        border = island._apply_widget_scaling(1)
        assert bar.winfo_x() + bar.winfo_width() <= frame.winfo_width() - border - 1
        assert bar.winfo_x() >= canvas.winfo_x() + canvas.winfo_width()
    finally:
        root.destroy()


def _check_real_card():
    import customtkinter as ctk

    from voice_muffin.devtools.profile_gui import sample_record

    try:
        root = ctk.CTk()
    except TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    layout = GuiLayout(root)
    layout.native_available = True
    try:
        root.withdraw()
        root.wm_attributes("-alpha", 0)
        root.geometry("850x600")
        scroll = LayoutScrollableFrame(root, layout=layout)
        scroll.pack(fill="both", expand=True)
        scroll.grid_columnconfigure(0, weight=1)
        root.deiconify()
        root.update()
        frame = ctk.CTkFrame(scroll, height=1)
        record = sample_record(1)
        view = LogCardView(frame, record, feedback_text="", on_copy=lambda: None)
        frame.grid(row=0, column=0, padx=4, sticky="ew")
        root.update()
        text = view.text
        # Laid out at the committed viewport width, fitted to its wrapped text.
        assert text.winfo_width() > 1
        assert text.yview() == (0.0, 1.0)
        assert frame.winfo_height() >= text.content_height()
        assert "Utterance 1" in view.plain_text()
        content = view.plain_text()
        view.set_feedback("Copied")
        view.update(replace(record, revision=2, explanation=replace(record.explanation, revision=2)))
        root.update()
        assert view.text is text
        assert view.plain_text() == content
        assert view._feedback.cget("text") == "Copied"
        frame.destroy()
        root.update()
    finally:
        layout.close()
        root.destroy()
        gc.collect()
