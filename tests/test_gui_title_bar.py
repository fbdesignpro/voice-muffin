# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The main window's own caption strip and its place in the shell."""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path
from tkinter import TclError
from typing import Any
from unittest.mock import Mock

import pytest

from voice_muffin.gui.shell import VoiceMuffinShell


@pytest.mark.parametrize("check", [
    "_check_buttons", "_check_window_states", "_check_close_tooltip", "_check_first_idle_quit",
    "_check_splash_layout",
])
def test_real_title_bar_in_subprocess(check: str) -> None:
    # Real Tk windows are isolated per check, as in test_gui_swiss_layout.
    result = subprocess.run(
        [sys.executable, "-c",
         ("import sys, pytest; from tests import test_gui_title_bar as checks\n"
          "try:\n    getattr(checks, sys.argv[1])()\n"
          "except pytest.skip.Exception as exc:\n    print('TK_SKIP:', exc)\n"), check],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if result.stdout.startswith("TK_SKIP:"):
        pytest.skip(result.stdout)


def _check_first_idle_quit() -> None:
    import customtkinter as ctk

    from voice_muffin.gui.shell import _StartupSplash

    # Use the real root and splash event handling without starting recognition workers.
    root = object.__new__(VoiceMuffinShell)
    try:
        ctk.CTk.__init__(root)
    except TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    events: list[str] = []
    root.after(0, lambda: events.append("timer"))
    splash = _StartupSplash(root)
    splash.resizable(False, False)
    assert events == [], "Creating the splash dispatched a pending timer inside its constructor"
    root.after_idle(root.destroy)
    root.mainloop()
    assert events == ["timer"]


def _check_splash_layout() -> None:
    import customtkinter as ctk

    from voice_muffin.gui.presenter import BootstrapFailedMsg, BootstrapStageMsg, Presenter
    from voice_muffin.gui.startup_surface import StartupSurfaceController
    from voice_muffin.runtime.bootstrap import BootstrapProgress

    # Render the same window through loading, failure and retry without starting workers.
    root: Any = object.__new__(VoiceMuffinShell)
    try:
        ctk.CTk.__init__(root)
    except TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    root._applied_options = {}
    root._surface_controller = StartupSurfaceController()
    root._presenter = presenter = Presenter()
    root._closing = False
    root._startup_started_monotonic = None
    root._splash = root._splash_unavailable_error = root._rendered_splash_diagnostics = None
    presenter.begin_loading()
    window = root._create_splash()

    def check_loading() -> None:
        root._render_splash()
        root.update()
        assert root._splash_title_label.winfo_viewable()
        assert root._splash_progress_bar.winfo_viewable()
        assert not root._splash_stage_label.winfo_viewable()
        assert not root._splash_detail_label.winfo_viewable()
        assert not root._splash_diagnostics.winfo_viewable()
        assert not root._splash_retry_button.winfo_viewable()

    check_loading()
    presenter.apply(BootstrapStageMsg(BootstrapProgress("model", "started", "detail " * 100)))
    check_loading()
    compact = window.winfo_height()
    presenter.apply(BootstrapFailedMsg("model", "Missing model"))
    root._render_splash()
    root.update()
    assert window.winfo_height() > compact
    assert not root._splash_progress_bar.winfo_viewable()
    assert root._splash_detail_label.cget("text") == "Missing model"
    assert root._splash_diagnostics.winfo_viewable()
    assert root._splash_retry_button.winfo_viewable()
    assert root._splash_quit_button.winfo_viewable()
    presenter.retry_intent()
    check_loading()
    assert window.winfo_height() == compact
    root.destroy()


def _title_bar(**options: Any) -> Any:
    import customtkinter as ctk

    from voice_muffin.gui.title_bar import TitleBar

    try:
        root = ctk.CTk()
    except TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    root.geometry("600x200")
    root.grid_columnconfigure(0, weight=1)
    bar = TitleBar(root, title="Voice Muffin", **options)
    bar.grid(row=0, column=0, sticky="new")
    # CTk lays out a withdrawn root only once it updates before showing.
    root.update()
    root.deiconify()
    root.update()
    return root, bar


def _check_buttons() -> None:
    from voice_muffin.gui.theme import ACCENT, CAPTION, DANGER
    from voice_muffin.gui.title_bar import TitleBar

    closed: list[bool] = []
    widths: list[int] = []
    root, bar = _title_bar(on_close=lambda: closed.append(True), on_layout=widths.append)
    each = round(bar._apply_widget_scaling(TitleBar.BUTTON_WIDTH))
    assert widths[-1] == bar.buttons_width == 3 * each
    right, middle = bar.winfo_width(), bar.winfo_height() // 2
    centres = {"close": right - each // 2, "maximize": right - 3 * each // 2,
               "minimize": right - 5 * each // 2}
    for name, x in centres.items():
        assert bar.button_at(x, middle) == name
    assert bar.button_at(right - 3 * each - 2, middle) is None

    def face(name: str) -> str:
        return str(bar.itemcget(bar._faces[name], "fill"))

    # One rollover at a time: yellow for minimize and maximize, red for close.
    bar.event_generate("<Motion>", x=centres["minimize"], y=middle)
    assert bar.hover == "minimize" and face("minimize") == bar._apply_appearance_mode(ACCENT)
    bar.event_generate("<Motion>", x=centres["close"], y=middle)
    assert face("close") == bar._apply_appearance_mode(DANGER)
    assert face("minimize") == bar._apply_appearance_mode(CAPTION)
    # Other windows can use the caption without advertising the main window's close action.
    assert bar._tooltip is None
    bar.event_generate("<Leave>")
    assert bar.hover is None and face("close") == bar._apply_appearance_mode(CAPTION)

    # A press that slides off its button does nothing, as with a native button.
    bar.event_generate("<ButtonPress-1>", x=centres["close"], y=middle)
    bar.event_generate("<ButtonRelease-1>", x=centres["maximize"], y=middle)
    root.update()
    assert not closed and root.state() == "normal"
    # A click acts on release and leaves the keyboard focus where it was
    # (CTk focuses every clicked widget). focus_lastfor() answers even while
    # another application has the focus.
    focus = root.focus_lastfor()
    bar.event_generate("<ButtonPress-1>", x=centres["close"], y=middle)
    bar.event_generate("<ButtonRelease-1>", x=centres["close"], y=middle)
    root.update()
    assert closed == [True]
    assert root.focus_lastfor() is focus is not bar

    bar.set_buttons(("minimize", "close"))
    assert widths[-1] == 2 * each
    assert bar.button_at(centres["maximize"], middle) == "minimize"
    assert not bar.find_withtag("glyph_maximize")
    bar.invoke("maximize")
    assert root.state() == "normal"
    bar.set_buttons(("minimize", "maximize", "close"))
    assert widths[-1] == 3 * each
    assert bar.button_at(centres["maximize"], middle) == "maximize"
    assert bar.find_withtag("glyph_maximize")
    root.destroy()


def _check_window_states() -> None:
    root, bar = _title_bar(on_close=lambda: None)
    assert not bar.zoomed and not bar.find_withtag("glyph_mask")

    bar.invoke("maximize")
    root.update()
    assert root.state() == "zoomed"
    # Maximized, the middle button shows the restore glyph.
    assert bar.zoomed and bar.find_withtag("glyph_mask")

    bar.invoke("maximize")
    root.update()
    assert root.state() == "normal"
    assert not bar.zoomed and not bar.find_withtag("glyph_mask")

    bar.invoke("minimize")
    root.update()
    assert root.state() == "iconic"
    root.destroy()


def _check_close_tooltip() -> None:
    from tkinter.font import Font

    from voice_muffin.gui.theme import INK, SURFACE

    text = [("Closes window ONLY", "Voice Muffin keeps running.")]
    closed: list[bool] = []
    root, bar = _title_bar(on_close=lambda: closed.append(True), close_tooltip=lambda: text[0])
    try:
        close_x = bar.winfo_width() - bar._scaled(bar.BUTTON_WIDTH) // 2
        y = bar.winfo_height() // 2

        def hover() -> None:
            bar.event_generate("<Motion>", x=close_x, y=y)

        # Rollover creates the overlay immediately, before the next event-loop turn.
        bar.event_generate("<Enter>", x=close_x, y=y)
        label = bar._tooltip
        assert label is not None
        hover()
        assert bar._tooltip is label
        bar.event_generate("<Leave>")
        assert bar._tooltip is None and not label.winfo_exists()

        focus = root.focus_lastfor()
        hover()
        label = bar._tooltip
        assert label is not None
        # Repeated owner configuration and appearance refreshes must not hide
        # the overlay when the button is still hovered.
        root.event_generate("<Configure>", width=root.winfo_width(), height=root.winfo_height())
        bar._refresh_colors()
        root.update()
        assert bar._tooltip is label and label.winfo_viewable()
        assert label.winfo_toplevel() == root
        heading, body = bar._tooltip_lines
        assert (heading.cget("text"), body.cget("text")) == text[0]
        # The first line is the tip's heading: bold over a regular explanation.
        assert Font(root=root, font=heading.cget("font")).actual("weight") == "bold"
        assert Font(root=root, font=body.cget("font")).actual("weight") == "normal"
        assert heading.winfo_rooty() < body.winfo_rooty()
        assert body.cget("fg") == bar._apply_appearance_mode(INK)
        assert label.cget("bg") == body.cget("bg") == bar._apply_appearance_mode(SURFACE)
        assert label.winfo_rooty() >= bar.winfo_rooty() + bar.winfo_height()
        assert root.focus_lastfor() == focus
        root.event_generate("<Configure>", width=root.winfo_width(), height=root.winfo_height())
        bar._refresh_colors()
        root.update()
        assert bar._tooltip is label and label.winfo_viewable()

        # Moving to another button dismisses instead of covering its controls.
        bar.event_generate("<Motion>", x=close_x - bar._scaled(bar.BUTTON_WIDTH), y=y)
        assert bar._tooltip is None and not label.winfo_exists()

        # The wording is resolved at display time, not captured as the GUI starts.
        text[0] = ("Exits Voice Muffin", "The system tray is unavailable.")
        hover()
        label = bar._tooltip
        assert label is not None
        assert tuple(line.cget("text") for line in bar._tooltip_lines) == text[0]
        bar.event_generate("<ButtonPress-1>", x=close_x, y=y)
        assert bar._tooltip is None and not closed
        bar.event_generate("<ButtonRelease-1>", x=close_x, y=y)
        assert closed == [True]

        hover()
        root.withdraw()
        root.update()
        assert bar._tooltip is None
    finally:
        root.destroy()


def _caption(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, Mock]:
    """A WindowCaption over fake windows, with its CustomFrame replaced by a mock."""

    from voice_muffin.gui import title_bar
    from voice_muffin.platform.windows import custom_frame

    bar = Mock(buttons_width=138)
    bar.winfo_id.return_value = 6
    monkeypatch.setattr(title_bar, "TitleBar", lambda *_args, **options: bar)
    frame = Mock(error=None)
    monkeypatch.setattr(custom_frame, "CustomFrame", lambda: frame)
    window = Mock()
    window.winfo_id.return_value = 5
    report = Mock()
    caption = title_bar.WindowCaption(window, title="Test", on_close=lambda: None, report=report)
    return caption, frame, report


def test_the_caption_attaches_the_frame_with_the_title_bar_buttons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caption, frame, _report = _caption(monkeypatch)

    caption.install()

    frame.attach.assert_called_once_with(5, 6)
    assert frame.buttons_width == 138
    caption._buttons_resized(207)
    assert frame.buttons_width == 207


def test_a_failed_attach_keeps_the_native_caption_and_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caption, frame, report = _caption(monkeypatch)
    frame.attach.side_effect = OSError("subclass failed")

    caption.install()
    caption.install()

    frame.attach.assert_called_once()
    frame.disable.assert_called_once()
    caption.title_bar.grid_forget.assert_called_once()
    exc, context = report.call_args.args
    assert isinstance(exc, OSError) and "native_caption" in context


def test_a_window_procedure_failure_falls_back_on_the_next_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caption, frame, report = _caption(monkeypatch)
    caption.install()
    frame.error = RuntimeError("hit test failed")

    caption.check()

    assert frame.error is None and caption.failed
    frame.disable.assert_called_once()
    caption.title_bar.grid_forget.assert_called_once()
    assert isinstance(report.call_args.args[0], RuntimeError)


@pytest.mark.parametrize("ending", ["applied", "closed", "failed"])
def test_a_resize_waits_for_the_frame_change_however_late(
    monkeypatch: pytest.MonkeyPatch, ending: str,
) -> None:
    caption, frame, _report = _caption(monkeypatch)
    window = caption._window
    root = window._root.return_value
    frame.applied = False
    resize = Mock()
    caption.install()

    caption.after_frame_change(resize)
    root.after_idle.call_args.args[0]()
    root.after.call_args.args[1]()

    # The posted change can arrive after any number of passes of the event loop.
    resize.assert_not_called()
    assert root.after.call_count == 2
    if ending == "closed":
        window.winfo_exists.return_value = False
    elif ending == "failed":
        caption.failed = True
    frame.applied = True
    root.after.call_args.args[1]()

    assert resize.call_count == (1 if ending == "applied" else 0)
    assert root.after.call_count == 2


def _bare_shell() -> Any:
    shell: Any = object.__new__(VoiceMuffinShell)
    shell._tk_thread_id = threading.get_ident()
    shell._caption = Mock()
    shell._report_gui_exception = Mock()
    return shell


def test_the_shell_installs_and_checks_its_caption() -> None:
    shell = _bare_shell()
    shell._layout = Mock()
    shell._resize_observer = None

    shell._install_custom_frame()
    shell._pump_layout()

    shell._caption.install.assert_called_once()
    shell._caption.check.assert_called_once()
    shell._layout.pump.assert_called_once()
    error = OSError("subclass failed")
    shell._report_caption(error, "custom_frame fallback=native_caption")
    assert shell._report_gui_exception.call_args.args[1] is error
    assert shell._report_gui_exception.call_args.kwargs["context"].endswith("native_caption")


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_only_windows_replaces_the_caption_and_nothing_else_lies_under_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str,
) -> None:
    from tests.test_gui_auto_start import _fake_view_classes, _shell, _Widget

    shell = _shell(tmp_path / "gui-preferences.json")
    shell.bind = lambda *_args, **_options: None
    shell.configure = lambda **_options: None
    _fake_view_classes(monkeypatch)
    # The real factory, so the platform decides; the strip itself stays a fake.
    from voice_muffin.gui import shell as shell_module
    from voice_muffin.gui import title_bar

    monkeypatch.setattr(shell_module, "window_caption", title_bar.window_caption)
    monkeypatch.setattr(title_bar, "TitleBar", _Widget)
    # Attaching subclasses real native windows; fakes have none.
    monkeypatch.setattr(VoiceMuffinShell, "_install_custom_frame", lambda _shell: None)
    monkeypatch.setattr(sys, "platform", platform)

    shell._build_controls()

    if platform == "win32":
        assert shell._caption.title_bar.grid_options["row"] == 0
        assert shell._caption.title_bar.options["on_close"] == shell._on_close
        assert shell._caption.title_bar.options["close_tooltip"] == shell._close_tip
    else:
        assert shell._caption is None
    # A caption click passes through the strip to Windows; a sibling beneath
    # the strip, like the paper backdrop, would take it instead.
    assert shell._backdrop.grid_options["row"] > 0
    assert shell._gui_error_label.grid_options["row"] > 0


@pytest.mark.parametrize("available", [True, False, None])
def test_close_tooltip_matches_tray_availability(tmp_path: Path, available: bool | None) -> None:
    from tests.test_gui_auto_start import _shell

    shell = _shell(tmp_path / "gui-preferences.json")
    shell._presenter.state.tray_available = available
    tip = shell._close_tip()
    assert tip is not None
    heading, body = tip
    if available is True:
        assert heading == "Closes window ONLY"
        assert "keeps running" in body and "EXIT" in body and "right-click the tray icon" in body
    else:
        assert heading == "Exits Voice Muffin" and "tray is unavailable" in body
    shell._presenter.state.quitting = True
    assert shell._close_tip() is None


def test_a_packed_strip_is_unpacked_when_the_caption_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caption, frame, _report = _caption(monkeypatch)
    # The splash packs its strip; every other window grids it.
    caption.title_bar.winfo_manager.return_value = "pack"
    frame.attach.side_effect = OSError("subclass failed")

    caption.install()

    caption.title_bar.pack_forget.assert_called_once()
    caption.title_bar.grid_forget.assert_not_called()


@pytest.mark.parametrize("failed", [False, True])
def test_the_splash_makes_room_for_its_own_title_bar(failed: bool) -> None:
    from voice_muffin.gui.title_bar import TitleBar

    shell: Any = object.__new__(VoiceMuffinShell)
    shell._applied_options = {}
    shell._splash_caption = Mock(failed=failed)
    splash = Mock()

    shell._set_splash_height(splash, 220)

    # The window's size includes the strip only while the strip replaces the caption.
    expected = 220 if failed else 220 + TitleBar.HEIGHT
    assert splash.geometry.call_args.args[0].endswith(f"x{expected}")
