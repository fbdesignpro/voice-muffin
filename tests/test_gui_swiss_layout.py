# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Home layout, status diagram mapping, themed widgets and paper scrolling."""

from __future__ import annotations

import subprocess
import sys
import threading
from tkinter import TclError
from typing import Any

import pytest

from voice_muffin.gui import status_diagram
from voice_muffin.gui.fonts import unstretched_pixel_size
from voice_muffin.gui.presenter import PresenterState
from voice_muffin.gui.shell import VoiceMuffinShell
from voice_muffin.gui.status_diagram import StatusView, sleep_face, status_view


def _state(**fields: Any) -> PresenterState:
    state = PresenterState()
    for name, value in fields.items():
        setattr(state, name, value)
    return state


@pytest.mark.parametrize(
    ("fields", "current", "pending", "actions"),
    [
        ({"phase": "idle"}, "off", None, {"active": "start"}),
        ({"phase": "ready", "environment_ready": True}, "off", None, {"active": "start"}),
        ({"phase": "failed"}, "off", None, {"active": "retry"}),
        # A plain runtime load cannot be cancelled from the box already shown as current.
        ({"phase": "loading"}, "off", None, {}),
        ({"phase": "loading", "start_requested_after_loading": True}, "off", "active",
         {"off": "stop"}),
        ({"phase": "starting"}, "off", "active", {"off": "stop"}),
        ({"phase": "running", "mic_state": "awake"}, "active", None,
         {"off": "stop", "sleep": "sleep"}),
        ({"phase": "running", "mic_state": "asleep"}, "sleep", None,
         {"off": "stop", "active": "wake"}),
        ({"phase": "stopping"}, None, "off", {}),
    ],
)
def test_status_view_follows_the_engine_phase_and_microphone(
    fields: dict[str, Any], current: str | None, pending: str | None, actions: dict[str, str],
) -> None:
    view = status_view(_state(**fields))

    assert view.title == f"STATUS: {fields['phase'].upper()}"
    assert (view.current, view.pending) == (current, pending)
    assert dict(view.actions) == actions
    assert view.failed == (fields["phase"] == "failed")


def test_status_view_blocks_start_during_a_device_switch_and_everything_while_quitting() -> None:
    assert status_view(_state(phase="ready"), busy=True).action("active") is None
    assert status_view(_state(phase="failed"), busy=True).action("active") is None
    # The microphone can still sleep while a device switch settles.
    running = _state(phase="running", mic_state="awake")
    assert status_view(running, busy=True).action("sleep") == "sleep"

    quitting = status_view(_state(phase="running", mic_state="awake", quitting=True))
    assert quitting.actions == ()
    assert not quitting.exit_enabled
    assert running.quitting is False and status_view(running).exit_enabled
    assert quitting.title == "STATUS: EXITING"
    assert not status_view(_state(phase="failed", quitting=True)).failed


@pytest.mark.parametrize(
    ("fields", "node", "handler"),
    [
        ({"phase": "ready", "environment_ready": True}, "active", "_on_start"),
        ({"phase": "failed"}, "active", "_on_retry"),
        ({"phase": "running", "mic_state": "awake"}, "off", "_on_stop"),
        ({"phase": "running", "mic_state": "awake"}, "sleep", "_on_mic_toggle"),
        ({"phase": "running", "mic_state": "asleep"}, "active", "_on_mic_toggle"),
    ],
)
def test_diagram_clicks_reuse_the_existing_intents(
    fields: dict[str, Any], node: str, handler: str,
) -> None:
    shell: Any = object.__new__(VoiceMuffinShell)
    shell._tk_thread_id = threading.get_ident()
    shell._presenter = type("P", (), {"state": _state(**fields)})()
    calls: list[str] = []
    for name in ("_on_start", "_on_stop", "_on_retry", "_on_mic_toggle"):
        setattr(shell, name, lambda name=name: calls.append(name))

    shell._on_status_node(node)
    # The current box offers nothing, so clicking it does nothing.
    shell._on_status_node(status_view(shell._presenter.state).current)

    assert calls == [handler]


@pytest.mark.parametrize(
    "check",
    ["_check_status_diagram", "_check_pill_button", "_check_pill_button_size", "_check_flat_slider",
     "_check_paper_scroll_region", "_check_paper_thumb", "_check_autohide_scrollbar",
     "_check_surface_colors", "_check_muffin_logo", "_check_more_settings", "_check_level_meter",
     "_check_followed_labels_never_widen_their_island", "_check_hidden_home_layout_settles"],
)
def test_real_widgets_in_subprocess(check: str) -> None:
    # Real Tk windows are isolated per check, as in test_gui_plain_widgets.
    result = subprocess.run(
        [sys.executable, "-c",
         ("import sys, pytest; from tests import test_gui_swiss_layout as checks\n"
          "try:\n    getattr(checks, sys.argv[1])()\n"
          "except pytest.skip.Exception as exc:\n    print('TK_SKIP:', exc)\n"), check],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if result.stdout.startswith("TK_SKIP:"):
        pytest.skip(result.stdout)


def _root():  # type: ignore[no-untyped-def]
    import customtkinter as ctk

    try:
        root = ctk.CTk()
    except TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    return root


def _check_more_settings() -> None:
    from types import SimpleNamespace

    from voice_muffin.core.config import GridConfig, HotkeysConfig, ShowConfig, parse_hotkey_binding
    from voice_muffin.gui.more_settings import MoreSettingsDialog

    root = _root()
    try:
        root.deiconify()
        root.update()
        config = SimpleNamespace(grid=GridConfig(), show=ShowConfig(), hotkeys=HotkeysConfig())
        recording: list[bool] = []
        dialog = MoreSettingsDialog(root, config, recording=recording.append)
        dialog.update()
        dialog._buttons["grid", "white_outline"].invoke()
        dialog._buttons["show", "dark_purple"].invoke()
        dialog._field.invoke()
        dialog._field.focus_force()
        dialog.update()
        dialog._field.event_generate("<Control-Shift-KeyPress-K>")
        dialog.update()
        assert recording == [True, False]
        assert dialog.choices.shortcut == parse_hotkey_binding("ctrl+shift+k")
        dialog._reset()
        assert dialog.choices.shortcut == HotkeysConfig().mic_toggle
        assert dialog.choices.grid_style == "white_outline"
        assert dialog.choices.show_style == "dark_purple"
        dialog._field.invoke()
        dialog._field.event_generate("<Escape>")
        assert recording == [True, False, True, False]
        assert dialog.winfo_exists()
        dialog.event_generate("<Escape>")
        assert dialog.result is None and not dialog.winfo_exists()
    finally:
        root.destroy()


def _check_muffin_logo() -> None:
    from voice_muffin.gui.assets import set_window_icon
    from voice_muffin.gui.flat_widgets import LogoMark

    root = _root()
    set_window_icon(root)
    # Header and splash share the artwork but can request different sizes.
    for logo, logical in ((LogoMark(root), LogoMark.SIZE), (LogoMark(root, size=52), 52)):
        logo.grid()
        for scale in (1.0, 1.25, 2.0):
            logo._set_scaling(scale, scale)
            root.update_idletasks()
            size = round(logical * scale)
            assert (logo.winfo_reqwidth(), logo.winfo_reqheight()) == (size, size)
            mark, = logo.find_all()
            assert logo.type(mark) == "image"
            assert logo.bbox(mark) == (0, 0, size, size)
    root.destroy()


class _Click:
    def __init__(self, x: int, y: int) -> None:
        self.x, self.y = x, y


def _check_status_diagram() -> None:
    from voice_muffin.gui.cards import Card
    from voice_muffin.gui.status_diagram import DIAGRAM_BOXES, StatusDiagram
    from voice_muffin.gui.theme import ACCENT, DANGER, DISABLED, PILL_SHADOW

    root = _root()
    try:
        selected: list[str] = []
        diagram = StatusDiagram(
            Card(root), on_select=selected.append, on_exit=lambda: selected.append("exit"),
        )
        diagram.pack()
        diagram.render(status_view(_state(phase="running", mic_state="awake")))
        box = {node: diagram._boxes[node][0] for node in DIAGRAM_BOXES}
        label = {node: diagram._boxes[node][1] for node in DIAGRAM_BOXES}

        def fill(item: int) -> str:
            if diagram.type(item) == "image":
                # Read the actual painted centre, independently of label and outline.
                photo = diagram.itemcget(item, "image")
                x0, y0, x1, y1 = diagram.bbox(item)
                rgb = diagram.tk.call(photo, "get", (x1 - x0) // 2, (y1 - y0) // 2)
                return "#{:02x}{:02x}{:02x}".format(*rgb)
            return str(diagram.itemcget(item, "fill")).casefold()

        def mode(color: tuple[str, str]) -> str:
            return str(diagram._apply_appearance_mode(color)).casefold()

        # The current state is solid accent; an unreachable box reads as disabled.
        assert fill(box["active"]) == mode(ACCENT)
        # Only the shadow can extend past the face when a state becomes current.
        active_bounds = diagram.bbox(box["active"])
        active_label = diagram.coords(label["active"])
        diagram.render(status_view(_state(phase="idle")))
        x0, y0, x1, y1 = diagram.bbox(box["active"])
        shadow = round(diagram._apply_widget_scaling(PILL_SHADOW))
        assert active_bounds == (x0, y0, x1 + shadow, y1 + shadow)
        assert diagram.coords(label["active"]) == active_label
        assert fill(label["sleep"]) == mode(DISABLED)

        for node in DIAGRAM_BOXES:
            diagram._select(node)
        assert selected == ["active", "exit"]

        # Keyboard: focus lands on the first actionable box; arrows move between boxes.
        diagram.render(status_view(_state(phase="running", mic_state="awake")))
        diagram._focused(None)
        assert diagram.lit == "off"
        diagram._moved("Right", None)
        diagram._moved("Down", None)
        assert diagram.lit == "sleep"
        diagram._moved("Left", None)
        assert diagram.lit == "sleep"
        diagram._select(diagram.lit)
        assert selected == ["active", "exit", "sleep"]

        # One rollover at a time: the pointer's box replaces the keyboard's.
        diagram._hovered("exit")
        assert diagram.lit == "exit"
        assert fill(box["exit"]) == mode(DANGER)
        assert fill(box["sleep"]) != mode(ACCENT)
        diagram._hovered(None)
        diagram._moved("Left", None)
        assert diagram.lit == "active"
        diagram._unfocused(None)
        assert diagram.lit is None

        # Clicking never hands the diagram keyboard focus (CTk focuses clicked widgets),
        # so OFF does not light up once the pointer leaves the clicked SLEEP.
        root.deiconify()
        root.update()
        x0, y0, x1, y1 = diagram.bbox(box["sleep"])
        diagram.event_generate("<Button-1>", x=round((x0 + x1) / 2), y=round((y0 + y1) / 2))
        root.update()
        diagram._hovered(None)
        assert root.focus_get() is not diagram
        assert diagram.lit is None

        # A registered shortcut sits small under SLEEP's name, both inside its box;
        # without one, the name returns to the middle.
        sleep_label, hint = label["sleep"], diagram._sleep_hint
        centred = diagram.coords(sleep_label)
        diagram.render(status_view(_state(
            phase="running", mic_state="awake", hotkey_shortcut="Ctrl+Alt+M",
        )))
        assert diagram.itemcget(hint, "text") == "Ctrl+Alt+M"
        assert diagram.itemcget(hint, "state") == "normal"
        _x0, top, _x1, bottom = diagram.bbox(box["sleep"])
        name_y, hint_y = diagram.coords(sleep_label)[1], diagram.coords(hint)[1]
        assert top < name_y < centred[1] < hint_y < bottom
        assert "sleep" in diagram.gettags(hint)  # pointing at it is pointing at SLEEP
        # Sized where GDI's whole-pixel letter heights do not stretch it.
        pixels = unstretched_pixel_size(status_diagram._SLEEP_HINT_SIZE, diagram._get_widget_scaling())
        assert int(root.tk.splitlist(diagram.itemcget(hint, "font"))[1]) == -pixels
        diagram.render(status_view(_state(phase="running", mic_state="awake")))
        assert diagram.itemcget(hint, "state") == "hidden"
        assert diagram.coords(sleep_label) == centred

        # While quitting, EXIT is disabled like every other box.
        diagram.render(status_view(_state(phase="running", mic_state="awake", quitting=True)))
        diagram._select("exit")
        assert selected == ["active", "exit", "sleep"]
        assert fill(label["exit"]) == mode(DISABLED)
    finally:
        root.destroy()


def _check_pill_button() -> None:
    from voice_muffin.gui.buttons import PillButton
    from voice_muffin.gui.cards import Card
    from voice_muffin.gui.theme import ACCENT, DANGER, SURFACE, WARNING

    root = _root()
    try:
        clicks: list[str] = []
        button = PillButton(Card(root), text="Exit", command=lambda: clicks.append("exit"))
        button.pack()
        root.update_idletasks()

        def face() -> str:
            # The painted pill beside its text, not the option it came from.
            photo = button.cget("image")
            width, height = (root.tk.call("image", side, photo) for side in ("width", "height"))
            return "#{:02x}{:02x}{:02x}".format(
                *root.tk.call(photo, "get", int(width) // 2, int(height) // 2)[:3]
            )

        def mode(color: tuple[str, str]) -> str:
            return str(button._apply_appearance_mode(color)).casefold()

        assert button.cget("selected") is False
        button.configure(selected=True)
        assert button.cget("selected") is True and face() == mode(ACCENT)
        button.configure(selected=False, outlined=True)
        assert face() == mode(SURFACE)
        for role, color in (("primary", ACCENT), ("danger", DANGER), ("warning", WARNING)):
            button.configure(role=role)
            assert face() == mode(color)
        # Under the pointer a destructive button must not look like the safe, gold one.
        button.configure(role="danger")
        button._set_flag("_hover", True)
        assert face() not in {mode(ACCENT), mode(DANGER)}
        button._set_flag("_hover", False)
        # A button that cannot be used never keeps its role's colour.
        button.configure(state="disabled")
        assert face() == mode(SURFACE)
        button.configure(state="normal", role="plain")

        # Return and space press it, and go no further: a dialog's own Return
        # binding must not answer the question as well.
        assert button._pressed(_Click(0, 0)) == "break"
        assert clicks == ["exit"]
        clicks.clear()

        button.invoke()
        # Releasing outside the label cancels the click, like a native button.
        button._released(_Click(-5, 2))
        button.configure(state="disabled")
        button.invoke()
        assert clicks == ["exit"]
        assert button.cget("state") == "disabled"
        assert str(button.cget("takefocus")) == "0"
        button.configure(state="normal", text="Exiting…")
        assert button.cget("text") == "Exiting…"
        assert str(button.cget("takefocus")) == "1"
    finally:
        root.destroy()


def _check_pill_button_size() -> None:
    from PIL import ImageTk

    from voice_muffin.gui.buttons import PillButton
    from voice_muffin.gui.cards import Card

    root = _root()
    try:
        island = Card(root)
        island.pack(fill="x")
        clicks: list[bool] = []
        button = PillButton(island, text="Refresh", outlined=True, command=lambda: clicks.append(True))
        button.pack(fill="x")
        root.deiconify()
        root.update()
        scale = button._get_widget_scaling()
        natural = button.winfo_reqwidth(), button.winfo_reqheight()
        # Stretching the face and returning from another monitor must not
        # feed the painted width back into the next requested size.
        root.geometry("500x200")
        root.update()
        assert button.winfo_width() > natural[0]
        for factor in (scale * 1.25, scale):
            button._set_scaling(factor, factor)
            root.update()
        assert (button.winfo_reqwidth(), button.winfo_reqheight()) == natural
        button.configure(text="Cancel download")
        assert button.winfo_reqwidth() > natural[0]
        button.event_generate("<ButtonRelease-1>", x=5, y=5)
        button.configure(state="disabled")
        button.event_generate("<ButtonRelease-1>", x=5, y=5)
        assert clicks == [True]

        # Identical pill backgrounds share a cache. Adding a mark must leave
        # the other buttons intact, even after a caption or focus change.
        def make_pill(**options: Any) -> PillButton:
            return PillButton(island, text="Link", width=180, outlined=True,
                              fill_color="#fffabc", **options)

        plain = make_pill()
        marked = make_pill(icon="discord")
        marked.configure(text="Feedback")
        assert marked.cget("text") == "Feedback"
        idle = ImageTk.getimage(marked._photo)
        assert idle.getpixel((idle.width // 2, idle.height // 2))[:3] == (255, 250, 188)
        assert idle.tobytes() != ImageTk.getimage(plain._photo).tobytes()
        marked._set_flag("_focused", True)
        assert ImageTk.getimage(marked._photo).tobytes() != idle.tobytes()
        marked._set_flag("_focused", False)
        assert ImageTk.getimage(marked._photo).tobytes() == idle.tobytes()
        assert ImageTk.getimage(make_pill()._photo).tobytes() == ImageTk.getimage(plain._photo).tobytes()
    finally:
        root.destroy()


def _check_level_meter() -> None:
    from PIL import ImageTk

    from voice_muffin.gui.flat_widgets import LevelMeter

    root = _root()
    try:
        meter = LevelMeter(root)
        meter.pack(fill="x")
        meter.set(0.5)
        root.deiconify()
        for scale in (1.0, 1.25, 1.5, 1.0):
            meter._set_scaling(scale, scale)
            root.update()
            half = ImageTk.getimage(meter._photo)
            width, height = half.size
            assert half.size == (meter.winfo_width(), meter.winfo_height())
            meter.set(1.0)
            full = ImageTk.getimage(meter._photo)
            meter.set(0.0)
            empty = ImageTk.getimage(meter._photo)
            y = height // 2
            # The end caps must stay opaque across their centres at every level.
            for face in (empty, half, full):
                for x in (0, width - 1):
                    assert face.getpixel((x, y))[3] > 200
            left, right = (width // 4, y), (3 * width // 4, y)
            assert half.getpixel(left) == full.getpixel(left) != empty.getpixel(left)
            assert half.getpixel(right) == empty.getpixel(right) != full.getpixel(right)
            # Silence restores the track all the way to the left, with no residual dot.
            assert empty.tobytes() == meter._empty.tobytes()
            meter.set(0.5)
    finally:
        root.destroy()


def _check_flat_slider() -> None:
    from voice_muffin.gui.cards import Card
    from voice_muffin.gui.flat_widgets import FlatSlider

    root = _root()
    try:
        values: list[float] = []
        slider = FlatSlider(Card(root), from_=0, to=100, number_of_steps=100,
                            command=values.append)
        slider.pack()
        root.update_idletasks()
        slider.set(70.4)
        assert slider.get() == 70
        slider.set(140)
        assert slider.get() == 100
        assert values == []  # set() never reports, like CTkSlider

        left, right = slider._bounds()
        slider._dragged(_Click(round(left), 5))
        assert values == [0]
        slider._dragged(_Click(round(left), 5))
        assert values == [0]  # an unchanged value is not reported again

        slider.configure(state="disabled")
        slider._dragged(_Click(round(right), 5))
        assert values == [0]
        assert slider.cget("state") == "disabled"
    finally:
        root.destroy()


def _check_paper_scroll_region() -> None:
    from voice_muffin.gui.cards import Card
    from voice_muffin.gui.flat_widgets import PaperScrollableFrame
    from voice_muffin.gui.layout import GuiLayout

    root = _root()
    try:
        root.geometry("400x300")
        page = PaperScrollableFrame(root, layout=GuiLayout(root))
        page.pack(fill="both", expand=True)
        Card(page.content).grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        root.deiconify()
        root.update()
        page._commit_region()
        canvas = page._parent_canvas
        # Paper reaches the screen edges, yet a short page must not scroll into it.
        assert canvas.find_withtag("paper")
        assert canvas.yview() == (0.0, 1.0)
        assert page.content.winfo_height() == canvas.winfo_height()
        assert page.content.find_withtag("paper")
    finally:
        root.destroy()


def _check_followed_labels_never_widen_their_island() -> None:
    from voice_muffin.gui.cards import Card
    from voice_muffin.gui.flat_widgets import follow_width
    from voice_muffin.gui.plain_widgets import PlainLabel

    root = _root()
    try:
        island = Card(root)
        island.grid_columnconfigure(0, weight=1)
        note = PlainLabel(island, text="A note long enough to need several lines. " * 3,
                          justify="left", wraplength=200)
        note.grid(row=0, column=0, sticky="ew")
        follow_width(island, (note,), inset=0)
        requested = set()
        heights = []
        for wrap in (100, 200, 400):
            note.configure(wraplength=wrap)
            root.update_idletasks()
            requested.add(island.winfo_reqwidth())
            heights.append(note.winfo_reqheight())
        assert len(requested) == 1
        # Wrapping itself still follows the width it is given.
        assert heights == sorted(heights, reverse=True) and heights[0] > heights[-1]
    finally:
        root.destroy()


def _check_hidden_home_layout_settles() -> None:
    """The start-up window flushes layout while Home is hidden; that must end at any scaling."""
    import _tkinter

    import customtkinter as ctk

    from voice_muffin.core.config import locate_default_config
    from voice_muffin.core.updates import application_updates
    from voice_muffin.core.user_data import temporary_data_root
    from voice_muffin.gui.plain_widgets import PlainLabel

    _root().destroy()
    # Home's own content decides this, so the real window is built; nothing is loaded or run.
    ctk.ScalingTracker.get_window_dpi_scaling = classmethod(  # type: ignore[method-assign]
        lambda cls, window: 1.0
    )
    VoiceMuffinShell._begin_bootstrap = lambda self: None  # type: ignore[method-assign]

    class NoTray:
        def start(self, menu_intents: Any) -> bool:
            return False

    with temporary_data_root("vm-home-layout-"):
        shell = VoiceMuffinShell(
            config_path=locate_default_config(), live=False, tray_icon=NoTray(),  # type: ignore[arg-type]
            # The shipped app's options: each adds notes that take part in the layout.
            updates=application_updates(None, []), acceleration=True,
        )
        try:
            notes = [
                label for island in shell._home_page.content.winfo_children()
                for label in island.winfo_children()
                if isinstance(label, PlainLabel) and label.cget("wraplength")
            ]
            assert notes

            def settle() -> int:
                steps = 0
                while shell.tk.dooneevent(_tkinter.IDLE_EVENTS | _tkinter.DONT_WAIT):
                    steps += 1
                    assert steps < 100, f"layout never settles at {scaling:.0%} scaling"
                return shell._home_page.content.winfo_reqwidth()

            # 100% is Windows' usual setting, and where the notes once never settled.
            for scaling in (1.0, 1.25, 1.5, 2.0):
                ctk.set_widget_scaling(scaling)
                settle()
                # Whether the loop began depended on fonts and event order. Its cause did
                # not: a hidden page takes its content's width, so notes must not set it.
                requested = set()
                for wrap in (1000, 120):
                    for note in notes:
                        note.configure(wraplength=wrap)
                    requested.add(settle())
                assert len(requested) == 1, f"notes widen Home at {scaling:.0%} scaling"
        finally:
            shell._microphone.close()
            shell._key_stats_worker.close()
            shell.destroy()


class _Pointer:
    def __init__(self, x: float, y: float, y_root: int = 0) -> None:
        self.x, self.y, self.y_root = round(x), round(y), y_root


def _check_paper_thumb() -> None:
    import tkinter

    from voice_muffin.gui.flat_widgets import PaperScrollableFrame
    from voice_muffin.gui.layout import GuiLayout
    from voice_muffin.gui.theme import INK, OUTER_PAD, SCROLL_COLOR

    root = _root()
    try:
        root.geometry("400x300")
        page = PaperScrollableFrame(root, layout=GuiLayout(root))
        page.pack(fill="both", expand=True)
        content, canvas = page.content, page._parent_canvas
        block = tkinter.Frame(content, width=10, height=round(content._apply_widget_scaling(900)))
        block.grid(row=0, column=0)

        def settle() -> None:
            root.update()
            page._commit_region()
            root.update()

        def fill() -> str:
            return str(content.itemcget("thumb", "fill")).casefold()

        root.deiconify()
        settle()
        # No scrollbar column: the thumb is drawn inside the content's right margin.
        assert not page._scrollbar.winfo_ismapped()
        assert page.overflowing
        x0, y0, x1, y1 = content.coords("thumb")
        width = content.winfo_width()
        assert width - content._apply_widget_scaling(OUTER_PAD) < x0 < x1 < width
        assert 0 < y0 < y1 < canvas.winfo_height()
        assert fill() == page._apply_appearance_mode(SCROLL_COLOR).casefold()

        # Dragging the thumb past its travel reaches the end of the page.
        page._thumb_press(_Pointer(x0 + 1, y0 + 1, y_root=0))
        assert fill() == page._apply_appearance_mode(INK).casefold()
        page._thumb_drag(_Pointer(x0 + 1, y0 + 1, y_root=100_000))
        settle()
        assert canvas.yview()[1] == 1.0
        page._thumb_release(_Pointer(0, 0))
        assert fill() == page._apply_appearance_mode(SCROLL_COLOR).casefold()

        # A click in the margin above the thumb pages back up.
        first = canvas.yview()[0]
        page._thumb_press(_Pointer(x0 + 1, canvas.canvasy(0) + 1))
        settle()
        assert canvas.yview()[0] < first
        # Clicks left of the margin belong to the page, not the thumb.
        page._thumb_press(_Pointer(1, canvas.canvasy(0) + 1))
        assert page._drag is None

        # Content that shrinks out of the view (the canvas unmaps it instead of
        # resizing it) still updates the region, without a manual commit.
        canvas.yview_moveto(1.0)
        root.update()
        block.configure(height=10)
        root.update()
        root.update()
        assert canvas.yview() == (0.0, 1.0)
        assert not page.overflowing
        assert not content.find_withtag("thumb")
        assert content.winfo_height() == canvas.winfo_height()
    finally:
        root.destroy()


def _check_autohide_scrollbar() -> None:
    from voice_muffin.gui.layout import LayoutScrollbar
    from voice_muffin.gui.theme import INK, SCROLL_COLOR, SURFACE, scrollbar_options

    root = _root()
    try:
        bar = LayoutScrollbar(root, orientation="vertical", **scrollbar_options(SURFACE))
        bar.pack(fill="y")
        root.update_idletasks()
        canvas = bar._canvas

        def thumb() -> str:
            return str(canvas.itemcget(canvas.find_withtag("scrollbar_parts")[0], "fill"))

        def mode(color: tuple[str, str]) -> str:
            return str(bar._apply_appearance_mode(color))

        # Nothing to scroll: the thumb takes the track colour, even under the pointer.
        assert bar.idle
        assert thumb().casefold() == mode(SURFACE).casefold()
        bar._on_enter()
        assert thumb().casefold() == mode(SURFACE).casefold()

        bar.set(0.0, 0.5)
        assert not bar.idle
        assert thumb().casefold() == mode(SCROLL_COLOR).casefold()
        bar._on_enter()
        assert thumb().casefold() == mode(INK).casefold()

        # The thumb is narrower than its column and centred in it.
        left, _top, right, _bottom = canvas.bbox("scrollbar_parts")
        column = canvas.winfo_reqwidth()
        assert 0 < left < right < column
        assert abs(left - (column - right)) <= 2
    finally:
        root.destroy()


def _check_surface_colors() -> None:
    from voice_muffin.gui.cards import Card
    from voice_muffin.gui.flat_widgets import DottedPaper
    from voice_muffin.gui.plain_widgets import PlainLabel, master_color
    from voice_muffin.gui.theme import INK, PAPER, SURFACE

    root = _root()
    try:
        island = Card(root)
        assert master_color(island) == SURFACE
        assert master_color(DottedPaper(root)) == PAPER
        band = PlainLabel(island, text="STATUS: IDLE", bg_color=INK, text_color=SURFACE)
        assert str(band.cget("bg")).casefold() == band._apply_appearance_mode(INK).casefold()
        band.configure(bg_color=SURFACE)
        assert band.cget("bg_color") == SURFACE
        assert str(band.cget("bg")).casefold() == band._apply_appearance_mode(SURFACE).casefold()
    finally:
        root.destroy()


def test_status_view_is_a_value() -> None:
    # The diagram skips repaints by comparing views, so equal states must compare equal.
    first = status_view(_state(phase="running", mic_state="awake"))
    second = status_view(_state(phase="running", mic_state="awake"))
    assert first == second
    assert isinstance(first, StatusView)


def test_sleep_outline_has_dashes_and_gaps_on_straight_and_curved_edges() -> None:
    face = sleep_face((144, 48), "white", "black", 3)
    # At either end and along both long edges, ink alternates with open gaps.
    for y in (1, 46):
        values = [face.getpixel((x, y))[0] for x in range(24, 120)]
        assert min(values) < 50 and max(values) > 205
    for x in (1, 142):
        assert face.getpixel((x, 24))[0] > 205
        assert face.getpixel((x, 19))[0] < 100
