# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The Home status island: an OFF / ACTIVE / SLEEP state diagram on one canvas.

``status_view`` maps presenter state to the highlighted box, a box the session
is moving towards, and the action each clickable box requests. The canvas only
draws that view; the shell performs the actions with its existing intents. An
unconnected EXIT box beside ACTIVE quits the application.
"""

from __future__ import annotations

import tkinter
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, TypeAlias

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageTk

from .cards import rounded_face
from .fonts import unstretched_pixel_size
from .plain_widgets import Color, _CtkPlumbing, master_color
from .presenter import PresenterState
from .theme import (
    ACCENT,
    ACCENT_TEXT,
    CONTROL_EDGE,
    DANGER,
    DANGER_TEXT,
    DIM,
    DISABLED,
    INK,
    PILL_SHADOW,
    PILL_STROKE,
    TAN,
)

StatusNode: TypeAlias = Literal["off", "active", "sleep"]
StatusAction: TypeAlias = Literal["start", "stop", "retry", "wake", "sleep"]
STATUS_NODES: tuple[StatusNode, ...] = ("off", "active", "sleep")
# Every clickable box: the three states, then the EXIT command.
DiagramBox: TypeAlias = Literal["off", "active", "sleep", "exit"]
DIAGRAM_BOXES: tuple[DiagramBox, ...] = (*STATUS_NODES, "exit")
_LABELS: dict[DiagramBox, str] = {
    "off": "OFF", "active": "ACTIVE", "sleep": "SLEEP", "exit": "EXIT",
}


@dataclass(frozen=True)
class StatusView:
    title: str
    failed: bool
    current: StatusNode | None
    # Where a transition is heading (starting, stopping, a reload that resumes).
    pending: StatusNode | None
    actions: tuple[tuple[StatusNode, StatusAction], ...]
    exit_enabled: bool = True
    # The keyboard shortcut that sleeps and wakes, small under SLEEP; empty shows none.
    sleep_hint: str = ""

    def action(self, node: StatusNode) -> StatusAction | None:
        return dict(self.actions).get(node)


def status_view(state: PresenterState, *, busy: bool = False) -> StatusView:
    """Describe the diagram; ``busy`` blocks Start/Retry during a device switch."""

    phase = state.phase
    current: StatusNode | None = None
    pending: StatusNode | None = None
    if phase == "running":
        current = "sleep" if state.mic_state == "asleep" else "active"
    elif phase in {"idle", "ready", "failed"}:
        current = "off"
    elif phase == "starting":
        current, pending = "off", "active"
    elif phase == "loading":
        current = "off"
        pending = "active" if state.start_requested_after_loading else None
    elif phase == "stopping":
        pending = "off"

    actions: dict[StatusNode, StatusAction] = {}
    if not state.quitting:
        # Cancelling a plain runtime load from OFF would read as a no-op click.
        if state.stop_enabled and (current != "off" or pending is not None):
            actions["off"] = "stop"
        if not busy and state.start_enabled:
            actions["active"] = "start"
        elif not busy and state.retry_enabled:
            actions["active"] = "retry"
        if state.mic_enabled and state.mic_state == "asleep":
            actions["active"] = "wake"
        elif state.mic_enabled and state.mic_state == "awake":
            actions["sleep"] = "sleep"
    title = "EXITING" if state.quitting else phase.upper()
    return StatusView(
        title=f"STATUS: {title}",
        failed=phase == "failed" and not state.quitting,
        current=current,
        pending=pending,
        actions=tuple(actions.items()),
        exit_enabled=not state.quitting,
        sleep_hint=state.hotkey_shortcut,
    )


# Box geometry in logical pixels, after the reference sketch: OFF to the left
# of ACTIVE, SLEEP under ACTIVE, joined by straight connectors; EXIT to the
# right of ACTIVE with no connector, set apart by a wider gap than the
# connected boxes. _SIZE's width sets HOME's left column (Status over Model).
_BOXES: dict[DiagramBox, tuple[int, int, int, int]] = {
    "off": (1, 1, 61, 33),
    "active": (85, 1, 181, 33),
    "sleep": (85, 53, 181, 85),
    "exit": (237, 1, 297, 33),
}
# Height matters: Status and Model share HOME's left column and must fit
# beside Audio, over the statistics, at the default window size without scrolling.
_SIZE = (299, 87)

# With a shortcut hint, SLEEP's name moves up and the hint sits below it,
# offsets from the box's middle in logical pixels.
_SLEEP_NAME_RAISE = 5
_SLEEP_HINT_DROP = 8
_SLEEP_HINT_SIZE = 9
# Arrow keys move between neighbouring boxes.
_MOVES: dict[tuple[DiagramBox, str], DiagramBox] = {
    ("off", "Right"): "active", ("active", "Left"): "off",
    ("active", "Down"): "sleep", ("sleep", "Up"): "active",
    ("active", "Right"): "exit", ("exit", "Left"): "active",
}


def sleep_face(size: tuple[int, int], fill: str, edge: str, stroke: int) -> Image.Image:
    """Draw a dashed capsule at high resolution; Windows collapses wide Tk dashes to dots."""
    width, height = (3 * n for n in size)
    radius = height // 2
    stroke *= 3
    face = Image.new("RGBA", (width, height))
    pen = ImageDraw.Draw(face)
    pen.rounded_rectangle((0, 0, width - 1, height - 1), radius, fill=fill)
    # Eight dashes across each straight span, six more around each end.
    step = (width - height) / 8
    for i in range(8):
        left, right = (round(radius + (i + offset) * step) for offset in (0.18, 0.82))
        for top in (0, height - stroke):
            pen.rectangle((left, top, right, top + stroke - 1), fill=edge)
    for x, start in ((0, 90), (width - height, -90)):
        for angle in range(start, start + 180, 30):
            pen.arc((x, 0, x + height - 1, height - 1), angle + 5, angle + 25,
                    fill=edge, width=stroke)
    return face.resize(size, Image.Resampling.LANCZOS)


class StatusDiagram(_CtkPlumbing, tkinter.Canvas):
    """Four clickable boxes on one canvas; the current state is solid gold.

    At most one box shows the rollover: the one under the pointer, or else the
    keyboard's box while the diagram has keyboard focus.
    """

    def __init__(
        self, master: Any, *, on_select: Callable[[StatusNode], None],
        on_exit: Callable[[], None],
    ) -> None:
        tkinter.Canvas.__init__(
            self, master, width=1, height=1, borderwidth=0, highlightthickness=0, takefocus=1,
        )
        self._init_plumbing()
        self._on_select = on_select
        self._on_exit = on_exit
        self._surface: Color = master_color(master)
        self._font = ctk.CTkFont(size=12, weight="bold")
        self._hint_family = str(ctk.CTkFont().cget("family"))
        self._view = StatusView("", False, None, None, ())
        self._hover: DiagramBox | None = None
        self._focus: DiagramBox | None = None
        self._has_focus = False
        self._links = (self.create_line(0, 0, 0, 0), self.create_line(0, 0, 0, 0))
        self._boxes: dict[DiagramBox, tuple[int, int]] = {}
        self._faces: dict[DiagramBox, ImageTk.PhotoImage] = {}
        self._painted: dict[DiagramBox, tuple[object, ...]] = {}
        for node in DIAGRAM_BOXES:
            box = self.create_image(0, 0, anchor="nw", tags=(node,))
            label = self.create_text(0, 0, text=_LABELS[node], anchor="center", tags=(node,))
            self._boxes[node] = (box, label)
            self.tag_bind(node, "<Enter>", lambda _event, n=node: self._hovered(n))
            self.tag_bind(node, "<Leave>", lambda _event: self._hovered(None))
            self.tag_bind(node, "<ButtonRelease-1>", lambda _event, n=node: self._select(n))
        # Tagged like SLEEP's box, so pointing at the hint is pointing at SLEEP.
        self._sleep_hint = self.create_text(0, 0, text="", anchor="center", tags=("sleep",))
        # CTk focuses every clicked widget; a click here would then also light the
        # keyboard's box (OFF) beside the clicked one. Only Tab gives keyboard focus.
        self.bind("<Button-1>", lambda _event: "break", add="+")
        self.bind("<FocusIn>", self._focused, add="+")
        self.bind("<FocusOut>", self._unfocused, add="+")
        for key in ("Left", "Right", "Up", "Down"):
            self.bind(f"<{key}>", partial(self._moved, key), add="+")
        for key in ("space", "Return"):
            self.bind(f"<{key}>", lambda _event: self._select(self._focus), add="+")
        self._refresh_scaling()

    @property
    def view(self) -> StatusView:
        return self._view

    def render(self, view: StatusView) -> None:
        if view != self._view:
            hint_changed = view.sleep_hint != self._view.sleep_hint
            self._view = view
            if hint_changed:
                self._place_sleep_text()
            self._restyle()

    def _enabled(self, node: DiagramBox) -> bool:
        if node == "exit":
            return self._view.exit_enabled
        return self._view.action(node) is not None

    @property
    def lit(self) -> DiagramBox | None:
        """The one box showing the rollover: the pointer's, else the keyboard's."""
        return self._hover if self._hover is not None else self._focus

    def _hovered(self, node: DiagramBox | None) -> None:
        self._hover = node
        if node is not None and self._has_focus:
            # The keyboard continues from wherever the pointer last was.
            self._focus = node
        enabled = node is not None and self._enabled(node)
        tkinter.Canvas.configure(self, cursor="hand2" if enabled else "")
        self._restyle()

    def _select(self, node: DiagramBox | None) -> None:
        if node is None or not self._enabled(node):
            return
        if node == "exit":
            self._on_exit()
        else:
            self._on_select(node)

    def _focused(self, _event: object) -> None:
        self._has_focus = True
        enabled = [node for node in DIAGRAM_BOXES if self._enabled(node)]
        self._set_focus(self._hover or (enabled[0] if enabled else self._view.current or "off"))

    def _unfocused(self, _event: object) -> None:
        self._has_focus = False
        self._set_focus(None)

    def _set_focus(self, node: DiagramBox | None) -> None:
        self._focus = node
        self._restyle()

    def _moved(self, key: str, _event: object) -> None:
        if self._focus is not None:
            # The pointer gives way to the keyboard until it moves onto a box again.
            self._hover = None
            self._set_focus(_MOVES.get((self._focus, key), self._focus))

    def _style(self, node: DiagramBox) -> tuple[Color, Color, Color, int]:
        """Return fill, text, outline, and logical outline width for ``node``."""
        view = self._view
        enabled = self._enabled(node)
        lit = enabled and node == self.lit
        if node == "exit":
            # EXIT alone uses the destructive rollover.
            if lit:
                return DANGER, DANGER_TEXT, DANGER, 1
            return (self._surface, INK, CONTROL_EDGE, 1) if enabled else (
                self._surface, DISABLED, DISABLED, 1)
        if node == view.current:
            return ACCENT, ACCENT_TEXT, ACCENT_TEXT, 2
        if lit:
            return TAN, INK, CONTROL_EDGE, 2
        if node == view.pending:
            return TAN, INK, CONTROL_EDGE, 1
        if enabled:
            return self._surface, INK, CONTROL_EDGE, 1
        return self._surface, DISABLED, DISABLED, 1

    def _restyle(self) -> None:
        color = self._apply_appearance_mode
        scale = self._apply_widget_scaling
        for node, (box, label) in self._boxes.items():
            fill, text, outline, width = self._style(node)
            pixels = max(1, round(scale(width)))
            x0, y0, x1, y1 = _BOXES[node]
            # The canvas has room outside each box for its shadow. Keep the face
            # centred on the fixed label and connectors through state changes.
            shadow = round(scale(PILL_SHADOW)) if width == 2 and node != "sleep" else 0
            size = round(scale(x1 - x0)) + shadow, round(scale(y1 - y0)) + shadow
            # Moving between a label and its background fires more Enter events.
            # Reuse unchanged photos so those events don't trigger new raster work.
            key = (size, color(fill), color(outline), pixels, shadow)
            if self._painted.get(node) != key:
                if node == "sleep":
                    face = sleep_face(size, color(fill), color(outline), pixels)
                else:
                    face = rounded_face(size, color(fill), color(outline), radius=size[1] // 2,
                                        stroke=pixels, shadow=shadow)
                self._faces[node] = ImageTk.PhotoImage(face, master=self)
                self.itemconfigure(box, image=self._faces[node])
                self._painted[node] = key
            self.itemconfigure(label, fill=color(text))
            if node == "sleep":
                self.itemconfigure(self._sleep_hint, fill=color(DIM if text == INK else text))
        for link in self._links:
            self.itemconfigure(link, fill=color(CONTROL_EDGE), width=max(1, round(scale(PILL_STROKE))))

    def _refresh_scaling(self) -> None:
        def scale(value: float) -> float:
            return float(self._apply_widget_scaling(value))

        tkinter.Canvas.configure(self, width=round(scale(_SIZE[0])), height=round(scale(_SIZE[1])))
        for node, (box, label) in self._boxes.items():
            x0, y0, x1, y1 = (scale(value) for value in _BOXES[node])
            self.coords(box, x0, y0)
            self.coords(label, (x0 + x1) / 2, (y0 + y1) / 2)
            self.itemconfigure(label, font=self._apply_font_scaling(self._font))
        off, active, sleep = (_BOXES[node] for node in STATUS_NODES)
        middle = (active[0] + active[2]) / 2
        self.coords(self._links[0], scale(off[2]), scale((off[1] + off[3]) / 2),
                    scale(active[0]), scale((active[1] + active[3]) / 2))
        self.coords(self._links[1], scale(middle), scale(active[3]), scale(middle), scale(sleep[1]))
        # Text this small is sized off the scaled ideal so GDI's whole-pixel
        # letter heights never stretch it; negative is pixels to Tk.
        pixels = unstretched_pixel_size(_SLEEP_HINT_SIZE, self._get_widget_scaling())
        self.itemconfigure(self._sleep_hint, font=(self._hint_family, -pixels))
        self._place_sleep_text()
        self._refresh_colors()

    def _place_sleep_text(self) -> None:
        """Centre SLEEP's name, or stack it over the shortcut hint when there is one."""
        hint = self._view.sleep_hint
        x0, y0, x1, y1 = (float(self._apply_widget_scaling(value)) for value in _BOXES["sleep"])
        middle_x, middle_y = (x0 + x1) / 2, (y0 + y1) / 2
        raise_by = float(self._apply_widget_scaling(_SLEEP_NAME_RAISE)) if hint else 0.0
        self.coords(self._boxes["sleep"][1], middle_x, middle_y - raise_by)
        self.coords(
            self._sleep_hint, middle_x, middle_y + float(self._apply_widget_scaling(_SLEEP_HINT_DROP)),
        )
        self.itemconfigure(self._sleep_hint, text=hint, state="normal" if hint else "hidden")

    def _refresh_colors(self) -> None:
        tkinter.Canvas.configure(self, bg=self._apply_appearance_mode(self._surface))
        self._restyle()
