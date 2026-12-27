# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Home Audio card: the Windows input setting and the independent signal meter.

The meter's on/off setting lives in the Settings card; this card only shows
or hides the level bar.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import customtkinter as ctk

from voice_muffin.audio.devices import device_labels
from voice_muffin.gui.buttons import PillButton
from voice_muffin.gui.cards import Card, CardHeading
from voice_muffin.gui.flat_widgets import FlatSlider, LevelMeter, follow_width
from voice_muffin.gui.layout import LayoutOptionMenu
from voice_muffin.gui.microphone import MicrophoneView
from voice_muffin.gui.plain_widgets import PlainLabel
from voice_muffin.gui.theme import (
    BUTTER,
    DIM,
    INK,
    ISLAND_PAD,
    checkbox_options,
    option_menu_options,
)

# An empty last row: the island's bottom margin under whichever line is last.
_BOTTOM_ROW = 11


class MicrophoneCard(Card):
    def __init__(
        self, master: Any, *, watch: bool, meter: bool,
        on_select: Callable[[str], None], on_refresh: Callable[[], None],
        on_volume: Callable[[float, bool], None], on_watch: Callable[[bool], None],
    ) -> None:
        super().__init__(master)
        self.grid_columnconfigure(0, weight=1)
        self._select = on_select
        self._volume = on_volume
        self._on_watch = on_watch
        self._labels: dict[str, str] = {}
        self._rendered: dict[tuple[Any, str], object] = {}
        self._desired: float | None = None
        self._peak = 0.0
        pad = ISLAND_PAD
        CardHeading(self, "Audio", "audio", BUTTER).grid(columnspan=2, pady=(2, 8))
        self.device = LayoutOptionMenu(self, values=["Discovering…"], command=self._selected,
                                       dynamic_resizing=False, **option_menu_options())
        self.device.grid(row=1, column=0, padx=(pad, 6), pady=3, sticky="ew")
        self.refresh = PillButton(self, text="Refresh", command=on_refresh, outlined=True,
                                  height=28, inset=10)
        self.refresh.grid(row=1, column=1, padx=(0, pad), pady=3)
        self.level = LevelMeter(self)
        self.show_level(meter)
        # What the device reads now, then the volume to keep and the watcher
        # that keeps it, side by side at the bottom.
        self.actual_text = PlainLabel(self, text="Actual volume: unavailable", anchor="w",
                                      height=20, text_color=INK)
        self.actual_text.grid(row=3, column=0, columnspan=2, padx=pad, pady=(6, 0), sticky="ew")
        self.actual = FlatSlider(self, from_=0, to=100, state="disabled")
        self.actual.set(0)
        self.actual.grid(row=4, column=0, columnspan=2, padx=pad, pady=3, sticky="ew")
        self.desired_text = PlainLabel(self, text="Desired volume: unavailable", anchor="w",
                                       height=20, text_color=INK)
        self.desired_text.grid(row=5, column=0, columnspan=2, padx=pad, pady=(6, 0), sticky="ew")
        self.desired = FlatSlider(self, from_=0, to=100, number_of_steps=100,
                                  command=lambda value: self._volume(value / 100, False))
        self.desired.grid(row=6, column=0, columnspan=2, padx=pad, pady=3, sticky="ew")
        self.desired.bind("<ButtonRelease-1>",
                          lambda _event: self._volume(self.desired.get() / 100, True), add="+")
        self.watch = ctk.CTkCheckBox(self, text="Watch volume and keep at level",
                                     command=self._changed_watch, **checkbox_options())
        self.watch.grid(row=7, column=0, columnspan=2, padx=pad, pady=(8, 0), sticky="w")
        if watch:
            self.watch.select()
        # Why the option exists, in the Settings island's note style.
        watch_note = PlainLabel(
            self, text="External applications sometimes change the volume.", wraplength=200,
            height=16, font=ctk.CTkFont(size=11), text_color=DIM, anchor="w", justify="left",
        )
        # Indented to the checkbox text: an 18 px box plus CTk's 6 px gap.
        watch_note.grid(row=8, column=0, columnspan=2, padx=(pad + 24, pad), pady=(0, 4),
                        sticky="ew")
        follow_width(self, (watch_note,), inset=2 * pad + 24)
        # The last correction the watcher made; shown only once there is one.
        self.adjustment = PlainLabel(self, text="", anchor="w", height=18,
                                    font=ctk.CTkFont(size=11), text_color=INK)
        self.adjustment.grid(row=9, column=0, columnspan=2, padx=pad, sticky="ew")
        self.adjustment.grid_remove()
        # Problems only (unsupported, session changing, notices, errors).
        # Wrapping follows the island width (see follow_width) so a narrow
        # three-column row never grows wider than the window.
        self.status = PlainLabel(self, text="", anchor="w", justify="left", wraplength=200,
                                 height=20, text_color=INK)
        self.status.grid(row=10, column=0, columnspan=2, padx=pad, pady=(2, 0), sticky="ew")
        self.status.grid_remove()
        follow_width(self, (self.status,), inset=2 * pad)
        # CTk canvases need explicit Tab/key bindings for keyboard-only operation.
        self.watch._canvas.configure(takefocus=1)
        self.watch.bind("<space>", lambda _event: self.watch.toggle(), add="+")
        self.device._canvas.configure(takefocus=1)
        self.device.bind("<Up>", lambda _event: self._cycle(-1), add="+")
        self.device.bind("<Down>", lambda _event: self._cycle(1), add="+")
        for key, step in (("Left", -1), ("Down", -1), ("Right", 1), ("Up", 1)):
            self.desired.bind(f"<{key}>", partial(self._step_key, step), add="+")

    def _refresh_scaling(self) -> None:
        super()._refresh_scaling()
        self.grid_rowconfigure(_BOTTOM_ROW, minsize=round(self._apply_widget_scaling(ISLAND_PAD)))

    def show_level(self, visible: bool) -> None:
        """Show the level bar while the input level setting is on."""
        if visible:
            self.level.grid(row=2, column=0, columnspan=2, padx=ISLAND_PAD, pady=(6, 3), sticky="ew")
        else:
            self.level.grid_remove()

    def _show(self, widget: Any, visible: bool) -> None:
        if self._rendered.get((widget, "visible")) != visible:
            if visible:
                widget.grid()
            else:
                widget.grid_remove()
            self._rendered[(widget, "visible")] = visible

    def _set(self, widget: Any, **options: object) -> None:
        changed = {name: value for name, value in options.items()
                   if self._rendered.get((widget, name)) != value}
        if changed:
            widget.configure(**changed)
            for name, value in changed.items():
                self._rendered[(widget, name)] = value

    def _selected(self, label: str) -> None:
        endpoint = self._labels.get(label)
        if endpoint is not None:
            self._select(endpoint)

    def _cycle(self, step: int) -> None:
        if self.device.cget("state") == "disabled" or not self._labels:
            return
        labels = list(self._labels)
        current = labels.index(self.device.get()) if self.device.get() in labels else 0
        label = labels[(current + step) % len(labels)]
        self.device.set(label)
        self._selected(label)

    def _step(self, step: int) -> None:
        if self.desired.cget("state") != "disabled":
            value = min(100, max(0, self.desired.get() + step))
            self.desired.set(value)
            self._volume(value / 100, True)

    def _step_key(self, step: int, _event: object) -> None:
        self._step(step)

    def _changed_watch(self) -> None:
        self._on_watch(bool(self.watch.get()))

    def render(self, view: MicrophoneView, *, running: bool, busy: bool) -> None:
        self._labels = device_labels(view.devices)
        selected = next((label for label, endpoint in self._labels.items()
                         if endpoint == view.selected_id), None)
        if selected is None:
            selected = (f"Unavailable — {view.selected_id}" if view.selected_id
                        else "No input device" if view.supported else "Unsupported")
        values = list(self._labels) or [selected]
        self._set(self.device, values=values, state="normal" if view.supported and not busy else "disabled")
        if self.device.get() != selected:
            self.device.set(selected)
        self._set(self.refresh, state="normal" if view.supported and not busy and not running else "disabled")
        self._set(self.watch, state="normal" if view.supported and not busy else "disabled")
        self._set(self.desired, state="normal" if view.supported and view.selected_id
                  and not view.unavailable and not busy and view.desired is not None else "disabled")
        if view.desired != self._desired:
            self._desired = view.desired
            self.desired.set((view.desired or 0) * 100)
        self._set(self.desired_text, text="Desired volume: " + (
            f"{view.desired:.0%}" if view.desired is not None else "unavailable"))
        actual = view.actual
        self.actual.set(actual.level * 100 if actual else 0)
        self._set(self.actual_text, text="Actual volume: " + (
            f"{actual.level:.0%}" + (" — Windows muted" if actual.muted else "")
            if actual else "unavailable"))
        if view.peak != self._peak:
            self._peak = view.peak
            self.level.set(view.peak)
        self._set(self.adjustment, text=view.adjustment)
        self._show(self.adjustment, bool(view.adjustment))
        problems = ([view.detail] if not view.supported
                    else ["Input controls paused — session changing."] if busy else [])
        if view.supported and view.notice:
            problems.append(view.notice)
        if view.supported and view.error:
            problems.append(view.error)
        self._set(self.status, text="\n".join(problems))
        self._show(self.status, bool(problems))

