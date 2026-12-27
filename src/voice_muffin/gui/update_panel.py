# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tk scheduling and controls for the application updater."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import customtkinter as ctk

from voice_muffin.core.updates import Unavailable, UpdateService

from .buttons import PillButton
from .dialogs import PAD, CardDialog, dialog_heading
from .flat_widgets import follow_width
from .plain_widgets import PlainLabel
from .preferences import save_gui_preferences
from .presenter import InternalErrorMsg, UpdateMsg
from .text_fields import TextBox
from .theme import DIM, ISLAND_PAD, checkbox_options, meter_options

if TYPE_CHECKING:
    from .shell import VoiceMuffinShell


_INTERVAL = timedelta(hours=12)


class UpdatePanel:
    """One outstanding operation across all pages, dialogs and recognition sessions."""

    def __init__(self, owner: VoiceMuffinShell, service: UpdateService | Unavailable):
        self.owner, self.service = owner, service
        self.timer: str | None = None
        self.started = False
        self.dialog: UpdateDialog | None = None
        self.log: deque[str] = deque(maxlen=100)
        self.next_check: datetime | None = None

    @property
    def state(self) -> UpdateMsg:
        return self.owner._presenter.state.update

    def build_indicator(self, parent: Any) -> None:
        self.indicator = PillButton(
            parent, text="!  Update", command=self.open, height=22, width=70, role="primary",
            font=ctk.CTkFont(size=11, weight="bold"), inset=8,
        )

    def build_settings(self, parent: Any) -> None:
        self.checkbox = ctk.CTkCheckBox(
            parent, text="Check for updates", command=self.toggle, **checkbox_options(),
        )
        self.checkbox.grid(row=6, column=0, padx=ISLAND_PAD, pady=(4, 0), sticky="w")
        if self.owner._preferences.check_for_updates:
            self.checkbox.select()
        self.checkbox._canvas.configure(takefocus=1)
        self.checkbox.bind("<space>", lambda _event: self.checkbox.toggle(), add="+")
        note = PlainLabel(
            parent, text="At startup and every 12 hours. Downloads need your approval.",
            height=16, font=ctk.CTkFont(size=11), text_color=DIM,
            anchor="w", justify="left", wraplength=200,
        )
        note.grid(row=7, column=0, padx=(ISLAND_PAD + 24, ISLAND_PAD), sticky="ew")
        follow_width(parent, (note,), inset=2 * ISLAND_PAD + 24)

    def start(self) -> None:
        if self.started:
            return
        self.started = True
        if isinstance(self.service, Unavailable):
            self.record("unavailable", self.service.reason)
        elif self.owner._preferences.check_for_updates:
            self.check()
        else:
            self.record("disabled")

    def toggle(self) -> None:
        if self.owner._closing:
            return
        enabled = bool(self.checkbox.get())
        preferences = replace(self.owner._preferences, check_for_updates=enabled)
        try:
            save_gui_preferences(preferences, self.owner._preferences_path)
        except OSError as exc:
            if enabled:
                self.checkbox.deselect()
            else:
                self.checkbox.select()
            self.owner._presenter.apply(InternalErrorMsg(f"Could not save update setting: {exc}"))
            self.owner._render()
            return
        self.owner._preferences = preferences
        self.cancel_timer()
        self.record("enabled" if enabled else "disabled")
        if enabled and self.started:
            self.check()

    def cancel_timer(self) -> None:
        if self.timer is not None:
            self.owner.after_cancel(self.timer)
            self.timer = None
        self.next_check = None

    def check(self) -> None:
        self._begin(download=False)

    def primary(self) -> None:
        if self.state.phase == "ready":
            self.close()
            self.owner._begin_shutdown("restart_update")
        elif self.state.offer is not None:
            self._begin(download=True)

    def _begin(self, *, download: bool) -> None:
        if (self.owner._closing or isinstance(self.service, Unavailable)
                or self.state.busy or self.state.phase == "ready"):
            return
        self.cancel_timer()
        offer = self.state.offer if download else None
        msg = UpdateMsg("downloading", offer) if offer else UpdateMsg("checking")
        # Claim the operation on Tk before a second click or timer can start another.
        self.owner._presenter.apply(msg)
        self.changed()
        self.owner._workers.update_application(self.service, offer)

    def changed(self) -> None:
        """Only terminal worker messages rearm the timer, including offline failures."""
        state = self.state
        if (not state.busy and state.phase != "ready" and self.started
                and self.owner._preferences.check_for_updates and not self.owner._closing):
            self.cancel_timer()
            self.next_check = datetime.now(UTC) + _INTERVAL
            self.timer = self.owner.after(int(_INTERVAL.total_seconds() * 1000), self.check)
        self.owner._set_gridded(self.indicator, state.offer is not None,
                                row=1, column=2, padx=(8, 0), pady=(0, 10), sticky="w")
        self.record(state.phase, state.error)
        if self.dialog:
            self.dialog.render()

    def record(self, phase: str, error: str = "") -> None:
        offer = self.state.offer
        fields = {
            "phase": phase, "source": getattr(self.service, "source", None),
            "current": getattr(self.service, "current", None),
            "offered": offer.version if offer else None, "progress": self.state.progress,
            "next_check": self.next_check.isoformat() if self.next_check else None, "error": error,
        }
        detail = " ".join(f"{key}={value}" for key, value in fields.items())
        self.log.append(f"{datetime.now(UTC).isoformat(timespec='seconds')} update {detail}")
        if self.owner._diagnostics:
            self.owner._diagnostics.record("update", **fields)

    def open(self, *, details: bool = False) -> None:
        if self.owner._closing:
            return
        if self.dialog is None:
            self.dialog = UpdateDialog(self)
        self.dialog.details = details
        self.dialog.render()
        self.dialog.lift()

    def close(self) -> None:
        if self.dialog:
            self.dialog.destroy()
            self.dialog = None


class UpdateDialog(CardDialog):
    """A nonmodal view. Closing it never interrupts a Velopack transfer."""

    def __init__(self, panel: UpdatePanel):
        super().__init__(panel.owner, title="Voice Muffin updates", on_close=panel.close)
        self.panel = panel
        self.details = False
        self.transient(panel.owner)
        self.bind("<Escape>", lambda _event: panel.close())
        card = self.card
        card.grid_rowconfigure(2, weight=1)
        self.heading = dialog_heading(card, "")
        self.heading.grid(row=0, column=0, padx=PAD, pady=(PAD - 2, 0), sticky="w")
        self.subtitle = PlainLabel(card, text="", justify="left", anchor="w", wraplength=480)
        self.subtitle.grid(row=1, column=0, padx=PAD, pady=(0, 8), sticky="w")
        self.body = TextBox(card, wrap="word")
        self.body.grid(row=2, column=0, padx=PAD, sticky="nsew")
        self.activity = ctk.CTkProgressBar(card, mode="indeterminate", **meter_options())
        controls = ctk.CTkFrame(card, fg_color="transparent")
        controls.grid(row=4, column=0, padx=PAD, pady=(12, PAD - 2), sticky="ew")
        controls.grid_columnconfigure(2, weight=1)
        self.more = PillButton(controls, text="Details", outlined=True, command=self._details)
        self.more.grid(row=0, column=0)
        self.check = PillButton(controls, text="Check now", outlined=True, command=panel.check)
        self.check.grid(row=0, column=1, padx=8)
        self.later = PillButton(controls, text="Later", outlined=True, command=panel.close)
        self.later.grid(row=0, column=3, padx=8)
        self.action = PillButton(controls, text="Download", role="primary", command=panel.primary)
        self.action.grid(row=0, column=4)
        self.open_over(panel.owner, 530, 360)

    def _details(self) -> None:
        self.details = not self.details
        self.render()

    def render(self) -> None:
        state, service = self.panel.state, self.panel.service
        offer = state.offer
        heading = {
            "idle": "Application updates", "checking": "Checking for updates…",
            "current": "No newer release found", "available": "Update available",
            "downloading": "Downloading and preparing update…", "ready": "Ready to restart",
            "failed": "Download failed" if offer else "Update check failed",
        }[state.phase]
        body = state.error
        if isinstance(service, Unavailable):
            subtitle = service.reason
        else:
            subtitle = f"Current version {service.current}"
            if offer:
                subtitle += f"   →   {offer.version}"
                if offer.pending:
                    subtitle += "\nRestart now or install automatically next time you open Voice Muffin."
                elif state.busy:
                    subtitle += "\nYou can close this window while the download continues."
                else:
                    subtitle += f"\nFull package {offer.full_bytes / 1e6:,.1f} MB"
                    if offer.delta_bytes:
                        subtitle += f"  ·  Delta {offer.delta_bytes / 1e6:,.1f} MB if available"
                body += ("\n\n" if body else "") + (offer.notes or "No release notes provided.")
            elif not body:
                body = f"Update source\n{service.source}"
        self.heading.configure(text=heading)
        self.subtitle.configure(text=subtitle)
        self.more.configure(text="Back" if self.details else "Details")
        self.body.configure(state="normal")
        self.body.delete("1.0", "end")
        self.body.insert("1.0", "\n".join(self.panel.log) if self.details else body)
        if self.details:
            self.body.see("end")
        self.body.configure(state="disabled")
        if state.busy:
            # SDK percentages can stall while a delta is being applied.
            self.activity.grid(row=3, column=0, padx=PAD, pady=(10, 0), sticky="ew")
            self.activity.start()
        else:
            self.activity.stop()
            self.activity.grid_forget()
        self.check.configure(state="disabled" if state.busy or state.phase == "ready"
                             or isinstance(service, Unavailable) else "normal")
        self.later.configure(text="Later" if offer and not state.busy else "Close")
        if offer and not state.busy:
            self.action.configure(text="Restart and update" if offer.pending else "Download")
            self.action.grid()
        else:
            self.action.grid_remove()
