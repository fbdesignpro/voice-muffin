# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tk projections of acceleration worker messages."""

from __future__ import annotations

import re
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import customtkinter as ctk

from voice_muffin.core.acceleration import WHISPER_LICENSE, Offer, models
from voice_muffin.core.model_catalog import GPU_RUNTIME, SMALL
from voice_muffin.core.model_download import Plan

from .acceleration import component_name, not_installed
from .buttons import PillButton
from .dialogs import PAD, CardDialog, TextWindow, dialog_heading
from .plain_widgets import PlainLabel
from .presenter import AccelerationMsg
from .text_fields import TextBox
from .theme import DIM, ISLAND_PAD, WARNING

TITLE = "GPU-enhanced recognition"
_BUSY = frozenset({"busy", "switch", "resume"})
# Plan results that still need a transfer or an installation, including blocked ones.
_WORK = frozenset({"ready", "path_too_long", "insufficient_space"})
_NAMES = {GPU_RUNTIME.id: "GPU runtime (NVIDIA cuBLAS and CTranslate2)",
          SMALL.id: "Whisper Small speech model"}


def megabytes(size: int, *, floor: bool = False) -> str:
    """Decimal megabytes, like the update dialog and the progress note.

    Sizes round to nearest so they match the progress note, but never to 0 MB;
    free space rounds down so it is never overstated.
    """
    whole = size // 1_000_000 if floor else max(1, round(size / 1_000_000)) if size else 0
    return f"{whole:,} MB"


def gigabytes(size: int, *, floor: bool = False) -> str:
    """Tenths of a decimal gigabyte. Requirements round up, free space rounds down."""
    tenths = size // 100_000_000 if floor else -(-size // 100_000_000)
    return f"{tenths / 10:,.1f} GB"


@dataclass(frozen=True)
class Component:
    """One download or installation, as the dialog lists it."""

    name: str
    size: str
    space: str
    location: str
    notes: tuple[str, ...]


@dataclass(frozen=True)
class OfferView:
    """The plain-language content of an offer; the exact plan stays in Offer.describe()."""

    heading: str
    components: tuple[Component, ...]
    notes: tuple[str, ...]
    warning: str
    terms: str
    accept: str


def _location(plan: Plan) -> str:
    if plan.destination is None:
        return ""
    # Managed storage internals mean nothing to the user: name the folder holding them.
    parts = plan.destination.parts
    return str(Path(*parts[:parts.index(".managed")]) if ".managed" in parts else plan.destination)


def _space_warning(work: list[Plan]) -> str:
    volumes: dict[str, list[Plan]] = {}
    for plan in work:
        volumes.setdefault(plan.volume, []).append(plan)
    for volume, plans in volumes.items():
        needed, available = sum(p.required_bytes for p in plans), min(p.available_bytes for p in plans)
        if needed > available:
            return (f"Not enough free space on {volume}: needs {gigabytes(needed)}, "
                    f"{gigabytes(available, floor=True)} available.")
    return "Not enough free disk space. Free some space, then try again."


def terms_text(offer: Offer) -> str:
    """Every license the acceptance covers, one block per component, links last."""
    blocks = [f"{info.attribution} Version {archive.version}.\n{info.terms}\n{info.terms_url}"
              for plan in offer.plans for archive in plan.asset.archives
              if (info := archive.disclosure)]
    covered = models(offer.scope)
    names = " and ".join(a.id.removeprefix("whisper-").title() for a in covered)
    noun = "models" if len(covered) > 1 else "model"
    blocks.append(f"Whisper {names} speech {noun}. {covered[0].attribution}\n"
                  f"{covered[0].license}\n{WHISPER_LICENSE}")
    return "\n\n".join(blocks)


def offer_view(offer: Offer) -> OfferView:
    """Say whether a download, an agreement or both are needed: what, how big, and where."""
    work = [p for p in offer.plans if p.result in _WORK]
    total = sum(p.remaining_bytes for p in work)
    components = []
    for plan in work:
        notes = []
        if plan.local.result == "corrupt":
            notes.append("Replaces damaged files.")
        elif plan.resumable_bytes:
            notes.append(f"{megabytes(plan.resumable_bytes, floor=True)} from an earlier try may resume.")
        flat = plan.local.flat
        if plan.local.result == "conflicting" and flat and flat.path:
            notes.append(f"The other copy in {flat.path} will not be used.")
        # Archives are unpacked beside the download; plain files are copied into place.
        purpose = "for extraction" if plan.asset.archives else "to install"
        components.append(Component(
            _NAMES.get(plan.asset.id, plan.asset.id),
            megabytes(plan.remaining_bytes) if plan.remaining_bytes else "already downloaded",
            f"requires {gigabytes(plan.required_bytes)} {purpose}", _location(plan), tuple(notes)))
    too_long = next((p for p in offer.plans if p.result == "path_too_long"), None)
    warning = (f"This folder path is too long for Windows: {too_long.offending_path}" if too_long
               else _space_warning(work) if offer.blocked else "")
    if total:
        heading, verb = "Download required for GPU-enhanced recognition", "download"
    elif work:
        heading, verb = "Installation required for GPU-enhanced recognition", "install"
    else:
        heading, verb = "License agreement required for GPU-enhanced recognition", "enable"
    remarks = () if work else ("Everything it needs is already downloaded.",)
    return OfferView(heading, tuple(components), remarks, warning,
                     terms_text(offer) if offer.terms else "",
                     f"Accept and {verb}" if offer.terms else verb.capitalize())


def declined_note(msg: AccelerationMsg) -> str:
    """The Model card's note after the offer was closed without accepting it."""
    if not msg.enabled:
        return "GPU-enhanced recognition is off."
    missing = [component_name(p.asset.id) for p in (msg.offer.plans if msg.offer else ())
               if p.result in _WORK]
    return (not_installed(*missing) if missing
            else "License terms not accepted. Choose Retry to review them again.")


def _fill(box: Any, text: str) -> None:
    """Replace a read-only textbox's text, making each URL a link to the browser."""
    box.configure(state="normal")
    box.delete("1.0", "end")
    for tag in box.tag_names():
        if tag.startswith("url"):
            box.tag_delete(tag)
    box.insert("1.0", text)
    for i, match in enumerate(re.finditer(r"https?://\S+", text)):
        tag = f"url{i}"
        box.tag_add(tag, f"1.0+{match.start()}c", f"1.0+{match.end()}c")
        box.tag_config(tag, underline=True)
        link = match.group()
        box.tag_bind(tag, "<Button-1>", lambda _, url=link: webbrowser.open(url))
        box.tag_bind(tag, "<Enter>", lambda _: box._textbox.configure(cursor="hand2"))
        box.tag_bind(tag, "<Leave>", lambda _: box._textbox.configure(cursor=""))
    box.configure(state="disabled")


class AccelerationPanel:
    """One checkbox for the preference, plus Cancel or Retry while it matters."""

    def __init__(self, owner: Any, parent: Any, note: Any, toggle: ctk.CTkCheckBox):
        self.owner, self.note = owner, note
        self.dialog: Any = None
        self.step: Any = None
        self.offer_dialog: OfferDialog | None = None
        self.last: AccelerationMsg | None = None
        # The user's latest choice, shown until the worker settles on a result.
        self.intent: bool | None = None
        self.toggle = toggle
        self.toggle.configure(command=self._toggled)
        self.toggle._canvas.configure(takefocus=1)
        self.toggle.bind("<space>", lambda _event: self.toggle.toggle(), add="+")
        self.action = PillButton(parent, text="Cancel", outlined=True, height=26,
                                 command=self._act)

    def run(self, action: str) -> None:
        self.owner._workers.accelerate(action)

    def _toggled(self) -> None:
        on = bool(self.toggle.get())
        self.intent = on
        self._render()
        self.run("review" if on else "disable")

    def cancel(self) -> None:
        msg = self.last
        if msg is None:
            return
        if msg.active:
            # The GPU already runs a model: only stop the Small upgrade.
            self.run("cancel")
            return
        # Nothing runs on the GPU yet, so stopping means the box goes back off.
        self.intent = False
        self._render()
        self.run("disable" if msg.enabled else "cancel")

    def _act(self) -> None:
        if self.last and self.last.phase in _BUSY:
            self.cancel()
        else:
            self.run("review")

    def apply(self, msg: AccelerationMsg) -> None:
        task = self.owner._workers.acceleration
        if not task or task.operation != msg.operation or task.shutdown:
            return
        self.last = msg
        busy = msg.phase in _BUSY
        if not busy and msg.phase != "offer":
            self.intent = None
        label = ("Whisper Small — GPU" if msg.active == "small.en" else
                 "Whisper Base — GPU" if msg.active else
                 "Fast recognition fallback" if msg.scope and msg.scope != "automatic" else
                 "Whisper Base — CPU" if msg.scope else "")
        if label:
            self.owner._quality_model_menu.set(label)
        self.note.configure(text=msg.text)
        self._render()
        if msg.phase == "switch":
            if self.dialog is None:
                self.dialog = window = CardDialog(
                    self.owner, title="Initializing recognition model", on_close=self.cancel)
                window.transient(self.owner)
                dialog_heading(window.card, "Recognition paused").grid(
                    row=0, column=0, padx=PAD, pady=(PAD, 0))
                self.step = PlainLabel(window.card, wraplength=400)
                self.step.grid(row=1, column=0, padx=PAD, pady=(4, 10))
                PillButton(window.card, text="Cancel", command=self.cancel, outlined=True, width=92,
                           height=32).grid(row=2, column=0, pady=(0, PAD))
                window.bind("<Escape>", lambda _: self.cancel())
                window.open_over(self.owner, 420, 140)
                window.grab_set()
            self.step.configure(text=f"{label}   →   {msg.text}")
        elif self.dialog is not None:
            self.dialog.destroy()
            self.dialog = None
        if msg.offer:
            if self.offer_dialog is not None:
                self.offer_dialog.destroy()
            self.offer_dialog = OfferDialog(self, msg)
            self._render()

    def _render(self) -> None:
        msg = self.last
        if msg is None:
            return
        busy = msg.phase in _BUSY
        shown = bool(msg.enabled or msg.active) if self.intent is None else self.intent
        if shown:
            self.toggle.select()
        else:
            self.toggle.deselect()
        # A saved preference can always be turned off, even when the GPU went away.
        usable = msg.enabled or bool(msg.scope and msg.phase != "unavailable")
        settled = self.intent is None and not busy and self.offer_dialog is None
        self.toggle.configure(state="normal" if usable and settled else "disabled")
        text = ("Cancel download" if busy and msg.downloading else "Cancel" if busy
                else "Retry" if msg.enabled and settled and msg.phase != "active"
                else "")
        # CTk replays grid() on DPI changes. Forget hidden buttons and always
        # supply the complete placement when showing them again.
        if text:
            self.action.configure(text=text)
            self.action.grid(row=5, column=0, padx=ISLAND_PAD, pady=(0, ISLAND_PAD), sticky="ew")
        else:
            self.action.grid_forget()

    def answered(self, accept: bool) -> None:
        """The offer dialog closed; only an accepted, still current offer starts work."""
        dialog, self.offer_dialog = self.offer_dialog, None
        msg = dialog.msg if dialog else None
        task = self.owner._workers.acceleration
        if (accept and msg and task and msg.operation == task.operation
                and task.offer is msg.offer):
            self.run("accept")
            return
        self.intent = None
        if msg and msg is self.last:
            self.note.configure(text=declined_note(msg))
        self._render()

    def evidence(self, page: str) -> None:
        task = self.owner._workers.acceleration
        if task:
            with task.guard:
                text = "\n".join(task.logs[page])
            self.details(page, text or "No events yet.")

    def details(self, title: str, text: str) -> None:
        TextWindow(self.owner, title=title, text=text, size=(720, 490), fill=_fill)


class OfferDialog(CardDialog):
    """Modal choice: what is missing, where it goes, and which terms apply."""

    WIDTH = 600

    def __init__(self, panel: AccelerationPanel, msg: AccelerationMsg):
        super().__init__(panel.owner, title=TITLE, on_close=self.decline)
        assert msg.offer is not None
        self.panel, self.msg, self.offer = panel, msg, msg.offer
        view = self.view = offer_view(msg.offer)
        self.showing_details = False
        self.transient(panel.owner)
        self.bind("<Escape>", lambda _event: self.decline())
        card = self.card
        card.grid_rowconfigure(6, weight=1)
        wrap = self.WIDTH - 40
        dialog_heading(card, view.heading, wraplength=wrap).grid(
            row=1, column=0, padx=PAD, pady=(PAD - 2, 0), sticky="w")
        body = ctk.CTkFrame(card, fg_color="transparent")
        body.grid(row=2, column=0, padx=PAD, sticky="ew")
        body.grid_columnconfigure(1, weight=1)
        row = 0

        def line(text: str, color: Any = DIM, pady: Any = 0) -> None:
            nonlocal row
            ctk.CTkLabel(body, text=text, text_color=color, justify="left", wraplength=wrap).grid(
                row=row, column=0, columnspan=2, pady=pady, sticky="w")
            row += 1

        for item in view.components:
            ctk.CTkLabel(body, text=item.name, font=ctk.CTkFont(size=15, weight="bold"),
                         justify="left", wraplength=wrap).grid(row=row, column=0, columnspan=2,
                                                               pady=(10, 0), sticky="w")
            ctk.CTkLabel(body, text="Size:", text_color=DIM).grid(
                row=row + 1, column=0, padx=(0, 8), sticky="nw")
            size = ctk.CTkFrame(body, fg_color="transparent")
            size.grid(row=row + 1, column=1, sticky="w")
            ctk.CTkLabel(size, text=item.size, font=ctk.CTkFont(weight="bold")).pack(side="left")
            ctk.CTkLabel(size, text=f"  ({item.space})", text_color=DIM).pack(side="left")
            row += 2
            if item.location:
                # Text anchored at the top, so the caption sits beside a wrapped path's first line.
                ctk.CTkLabel(body, text="Location:", text_color=DIM, anchor="nw").grid(
                    row=row, column=0, padx=(0, 8), sticky="nw")
                ctk.CTkLabel(body, text=item.location, justify="left", anchor="nw",
                             wraplength=wrap - 80).grid(row=row, column=1, sticky="nw")
                row += 1
            for note in item.notes:
                line(note)
        for note in view.notes:
            line(note, pady=(8, 0))
        if view.warning:
            line(view.warning, WARNING, (8, 0))
        self.box_title = ctk.CTkLabel(card, text="", font=ctk.CTkFont(size=13, weight="bold"))
        self.box = TextBox(card, wrap="word", height=150, font=ctk.CTkFont(size=12))
        controls = ctk.CTkFrame(card, fg_color="transparent")
        controls.grid(row=7, column=0, padx=PAD, pady=(12, PAD - 2), sticky="ew")
        controls.grid_columnconfigure(2, weight=1)
        # The exact plan (bytes, sources, paths) stays one click away for diagnosis.
        self.more = PillButton(controls, text="Details", subdued=True, outlined=True,
                               command=self._details)
        self.more.grid(row=0, column=0)
        self.copy = PillButton(controls, text="Copy", subdued=True, outlined=True,
                               command=self._copy)
        PillButton(controls, text="Not now", outlined=True, command=self.decline).grid(
            row=0, column=3, padx=8)
        self.accept = PillButton(controls, text=view.accept, role="primary", command=self._accept,
                                 state="disabled" if self.offer.blocked else "normal")
        self.accept.grid(row=0, column=4)
        self._show_box()
        # Sized to its content; the text box takes whatever room is left over.
        self.short = 116 + 28 * row + 10 * len(view.components)
        self.tall = self.short + 200
        self.open_over(panel.owner, self.WIDTH, self.tall if view.terms else self.short)
        self.grab_set()

    def _show_box(self) -> None:
        text = self.offer.describe() if self.showing_details else self.view.terms
        if not text:
            self.box_title.grid_forget()
            self.box.grid_forget()
            return
        self.box_title.configure(text="Technical details" if self.showing_details else "License terms")
        self.box_title.grid(row=5, column=0, padx=PAD, pady=(10, 2), sticky="w")
        self.box.grid(row=6, column=0, padx=PAD, sticky="nsew")
        _fill(self.box, text)

    def _details(self) -> None:
        self.showing_details = not self.showing_details
        self.more.configure(text="Back" if self.showing_details else "Details")
        if self.showing_details:
            self.copy.grid(row=0, column=1, padx=8)
            if not self.view.terms:
                # An offer without terms opened short; make room for the text.
                self.resize_card(self.WIDTH, self.tall)
        else:
            self.copy.grid_forget()
        self._show_box()

    def _copy(self) -> None:
        self.clipboard_clear()
        self.clipboard_append(self.offer.describe())

    def _accept(self) -> None:
        self.destroy()
        self.panel.answered(True)

    def decline(self) -> None:
        self.destroy()
        self.panel.answered(False)
