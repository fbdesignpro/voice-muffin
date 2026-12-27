# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Application teaching prompts rendered without activating another window."""

from __future__ import annotations

import ntpath
from dataclasses import dataclass
from typing import Protocol

from voice_muffin.context.model import Rect
from voice_muffin.platform.caret_geometry import CaretAnchor
from voice_muffin.platform.correction_chooser import (
    ChooserPanel,
    ChooserPanelSection,
    ChooserPanelStyle,
    CorrectionChooserRenderer,
    CorrectionChooserRow,
    CorrectionChooserSnapshot,
    numbered_labels,
)


@dataclass(frozen=True)
class ApplicationPromptAction:
    """One thing to say: as shown, a note under it, and what a click does ("" for none)."""

    spoken: str
    note: str
    action: str = ""


@dataclass(frozen=True)
class ApplicationPrompt:
    epoch: int
    bounds: Rect
    heading: str
    application: str  # the application's name
    title: str  # its window title
    executable: str
    explanation: str
    actions: tuple[ApplicationPromptAction, ...]
    footer: str
    feedback: bool = False  # the footer answers what was just said


class ApplicationPromptRenderer(Protocol):
    def show(self, prompt: ApplicationPrompt) -> bool: ...
    def hide(self) -> None: ...
    def choices(self) -> tuple[tuple[int, str], ...]: ...
    def success(self, bounds: Rect, text: str) -> None: ...
    def stop(self, deadline: float) -> bool: ...


class ApplicationChooserPrompt:
    """Adapt the existing nonactivating native renderer with separate ownership."""

    def __init__(self, renderer: CorrectionChooserRenderer) -> None:
        self.renderer = renderer
        self.prompt: ApplicationPrompt | None = None

    def show(self, prompt: ApplicationPrompt) -> bool:
        if not self.renderer.start().available:
            return False
        labels = numbered_labels(len(prompt.actions))
        rows = tuple(
            CorrectionChooserRow(index, labels[index], action.spoken, (0, 0), "undo")
            for index, action in enumerate(prompt.actions)
        )
        ack = self.renderer.show(CorrectionChooserSnapshot(
            prompt.epoch, _anchor(prompt.bounds), rows, show_sources=False,
            panel=application_panel(prompt),
        ))
        self.prompt = prompt if ack.status == "shown" else None
        return self.prompt is not None

    def hide(self) -> None:
        self.prompt = None
        self.renderer.hide()

    def choices(self) -> tuple[tuple[int, str], ...]:
        prompt = self.prompt
        choices = self.renderer.drain_choices()
        observations = self.renderer.drain_input_observations()
        if prompt is None:
            return ()
        picked = tuple(
            (choice.epoch, prompt.actions[choice.choice_index].action)
            for choice in choices
            if choice.epoch == prompt.epoch
            and 0 <= choice.choice_index < len(prompt.actions)
            and prompt.actions[choice.choice_index].action
        )
        # A click on the dimmed backdrop around the panel closes it.
        dismissed = tuple(
            (observation.epoch, "cancel")
            for observation in observations
            if observation.kind == "cancelled" and observation.epoch == prompt.epoch
        )
        return picked + dismissed[:1]

    def success(self, bounds: Rect, text: str) -> None:
        self.renderer.show_notice(_anchor(bounds), text, 2.0)

    def stop(self, deadline: float) -> bool:
        return self.renderer.stop(deadline)


def application_panel(prompt: ApplicationPrompt) -> ChooserPanel:
    """The prompt as a panel: the application in focus, what saying a name does, what to say."""
    application: list[tuple[ChooserPanelStyle, str]] = [
        ("strong", prompt.application or ntpath.basename(prompt.executable) or "Unknown application"),
    ]
    if prompt.title:
        application.append(("body", f"Window title: {prompt.title}"))
    if prompt.executable:
        application.append(("dim", prompt.executable))
    return ChooserPanel(
        prompt.heading,
        (
            ChooserPanelSection("Application in focus", tuple(application)),
            ChooserPanelSection("What this does", (("body", prompt.explanation),)),
        ),
        "Please say",
        tuple(action.note for action in prompt.actions),
        tuple(bool(action.action) for action in prompt.actions),
        prompt.footer,
        alert=prompt.feedback,
    )


def _anchor(bounds: Rect) -> CaretAnchor:
    # Place from the captured window, never recapture the widget through UIA.
    return CaretAnchor(Rect(bounds.x + bounds.width // 2, bounds.y + 40, 1, 1), "explicit")
