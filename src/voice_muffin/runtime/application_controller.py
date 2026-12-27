# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""One frozen application target and a generation-stamped teaching interaction."""

from __future__ import annotations

import ntpath
import threading
import time
from collections.abc import Callable

from voice_muffin.commands.application_preferences import (
    ApplicationPreference,
    ApplicationPreferenceSnapshot,
    application_phrase,
)
from voice_muffin.commands.model import ActivateWindowStep, CommandSpec
from voice_muffin.commands.pattern import PatternValidationError, trailing_slot_prefixes
from voice_muffin.context.model import WindowInfo
from voice_muffin.platform.application_prompt import (
    ApplicationPrompt,
    ApplicationPromptAction,
    ApplicationPromptRenderer,
)
from voice_muffin.runtime.events import ApplicationInteractionEvent

_TIMEOUT_S = 60.0
_LISTENING = "Listening. This closes by itself after 60 seconds."
_EXPLANATION = (
    'Adds a "switch to" command with the name you say. It brings up this application, and '
    "when several of its windows are open, this exact window, recognized by its title."
)
_CANCEL = ApplicationPromptAction('"cancel"', "close without saving", "cancel")


class ApplicationController:
    def __init__(
        self,
        switch_names: Callable[[], ApplicationPreferenceSnapshot],
        renderer: ApplicationPromptRenderer,
        specs: tuple[CommandSpec, ...], *,
        save: Callable[[ApplicationPreference], None],
        can_listen: Callable[[], bool],
        publish: Callable[[], None],
        emit: Callable[[ApplicationInteractionEvent], None],
        max_words: int,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        # Read anew at each step: the Applications window may change them meanwhile.
        self.switch_names = switch_names
        self.save = save
        self.renderer = renderer
        self.can_listen = can_listen
        self.publish = publish
        self.emit = emit
        self.max_words = max_words
        self.monotonic = monotonic
        # Every closed reading of a switch command's words before its window
        # slot, so an edited `(switch | go) to <target>` teaches with both.
        self.prefixes = tuple(dict.fromkeys(
            application_phrase(prefix)
            for spec in specs
            for step in spec.steps if isinstance(step, ActivateWindowStep)
            for pattern in spec.spoken_patterns
            for prefix in _switch_prefixes(pattern, spec, step.slot)
        ))
        self._lock = threading.RLock()
        # `generation` routes speech and changes only when what an utterance
        # would do changes; `epoch` numbers every painted prompt, so a repaint
        # with feedback does not turn speech already in flight stale.
        self.generation = 0
        self.epoch = 0
        self.target: WindowInfo | None = None
        self.phrase = ""
        self.feedback = ""
        self.expires = 0.0

    def admission(self) -> int | None:
        with self._lock:
            return self.generation if self.target is not None else None

    def begin(self, target: WindowInfo | None) -> str:
        """Freeze the target and show the prompt; its speech then takes any name."""
        with self._lock:
            self.cancel("restarted")
            if (target is None or not target.app_id or not target.bounds
                    or not self.switch_names().available):
                self._record("target_unavailable", target=target)
                return "target_unavailable"
            if not self.can_listen():
                # A name is open vocabulary: only the modal speech route hears it.
                self._record("recognition_unavailable", target=target)
                return "recognition_unavailable"
            self.target = target
            self.phrase = ""
            self.feedback = ""
            self.generation += 1
            self._present()
            return "prompted" if self.target is not None else "renderer_unavailable"

    def consume(self, text: str, generation: int, *, unknown: bool = False) -> str:
        """Interpret input only for the generation it was heard or clicked in."""
        with self._lock:
            if self.target is None or generation != self.generation:
                self._record("stale_input", recognized=text)
                return "stale_input"
            if self.monotonic() >= self.expires:
                self.cancel("timeout")
                return "timeout"
            normalized = "" if unknown else application_phrase(text)
            if normalized == "cancel":
                self.cancel("cancelled")
                return "cancelled"
            if self.phrase and normalized == "confirm":
                return self._save()
            phrase = self._named(normalized)
            if not phrase:
                self._record("invalid_input", recognized=text)
                self._retry(self._unusable(text, unknown))
                return "invalid_input"
            # Every switch-name word joins the recognizers' bias list, which is bounded.
            if len(set(self.switch_names().words) | set(phrase.split())) > self.max_words:
                self._record("name_too_long", recognized=text)
                self._retry(
                    f'"{phrase}" would take "switch to" overrides past {self.max_words} different words.'
                    ' Say a shorter name, or "cancel".'
                )
                return "name_too_long"
            self.phrase = phrase
            self.feedback = ""
            # A "confirm" heard for the previous name must not save this one.
            self.generation += 1
            self._record("recognized", recognized=text)
            self._present()
            return "confirming"

    def _named(self, normalized: str) -> str:
        """The name after a switch prefix, or "" when `normalized` names nothing."""
        # Longest first, so "switch to x" never reads as "switch" + "to x".
        for prefix in sorted(self.prefixes, key=len, reverse=True):
            if normalized.startswith(prefix + " "):
                return normalized[len(prefix) + 1:].strip()
        return ""

    def _unusable(self, text: str, unknown: bool) -> str:
        options = (
            '"confirm", "switch to" and a name, or "cancel"' if self.phrase
            else '"switch to" and a name, or "cancel"'
        )
        heard = " ".join(text.split())
        if unknown or not heard:
            return f"Didn't catch that. Say {options}."
        return f'Heard "{heard}". Say {options}.'

    def _retry(self, feedback: str) -> None:
        self.feedback = feedback
        self._present()

    def _save(self) -> str:
        """Commit the preference before retiring the interaction or acknowledging success."""
        target = self.target
        assert target is not None and target.app_id and target.bounds
        try:
            self.save(ApplicationPreference(self.phrase, target.app_id,
                                            target.title, target.app_name))
        except (OSError, RuntimeError, ValueError) as exc:
            self._record("write_failed", recognized=str(exc))
            self.cancel("write_failed")
            return "write_failed"
        phrase = self.phrase
        self.publish()
        self._record("saved")
        self.cancel("completed")
        try:
            self.renderer.success(target.bounds, f"Remembered: switch to {phrase}")
        except (OSError, RuntimeError, ValueError) as exc:
            self._record("notice_failed", recognized=str(exc), target=target)
        return "saved"

    def _present(self) -> None:
        """Paint the prompt for the current state under a new epoch, so old clicks miss it."""
        target = self.target
        assert target is not None and target.bounds is not None
        self.epoch += 1
        self.expires = self.monotonic() + _TIMEOUT_S
        actions: tuple[ApplicationPromptAction, ...]
        if self.phrase:
            # Show the intended command even when recognition used a spoken alias.
            command = f"switch to {self.phrase}"
            heading = f'"{command}" will now select this window'
            explanation = self._destination_note(command, target)
            actions = (
                ApplicationPromptAction('"confirm"', "save this name", "confirm"),
                ApplicationPromptAction('"switch to …"', "say a different name"),
                _CANCEL,
            )
        else:
            heading = "Name this application"
            explanation = _EXPLANATION
            actions = (ApplicationPromptAction('"switch to …"', "followed by your name for it"), _CANCEL)
        prompt = ApplicationPrompt(
            self.epoch, target.bounds, heading, target.app_name, target.title, target.app_id or "",
            explanation, actions, self.feedback or _LISTENING, feedback=bool(self.feedback),
        )
        try:
            shown = self.renderer.show(prompt)
        except (OSError, RuntimeError, ValueError) as exc:
            # A failed native presentation must never leave the speech route modal.
            self._record("renderer_failed", recognized=str(exc))
            shown = False
        if not shown:
            self.cancel("renderer_unavailable")

    def _destination_note(self, command: str, target: WindowInfo) -> str:
        """What confirming changes: a new name, or where a taken name leads now."""
        existing = self.switch_names().find(self.phrase)
        if existing is None:
            return 'Nothing is saved until you say "confirm". To use another name, say "switch to" and that name.'
        if (ntpath.normcase(existing.executable) == ntpath.normcase(target.app_id or "")
                and existing.title == target.title):
            return f'"{command}" already brings up this window. Confirming saves it again.'
        where = existing.app_name or ntpath.basename(existing.executable)
        if existing.title:
            where += f' ("{existing.title}")'
        return f'"{command}" brings up {where} now. Confirming points it at this window instead.'

    def poll(self, *, asleep: bool = False) -> None:
        with self._lock:
            if self.target is not None and (asleep or self.monotonic() >= self.expires):
                self.cancel("mic_asleep" if asleep else "timeout")
            for epoch, action in self.renderer.choices():
                # A click counts only on the prompt painted last.
                if self.target is None or epoch != self.epoch:
                    self._record("stale_input", recognized=action)
                    continue
                self.consume(action, self.generation)

    def cancel(self, reason: str) -> None:
        with self._lock:
            if self.target is not None:
                self._record(reason)
                self.target = None
                self.phrase = ""
                self.feedback = ""
                self.generation += 1
                self.epoch += 1
                self.renderer.hide()

    def _record(self, reason: str, *, recognized: str = "", target: WindowInfo | None = None) -> None:
        selected = target or self.target
        self.emit(ApplicationInteractionEvent(
            reason, self.phrase, "" if selected is None else selected.app_id or "",
            "" if selected is None else selected.title, recognized,
        ))


def _switch_prefixes(pattern: str, spec: CommandSpec, slot: str) -> tuple[str, ...]:
    try:
        return trailing_slot_prefixes(pattern, spec.slots, slot)
    except PatternValidationError:
        return ()
