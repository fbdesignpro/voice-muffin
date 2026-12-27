# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Authoring operations on the user's application entries and switch names.

Runs on the authoring worker against the store the runtime owns (or the
host's own while none runs). An edit names the record it started from; when
the stored record has changed since, the save is refused rather than merged,
so a voice-taught name or another window's edit is never silently lost.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from voice_muffin.applications.documents import inherit_builtin
from voice_muffin.applications.model import ApplicationDefinition
from voice_muffin.applications.store import (
    ApplicationFile,
    ApplicationsSnapshot,
    ApplicationStore,
)
from voice_muffin.commands.application_preferences import (
    ApplicationPreference,
    application_phrase,
)
from voice_muffin.core.categories import generate_stable_id
from voice_muffin.core.config import AppConfig
from voice_muffin.core.json_store import AuthoringConflictError
from voice_muffin.platform.open_windows import OpenWindows, list_open_windows

# The words a loaded recognizer cannot hear; None while no recognizer is loaded.
WordChecker = Callable[[tuple[str, ...]], tuple[str, ...] | None]
_CHANGED = "It was changed elsewhere since you opened it. Reload it, then make your change again."


@dataclass(frozen=True)
class WordCheck:
    """Whether every word of a spoken name can be heard."""

    checked: bool
    unknown: tuple[str, ...] = ()

    @property
    def message(self) -> str:
        if not self.checked:
            return "Words are checked once Voice Muffin is loaded."
        if self.unknown:
            return "Not in the recognizer's vocabulary: " + ", ".join(self.unknown)
        return ""


class ApplicationAuthoringService:
    """What the Applications manager and the developer tool may do to the files."""

    def __init__(
        self,
        config: AppConfig,
        store: ApplicationStore,
        word_checker: WordChecker = lambda _words: None,
        open_windows: Callable[[], OpenWindows] = list_open_windows,
    ) -> None:
        self.config = config
        self.store = store
        self._word_checker = word_checker
        self._open_windows = open_windows

    def snapshot(self) -> ApplicationsSnapshot:
        return self.store.snapshot()

    @property
    def can_check_words(self) -> bool:
        """Whether a loaded recognizer can say which words it hears."""

        return self._word_checker(()) is not None

    @property
    def max_switch_words(self) -> int:
        return self.config.recognition.bias_context_max_dynamic_words

    # -- application entries ------------------------------------------------

    def new_application_id(self, label: str) -> str:
        snapshot = self.store.snapshot()
        taken = {*snapshot.builtin.ids, *(entry.id for entry in snapshot.settings.entries)}
        return generate_stable_id(label, taken, prefix="app_")

    def current_builtin(self, entry_id: str) -> ApplicationDefinition | None:
        """A built-in entry as the user has it now, changed or not."""

        snapshot = self.store.snapshot()
        builtin = snapshot.builtin.entry(entry_id)
        if builtin is None:
            return None
        override = snapshot.settings.overrides.get(entry_id)
        return builtin if override is None else inherit_builtin(override, builtin)

    def save_application(
        self, entry: ApplicationDefinition, *, base: ApplicationDefinition | None
    ) -> str:
        """Save one entry; `base` is what the edit started from (None: a new entry)."""

        snapshot = self.store.snapshot()
        if entry.id in snapshot.builtin.ids:
            self._unchanged(self.current_builtin(entry.id), base)
            self.store.save_builtin(entry)
        else:
            self._unchanged(snapshot.settings.entry(entry.id), base)
            self.store.save_application(entry)
        return entry.id

    def delete_application(self, entry_id: str, *, base: ApplicationDefinition) -> None:
        self._unchanged(self.store.snapshot().settings.entry(entry_id), base)
        self.store.delete_application(entry_id)

    def set_builtin_disabled(self, entry_id: str, disabled: bool) -> None:
        self.store.set_builtin_disabled(entry_id, disabled)

    def restore_builtin(self, entry_id: str) -> None:
        self.store.restore_builtin(entry_id)

    def remove_stale(self, entry_id: str) -> None:
        self.store.remove_stale(entry_id)

    def start_over(self, which: ApplicationFile) -> Path | None:
        return self.store.start_over(which)

    def reload(self) -> None:
        self.store.reload()

    # -- switch names -----------------------------------------------------------

    def check_words(self, phrase: str) -> WordCheck:
        words = tuple(application_phrase(phrase).split())
        missing = self._word_checker(words)
        return WordCheck(False) if missing is None else WordCheck(True, missing)

    def save_switch_name(
        self, entry: ApplicationPreference, *, base: ApplicationPreference | None
    ) -> WordCheck:
        """Save a name; a rename replaces `base` in the same write.

        A word the recognizer does not know is refused: such a name might never
        be heard. Voice teaching skips this, its name having just been heard.
        Unchecked while nothing is loaded.
        """

        names = self.store.snapshot().switch_names
        if base is not None:
            self._unchanged(names.find(base.phrase), base)
        clash = names.find(entry.phrase)
        if clash is not None and (base is None or clash.phrase != base.phrase):
            raise ValueError(
                f"'switch to {entry.phrase}' already opens {clash.app_name or clash.executable}"
            )
        kept = {
            word
            for value in names.entries
            if base is None or value.phrase != base.phrase
            for word in value.phrase.split()
        }
        if len(kept | set(entry.phrase.split())) > self.max_switch_words:
            raise ValueError(
                f"All “switch to” overrides together may use at most {self.max_switch_words} "
                "different words"
            )
        check = self.check_words(entry.phrase)
        if check.unknown:
            raise ValueError(check.message)
        self.store.save_switch_name(entry, replacing=None if base is None else base.phrase)
        return check

    def delete_switch_name(self, phrase: str, *, base: ApplicationPreference) -> None:
        self._unchanged(self.store.snapshot().switch_names.find(phrase), base)
        self.store.delete_switch_name(phrase)

    def open_windows(self) -> OpenWindows:
        return self._open_windows()

    @staticmethod
    def _unchanged(current: object, base: object) -> None:
        if current != base:
            raise AuthoringConflictError(_CHANGED)


__all__ = ["ApplicationAuthoringService", "WordCheck", "WordChecker"]
