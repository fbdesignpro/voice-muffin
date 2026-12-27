# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared M133B fixtures: the Commands presenter over an isolated user folder."""

from __future__ import annotations

import queue
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tests.m133_helpers import config_at
from voice_muffin.authoring.commands import CommandAuthoringService
from voice_muffin.authoring.service import AuthoringService
from voice_muffin.commands.store import CommandStore
from voice_muffin.gui.authoring_host import AuthoringResult
from voice_muffin.gui.commands.presenter import CommandsPresenter
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.platform.open_windows import OpenWindow, OpenWindows
from voice_muffin.transcription.punctuation_store import PunctuationStore


def commands_service(tmp_path: Path) -> AuthoringService:
    """An authoring service whose commands.json lives in the test's own folder."""

    folder = tmp_path / "commands"
    config = config_at(tmp_path, f'[commands]\ndata_dir = "{folder.as_posix()}"\n')
    return AuthoringService(
        config,
        LexiconStore.from_app_config(config),
        PunctuationStore.from_config(config.transcription),
        commands=CommandAuthoringService(
            config,
            CommandStore.from_config(config),
            word_checker=lambda words: tuple(word for word in words if word == "zyxx"),
            open_windows=lambda: OpenWindows((OpenWindow("Notes", "notepad", "notepad.exe"),)),
            known_programs=lambda: ("code",),
        ),
    )


class CommandsHarness:
    """A Commands presenter whose worker operations run only when the test says so."""

    def __init__(self, service: AuthoringService) -> None:
        self.service = service
        self.pending: queue.Queue[tuple[int, Callable[[AuthoringService], object]]] = (
            queue.Queue()
        )
        self.next_id = 0
        # What the running environment uses; tests move it to simulate Apply.
        self.active_digest: str | None = service.commands_service().saved_digest()
        self.apply_requests = 0
        self.presenter = CommandsPresenter(
            self._submit,
            active_digest=lambda: self.active_digest,
            request_apply=self._request_apply,
        )
        self.presenter.open()
        self.run()

    def _request_apply(self) -> bool:
        self.apply_requests += 1
        return True

    def _submit(self, action: Callable[[AuthoringService], object]) -> int:
        self.next_id += 1
        self.pending.put((self.next_id, action))
        return self.next_id

    def perform(self) -> AuthoringResult:
        operation_id, action = self.pending.get_nowait()
        try:
            return AuthoringResult(operation_id, action(self.service))
        except Exception as exc:  # noqa: BLE001 -- the worker reports any failure.
            return AuthoringResult(operation_id, error=exc)

    def step(self) -> None:
        self.presenter.on_result(self.perform())

    def run(self) -> None:
        while not self.pending.empty():
            self.step()

    def open(self, entry_id: str) -> None:
        self.presenter.open_entry(entry_id)
        self.run()

    @property
    def fields(self) -> dict[str, Any]:
        draft = self.presenter.current.draft
        assert draft is not None
        return dict(draft.fields)

    def edit(self, **values: object) -> None:
        for name, value in values.items():
            self.presenter.edit(name, value)

    def row(self, entry_id: str) -> Any:
        """The entry's row on whichever tab lists it (each tab lists one kind)."""

        layer = "user" if entry_id.startswith("user.") else "builtin"
        for name, tab in self.presenter.tabs.items():
            row = self.presenter.tab_states[name].items.row(tab.ref(layer, entry_id))
            if row is not None:
                return row
        raise AssertionError(f"{entry_id} is listed on no tab")

    def tab_of(self, entry_id: str) -> str:
        row = self.row(entry_id)
        return str(row.ref.catalog)

    def row_status(self, entry_id: str) -> str:
        return str(self.row(entry_id).status)


__all__ = ["CommandsHarness", "commands_service"]
