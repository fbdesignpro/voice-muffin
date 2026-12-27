# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared M136 fixtures: the Applications presenter over isolated folders."""

from __future__ import annotations

import queue
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tests.m133_helpers import config_at
from voice_muffin.applications.store import ApplicationStore
from voice_muffin.authoring.applications import ApplicationAuthoringService
from voice_muffin.authoring.service import AuthoringService
from voice_muffin.gui.applications.presenter import ApplicationsPresenter
from voice_muffin.gui.authoring_host import AuthoringResult
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.platform.open_windows import OpenWindow, OpenWindows
from voice_muffin.transcription.punctuation_store import PunctuationStore

NOTES_WINDOW = OpenWindow("Notes - Scratch", "notes", r"C:\Apps\notes.exe")
ONE_WINDOW = OpenWindows((NOTES_WINDOW,))


def applications_service(
    tmp_path: Path,
    *,
    known: set[str] | None = None,
    windows: OpenWindows = ONE_WINDOW,
) -> AuthoringService:
    """An authoring service whose word check knows `known` (None: no model loaded)."""

    config = config_at(tmp_path)
    return AuthoringService(
        config,
        LexiconStore.from_app_config(config),
        PunctuationStore.from_config(config.transcription),
        applications=ApplicationAuthoringService(
            config,
            ApplicationStore.from_app_config(config),
            word_checker=(
                (lambda _words: None)
                if known is None
                else (lambda words: tuple(word for word in words if word not in known))
            ),
            open_windows=lambda: windows,
        ),
    )


class ApplicationsHarness:
    """An Applications presenter whose worker operations run only when the test says so."""

    def __init__(self, service: AuthoringService) -> None:
        self.service = service
        self.pending: queue.Queue[tuple[int, Callable[[AuthoringService], object]]] = (
            queue.Queue()
        )
        self.next_id = 0
        self.presenter = ApplicationsPresenter(self._submit)
        self.presenter.open()
        self.run()

    @property
    def store(self) -> ApplicationStore:
        return self.service.applications_service().store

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

    def run(self) -> None:
        while not self.pending.empty():
            self.presenter.on_result(self.perform())

    @property
    def fields(self) -> dict[str, Any]:
        draft = self.presenter.current.draft
        assert draft is not None
        return dict(draft.fields)


__all__ = ["NOTES_WINDOW", "ApplicationsHarness", "applications_service"]
