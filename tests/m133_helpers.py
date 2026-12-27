# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared M133 fixtures: an authoring service over isolated folders, and no real provider."""

from __future__ import annotations

import queue
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tests.test_corrections_store_m132 import chosen, homophone, linked
from voice_muffin.authoring.service import AuthoringService
from voice_muffin.core.config import AppConfig, load_config_text
from voice_muffin.gui.authoring_host import AuthoringResult
from voice_muffin.gui.manager.presenter import ManagerPresenter
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.phonetics.config import PhoneticsConfig
from voice_muffin.phonetics.pronunciation import PronunciationService
from voice_muffin.transcription.punctuation_store import PunctuationStore

__all__ = ["LetterProvider", "ManagerHarness", "chosen", "config_at", "homophone", "learn",
           "linked", "service_at"]


class LetterProvider:
    """One phone per letter, or a failure; no native library is ever loaded."""

    identity = "letters:1"

    def __init__(self, failure: str = "") -> None:
        self.failure = failure
        self.calls: list[tuple[str, ...]] = []

    def pronounce(self, words: Any) -> tuple[tuple[str, ...], ...]:
        self.calls.append(tuple(words))
        if self.failure:
            raise RuntimeError(self.failure)
        return tuple(tuple(word.replace(" ", "").casefold()) for word in words)


def config_at(tmp_path: Path, extra: str = "") -> AppConfig:
    """A configuration whose user folders are all inside the test's own directory."""

    lexicon, punctuation = tmp_path / "lexicon", tmp_path / "transcription"
    applications = tmp_path / "applications"
    return load_config_text(
        f'[lexicon]\ndata_dir = "{lexicon.as_posix()}"\n'
        f'[transcription]\npunctuation_user_dir = "{punctuation.as_posix()}"\n'
        f'[applications]\ndata_dir = "{applications.as_posix()}"\n{extra}'
    )


def service_at(tmp_path: Path, *, failure: str = "") -> AuthoringService:
    config = config_at(tmp_path)
    provider = LetterProvider(failure)
    return AuthoringService(
        config,
        LexiconStore.from_app_config(config),
        PunctuationStore.from_config(config.transcription),
        service_factory=lambda _config: PronunciationService(
            PhoneticsConfig(), provider=provider
        ),
    )


def learn(service: AuthoringService, identity: Any) -> str:
    """Record one chosen correction, and return its key."""

    outcome = service.store.apply_correction(
        chosen(identity, basis=service.store.counting_basis)
    )
    assert outcome.disposition == "updated"
    return str(identity.key)


class ManagerHarness:
    """A presenter whose worker operations run only when the test says so."""

    def __init__(self, service: AuthoringService) -> None:
        self.service = service
        self.pending: queue.Queue[tuple[int, Callable[[AuthoringService], object]]] = (
            queue.Queue()
        )
        self.next_id = 0
        self.active_digest: str | None = (
            service.config.spoken_punctuation_catalog.identity.semantic_digest
        )
        self.apply_accepted = True
        self.apply_requests = 0
        self.presenter = ManagerPresenter(
            self._submit,
            active_punctuation_digest=lambda: self.active_digest,
            request_apply=self._apply,
        )
        self.presenter.open()
        self.run()

    def _submit(self, action: Callable[[AuthoringService], object]) -> int:
        self.next_id += 1
        self.pending.put((self.next_id, action))
        return self.next_id

    def _apply(self) -> bool:
        self.apply_requests += 1
        return self.apply_accepted

    def perform(self) -> AuthoringResult:
        """Run the oldest operation on the 'worker' without delivering its result."""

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
