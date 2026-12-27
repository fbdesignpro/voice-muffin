# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Who may touch the user's authored files, and the one thread that does.

The running environment owns the lexicon store; a manager borrows it. Before an
environment exists, or after its bootstrap failed, the host opens an
authoring-only store of its own and closes it before a runtime adopts the same
files, so two writers of one file never exist at once.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from voice_muffin.applications.store import ApplicationStore
from voice_muffin.authoring.applications import ApplicationAuthoringService
from voice_muffin.authoring.commands import CommandAuthoringService
from voice_muffin.authoring.service import AuthoringService
from voice_muffin.commands.store import CommandStore
from voice_muffin.core.categories import failed_catalog_directory
from voice_muffin.core.config import AppConfig, load_config
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.recognition.vosk import missing_model_words
from voice_muffin.transcription.punctuation_store import PunctuationStore

if TYPE_CHECKING:
    from voice_muffin.runtime.bootstrap import EnvironmentOptions, RuntimeEnvironment

_CLOSE_JOIN_SECONDS = 2.0


class AuthoringUnavailableError(RuntimeError):
    """Nothing may be edited right now; the reason is the message."""


class AuthoringSourceError(RuntimeError):
    """What the stores are built from could not be loaded: a setting or a built-in file."""

    def __init__(self, path: Path, error: Exception, *, builtin: bool) -> None:
        self.path = path
        self.builtin = builtin
        super().__init__(f"{type(error).__name__}: {error}")


class ThreadFactory(Protocol):
    def __call__(
        self, *, target: Callable[[], None], name: str, daemon: bool = False
    ) -> threading.Thread: ...


@dataclass(frozen=True)
class _Session:
    """One service and the environment it was built for (None: authoring only)."""

    environment: RuntimeEnvironment | None
    service: AuthoringService
    unsubscribe: Callable[[], None]
    # The application store this host opened itself, and so must close.
    own_applications: ApplicationStore | None = None


class AuthoringHost:
    """Hands out the authoring service of whichever owner currently holds the files."""

    def __init__(
        self,
        options: EnvironmentOptions,
        runtime_environment: Callable[[], RuntimeEnvironment | None],
        *,
        published: Callable[[int], None] = lambda _revision: None,
        applications_published: Callable[[], None] = lambda: None,
        config_loader: Callable[[EnvironmentOptions], AppConfig] | None = None,
    ) -> None:
        self._options = options
        self._runtime_environment = runtime_environment
        self._published = published
        self._applications_published = applications_published
        self._config_loader = config_loader or _load_authoring_config
        # Held for each whole operation and for each ownership change, so a
        # handoff waits for the edit in flight and no edit starts during it.
        self._lock = threading.RLock()
        self._session: _Session | None = None
        self._unavailable = ""
        self._closed = False

    @contextmanager
    def service(self) -> Iterator[AuthoringService]:
        with self._lock:
            if self._closed:
                raise AuthoringUnavailableError("Voice Muffin is closing.")
            if self._unavailable:
                raise AuthoringUnavailableError(self._unavailable)
            yield self._current().service

    def begin_handoff(self, reason: str = "The runtime is loading; try again shortly.") -> None:
        """Close an authoring-only store before a runtime adopts the same files."""

        with self._lock:
            self._unavailable = reason
            session = self._session
            if session is not None and session.environment is None:
                self._drop()

    def end_handoff(self) -> None:
        with self._lock:
            self._unavailable = ""

    def close(self, timeout: float = _CLOSE_JOIN_SECONDS) -> bool:
        # Refuse new operations first; an edit stuck in a native pronunciation
        # call must not hold the whole application open.
        self._closed = True
        if not self._lock.acquire(timeout=timeout):
            return False
        try:
            return self._drop()
        finally:
            self._lock.release()

    def _current(self) -> _Session:
        environment = self._runtime_environment()
        store = None if environment is None else environment.lexicon_store
        if environment is not None and (store is None or store.closed):
            environment, store = None, None
        session = self._session
        if session is not None and session.environment is environment:
            return session
        self._drop()
        if environment is not None and store is not None:
            config = environment.config
        else:
            config = self._load_config()
            store = LexiconStore.from_app_config(
                config, data_dir=self._options.lexicon_data_dir
            )
        # Read tolerantly: frontends' test doubles stand in for the environment.
        applications = getattr(environment, "application_store", None)
        own_applications: ApplicationStore | None = None
        if applications is None or applications.closed:
            # Before a runtime holds the files, or after it failed: the host is the owner.
            applications = own_applications = ApplicationStore.from_app_config(
                config, data_dir=self._options.applications_data_dir
            )
        model = getattr(environment, "model", None)
        # Only a loaded model can say which words it hears.
        word_checker = (
            (lambda _words: None)
            if model is None
            else (lambda words: missing_model_words(model, words))
        )
        application_store = applications

        def known_programs() -> tuple[str, ...]:
            snapshot = application_store.snapshot()
            return tuple(
                program
                for entry in (*snapshot.builtin.entries, *snapshot.settings.entries)
                for program in entry.match.programs
            )
        unsubscribe_lexicon = store.add_publication_listener(self._published)
        unsubscribe_applications = applications.add_publication_listener(
            self._applications_published
        )

        def unsubscribe() -> None:
            unsubscribe_lexicon()
            unsubscribe_applications()

        self._session = _Session(
            environment,
            AuthoringService(
                config,
                store,
                PunctuationStore.from_config(
                    config.transcription, data_dir=self._options.punctuation_data_dir
                ),
                applications=ApplicationAuthoringService(
                    config, applications, word_checker=word_checker
                ),
                # Configuration-scoped like punctuation: a fresh store per
                # configuration, never one the runtime holds.
                commands=CommandAuthoringService(
                    config,
                    CommandStore.from_config(config),
                    word_checker=word_checker,
                    known_programs=known_programs,
                ),
            ),
            unsubscribe,
            own_applications,
        )
        return self._session

    def _load_config(self) -> AppConfig:
        try:
            return self._config_loader(self._options)
        except (OSError, TypeError, ValueError) as exc:
            directory = failed_catalog_directory(exc)
            raise AuthoringSourceError(
                Path(self._options.config_path) if directory is None else directory,
                exc,
                builtin=directory is not None,
            ) from exc

    def _drop(self) -> bool:
        session, self._session = self._session, None
        if session is None:
            return True
        session.unsubscribe()
        if session.own_applications is not None:
            session.own_applications.close()
        if session.environment is None:
            # Authoring-only: this host is the owner, so it closes the writer.
            return session.service.store.close()
        return True


def _load_authoring_config(options: EnvironmentOptions) -> AppConfig:
    # An invalid punctuation document stops the runtime from loading, so the
    # manager must be able to open without it in order to repair it. An invalid
    # commands document cannot stop it: the catalog records its errors instead.
    overrides: dict[str, Any] = {
        name: value
        for name, value in (
            ("command_packs_dir", options.packs_dir),
            ("command_data_dir", options.command_data_dir),
        )
        if value is not None
    }
    return load_config(options.config_path, base_punctuation_only=True, **overrides)


@dataclass(frozen=True)
class AuthoringResult:
    """One finished operation; `error` is set instead of `value` when it failed."""

    operation_id: int
    value: object = None
    error: Exception | None = None


class AuthoringWorker:
    """One lazy daemon thread that runs authoring operations in submission order."""

    def __init__(
        self,
        host: AuthoringHost,
        post: Callable[[AuthoringResult], None],
        *,
        thread_factory: ThreadFactory = threading.Thread,
    ) -> None:
        self._host = host
        self._post = post
        self._thread_factory = thread_factory
        self._queue: queue.Queue[tuple[int, Callable[[AuthoringService], object]] | None] = (
            queue.Queue()
        )
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._next_id = 0

    def submit(self, action: Callable[[AuthoringService], object]) -> int | None:
        """Queue one operation; its result carries the returned id."""

        with self._lock:
            if self._closed:
                return None
            self._next_id += 1
            operation_id = self._next_id
            self._queue.put((operation_id, action))
            if self._thread is None:
                self._thread = self._thread_factory(
                    target=self._run, name="voice-muffin-gui-authoring", daemon=True
                )
                self._thread.start()
            return operation_id

    def close(self, timeout: float = _CLOSE_JOIN_SECONDS) -> bool:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._queue.put(None)
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
        return thread is None or not thread.is_alive()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            operation_id, action = item
            try:
                with self._host.service() as service:
                    result = AuthoringResult(operation_id, action(service))
            except Exception as exc:  # noqa: BLE001 -- reported to the editor that asked.
                result = AuthoringResult(operation_id, error=exc)
            self._post(result)


def adopting_options(options: EnvironmentOptions, host: AuthoringHost) -> EnvironmentOptions:
    """Have a composing runtime take the files over from the host first."""

    return replace(options, before_store_adoption=host.begin_handoff)


__all__ = [
    "AuthoringHost",
    "AuthoringResult",
    "AuthoringSourceError",
    "AuthoringUnavailableError",
    "AuthoringWorker",
    "adopting_options",
]
