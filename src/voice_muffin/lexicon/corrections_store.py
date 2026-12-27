# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The stateful owner of `corrections.json` and its dedicated save thread (M132).

`CorrectionsStore` keeps the learned entries in memory and is driven only by
`LexiconStore`, under its lock, so learning and user edits are serialized by
one owner. Persistence never runs on the command path: every change hands the
newest immutable entries to `CorrectionsWriter`, whose one thread keeps a
single pending snapshot beside the write in flight. Coalescing bounds memory
without dropping statistics, because the pending snapshot already contains
every earlier change.

Durability is deliberately limited: there is no journal, so a crash loses the
updates made since the last completed save, coalesced ones included. The
dirty and saved revisions are exposed so diagnostics can say so.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeAlias

from voice_muffin.core.file_replace import replace_file
from voice_muffin.core.json_store import StoreLocaleError, failure_cause
from voice_muffin.lexicon.learning import (
    CountingBasis,
    LearnedCorrection,
    zeroed_for_basis,
)
from voice_muffin.lexicon.model import LexiconLoadError
from voice_muffin.lexicon.storage import (
    CORRECTIONS_DEBUG_FILE_NAME,
    CORRECTIONS_DEBUG_MAX_BYTES,
    CORRECTIONS_DEBUG_ROLLOVER_FILE_NAME,
    CORRECTIONS_FILE_NAME,
    corrections_from_data,
    corrections_to_data,
    read_json_document,
    write_backup,
    write_json_document,
)

if TYPE_CHECKING:
    from voice_muffin.core.config import LexiconLearningConfig

_LOGGER = logging.getLogger(__name__)

# Shutdown and reload wait at most this long for the newest snapshot to reach
# disk; they wait only while something is unsaved. One pretty-JSON save at the
# shipped capacity (8192 entries, 64 words per bucket, 107 MB) measured 5.0 s
# on 2026-09-24, so this leaves room for one in flight plus one pending.
CORRECTIONS_FLUSH_TIMEOUT_S = 15.0
# Debug lines waiting for the writer; older ones are dropped past this.
_DEBUG_QUEUE_LIMIT = 256

# `missing` and `ok` are writable. `invalid` is a file that failed to load and
# is never written automatically. `migration_blocked` is a counting-basis
# reset that could not be persisted safely (no backup, or learning disabled);
# it exposes zeroed statistics and writes nothing.
CorrectionsStatus: TypeAlias = Literal["missing", "ok", "invalid", "migration_blocked"]
PersistenceStore: TypeAlias = Literal["corrections", "corrections_debug"]


@dataclass(frozen=True)
class PersistenceFailure:
    store: PersistenceStore
    path: str
    revision: int
    error: str


PersistenceCallback = Callable[[PersistenceFailure], None]


@dataclass(frozen=True)
class PersistenceStatus:
    path: str
    status: CorrectionsStatus
    # The newest in-memory revision, and the newest one known to be on disk.
    revision: int
    saved_revision: int
    failed_revision: int | None = None
    last_error: str = ""
    entries: int = 0
    over_capacity: bool = False

    @property
    def dirty(self) -> bool:
        return self.revision > self.saved_revision


@dataclass(frozen=True)
class CorrectionsLoadReport:
    """What loading found, reported once through `LexiconChanged`."""

    status: CorrectionsStatus
    error: LexiconLoadError | None = None
    # Counting-basis fields that differed; statistics were reset (or would be).
    reset_fields: tuple[str, ...] = ()
    backup_path: str = ""
    detail: str = ""
    over_capacity: bool = False
    # A reload found unsaved learning it could not flush and kept it.
    kept_unsaved: bool = False


@dataclass(frozen=True)
class _SaveRequest:
    revision: int
    locale: str
    basis: CountingBasis
    entries: tuple[LearnedCorrection, ...]


class CorrectionsWriter:
    """One daemon thread that writes the newest snapshot and the debug log.

    Started lazily on the first request, so a store nothing learns in never
    creates a thread or a file.
    """

    def __init__(
        self,
        path: Path,
        *,
        debug_path: Path,
        debug_rollover_path: Path,
        thread_factory: Callable[..., threading.Thread] = threading.Thread,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._path = path
        self._debug_path = debug_path
        self._debug_rollover_path = debug_rollover_path
        self._thread_factory = thread_factory
        self._monotonic = monotonic
        self._condition = threading.Condition()
        self._thread: threading.Thread | None = None
        self._pending: _SaveRequest | None = None
        # A failed snapshot is retried by the next flush, not in a hot loop.
        self._retry: _SaveRequest | None = None
        self._debug: deque[Mapping[str, object]] = deque()
        self._busy = False
        self._closed = False
        self._submitted = 0
        self._saved = 0
        self._failed_revision: int | None = None
        self._last_error = ""
        self._debug_failure_reported = False
        self._callback: PersistenceCallback | None = None

    # -- requests --------------------------------------------------------------

    def set_callback(self, callback: PersistenceCallback | None) -> None:
        with self._condition:
            self._callback = callback

    def mark_saved(self, revision: int) -> None:
        """Record a revision written synchronously (a load-time migration or reset)."""

        with self._condition:
            self._submitted = max(self._submitted, revision)
            self._saved = max(self._saved, revision)

    def submit(self, request: _SaveRequest) -> None:
        with self._condition:
            if self._closed:
                return
            self._submitted = max(self._submitted, request.revision)
            if self._pending is None or request.revision >= self._pending.revision:
                self._pending = request
            self._retry = None
            self._ensure_thread_locked()
            self._condition.notify_all()

    def append_debug(self, record: Mapping[str, object]) -> None:
        with self._condition:
            if self._closed:
                return
            self._debug.append(record)
            while len(self._debug) > _DEBUG_QUEUE_LIMIT:
                self._debug.popleft()
            self._ensure_thread_locked()
            self._condition.notify_all()

    def flush(self, timeout: float) -> bool:
        """Wait for everything submitted to be written; True when nothing is left dirty."""

        deadline = self._monotonic() + max(0.0, timeout)
        with self._condition:
            if self._retry is not None and self._pending is None and not self._closed:
                self._pending, self._retry = self._retry, None
                self._ensure_thread_locked()
                self._condition.notify_all()
            while self._pending is not None or self._busy or self._debug:
                if self._thread is None:
                    break
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(remaining)
            return (
                self._pending is None
                and not self._busy
                and self._saved >= self._submitted
            )

    def close(self, timeout: float) -> bool:
        """Flush with a bounded wait, then fence: nothing new starts afterwards."""

        deadline = self._monotonic() + timeout
        flushed = self.flush(timeout)
        with self._condition:
            self._closed = True
            # An unstarted request is abandoned; a write in flight completes.
            self._pending = None
            self._retry = None
            self._debug.clear()
            self._condition.notify_all()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(0.0, deadline - self._monotonic()))
        complete = flushed and (thread is None or not thread.is_alive())
        if not complete:
            from voice_muffin.core.data_lock import note_unacknowledged_writer

            note_unacknowledged_writer("corrections writer")
        return complete

    @property
    def saved_revision(self) -> int:
        with self._condition:
            return self._saved

    def failure(self) -> tuple[int | None, str]:
        with self._condition:
            return self._failed_revision, self._last_error

    # -- thread ----------------------------------------------------------------

    def _ensure_thread_locked(self) -> None:
        if self._thread is not None or self._closed:
            return
        thread = self._thread_factory(
            target=self._run,
            name="voice-muffin-corrections-writer",
            daemon=True,
        )
        self._thread = thread
        thread.start()

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._closed and self._pending is None and not self._debug:
                    self._condition.wait()
                if self._closed and self._pending is None and not self._debug:
                    return
                request, self._pending = self._pending, None
                lines = list(self._debug)
                self._debug.clear()
                self._busy = True
            failure: PersistenceFailure | None = None
            debug_failure: PersistenceFailure | None = None
            if request is not None:
                try:
                    # Serialization belongs here, never on the command path.
                    write_json_document(
                        self._path,
                        corrections_to_data(
                            locale=request.locale,
                            basis=request.basis,
                            entries=request.entries,
                        ),
                    )
                except Exception as exc:  # The writer must outlive any one failed save.
                    failure = PersistenceFailure(
                        "corrections",
                        str(self._path),
                        request.revision,
                        f"{type(exc).__name__}: {exc}",
                    )
            if lines:
                try:
                    self._append_debug_lines(lines)
                except Exception as exc:  # Debug logging must never disturb learning.
                    with self._condition:
                        report = not self._debug_failure_reported
                        self._debug_failure_reported = True
                    if report:
                        debug_failure = PersistenceFailure(
                            "corrections_debug",
                            str(self._debug_path),
                            request.revision if request is not None else 0,
                            f"{type(exc).__name__}: {exc}",
                        )
            with self._condition:
                self._busy = False
                if request is not None:
                    if failure is None:
                        # An older completion can never clear a newer revision.
                        self._saved = max(self._saved, request.revision)
                    else:
                        self._failed_revision = request.revision
                        self._last_error = failure.error
                        if self._pending is None:
                            self._retry = request
                callback = self._callback
                self._condition.notify_all()
            for reported in (failure, debug_failure):
                if reported is not None and callback is not None:
                    try:
                        callback(reported)
                    except Exception:  # A session's reporting fault must not stop saving.
                        _LOGGER.exception("learned-correction failure report failed")

    def _append_debug_lines(self, records: Iterable[Mapping[str, object]]) -> None:
        self._debug_path.parent.mkdir(parents=True, exist_ok=True)
        for record in records:
            line = (json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode(
                "utf-8"
            )
            try:
                size = self._debug_path.stat().st_size
            except FileNotFoundError:
                size = 0
            if size and size + len(line) > CORRECTIONS_DEBUG_MAX_BYTES:
                # Exactly one predecessor is kept; deleting either changes nothing.
                replace_file(self._debug_path, self._debug_rollover_path)
            with self._debug_path.open("ab") as handle:
                handle.write(line)


class CorrectionsStore:
    """In-memory learned entries, driven by `LexiconStore` under its lock.

    Not thread-safe on its own; `LexiconStore` serializes every call.
    """

    def __init__(
        self,
        data_dir: Path,
        *,
        locale: str,
        basis: CountingBasis,
        learning: LexiconLearningConfig,
        thread_factory: Callable[..., threading.Thread] = threading.Thread,
    ) -> None:
        self._path = data_dir / CORRECTIONS_FILE_NAME
        self._locale = locale
        self._basis = basis
        self._learning = learning
        self._writer = CorrectionsWriter(
            self._path,
            debug_path=data_dir / CORRECTIONS_DEBUG_FILE_NAME,
            debug_rollover_path=data_dir / CORRECTIONS_DEBUG_ROLLOVER_FILE_NAME,
            thread_factory=thread_factory,
        )
        self._entries: dict[str, LearnedCorrection] = {}
        self._status: CorrectionsStatus = "missing"
        self._revision = 0
        self._scheduled = 0
        self.report = CorrectionsLoadReport("missing")

    # -- identity --------------------------------------------------------------

    @property
    def path(self) -> Path:
        return self._path

    @property
    def basis(self) -> CountingBasis:
        return self._basis

    @property
    def status(self) -> CorrectionsStatus:
        return self._status

    @property
    def writable(self) -> bool:
        return self._status in {"missing", "ok"}

    @property
    def entries(self) -> Mapping[str, LearnedCorrection]:
        return self._entries

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def dirty(self) -> bool:
        return self._revision > self._writer.saved_revision

    def persistence_status(self) -> PersistenceStatus:
        failed, error = self._writer.failure()
        saved = self._writer.saved_revision
        # `missing` describes the file at load; once a save lands the file exists.
        status: CorrectionsStatus = (
            "ok" if self._status == "missing" and saved > 0 else self._status
        )
        return PersistenceStatus(
            path=str(self._path),
            status=status,
            revision=self._revision,
            saved_revision=saved,
            failed_revision=failed,
            last_error=error,
            entries=len(self._entries),
            over_capacity=len(self._entries) > self._learning.max_entries,
        )

    def set_persistence_callback(self, callback: PersistenceCallback | None) -> None:
        self._writer.set_callback(callback)

    # -- loading ---------------------------------------------------------------

    def load(self, *, flush_timeout: float = CORRECTIONS_FLUSH_TIMEOUT_S) -> CorrectionsLoadReport:
        """Read the file; unsaved in-memory learning is flushed first, never dropped."""

        if self.dirty and self.writable and not self._writer.flush(flush_timeout):
            self.report = CorrectionsLoadReport(
                self._status,
                reset_fields=(),
                detail="unsaved learned corrections could not be flushed; kept in memory",
                over_capacity=len(self._entries) > self._learning.max_entries,
                kept_unsaved=True,
            )
            return self.report
        self.report = self._read()
        return self.report

    def _read(self) -> CorrectionsLoadReport:
        path = self._path
        self._entries = {}
        if not path.is_file():
            self._status = "missing"
            return CorrectionsLoadReport("missing")
        try:
            raw = read_json_document(path)
            locale, basis, entries = corrections_from_data(raw)
        except (OSError, TypeError, ValueError) as exc:
            return self._invalid(exc)
        if locale.casefold() != self._locale.casefold():
            return self._invalid(
                StoreLocaleError(
                    f"store locale {locale!r} differs from the session locale {self._locale!r}"
                )
            )
        loaded = {entry.key: entry for entry in entries}
        if len(loaded) != len(entries):
            return self._invalid(ValueError("duplicate learned correction key"))
        over_capacity = len(loaded) > self._learning.max_entries
        fields = basis.differing_fields(self._basis)
        if not fields:
            self._entries = loaded
            self._status = "ok"
            return CorrectionsLoadReport("ok", over_capacity=over_capacity)
        # Statistics collected under another bucket definition are never mixed
        # with current ones: scoring sees zeroed counts from here on.
        zeroed = {key: zeroed_for_basis(entry) for key, entry in loaded.items()}
        self._entries = zeroed
        if not self._learning.enabled:
            self._status = "migration_blocked"
            return CorrectionsLoadReport(
                "migration_blocked",
                reset_fields=fields,
                detail="learning is disabled, so the counting-basis reset is not written",
                over_capacity=over_capacity,
            )
        try:
            backup = write_backup(path)
        except OSError as exc:
            self._status = "migration_blocked"
            return CorrectionsLoadReport(
                "migration_blocked",
                reset_fields=fields,
                detail=f"backup failed, original kept: {type(exc).__name__}: {exc}",
                over_capacity=over_capacity,
            )
        try:
            write_json_document(
                path,
                corrections_to_data(
                    locale=self._locale, basis=self._basis, entries=tuple(zeroed.values())
                ),
            )
        except OSError as exc:
            self._status = "migration_blocked"
            return CorrectionsLoadReport(
                "migration_blocked",
                reset_fields=fields,
                backup_path="" if backup is None else str(backup),
                detail=f"reset write failed, original kept: {type(exc).__name__}: {exc}",
                over_capacity=over_capacity,
            )
        self._status = "ok"
        self._revision += 1
        self._writer.mark_saved(self._revision)
        return CorrectionsLoadReport(
            "ok",
            reset_fields=fields,
            backup_path="" if backup is None else str(backup),
            over_capacity=over_capacity,
        )

    def _invalid(self, exc: Exception) -> CorrectionsLoadReport:
        self._status = "invalid"
        cause = failure_cause(exc)
        return CorrectionsLoadReport(
            "invalid",
            error=LexiconLoadError(
                "corrections",
                str(self._path),
                "unreadable" if cause == "unreadable" else "invalid",
                f"{type(exc).__name__}: {exc}",
                cause,
            ),
        )

    # -- mutation --------------------------------------------------------------

    def replace_entries(self, entries: Mapping[str, LearnedCorrection]) -> int:
        """Adopt new entries and hand them to the writer; returns the new revision."""

        if not self.writable:
            raise RuntimeError(f"corrections store is {self._status}; nothing is written")
        self._entries = dict(entries)
        self._revision += 1
        self._schedule()
        return self._revision

    def adopt_usage(self, entries: Mapping[str, LearnedCorrection]) -> None:
        """A usage-only change: kept in memory and saved with the next write or at stop."""

        if not self.writable:
            return
        self._entries = dict(entries)
        self._revision += 1

    def drop(self, keys: Iterable[str], *, persist: bool) -> tuple[str, ...]:
        """Remove entries the user deleted; returns what was removed."""

        removed = tuple(sorted(key for key in set(keys) if key in self._entries))
        if not removed:
            return ()
        for key in removed:
            del self._entries[key]
        self._revision += 1
        if persist and self.writable:
            self._schedule()
        return removed

    def request_save(self) -> None:
        """Persist in-memory changes, usage counts included, without waiting."""

        if self.writable and self._revision > self._scheduled:
            self._schedule()

    def reset(self) -> tuple[str, str]:
        """Explicit user reset: back up the file first, then write an empty store.

        The only way out of `invalid` or `migration_blocked` other than a
        repaired file. Returns the backup path (or "") and the new revision's
        status. Raises OSError when the backup cannot be written.
        """

        backup = write_backup(self._path) if self._path.is_file() else None
        self._entries = {}
        self._status = "ok"
        self._revision += 1
        self._schedule()
        return ("" if backup is None else str(backup)), self._status

    def append_debug(self, record: Mapping[str, object]) -> None:
        if self.writable and self._learning.enabled and self._learning.debug_log:
            self._writer.append_debug(record)

    def flush(self, timeout: float) -> bool:
        self.request_save()
        return self._writer.flush(timeout)

    def close(self, timeout: float) -> bool:
        self.request_save()
        return self._writer.close(timeout)

    def _schedule(self) -> None:
        self._scheduled = self._revision
        self._writer.submit(
            _SaveRequest(
                revision=self._revision,
                locale=self._locale,
                basis=self._basis,
                entries=tuple(self._entries.values()),
            )
        )


__all__ = [
    "CORRECTIONS_FLUSH_TIMEOUT_S",
    "CorrectionsLoadReport",
    "CorrectionsStatus",
    "CorrectionsStore",
    "CorrectionsWriter",
    "PersistenceCallback",
    "PersistenceFailure",
    "PersistenceStatus",
]
