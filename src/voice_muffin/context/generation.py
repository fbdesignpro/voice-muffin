# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class NativePointerEvent:
    sequence: int
    kind: int  # 1 down, 2 up, 3 wheel.
    button: int
    timestamp_ms: int
    x: int
    y: int


@dataclass(frozen=True)
class NativePointerSnapshot:
    source_id: int
    sequence: int
    overflow: int
    counts: dict[str, int]
    events: tuple[NativePointerEvent, ...]


class InvalidationSourceLike(Protocol):
    """Read-only invalidation surface consumed by the generation counter."""

    def generation(self) -> int: ...

    def counts(self) -> dict[str, int]: ...

    def is_running(self) -> bool: ...


class EnvironmentGenerationCounter:
    """Thread-safe composition of local and platform invalidation generations."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._local_generation = 0
        self._local_counts: dict[str, int] = {}
        self._source: InvalidationSourceLike | None = None
        self._source_generation_at_attachment = 0
        self._source_generation_high_water = 0

    def generation(self) -> int:
        """Return the current composite generation."""

        with self._lock:
            return self._generation_locked()

    def increment(self, source: str) -> int:
        """Record one local invalidation and return the composite generation."""

        with self._lock:
            self._local_generation += 1
            self._local_counts[source] = self._local_counts.get(source, 0) + 1
            return self._generation_locked()

    def attach(self, source: InvalidationSourceLike) -> None:
        """Attach one running native source without changing the current value."""

        with self._lock:
            if self._source is not None:
                raise RuntimeError("an invalidation source is already attached")
            if not source.is_running():
                raise RuntimeError("cannot attach an invalidation source that is not running")

            source_generation = source.generation()
            if not source.is_running():
                raise RuntimeError("invalidation source stopped during attachment")

            self._source = source
            self._source_generation_at_attachment = source_generation
            self._source_generation_high_water = source_generation

    def attach_source(self, source: InvalidationSourceLike) -> None:
        """Named alias for callers that prefer an explicit attachment operation."""

        self.attach(source)

    def counts(self) -> dict[str, int]:
        """Return a detached combination of local and native diagnostic counts."""

        with self._lock:
            counts = dict(self._local_counts)
            source = self._source
            if source is not None:
                for name, count in source.counts().items():
                    counts[name] = counts.get(name, 0) + count
            return counts

    def is_running(self) -> bool:
        """Report whether the optional attached invalidation source is running."""

        with self._lock:
            source = self._source
            return source is not None and source.is_running()

    def source_generation(self) -> int:
        """Return only the attached native source generation for input evidence."""

        with self._lock:
            source = self._source
            return 0 if source is None else source.generation()

    def source_counts(self) -> dict[str, int]:
        """Return native counts without local utterance-transaction invalidations."""

        with self._lock:
            source = self._source
            return {} if source is None else dict(source.counts())

    def source_pointer_snapshot(self) -> NativePointerSnapshot | None:
        """Read native counts and pointer evidence in one source-owned snapshot."""
        with self._lock:
            source = self._source
            sampler = None if source is None else getattr(source, "pointer_snapshot", None)
            if not callable(sampler):
                return None
            result = sampler()
            return result if isinstance(result, NativePointerSnapshot) else None

    def _generation_locked(self) -> int:
        source = self._source
        if source is not None:
            self._source_generation_high_water = max(
                self._source_generation_high_water,
                source.generation(),
            )
        return (
            self._local_generation
            + self._source_generation_high_water
            - self._source_generation_at_attachment
        )


class AttachedInvalidationSourceView:
    """Expose only attached native evidence through InputObservationSource."""

    def __init__(self, counter: EnvironmentGenerationCounter) -> None:
        self._counter = counter

    def generation(self) -> int:
        return self._counter.source_generation()

    def counts(self) -> dict[str, int]:
        return self._counter.source_counts()

    def is_running(self) -> bool:
        return self._counter.is_running()
