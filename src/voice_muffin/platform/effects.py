# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypeAlias

from voice_muffin.commands.model import (
    ExecutionOp,
    OpActivateWindow,
    OpKeyTap,
    OpModifierDown,
    OpModifierUp,
    OpMouseClick,
    OpMouseClickAt,
    OpMouseMoveAt,
    OpMouseWheel,
    OpMoveCaretToText,
    OpSelectText,
    OpSetWindowState,
    OpText,
)

PoisonCause: TypeAlias = Literal[
    "semantic_worker_abandoned",
    "input_cleanup_uncertain",
    "backend_effect_boundary_breach",
]

EFFECT_AUTHORITY_ACQUIRE_SLICE_SECONDS = 0.05


@dataclass(frozen=True)
class PoisonRecord:
    cause: PoisonCause
    details: str = ""


class EffectAuthority:
    """One cancellation-aware serialization and poison owner for platform effects."""

    def __init__(
        self,
        *,
        acquire_slice_seconds: float = EFFECT_AUTHORITY_ACQUIRE_SLICE_SECONDS,
    ) -> None:
        if acquire_slice_seconds <= 0:
            raise ValueError("acquire_slice_seconds must be positive")
        self._acquire_slice_seconds = acquire_slice_seconds
        self._effect_lock = threading.Lock()
        self._poison_lock = threading.Lock()
        self._poison_record: PoisonRecord | None = None

    @property
    def acquire_slice_seconds(self) -> float:
        return self._acquire_slice_seconds

    @property
    def poison_record(self) -> PoisonRecord | None:
        with self._poison_lock:
            return self._poison_record

    def acquire(
        self,
        cancel: threading.Event | None = None,
        *,
        deadline_monotonic: float | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> bool:
        if cancel is not None and cancel.is_set():
            return False
        while True:
            remaining: float | None = None
            if deadline_monotonic is not None:
                remaining = deadline_monotonic - monotonic()
                if remaining <= 0:
                    return False
            wait_seconds = (
                self._acquire_slice_seconds
                if remaining is None
                else min(self._acquire_slice_seconds, remaining)
            )
            if self._effect_lock.acquire(timeout=wait_seconds):
                if (
                    (cancel is not None and cancel.is_set())
                    or (
                        deadline_monotonic is not None
                        and monotonic() >= deadline_monotonic
                    )
                ):
                    self._effect_lock.release()
                    return False
                return True
            if cancel is not None and cancel.is_set():
                return False

    def release(self) -> None:
        self._effect_lock.release()

    def publish_poison(
        self,
        cause: PoisonCause,
        details: str = "",
    ) -> PoisonRecord:
        with self._poison_lock:
            if self._poison_record is None:
                self._poison_record = PoisonRecord(cause=cause, details=details)
            return self._poison_record


def _is_platform_affecting(op: ExecutionOp) -> bool:
    return isinstance(
        op,
        (
            OpKeyTap,
            OpText,
            OpMouseClick,
            OpMouseClickAt,
            OpMouseMoveAt,
            OpMouseWheel,
            OpModifierDown,
            OpModifierUp,
            OpActivateWindow,
            OpSetWindowState,
            OpSelectText,
            OpMoveCaretToText,
        ),
    )


def _requires_active_window_preflight(op: ExecutionOp) -> bool:
    # Coordinate Show clicks may intentionally target an exposed background
    # window and use the point authorized by the spoken displayed number.
    return isinstance(
        op,
        (
            OpKeyTap,
            OpText,
            OpMouseClick,
            OpMouseWheel,
            OpModifierDown,
            OpModifierUp,
            OpSetWindowState,
            OpSelectText,
            OpMoveCaretToText,
        ),
    )


def platform_effect_count(ops: tuple[ExecutionOp, ...]) -> int:
    return sum(_is_platform_affecting(op) for op in ops)


__all__ = [
    "EFFECT_AUTHORITY_ACQUIRE_SLICE_SECONDS",
    "EffectAuthority",
    "PoisonCause",
    "PoisonRecord",
]
