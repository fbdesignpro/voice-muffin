# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Persistent startup-duration history for the graphical splash screen."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from voice_muffin.core.file_replace import replace_file
from voice_muffin.core.quality_models import (
    QUALITY_MODEL_IDS,
    QualityModelId,
    normalize_quality_model_id,
)
from voice_muffin.core.user_data import user_data_dir

# Keep loading estimates responsive to recent changes in startup time.
STARTUP_HISTORY_LIMIT = 2
DEFAULT_STARTUP_TARGET_SECONDS = 5.0
_FILE_NAME = "startup-timings.json"
_SCHEMA = "voice-muffin.startup-timings.v2"


def default_startup_timing_path() -> Path:
    """Return the per-user location that survives application upgrades."""

    return user_data_dir() / _FILE_NAME


@dataclass(frozen=True)
class StartupTimingHistory:
    """The newest two successful startup durations, in seconds."""

    durations_seconds: tuple[float, ...] = ()

    @property
    def target_seconds(self) -> float:
        if not self.durations_seconds:
            return DEFAULT_STARTUP_TARGET_SECONDS
        return sum(self.durations_seconds) / len(self.durations_seconds)

    def record(self, duration_seconds: float) -> StartupTimingHistory:
        if (
            isinstance(duration_seconds, bool)
            or not isinstance(duration_seconds, int | float)
            or not math.isfinite(duration_seconds)
            or duration_seconds < 0
        ):
            raise ValueError("startup duration must be a finite non-negative number")
        return StartupTimingHistory(
            (*self.durations_seconds, duration_seconds)[-STARTUP_HISTORY_LIMIT:]
        )


@dataclass(frozen=True)
class StartupTimingStore:
    """Independent bounded timing histories for each supported quality model."""

    histories: tuple[tuple[QualityModelId, StartupTimingHistory], ...] = ()

    def history_for(self, model_id: QualityModelId) -> StartupTimingHistory:
        for candidate, history in self.histories:
            if candidate == model_id:
                return history
        return StartupTimingHistory()

    def record(
        self,
        model_id: QualityModelId,
        duration_seconds: float,
    ) -> StartupTimingStore:
        updated = {candidate: history for candidate, history in self.histories}
        updated[model_id] = self.history_for(model_id).record(duration_seconds)
        return StartupTimingStore(
            tuple(
                (candidate, updated[candidate])
                for candidate in QUALITY_MODEL_IDS
                if candidate in updated
            )
        )


def load_startup_timing_history(path: Path | None = None) -> StartupTimingStore:
    """Read per-model durations; malformed and legacy local state is ignored."""

    timing_path = path or default_startup_timing_path()
    try:
        payload = json.loads(timing_path.read_text(encoding="utf-8"))
        if payload.get("schema") != _SCHEMA:
            return StartupTimingStore()
        values = payload["models"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return StartupTimingStore()
    if not isinstance(values, dict):
        return StartupTimingStore()
    histories: list[tuple[QualityModelId, StartupTimingHistory]] = []
    for raw_model_id, raw_durations in values.items():
        try:
            model_id = normalize_quality_model_id(raw_model_id)
        except (TypeError, ValueError):
            continue
        if not isinstance(raw_durations, list):
            continue
        valid_durations: list[float] = []
        for value in raw_durations:
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            try:
                duration = float(value)
            except OverflowError:
                continue
            if math.isfinite(duration) and duration >= 0:
                valid_durations.append(duration)
        durations = tuple(valid_durations[-STARTUP_HISTORY_LIMIT:])
        histories.append((model_id, StartupTimingHistory(durations)))
    ordered = tuple(
        (model_id, next(history for candidate, history in histories if candidate == model_id))
        for model_id in QUALITY_MODEL_IDS
        if any(candidate == model_id for candidate, _history in histories)
    )
    return StartupTimingStore(ordered)


def save_startup_timing_history(
    history: StartupTimingStore,
    path: Path | None = None,
) -> None:
    """Persist the bounded history without allowing telemetry storage to block startup."""

    timing_path = path or default_startup_timing_path()
    temporary_path: Path | None = None
    try:
        timing_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": _SCHEMA,
            "models": {
                model_id: list(model_history.durations_seconds)
                for model_id, model_history in history.histories
            },
        }
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=timing_path.parent,
            prefix=f".{timing_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(payload, temporary, sort_keys=True)
            temporary.write("\n")
        replace_file(temporary_path, timing_path)
    except OSError:
        # Startup UX must remain available when user-local storage is unavailable.
        return
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


__all__ = [
    "DEFAULT_STARTUP_TARGET_SECONDS",
    "STARTUP_HISTORY_LIMIT",
    "StartupTimingHistory",
    "StartupTimingStore",
    "default_startup_timing_path",
    "load_startup_timing_history",
    "save_startup_timing_history",
]
