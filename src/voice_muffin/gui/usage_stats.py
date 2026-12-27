# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Persistent local audio-usage statistics for the graphical home page."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Literal, TypeAlias, cast

from voice_muffin.commands.model import MicState
from voice_muffin.core.file_replace import replace_file
from voice_muffin.core.user_data import user_data_dir
from voice_muffin.runtime.events import (
    CommandMatched,
    CommandProgramResolved,
    ContextCaptured,
    MicStateChanged,
    RecognitionArbitrated,
    RuntimeEvent,
    UtteranceOutcome,
    UtteranceRecognized,
)

UsageCategory: TypeAlias = Literal["command", "text", "false_start", "awaken_check"]
USAGE_CATEGORIES: tuple[UsageCategory, ...] = (
    "command",
    "text",
    "false_start",
    "awaken_check",
)
_FILE_NAME = "usage-stats.json"
KeySource: TypeAlias = Literal["voice_muffin", "physical"]


@dataclass(frozen=True)
class KeyUsage:
    """Daily key-down counts, independent of utterance and audio statistics."""

    by_day: dict[str, int] = field(default_factory=dict)

    def add(self, day: date, count: int) -> KeyUsage:
        if type(count) is not int or count < 0:
            raise ValueError("key count must be a non-negative integer")
        if count == 0:
            return self
        key = day.isoformat()
        return KeyUsage({**self.by_day, key: self.by_day.get(key, 0) + count})

    def count(self, period: str, today: date) -> int:
        prefix = today.isoformat() if period == "today" else _month_key(today)
        return sum(
            count for day, count in self.by_day.items()
            if period == "all_time" or day.startswith(prefix)
        )

    def daily_average(self, *, weekend: bool) -> float:
        counts = [
            count for day, count in self.by_day.items()
            if count > 0 and (date.fromisoformat(day).weekday() >= 5) == weekend
        ]
        return sum(counts) / len(counts) if counts else 0.0


def default_usage_stats_path() -> Path:
    """Return the per-user statistics path that survives application upgrades."""

    return user_data_dir() / _FILE_NAME


@dataclass(frozen=True)
class UsageMeasure:
    """The number and captured audio duration for one usage category."""

    count: int = 0
    audio_ms: float = 0.0

    def add(self, audio_ms: float) -> UsageMeasure:
        if audio_ms < 0:
            raise ValueError("usage audio duration must not be negative")
        return UsageMeasure(self.count + 1, self.audio_ms + audio_ms)


@dataclass(frozen=True)
class UsagePeriod:
    """Mutually exclusive command, text, false-start, and awaken-check totals."""

    command: UsageMeasure = field(default_factory=UsageMeasure)
    text: UsageMeasure = field(default_factory=UsageMeasure)
    false_start: UsageMeasure = field(default_factory=UsageMeasure)
    awaken_check: UsageMeasure = field(default_factory=UsageMeasure)

    @property
    def total(self) -> UsageMeasure:
        measures = tuple(getattr(self, category) for category in USAGE_CATEGORIES)
        return UsageMeasure(
            sum(measure.count for measure in measures),
            sum(measure.audio_ms for measure in measures),
        )

    def add(self, category: UsageCategory, audio_ms: float) -> UsagePeriod:
        values = {name: getattr(self, name) for name in USAGE_CATEGORIES}
        values[category] = values[category].add(audio_ms)
        return UsagePeriod(**values)


@dataclass(frozen=True)
class UsageStats:
    """Cumulative totals plus the current local day and calendar month."""

    today_date: str
    today: UsagePeriod = field(default_factory=UsagePeriod)
    all_time: UsagePeriod = field(default_factory=UsagePeriod)
    month: UsagePeriod = field(default_factory=UsagePeriod)
    month_date: str = ""
    voice_muffin_keys: KeyUsage = field(default_factory=KeyUsage)
    physical_keys: KeyUsage = field(default_factory=KeyUsage)

    @classmethod
    def empty(cls, today: date) -> UsageStats:
        return cls(today.isoformat(), month_date=_month_key(today))

    def rolled_to(self, today: date) -> UsageStats:
        day = today.isoformat()
        month_date = _month_key(today)
        if self.today_date == day and self.month_date == month_date:
            return self
        # Older files have no month key; only today's data can be safely
        # migrated into the new month total without inventing past history.
        month = (
            self.month
            if self.month_date == month_date
            else self.today
            if not self.month_date and self.today_date == day
            else UsagePeriod()
        )
        return replace(self,
            today_date=day,
            today=self.today if self.today_date == day else UsagePeriod(),
            all_time=self.all_time,
            month=month,
            month_date=month_date,
        )

    def add(
        self,
        category: UsageCategory,
        audio_ms: float,
        *,
        today: date,
    ) -> UsageStats:
        current = self.rolled_to(today)
        return replace(current,
            today_date=current.today_date,
            today=current.today.add(category, audio_ms),
            all_time=current.all_time.add(category, audio_ms),
            month=current.month.add(category, audio_ms),
            month_date=current.month_date,
        )


@dataclass
class _PendingUtterance:
    audio_ms: float = 0.0
    recognized_text: bool = False
    command: bool = False
    mic_state: MicState = "awake"


class UsageStatsRecorder:
    """Build and persist one statistics row when an utterance becomes terminal."""

    def __init__(
        self,
        stats: UsageStats,
        *,
        path: Path | None = None,
        today: Callable[[], date] = date.today,
        defer_saves: bool = False,
    ) -> None:
        self._stats = stats.rolled_to(today())
        self._path = path or default_usage_stats_path()
        self._today = today
        self._pending: dict[str, _PendingUtterance] = {}
        self._mic_state: MicState = "awake"
        self._lock = threading.Lock()
        self._save_lock = threading.Lock()
        self._revision = 0
        self._saved_revision = 0
        self._defer_saves = defer_saves

    def record_keys(self, source: KeySource, count: int, *, day: date | None = None) -> None:
        """Update memory only: input submission must never wait for a disk write."""
        if count == 0:
            return
        with self._lock:
            if source == "voice_muffin":
                self._stats = replace(self._stats, voice_muffin_keys=(
                    self._stats.voice_muffin_keys.add(day or self._today(), count)
                ))
            else:
                self._stats = replace(self._stats, physical_keys=(
                    self._stats.physical_keys.add(day or self._today(), count)
                ))
            self._revision += 1

    def record_voice_muffin_keys(self, count: int) -> None:
        self.record_keys("voice_muffin", count)

    def flush(self) -> bool:
        """Serialize snapshots without holding the input update lock during I/O."""
        with self._save_lock:
            with self._lock:
                revision = self._revision
                if revision == self._saved_revision:
                    return True
                stats = self._stats
            if _save_usage_stats(stats, self._path):
                with self._lock:
                    self._saved_revision = revision
                return True
            return False

    @classmethod
    def load(
        cls,
        path: Path | None = None,
        *,
        today: Callable[[], date] = date.today,
        defer_saves: bool = False,
    ) -> UsageStatsRecorder:
        stats_path = path or default_usage_stats_path()
        return cls(
            _load_usage_stats(stats_path, today()), path=stats_path, today=today,
            defer_saves=defer_saves,
        )

    @property
    def stats(self) -> UsageStats:
        with self._lock:
            self._stats = self._stats.rolled_to(self._today())
            return self._stats

    def observe(self, event: RuntimeEvent) -> UsageStats | None:
        """Consume runtime evidence and return changed totals at terminal outcome."""

        utterance_id = getattr(event, "utterance_id", "")
        with self._lock:
            if isinstance(event, MicStateChanged):
                if utterance_id:
                    # Voice transitions precede the outcome; retain the old state
                    # for that utterance and apply the new state only to later ones.
                    self._pending.setdefault(
                        utterance_id, _PendingUtterance(mic_state=event.old_state)
                    )
                self._mic_state = event.new_state
                return None
            if not utterance_id:
                return None
            pending = self._pending.setdefault(
                utterance_id, _PendingUtterance(mic_state=self._mic_state)
            )
            if isinstance(event, ContextCaptured):
                # The snapshot is authoritative, including a new session whose
                # initial state differs from the previous session's final state.
                pending.mic_state = event.mic_state
                self._mic_state = event.mic_state
                return None
            if isinstance(event, UtteranceRecognized):
                # Multi-source recognition reports the same captured span per source.
                pending.audio_ms = max(pending.audio_ms, event.audio_duration_ms)
                pending.recognized_text |= event.status == "success" and bool(
                    event.text.strip()
                )
                return None
            if isinstance(event, CommandMatched):
                pending.command = True
                return None
            if isinstance(event, RecognitionArbitrated):
                pending.command |= event.selected_shape in {"closed", "open_window"}
                return None
            if isinstance(event, CommandProgramResolved):
                pending.command |= event.status == "selected" and bool(event.steps)
                return None
            if not isinstance(event, UtteranceOutcome):
                return None

            # A non-empty terminal transcript is useful fallback evidence for
            # single-source and synthetic sessions that omit recognition detail.
            has_text = pending.recognized_text or bool(event.text.strip())
            category: UsageCategory = (
                "awaken_check"
                if pending.mic_state == "asleep"
                else "command"
                if pending.command
                else "text"
                if has_text
                else "false_start"
            )
            self._stats = self._stats.add(
                category,
                max(0.0, pending.audio_ms),
                today=self._today(),
            )
            self._pending.pop(utterance_id, None)
            self._revision += 1
            stats = self._stats
        if not self._defer_saves:
            self.flush()
        return stats


def _load_usage_stats(path: Path, today: date) -> UsageStats:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        stats = UsageStats(
            today_date=_valid_date(payload["today_date"]),
            today=_period_from_json(payload["today"]),
            all_time=_period_from_json(payload["all_time"]),
            month=(
                _period_from_json(payload["month"])
                if "month" in payload
                else UsagePeriod()
            ),
            month_date=(
                _valid_month(payload["month_date"])
                if "month_date" in payload
                else ""
            ),
            # New keyboard history starts empty; existing audio totals stay intact.
            voice_muffin_keys=_keys_from_json(payload.get("voice_muffin_keys", {})),
            physical_keys=_keys_from_json(payload.get("physical_keys", {})),
        )
    except (OSError, ValueError, KeyError, TypeError):
        return UsageStats.empty(today)
    return stats.rolled_to(today)


def _valid_date(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("statistics date must be text")
    date.fromisoformat(value)
    return value


def _month_key(value: date) -> str:
    return value.strftime("%Y-%m")


def _valid_month(value: object) -> str:
    if not isinstance(value, str) or len(value) != 7 or value[4] != "-":
        raise TypeError("statistics month must be text")
    date.fromisoformat(f"{value}-01")
    return value


def _period_from_json(value: object) -> UsagePeriod:
    if not isinstance(value, dict):
        raise TypeError("statistics period must be an object")
    measures: dict[str, UsageMeasure] = {}
    for category in USAGE_CATEGORIES:
        # Older files cannot distinguish sleep checks from normal usage; keep
        # their existing totals and start only the new category at zero.
        if category == "awaken_check" and category not in value:
            measures[category] = UsageMeasure()
            continue
        raw = value[category]
        if not isinstance(raw, dict):
            raise TypeError("statistics measure must be an object")
        count = raw["count"]
        audio_ms = raw["audio_ms"]
        if (
            not isinstance(count, int)
            or isinstance(count, bool)
            or count < 0
            or not isinstance(audio_ms, (int, float))
            or isinstance(audio_ms, bool)
            or audio_ms < 0
        ):
            raise ValueError("statistics measures must be non-negative numbers")
        measures[category] = UsageMeasure(count, float(audio_ms))
    return UsagePeriod(**cast(dict[UsageCategory, UsageMeasure], measures))


def _keys_from_json(value: object) -> KeyUsage:
    if not isinstance(value, dict):
        raise TypeError("keyboard statistics must be an object")
    counts: dict[str, int] = {}
    for day, count in value.items():
        key = _valid_date(day)
        if type(count) is not int or count < 0:
            raise ValueError("key count must be a non-negative integer")
        counts[key] = count
    return KeyUsage(counts)


def _save_usage_stats(stats: UsageStats, path: Path) -> bool:
    def period_payload(period: UsagePeriod) -> dict[str, dict[str, float | int]]:
        return {
            category: {
                "count": getattr(period, category).count,
                "audio_ms": getattr(period, category).audio_ms,
            }
            for category in USAGE_CATEGORIES
        }

    payload = {
        "version": 4,
        "today_date": stats.today_date,
        "today": period_payload(stats.today),
        "month_date": stats.month_date,
        "month": period_payload(stats.month),
        "all_time": period_payload(stats.all_time),
        "voice_muffin_keys": stats.voice_muffin_keys.by_day,
        "physical_keys": stats.physical_keys.by_day,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(".tmp")
        temporary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        replace_file(temporary_path, path)
    except OSError:
        # Usage reporting must never interrupt recognition or event forwarding.
        return False
    return True


__all__ = [
    "USAGE_CATEGORIES",
    "UsageCategory",
    "UsageMeasure",
    "UsagePeriod",
    "UsageStats",
    "UsageStatsRecorder",
    "default_usage_stats_path",
]
