# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The Home usage-statistics table, drawn as one canvas instead of ~60 labels."""

from __future__ import annotations

from collections.abc import Hashable
from datetime import date
from typing import Any

from .plain_widgets import CanvasTable, CellStyle, TableCell, TableColumn, TableRow
from .theme import DIM, INK, ISLAND_PAD, SECTION_RULE, TABLE_BAND, TABLE_RULE
from .usage_stats import USAGE_CATEGORIES, UsageMeasure, UsageStats

PHYSICAL_NOTE_KEY = "physical_note"
# Statuses in which the physical-key row is working or about to be.
_PHYSICAL_HEALTHY = frozenset({"ready", "starting"})
# Part of the existing inset now sits outside the canvas, around the curved corners.
_EDGE = ISLAND_PAD - 8

_PERIODS = (("today", "Today", 2), ("month", "This month", 5), ("all_time", "All time", 8))
_AUDIO_ROWS = (
    ("total", "Total audio"),
    ("text", "Text"),
    ("command", "Commands"),
    ("false_start", "False starts"),
    ("awaken_check", "Awaken checks"),
)
_KEY_ROWS = (("voice_muffin_keys", "Keystrokes sent"), ("physical_keys", "Physical keys"))
_AVERAGE_COLUMN = 11
# Shares stay fixed as counters grow. Longer periods have room for more digits.
_RULE_COLUMN = TableColumn(weight=8, rule=True)
_AUDIO_COLUMN = TableColumn(weight=71, pad=(4, 4))
_COLUMNS = (
    TableColumn(weight=118, pad=(_EDGE, 2)),  # row titles
    _RULE_COLUMN,
    TableColumn(weight=54, pad=(4, 4)), _AUDIO_COLUMN,  # today
    _RULE_COLUMN,
    TableColumn(weight=63, pad=(4, 4)), _AUDIO_COLUMN,  # month
    _RULE_COLUMN,
    TableColumn(weight=76, pad=(4, 4)), _AUDIO_COLUMN,  # all time
    _RULE_COLUMN,
    # Leave room for both five-digit daily averages in the regular bold face.
    TableColumn(weight=174, pad=(2, _EDGE)),
)
# Body rows: a little air above and below, so the bands read as stripes.
_BODY_PADY = (3, 3)


def format_audio_duration(measure: UsageMeasure) -> str:
    """Format captured audio compactly while keeping short samples visible."""

    seconds = measure.audio_ms / 1000.0
    if seconds < 60:
        return f"{seconds:.1f} s"
    whole_seconds = round(seconds)
    hours, remainder = divmod(whole_seconds, 3600)
    minutes, remaining_seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m {remaining_seconds:02d}s"


def format_average_audio_duration(measure: UsageMeasure) -> str:
    if measure.count == 0:
        return "—"
    return format_audio_duration(UsageMeasure(audio_ms=measure.audio_ms / measure.count))


def usage_table_rows(*, physical_keys: bool) -> tuple[tuple[TableRow, ...], tuple[int, int]]:
    """Return the table rows and the first/last row spanned by vertical rules."""

    rows: list[TableRow] = [
        # The island's top padding, a row of its own so the vertical rules start below it.
        TableRow(height=0, pady=(_EDGE - 4, 0)),
        TableRow(
            (
                *(
                    TableCell(column, title, span=2, anchor="center", style="header")
                    for _period, title, column in _PERIODS
                ),
                TableCell(_AVERAGE_COLUMN, "All-time average", anchor="center", style="header"),
            ),
            pady=(0, 0),
        ),
        TableRow(
            (
                *(
                    TableCell(column + offset, text, anchor="center", style="muted")
                    for _period, _title, column in _PERIODS
                    for offset, text in ((0, "Count"), (1, "Audio"))
                ),
                TableCell(_AVERAGE_COLUMN, "Per utterance", anchor="center", style="muted"),
            ),
            pady=(0, 4),
        ),
        TableRow(rule=True, pady=(0, 0)),
    ]
    # Alternate body rows are banded; the total, first, reads in bold.
    for index, (category, title) in enumerate(_AUDIO_ROWS):
        style: CellStyle = "header" if category == "total" else "body"
        rows.append(TableRow(
            (
                TableCell(0, title, anchor="w", style=style),
                *(
                    TableCell(column + offset, "0", key=(category, period, metric), style=style)
                    for period, _title, column in _PERIODS
                    for offset, metric in ((0, "count"), (1, "audio"))
                ),
                TableCell(_AVERAGE_COLUMN, "0", key=(category, "all_time", "average"), style=style),
            ),
            pady=_BODY_PADY,
            band=index % 2 == 1,
        ))
    rows.append(TableRow(rule=True, pady=(0, 0)))
    key_rows = _KEY_ROWS if physical_keys else _KEY_ROWS[:1]
    for index, (category, title) in enumerate(key_rows):
        rows.append(TableRow(
            (
                TableCell(0, title, anchor="w", style="header"),
                # A keyboard total belongs to the whole period, spanning Count and Audio.
                *(
                    TableCell(column, "0", key=(category, period, "count"),
                              span=2, anchor="center", style="header")
                    for period, _title, column in _PERIODS
                ),
                TableCell(_AVERAGE_COLUMN, "", key=(category, "all_time", "average"),
                          anchor="center", style="header"),
            ),
            pady=_BODY_PADY,
            band=index % 2 == 1,
        ))
    rule_rows = (1, len(rows) - 1)
    rows.append(TableRow(
        (TableCell(0, "", key=PHYSICAL_NOTE_KEY, span=len(_COLUMNS), anchor="w"),),
        pady=(4, 0),
        key=PHYSICAL_NOTE_KEY,
        visible=False,
    ))
    # The island's bottom padding, under whichever row is last.
    rows.append(TableRow(height=0, pady=(_EDGE - 4, 0)))
    return tuple(rows), rule_rows


def usage_table_texts(
    stats: UsageStats, *, physical_status: str, physical_keys: bool,
) -> dict[Hashable, str]:
    """Map every updatable table cell to its text for ``stats``."""

    texts: dict[Hashable, str] = {}
    for category in ("total", *USAGE_CATEGORIES):
        for period_name, _title, _column in _PERIODS:
            period = getattr(stats, period_name)
            measure = period.total if category == "total" else getattr(period, category)
            texts[(category, period_name, "count")] = f"{measure.count:,}"
            texts[(category, period_name, "audio")] = format_audio_duration(measure)
        all_time = (
            stats.all_time.total if category == "total" else getattr(stats.all_time, category)
        )
        texts[(category, "all_time", "average")] = format_average_audio_duration(all_time)
    today = date.fromisoformat(stats.today_date)
    for category, _title in _KEY_ROWS if physical_keys else _KEY_ROWS[:1]:
        usage = getattr(stats, category)
        for period_name, _title, _column in _PERIODS:
            texts[(category, period_name, "count")] = f"{usage.count(period_name, today):,}"
        texts[(category, "all_time", "average")] = (
            f"{usage.daily_average(weekend=False):,.0f}/day weekdays\n"
            f"{usage.daily_average(weekend=True):,.0f}/day weekends"
        )
    texts[PHYSICAL_NOTE_KEY] = f"Physical key monitoring unavailable: {physical_status}"
    return texts


class UsageStatsTable(CanvasTable):
    """Home statistics: audio usage by category, then keyboard counts."""

    def __init__(self, master: Any, *, physical_keys: bool) -> None:
        rows, rule_rows = usage_table_rows(physical_keys=physical_keys)
        super().__init__(master, columns=_COLUMNS, rows=rows, vertical_rule_rows=rule_rows,
                         rule_width=1, rule_inset=0, text_color=INK, muted_color=DIM,
                         rule_color=TABLE_RULE, band_color=TABLE_BAND,
                         horizontal_rule_width=1.5, horizontal_rule_color=SECTION_RULE)
        self._physical_keys = physical_keys

    def render(self, stats: UsageStats, *, physical_status: str) -> None:
        self.set_texts(usage_table_texts(
            stats, physical_status=physical_status, physical_keys=self._physical_keys,
        ))
        self.set_row_visible(
            PHYSICAL_NOTE_KEY,
            self._physical_keys and physical_status not in _PHYSICAL_HEALTHY,
        )


__all__ = [
    "PHYSICAL_NOTE_KEY",
    "UsageStatsTable",
    "format_audio_duration",
    "format_average_audio_duration",
    "usage_table_rows",
    "usage_table_texts",
]
