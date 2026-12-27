# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from unittest.mock import Mock

import pytest

from tests.test_file_replace import held_open, windows_only
from voice_muffin.commands.model import MicState
from voice_muffin.context.model import ContextConsistency
from voice_muffin.gui.preferences import GuiPreferences
from voice_muffin.gui.presenter import Presenter
from voice_muffin.gui.shell import VoiceMuffinShell
from voice_muffin.gui.usage_stats import KeyUsage, UsageMeasure, UsageStats, UsageStatsRecorder
from voice_muffin.gui.usage_table import (
    PHYSICAL_NOTE_KEY,
    format_audio_duration,
    format_average_audio_duration,
    usage_table_rows,
    usage_table_texts,
)
from voice_muffin.runtime.events import (
    CommandMatched,
    CommandProgramResolved,
    CommandProgramStepSelected,
    ContextCaptured,
    MicChangeOrigin,
    MicStateChanged,
    RecognitionArbitrated,
    RuntimeEvent,
    UtteranceOutcome,
    UtteranceRecognized,
)


def _recognized(
    utterance_id: str,
    text: str,
    audio_ms: float,
    *,
    source: str = "general",
    status: str = "success",
) -> UtteranceRecognized:
    return UtteranceRecognized(
        utterance_id,
        text,
        1.0,
        source=source,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        audio_duration_ms=audio_ms,
    )


def _outcome(utterance_id: str, text: str) -> UtteranceOutcome:
    return UtteranceOutcome(utterance_id, text, "success", "snapshot")


def _captured(utterance_id: str, mic_state: MicState) -> ContextCaptured:
    return ContextCaptured(
        utterance_id=utterance_id,
        source="disabled",
        snapshot_id="snapshot",
        requested_groups=frozenset(),
        obtained_groups=frozenset(),
        capture_duration_ms=0.0,
        barrier_wait_ms=0.0,
        environment_generation=0,
        voice_muffin_state_epoch=0,
        consistency=ContextConsistency(),
        mic_state=mic_state,
    )


def test_recorder_classifies_exclusive_rows_and_uses_one_multisource_span(tmp_path) -> None:
    stats_path = tmp_path / "usage.json"
    current_day = date(2026, 8, 19)
    recorder = UsageStatsRecorder.load(stats_path, today=lambda: current_day)

    assert recorder.observe(_recognized("command", "press enter", 900.0)) is None
    assert (
        recorder.observe(
            _recognized("command", "press enter", 1_100.0, source="command_bias")
        )
        is None
    )
    assert (
        recorder.observe(CommandMatched("command", "press.enter", {}, ())) is None
    )
    recorder.observe(_outcome("command", "press enter"))

    recorder.observe(_recognized("text", "hello world", 2_400.0))
    recorder.observe(_outcome("text", "hello world"))

    recorder.observe(_recognized("empty", "", 650.0, status="no_text"))
    stats = recorder.observe(_outcome("empty", ""))

    assert stats is not None
    assert stats.today == stats.all_time
    assert stats.month == stats.all_time
    assert stats.today.command.count == 1
    assert stats.today.command.audio_ms == 1_100.0
    assert stats.today.text.count == 1
    assert stats.today.text.audio_ms == 2_400.0
    assert stats.today.false_start.count == 1
    assert stats.today.false_start.audio_ms == 650.0
    assert stats.today.total.count == 3
    assert stats.today.total.audio_ms == 4_150.0
    assert UsageStatsRecorder.load(stats_path, today=lambda: current_day).stats == stats


@pytest.mark.parametrize("origin", ["gui", "hotkey", "api"])
def test_external_sleep_counts_text_and_false_starts_only_as_awaken_checks(
    tmp_path, origin: MicChangeOrigin,
) -> None:
    recorder = UsageStatsRecorder.load(tmp_path / "usage.json")

    assert recorder.observe(MicStateChanged("awake", "asleep", "", origin)) is None
    assert recorder.stats.all_time.total == UsageMeasure()
    for utterance_id, text, status, audio_ms in (
        ("text", "background conversation", "success", 800.0),
        ("empty", "", "no_text", 500.0),
        ("silence", "", "no_speech", 200.0),
        ("failed", "", "error", 100.0),
    ):
        recorder.observe(_recognized(utterance_id, text, audio_ms, status=status))
        recorder.observe(_outcome(utterance_id, text))

    stats = recorder.stats
    assert stats.today == stats.month == stats.all_time
    assert stats.today.awaken_check == UsageMeasure(4, 1_600.0)
    assert stats.today.total == stats.today.awaken_check
    assert stats.today.command == stats.today.text == stats.today.false_start == UsageMeasure()


@pytest.mark.parametrize("command_evidence", [
    CommandMatched("check", "meta.wake", {}, ()),
    RecognitionArbitrated("check", "selected", "general", "selected", 1,
                          selected_shape="closed"),
    RecognitionArbitrated("check", "selected", "general", "selected", 1,
                          selected_shape="open_window"),
    CommandProgramResolved(
        "check", "candidate", "general", "selected", "selected", step_count=1,
        steps=(CommandProgramStepSelected(0, "meta.wake", 0, 3, "low", None),),
    ),
])
def test_sleep_classification_overrides_command_evidence_and_counts_audio_once(
    tmp_path, command_evidence: RuntimeEvent,
) -> None:
    recorder = UsageStatsRecorder.load(tmp_path / "usage.json")
    recorder.observe(_captured("check", "asleep"))
    recorder.observe(_recognized("check", "listen to me", 700.0))
    recorder.observe(_recognized("check", "listen to me", 900.0, source="command_bias"))
    recorder.observe(command_evidence)

    stats = recorder.observe(_outcome("check", "listen to me"))

    assert stats is not None
    assert stats.today.awaken_check == UsageMeasure(1, 900.0)
    assert stats.today.total == stats.today.awaken_check


def test_voice_transitions_classify_using_the_state_before_the_command(tmp_path) -> None:
    recorder = UsageStatsRecorder.load(tmp_path / "usage.json")
    recorder.observe(_captured("sleep", "awake"))
    recorder.observe(_recognized("sleep", "go to sleep", 600.0))
    recorder.observe(CommandMatched("sleep", "meta.sleep", {}, ()))
    recorder.observe(MicStateChanged("awake", "asleep", "sleep"))
    recorder.observe(_outcome("sleep", "go to sleep"))

    recorder.observe(_captured("wake", "asleep"))
    recorder.observe(_recognized("wake", "listen to me", 800.0))
    recorder.observe(CommandMatched("wake", "meta.wake", {}, ()))
    recorder.observe(MicStateChanged("asleep", "awake", "wake"))
    recorder.observe(_outcome("wake", "listen to me"))

    recorder.observe(_recognized("text", "hello world", 500.0))
    recorder.observe(_outcome("text", "hello world"))
    recorder.observe(_recognized("empty", "", 100.0, status="no_text"))
    stats = recorder.observe(_outcome("empty", ""))

    assert stats is not None
    assert stats.today.command == UsageMeasure(1, 600.0)
    assert stats.today.awaken_check == UsageMeasure(1, 800.0)
    assert stats.today.text == UsageMeasure(1, 500.0)
    assert stats.today.false_start == UsageMeasure(1, 100.0)
    assert stats.today.total == UsageMeasure(4, 2_000.0)


@pytest.mark.parametrize("mic_state", ["awake", "asleep"])
def test_context_resynchronizes_initial_and_restarted_session_state(
    tmp_path, mic_state: MicState,
) -> None:
    recorder = UsageStatsRecorder.load(tmp_path / "usage.json")
    if mic_state == "awake":
        # A replacement runtime starts awake even if the stopped one was asleep.
        recorder.observe(MicStateChanged("awake", "asleep", "", "gui"))
    recorder.observe(_captured("first", mic_state))
    recorder.observe(_recognized("first", "hello", 700.0))
    # A later toggle cannot change the state captured for an in-flight utterance.
    new_state: MicState = "awake" if mic_state == "asleep" else "asleep"
    recorder.observe(MicStateChanged(mic_state, new_state, "", "hotkey"))

    stats = recorder.observe(_outcome("first", "hello"))

    assert stats is not None
    category = "awaken_check" if mic_state == "asleep" else "text"
    assert getattr(stats.today, category) == UsageMeasure(1, 700.0)
    assert stats.today.total == getattr(stats.today, category)


def test_recorder_rolls_today_forward_without_losing_all_time(tmp_path) -> None:
    stats_path = tmp_path / "usage.json"
    day = [date(2026, 8, 19)]
    recorder = UsageStatsRecorder(UsageStats.empty(day[0]), path=stats_path, today=lambda: day[0])
    recorder.observe(_recognized("first", "hello", 500.0))
    recorder.observe(_outcome("first", "hello"))

    day[0] = date(2026, 8, 20)
    assert recorder.stats.today.total.count == 0
    assert recorder.stats.month.text.count == 1
    assert recorder.stats.all_time.text.count == 1

    recorder.observe(_recognized("second", "", 250.0, status="no_speech"))
    stats = recorder.observe(_outcome("second", ""))

    assert stats is not None
    assert stats.today_date == "2026-08-20"
    assert stats.today.false_start.count == 1
    assert stats.month.total.count == 2
    assert stats.all_time.total.count == 2


@windows_only
def test_statistics_are_saved_while_another_process_holds_the_file_open(tmp_path) -> None:
    # The save swallows OSError, so a refused replace silently dropped the row.
    stats_path = tmp_path / "usage.json"
    today = date(2026, 8, 19)
    recorder = UsageStatsRecorder(UsageStats.empty(today), path=stats_path, today=lambda: today)
    recorder.observe(_recognized("first", "hello", 500.0))
    recorder.observe(_outcome("first", "hello"))

    with held_open(stats_path):
        recorder.observe(_recognized("second", "world", 250.0))
        recorder.observe(_outcome("second", "world"))

    reloaded = UsageStatsRecorder.load(stats_path, today=lambda: today)
    assert reloaded.stats.all_time.total.count == 2
    assert [item.name for item in tmp_path.iterdir()] == [stats_path.name]


def test_recorder_rolls_month_forward_at_calendar_boundary(tmp_path) -> None:
    stats_path = tmp_path / "usage.json"
    day = [date(2026, 8, 31)]
    recorder = UsageStatsRecorder.load(stats_path, today=lambda: day[0])
    recorder.observe(_recognized("august", "hello", 500.0))
    recorder.observe(_outcome("august", "hello"))

    day[0] = date(2026, 9, 1)
    assert recorder.stats.today.total.count == 0
    assert recorder.stats.month.total.count == 0
    assert recorder.stats.all_time.text.count == 1

    recorder.observe(_recognized("september", "world", 250.0))
    stats = recorder.observe(_outcome("september", "world"))

    assert stats is not None
    assert stats.month.total.count == 1
    assert stats.month.text.audio_ms == 250.0
    assert stats.all_time.total.count == 2


def test_closed_arbitration_counts_show_and_other_special_routes_as_commands(
    tmp_path,
) -> None:
    recorder = UsageStatsRecorder.load(
        tmp_path / "usage.json",
        today=lambda: date(2026, 8, 19),
    )
    recorder.observe(_recognized("show", "three", 700.0, source="show_number"))
    recorder.observe(
        RecognitionArbitrated(
            "show",
            "selected",
            "show_number",
            "show_number_selected",
            1,
            selected_shape="closed",
        )
    )

    stats = recorder.observe(_outcome("show", "three"))

    assert stats is not None
    assert stats.today.command.count == 1
    assert stats.today.text.count == 0


def test_awaken_checks_roll_over_and_persist_with_other_categories(tmp_path) -> None:
    path = tmp_path / "usage.json"
    day = [date(2026, 8, 30)]
    recorder = UsageStatsRecorder.load(path, today=lambda: day[0])
    recorder.observe(MicStateChanged("awake", "asleep", "", "gui"))
    for utterance_id, current_day in (
        ("first", date(2026, 8, 30)),
        ("next-day", date(2026, 8, 31)),
        ("next-month", date(2026, 9, 1)),
    ):
        day[0] = current_day
        recorder.observe(_recognized(utterance_id, "", 250.0, status="no_text"))
        recorder.observe(_outcome(utterance_id, ""))
        stats = recorder.stats
        assert stats.today.awaken_check == UsageMeasure(1, 250.0)
        assert stats.month.awaken_check == (
            UsageMeasure(2, 500.0) if utterance_id == "next-day" else UsageMeasure(1, 250.0)
        )
        assert UsageStatsRecorder.load(path, today=lambda: day[0]).stats == stats

    assert recorder.stats.all_time.awaken_check == UsageMeasure(3, 750.0)
    assert recorder.stats.all_time.total == UsageMeasure(3, 750.0)


@pytest.mark.parametrize("version", [1, 2])
def test_older_statistics_keep_their_totals_when_awaken_checks_are_added(
    tmp_path, version: int,
) -> None:
    path = tmp_path / "usage.json"
    day = date(2026, 8, 28)
    legacy_period = {
        category: {"count": count, "audio_ms": count * 500.0}
        for count, category in enumerate(("command", "text", "false_start"), start=1)
    }
    payload = {
        "version": version,
        "today_date": day.isoformat(),
        "today": legacy_period,
        "all_time": legacy_period,
    }
    if version == 2:
        payload.update({"month_date": "2026-08", "month": legacy_period})
    path.write_text(json.dumps(payload), encoding="utf-8")

    recorder = UsageStatsRecorder.load(path, today=lambda: day)

    assert recorder.stats.today == recorder.stats.month == recorder.stats.all_time
    assert recorder.stats.today.command == UsageMeasure(1, 500.0)
    assert recorder.stats.today.text == UsageMeasure(2, 1_000.0)
    assert recorder.stats.today.false_start == UsageMeasure(3, 1_500.0)
    assert recorder.stats.today.awaken_check == UsageMeasure()
    assert recorder.stats.today.total == UsageMeasure(6, 3_000.0)

    recorder.observe(_captured("check", "asleep"))
    recorder.observe(_recognized("check", "", 250.0, status="no_text"))
    stats = recorder.observe(_outcome("check", ""))

    assert stats is not None
    assert stats.today.total == UsageMeasure(7, 3_250.0)
    assert stats.today.awaken_check == UsageMeasure(1, 250.0)
    assert UsageStatsRecorder.load(path, today=lambda: day).stats == stats
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["version"] == 4
    assert all(
        saved[period]["awaken_check"] == {"count": 1, "audio_ms": 250.0}
        for period in ("today", "month", "all_time")
    )


def test_malformed_persistence_is_ignored(tmp_path) -> None:
    stats_path = tmp_path / "usage.json"
    stats_path.write_text('{"today_date": "not-a-date"}', encoding="utf-8")

    stats = UsageStatsRecorder.load(
        stats_path,
        today=lambda: date(2026, 8, 19),
    ).stats

    assert stats == UsageStats.empty(date(2026, 8, 19))


@pytest.mark.parametrize(
    ("audio_ms", "expected"),
    [(0, "0.0 s"), (200, "0.2 s"), (1_400, "1.4 s"), (1_600, "1.6 s"),
     (59_900, "59.9 s"), (90_000, "1m 30s"), (3_660_000, "1h 01m")],
)
def test_audio_duration_retains_its_format(audio_ms: float, expected: str) -> None:
    assert format_audio_duration(UsageMeasure(audio_ms=audio_ms)) == expected


def test_average_audio_duration_is_per_utterance() -> None:
    assert format_average_audio_duration(UsageMeasure()) == "—"
    assert format_average_audio_duration(UsageMeasure(4, 10_000.0)) == "2.5 s"


def _awaken_and_key_stats() -> UsageStats:
    stats = UsageStats.empty(date(2026, 7, 31))
    stats = stats.add("awaken_check", 500.0, today=date(2026, 7, 31))
    stats = stats.add("awaken_check", 1_000.0, today=date(2026, 8, 27))
    stats = stats.add("awaken_check", 3_000.0, today=date(2026, 8, 28))
    return replace(stats, voice_muffin_keys=KeyUsage({
        "2026-08-27": 10, "2026-08-28": 20, "2026-08-29": 6,
    }), physical_keys=KeyUsage({"2026-08-28": 42}))


def test_usage_table_texts_cover_awaken_checks_totals_and_key_rows() -> None:
    texts = usage_table_texts(
        _awaken_and_key_stats(), physical_status="hook_failed", physical_keys=True,
    )

    for period, expected_count, expected_audio in (
        ("today", "1", "3.0 s"),
        ("month", "2", "4.0 s"),
        ("all_time", "3", "4.5 s"),
    ):
        for category in ("awaken_check", "total"):
            assert texts[(category, period, "count")] == expected_count
            assert texts[(category, period, "audio")] == expected_audio
    assert texts[("awaken_check", "all_time", "average")] == "1.5 s"
    for category, today, month, total, average in (
        ("voice_muffin_keys", "20", "36", "36", "15/day weekdays\n6/day weekends"),
        ("physical_keys", "42", "42", "42", "42/day weekdays\n0/day weekends"),
    ):
        assert texts[(category, "today", "count")] == today
        assert texts[(category, "month", "count")] == month
        assert texts[(category, "all_time", "count")] == total
        assert texts[(category, "all_time", "average")] == average
    assert texts[PHYSICAL_NOTE_KEY] == "Physical key monitoring unavailable: hook_failed"


@pytest.mark.parametrize("physical_keys", [False, True])
def test_keyboard_rows_show_counts_averages_and_the_sent_keystrokes_label(physical_keys: bool) -> None:
    rows, _ = usage_table_rows(physical_keys=physical_keys)
    keyboard_rows = {
        row.cells[0].text: row
        for row in rows
        if row.cells and row.cells[0].text in {"Keystrokes sent", "Physical keys"}
    }
    assert set(keyboard_rows) == (
        {"Keystrokes sent", "Physical keys"} if physical_keys else {"Keystrokes sent"}
    )
    # Each period has one keyboard total across both of its audio metrics.
    audio_columns = {
        cell.key[1:]: cell.column for row in rows for cell in row.cells
        if isinstance(cell.key, tuple) and cell.key[0] == "total"
    }
    for row in keyboard_rows.values():
        assert len(row.cells) == 5
        for cell, period in zip(row.cells[1:4], ("today", "month", "all_time"), strict=True):
            assert cell.key[1:] == (period, "count")
            assert cell.column == audio_columns[period, "count"]
            assert cell.column + cell.span - 1 == audio_columns[period, "audio"]
            assert cell.anchor == "center"
        assert row.cells[-1].key[-1] == "average"
        assert row.cells[-1].anchor == "center"


def test_fractional_key_averages_display_without_decimal_places() -> None:
    usage = KeyUsage({
        "2026-08-27": 10_000,
        "2026-08-28": 10_001,
        "2026-08-29": 3,
        "2026-08-30": 4,
    })
    stats = replace(_awaken_and_key_stats(), voice_muffin_keys=usage, physical_keys=usage)
    texts = usage_table_texts(stats, physical_status="ready", physical_keys=True)
    assert usage.daily_average(weekend=False) == 10_000.5
    assert usage.daily_average(weekend=True) == 3.5
    for category in ("voice_muffin_keys", "physical_keys"):
        assert texts[(category, "all_time", "average")] == "10,000/day weekdays\n4/day weekends"
        # Thousands are grouped in counts too, so long columns read at a glance.
        assert texts[(category, "all_time", "count")] == "20,008"


def test_usage_table_texts_omit_physical_keys_while_gated_off() -> None:
    texts = usage_table_texts(
        _awaken_and_key_stats(), physical_status="starting", physical_keys=False,
    )

    assert texts[("voice_muffin_keys", "today", "count")] == "20"
    assert not any(isinstance(key, tuple) and key[0] == "physical_keys" for key in texts)


@pytest.mark.parametrize("physical_enabled", [False, True])
def test_home_builds_one_stats_table_and_renders_current_stats_through_it(
    monkeypatch, physical_enabled: bool,
) -> None:
    # Exercise the real Home builder and renderer without opening a Tk window.
    monkeypatch.setattr("voice_muffin.gui.shell.PHYSICAL_KEY_STATS_ENABLED", physical_enabled)

    def make_widget(*_args: object, **_options: object) -> Mock:
        return Mock()

    for name in (
        "CTkFrame",
        "CTkButton",
        "CTkCheckBox",
        "CTkLabel",
        "CTkFont",
    ):
        monkeypatch.setattr(f"voice_muffin.gui.shell.ctk.{name}", make_widget)
    for name in (
        "LayoutOptionMenu", "MicrophoneCard", "PlainLabel", "PillButton", "StatusDiagram",
        "Card", "CardHeading", "follow_width",
    ):
        monkeypatch.setattr(f"voice_muffin.gui.shell.{name}", make_widget)
    table_class = Mock()
    monkeypatch.setattr("voice_muffin.gui.shell.UsageStatsTable", table_class)
    shell = object.__new__(VoiceMuffinShell)
    shell._preferences = GuiPreferences()
    shell._show_home_diagnostics = False
    shell._home_page = Mock()
    shell._applied_options = {}
    shell._presenter = Presenter()
    stats = _awaken_and_key_stats()
    shell._presenter.state.usage_stats = stats

    shell._build_home_page()
    shell._render_usage_stats()

    table_class.assert_called_once()
    assert table_class.call_args.kwargs == {"physical_keys": physical_enabled}
    table_class.return_value.render.assert_called_once_with(
        stats, physical_status=shell._presenter.state.physical_key_status,
    )
