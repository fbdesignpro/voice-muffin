# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json

from tests.test_file_replace import held_open, windows_only
from voice_muffin.gui.startup_timing import (
    DEFAULT_STARTUP_TARGET_SECONDS,
    StartupTimingHistory,
    StartupTimingStore,
    load_startup_timing_history,
    save_startup_timing_history,
)


def test_empty_history_uses_a_stable_default_target() -> None:
    assert StartupTimingHistory().target_seconds == DEFAULT_STARTUP_TARGET_SECONDS


def test_history_keeps_only_the_last_two_durations_and_averages_them() -> None:
    history = StartupTimingHistory()
    for duration in range(1, 8):
        history = history.record(float(duration))

    assert history.durations_seconds == (6.0, 7.0)
    assert history.target_seconds == 6.5


def test_history_round_trips_through_user_local_storage(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "startup-timings.json"
    saved = StartupTimingStore().record("whisper-base", 1.25).record(
        "whisper-base", 2.5
    ).record("vosk-big", 0.75)

    save_startup_timing_history(saved, path)

    assert load_startup_timing_history(path) == saved


@windows_only
def test_history_is_saved_while_another_process_holds_the_file_open(tmp_path) -> None:  # type: ignore[no-untyped-def]
    # The save swallows OSError, so a refused replace silently kept the old history.
    path = tmp_path / "startup-timings.json"
    first = StartupTimingStore().record("whisper-base", 1.25)
    save_startup_timing_history(first, path)
    second = first.record("whisper-base", 2.5)

    with held_open(path):
        save_startup_timing_history(second, path)

    assert load_startup_timing_history(path) == second
    assert [item.name for item in tmp_path.iterdir()] == [path.name]


def test_malformed_history_is_ignored(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "startup-timings.json"
    path.write_text("not json", encoding="utf-8")

    assert load_startup_timing_history(path) == StartupTimingStore()


def test_loader_keeps_the_latest_two_valid_samples_per_model(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "startup-timings.json"
    path.write_text(
        json.dumps(
            {
                "schema": "voice-muffin.startup-timings.v2",
                "models": {"whisper-base": [1.0, 2.0, "invalid"]},
            }
        ),
        encoding="utf-8",
    )

    history = load_startup_timing_history(path)

    assert history.history_for("whisper-base").durations_seconds == (1.0, 2.0)


def test_model_histories_are_independent_and_bounded() -> None:
    store = StartupTimingStore()
    for duration in (1.0, 2.0, 3.0):
        store = store.record("vosk-big", duration)
    store = store.record("whisper-small", 9.0)

    assert store.history_for("vosk-big").durations_seconds == (2.0, 3.0)
    assert store.history_for("vosk-big").target_seconds == 2.5
    assert store.history_for("whisper-base").target_seconds == (
        DEFAULT_STARTUP_TARGET_SECONDS
    )
    assert store.history_for("whisper-small").durations_seconds == (9.0,)


def test_unkeyed_legacy_history_is_rejected(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "startup-timings.json"
    path.write_text('{"durations_seconds": [1.0, 2.0]}', encoding="utf-8")

    assert load_startup_timing_history(path) == StartupTimingStore()
