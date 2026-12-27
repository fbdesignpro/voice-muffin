# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from typing import Any

import pytest

from voice_muffin.gui.presenter import Presenter, SessionDisplayInfo, SessionReadyMsg
from voice_muffin.gui.shell import VoiceMuffinShell
from voice_muffin.gui.startup_timing import StartupTimingStore


def _loading_shell() -> Any:
    """Exercise splash progress without creating a Tk window or runtime workers."""

    shell: Any = object.__new__(VoiceMuffinShell)
    shell._presenter = Presenter()
    shell._presenter.begin_loading()
    shell._startup_started_monotonic = 100.0
    shell._startup_timing_history = StartupTimingStore().record(
        "whisper-base", 8.0
    ).record("whisper-base", 12.0)
    shell._timing_model_id = "whisper-base"
    return shell


@pytest.mark.parametrize(
    ("elapsed_seconds", "expected_fraction"),
    [
        (-1.0, 0.0),
        (0.0, 0.0),
        (5.0, 0.5),
        (9.5, 0.95),
        (9.8, 0.98),
        (10.0, 1.0),
        (12.0, 1.0),
    ],
)
def test_splash_estimate_advances_to_full_progress(
    monkeypatch: pytest.MonkeyPatch,
    elapsed_seconds: float,
    expected_fraction: float,
) -> None:
    shell = _loading_shell()
    monkeypatch.setattr(
        "voice_muffin.gui.shell.time.monotonic", lambda: 100.0 + elapsed_seconds
    )

    assert shell._splash_progress_fraction() == pytest.approx(expected_fraction)


def test_zero_duration_history_does_not_divide_by_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shell = _loading_shell()
    shell._startup_timing_history = StartupTimingStore().record(
        "whisper-base", 0.0
    )
    monkeypatch.setattr("voice_muffin.gui.shell.time.monotonic", lambda: 100.0)

    assert shell._splash_progress_fraction() == 1.0


@pytest.mark.parametrize("explicit", [False, True])
def test_fast_startup_paints_full_progress_before_showing_main_window(
    monkeypatch: pytest.MonkeyPatch,
    explicit: bool,
) -> None:
    shell = _loading_shell()
    monkeypatch.setattr("voice_muffin.gui.shell.time.monotonic", lambda: 101.0)
    assert shell._splash_progress_fraction() == 0.1
    shell._presenter.apply(SessionReadyMsg(SessionDisplayInfo(
        recognition_sources=("general",),
        bias_vocabulary="command_plus_context",
        mixed_text_mode="live",
        quality_status="vosk",
    )))
    shell._startup_started_monotonic = None
    calls: list[tuple[str, float]] = []
    rendered: list[float] = []

    def render() -> None:
        rendered.append(shell._splash_progress_fraction())
        calls.append(("render", rendered[-1]))

    shell._render = render
    shell.update_idletasks = lambda: calls.append(("paint", rendered[-1]))
    shell.deiconify = lambda: calls.append(("show_main", rendered[-1]))
    shell.lift = lambda: calls.append(("lift_main", rendered[-1]))

    shell._display_main(explicit=explicit)

    expected = [("render", 1.0), ("paint", 1.0), ("show_main", 1.0)]
    if explicit:
        expected.append(("lift_main", 1.0))
    assert calls == expected
    assert shell._main_visible
