# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import pytest
import typer

from voice_muffin.devtools import run_commands


def test_live_and_recording_flags_conflict_before_config_or_model_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_called = False

    def unexpected_config_load(*args: object, **kwargs: object) -> object:
        nonlocal config_called
        del args, kwargs
        config_called = True
        raise AssertionError("configuration work must not start")

    monkeypatch.setattr(
        run_commands,
        "load_runtime_environment",
        unexpected_config_load,
    )

    with pytest.raises(typer.Exit) as exc_info:
        run_commands.main(
            live=True,
            record_mixed_text=True,
            transcribe_only=False,
        )

    assert exc_info.value.exit_code == 2
    assert not config_called
