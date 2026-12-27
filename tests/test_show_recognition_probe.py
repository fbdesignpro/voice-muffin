# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.test_session import speech_end
from voice_muffin.core.config import SHOW_MAX_TARGETS_LIMIT, load_config
from voice_muffin.devtools.probe_show_recognition import _print_take, _TakeResult
from voice_muffin.recognition.model import AdapterFinalResult


@pytest.mark.parametrize("with_general_veto", (False, True))
@pytest.mark.parametrize(
    "expected,constrained,number",
    (
        ("one", "won", 1),
        ("two", "to", 2),
        ("two", "too", 2),
        ("twenty one", "twenty won", 21),
        ("two fifteen", "to fifteen", 215),
        ("four ninety nine", "for ninety nine", 499),
    ),
)
def test_show_probe_reports_repaired_number_and_preserves_raw_text(
    with_general_veto: bool,
    expected: str,
    constrained: str,
    number: int,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = _TakeResult(
        AdapterFinalResult("success", text=constrained),
        AdapterFinalResult("success", text=expected) if with_general_veto else None,
        speech_end("homophone-probe"),
    )
    loaded = load_config()
    config = replace(
        loaded,
        show=replace(
            loaded.show,
            enabled=True,
            max_targets=SHOW_MAX_TARGETS_LIMIT,
        ),
    )

    assert _print_take(
        expected,
        1,
        result,
        config,
        with_general_veto=with_general_veto,
    )
    output = capsys.readouterr().out
    assert output.startswith("show-probe-result ")
    assert f"constrained={constrained!r} complete_integer={number} " in output
    assert "actionable=true" in output
