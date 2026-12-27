# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from voice_muffin.context.model import ContextHint
from voice_muffin.devtools import show_context
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.platform.base import CaptureGroup
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.runtime.context_status import ContextStatus
from voice_muffin.runtime.events import ContextStatusChanged, SamplerDiagnostics


def _status(**changes: object) -> ContextStatus:
    values: dict[str, object] = {
        "target": "ok",
        "target_reason": "reliable",
        "text": "near_caret",
        "text_reason": "surrounding_contiguous",
        "continuity": "none",
        "continuity_reason": "no_chain",
        "environment_generation": 12,
        "is_password": False,
        "captured_left_context": True,
        **changes,
    }
    return ContextStatus(**values)  # type: ignore[arg-type]


def test_verbose_context_status_line_carries_every_documented_field() -> None:
    event = ContextStatusChanged(
        utterance_id="utt-121",
        source="endpoint",
        status=_status(),
        snapshot_id="snap-1",
        captured_monotonic=1.0,
        capture_duration_ms=84.24,
        capture_groups_obtained=frozenset(
            {CaptureGroup.FOCUS, CaptureGroup.TEXT, CaptureGroup.WINDOWS}
        ),
        app_name="notepad",
        window_title="Untitled - Notepad",
        focus_role="document",
        hints=(ContextHint(id="docs_braille_off_or_empty"),),
    )

    line = _format_event(event)

    # One logical line; the terminal may wrap it visually.
    assert "\n" not in line
    assert line == (
        "utt-121 context_status source=endpoint snapshot=snap-1 generation=12 "
        "target=ok/reliable text=near_caret/surrounding_contiguous "
        "continuity=none/no_chain app=notepad title='Untitled - Notepad' "
        "role=document is_password=False groups=focus,text,windows "
        "capture_ms=84.2 hints=docs_braille_off_or_empty"
    )


def test_session_scoped_status_line_marks_missing_values() -> None:
    event = ContextStatusChanged(
        utterance_id="",
        source="continuity",
        status=_status(continuity="live", continuity_reason="chain_valid", is_password=None),
    )

    line = _format_event(event)

    assert line.startswith("- context_status source=continuity snapshot=- generation=12 ")
    assert "continuity=live/chain_valid" in line
    assert "app=- title=- role=- is_password=- groups=- capture_ms=- hints=-" in line


def test_sampler_status_line_appends_trigger_settle_backoff_and_capture() -> None:
    event = ContextStatusChanged(
        utterance_id="",
        source="status_sample",
        status=_status(text="unknown", text_reason="slow_window_backoff"),
        captured_monotonic=2.0,
        capture_duration_ms=12.0,
        capture_groups_obtained=frozenset({CaptureGroup.FOCUS, CaptureGroup.WINDOWS}),
        app_name="chrome",
        window_title="Docs",
        focus_role="document",
        sampler=SamplerDiagnostics(trigger="settle", settle_ms=2000, backoff="slow_window"),
    )

    line = _format_event(event)

    assert "\n" not in line
    assert line.startswith("- context_status source=status_sample snapshot=- generation=12 ")
    assert "text=unknown/slow_window_backoff" in line
    assert line.endswith(
        "groups=focus,windows capture_ms=12.0 hints=- "
        "trigger=settle settle_ms=2000 backoff=slow_window capture=captured"
    )
    timed_out = replace(
        event,
        sampler=SamplerDiagnostics(trigger="heartbeat", settle_ms=2000, capture="timed_out"),
    )
    assert _format_event(timed_out).endswith(
        "trigger=heartbeat settle_ms=2000 backoff=none capture=timed_out"
    )


def test_show_context_status_prints_classification_block(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        show_context,
        "create_platform_backend",
        lambda **_: DryRunBackend(),
    )

    show_context.main(
        config_path=config_path,
        json_output=False,
        raw=False,
        watch=False,
        interval=1.0,
        status=True,
    )

    output = capsys.readouterr().out
    assert (
        "status: target=ok/reliable text=none/surrounding_unavailable "
        "continuity=none/no_chain"
    ) in output
    assert (
        "insertion mode: Exact: no text next to the caret was available; "
        "no earlier dictation has established usable continuity in this session"
    ) in output
    assert "selection: Unavailable: no text next to the caret was available" in output


def test_show_context_status_json_adds_a_context_status_object(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        show_context,
        "create_platform_backend",
        lambda **_: DryRunBackend(),
    )
    output: list[str] = []
    monkeypatch.setattr(show_context.typer, "echo", output.append)

    show_context.main(
        config_path=config_path,
        json_output=True,
        raw=True,
        watch=False,
        interval=1.0,
        status=True,
    )

    payload = json.loads(output[0])
    assert payload["context_status"]["target"] == "ok"
    assert payload["context_status"]["continuity_reason"] == "no_chain"
    assert payload["context_status"]["selection"] == (
        "Unavailable: no text next to the caret was available"
    )


def test_verbose_status_line_names_each_hints_application_and_its_note() -> None:
    event = ContextStatusChanged(
        utterance_id="",
        source="status_sample",
        status=_status(),
        hints=(
            ContextHint(
                id="docs_braille_off_or_empty", application_id="google_docs",
                application_note="Turn on braille support.",
            ),
            ContextHint(id="gridcell_fresh_entry", severity="info"),
        ),
    )

    first, note = _format_event(event).split("\n")

    assert first.endswith("hints=docs_braille_off_or_empty@google_docs,gridcell_fresh_entry")
    assert note == "  note[google_docs]='Turn on braille support.'"
