# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import io
import json
import queue
from pathlib import Path

import pytest

from voice_muffin.commands.model import OpSelectText, ResolvedTextTarget
from voice_muffin.commands.resolver import TextResolution
from voice_muffin.context.model import CapabilityReport
from voice_muffin.devtools import command_repl
from voice_muffin.devtools.run_commands import (
    _format_event,
    _next_diagnostic_event,
    _print_event,
)
from voice_muffin.devtools.run_commands import (
    _format_slot_value as _format_runtime_slot_value,
)
from voice_muffin.platform.base import CaptureGroup
from voice_muffin.platform.dryrun import DryRunBackend, summarize_ops
from voice_muffin.runtime.events import (
    CommandRejected,
    DictationContinuity,
    LastDictationRecorded,
    MixedTextConsumed,
    PreviousDictationCommandResolved,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_repl_app_and_title_options_synthesize_offline_context(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text("", encoding="utf-8")
    (tmp_path / "commands.yaml").write_text(
        """
schema_version: 1
category:
  id: test_1
  label: Test 1
commands:
  edit.comment_toggle:
    spoken: ["comment that"]
    variants:
      - when: { app: code, window_title: voice muffin }
        do: [{ key: c-slash }]
      - do: [{ text: "// " }]
""",
        encoding="utf-8",
    )

    command_repl.main(
        packs_dir=tmp_path,
        utterance="comment that",
        live=False,
        config_path=config_path,
        app="CODE",
        window_title="main.py - Voice Muffin",
    )

    output = capsys.readouterr().out
    assert "edit.comment_toggle" in output
    assert "c-slash" in output


def test_repl_and_run_commands_render_bounded_rejection_details(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    resolution = TextResolution(
        matches=(),
        plan=None,
        rejection_reason="context_unavailable",
        rejection_details="bounded provider detail [app='notepad', title='one']",
    )
    monkeypatch.setattr(
        command_repl.CommandResolver,
        "resolve",
        lambda *args, **kwargs: resolution,
    )

    command_repl._handle_utterance(
        command_repl.Console(),
        (),
        "switch to code",
        False,
        (),
        backend=DryRunBackend(),
    )

    output = capsys.readouterr().out
    assert "bounded provider detail" in output
    assert "[app='notepad'," in output
    assert "title='one']" in output
    event = CommandRejected(
        "utt",
        "switch to code",
        "context_unavailable",
        details="bounded provider detail [app='notepad', title='one']",
    )
    rendered = _format_event(event)
    assert "bounded provider detail" in rendered
    buffer = io.StringIO()
    _print_event(command_repl.Console(file=buffer, width=200), event)
    assert "[app='notepad', title='one']" in buffer.getvalue()


def test_run_commands_renders_last_dictation_proof_text() -> None:
    recorded = _format_event(
        LastDictationRecorded(
            utterance_id="dictation",
            source_program_id="dictation:payload",
            disposition="created_from_dictation",
            record_present_after=True,
            execution_mode="live",
            diagnostic_visible_text=" hello ",
            diagnostic_intrinsic_text="hello",
        )
    )
    resolved = _format_event(
        PreviousDictationCommandResolved(
            utterance_id="select",
            program_id="select:text.select_that",
            verb="select",
            target_source="record",
            stage="verified",
            reason_code=None,
            reason_classification=None,
            resolved=True,
            diagnostic_expected_text=" hello ",
            diagnostic_readback_texts=(" hell", " hello "),
        )
    )

    assert "visible=' hello '" in recorded
    assert "intrinsic='hello'" in recorded
    assert "expected=' hello '" in resolved
    assert "readbacks=[1:' hell', 2:' hello ']" in resolved


def test_run_commands_renders_exact_dictation_continuity_evidence() -> None:
    rendered = _format_event(
        DictationContinuity(
            utterance_id="continued",
            mode="inferred_left",
            update="extended",
            reason="chain_valid",
            chain_id="dictation-context:one",
            target_match="window_fallback",
            counts_before=(
                ("foreground", 1),
                ("keyboard", 2),
                ("mouse_button", 3),
            ),
            counts_after=(
                ("foreground", 1),
                ("keyboard", 2),
                ("mouse_button", 3),
            ),
            ignored_wheel_delta=2,
            tail_before="hello",
            effective_left="hello",
            rendered=" world",
            tail_after="hello world",
        )
    )

    for expected in (
        "dictation_continuity",
        "mode=inferred_left",
        "update=extended",
        "reason=chain_valid",
        "chain_id=dictation-context:one",
        "target_match=window_fallback",
        (
            "counts_before=[('foreground', 1), ('keyboard', 2), "
            "('mouse_button', 3)]"
        ),
        (
            "counts_after=[('foreground', 1), ('keyboard', 2), "
            "('mouse_button', 3)]"
        ),
        "ignored_wheel_delta=2",
        "tail_before='hello'",
        "effective_left='hello'",
        "rendered=' world'",
        "tail_after='hello world'",
    ):
        assert expected in rendered


def test_run_commands_renders_mixed_text_boundary_evidence() -> None:
    rendered = _format_event(
        MixedTextConsumed(
            utterance_id="quote",
            program_id="quote:program",
            consumer_id="live_mixed_text",
            status="success",
            directive_ids=(),
            payload_present=True,
            payload_source="general_fallback",
            execution_observation_present=False,
            consumed=True,
            committed=True,
            boundary_decisions=(
                (
                    "left",
                    "insert",
                    "spacing.ambiguous_quote_boundary",
                ),
                ("right", "no_change", "context.document_edge"),
            ),
        )
    )

    assert (
        "boundaries=[('left', 'insert', "
        "'spacing.ambiguous_quote_boundary'), "
        "('right', 'no_change', 'context.document_edge')]"
    ) in rendered


def test_repl_plain_payload_is_redacted_and_uses_mixed_consumer_gate(
    capsys: pytest.CaptureFixture[str],
) -> None:
    command_repl._handle_utterance(
        command_repl.Console(),
        (),
        "private payload 42",
        False,
        (),
        snapshot=command_repl._synthetic_context(None, None),
        backend=DryRunBackend(),
    )

    output = capsys.readouterr().out
    assert "Program: form=plain_payload" in output
    assert "text=<redacted> text_length=18" in output
    assert "text_classes=letters,digits,whitespace" in output
    assert "private payload 42" not in output
    assert "Rejected: mixed_text_consumer_unavailable (zero effects)" in output
    assert "directive_consumer_unavailable" not in output


def test_semantic_slot_diagnostics_bound_target_and_omit_context_contents() -> None:
    target = ResolvedTextTarget(
        text="target-" + "x" * 500,
        source="document",
        start_offset=500,
        end_offset=1007,
        context_before="private-before-" * 5,
        context_after="private-after-" * 5,
        occurrence_index=0,
        total_occurrences=1,
        focus_ref=None,
        source_text_length=2000,
    )

    for rendered in (
        command_repl._format_slot_value(target),
        _format_runtime_slot_value(target),
    ):
        assert len(rendered) < 500
        assert target.text not in rendered
        assert "private-before" not in rendered
        assert "private-after" not in rendered
        assert "context_chars=" in rendered
        assert "context_truncated=true/true" in rendered
    summary = summarize_ops((OpSelectText(target),))
    assert len(summary) < 160
    assert target.text not in summary
    assert "private-before" not in summary
    assert "private-after" not in summary


def test_run_commands_separates_utterances_with_one_blank_line() -> None:
    console_output = io.StringIO()
    console = command_repl.Console(file=console_output, width=200)
    first = CommandRejected("utt-1", "space", "unmatched")
    same_utterance = CommandRejected("utt-1", "space", "still_unmatched")
    next_utterance = CommandRejected("utt-2", "undo", "unmatched")

    previous = _print_event(console, first)
    previous = _print_event(
        console,
        same_utterance,
        previous_utterance_id=previous,
    )
    _print_event(
        console,
        next_utterance,
        previous_utterance_id=previous,
    )

    output = console_output.getvalue()
    assert (
        "reason=unmatched text='space' text_length=0 text_classes=-\n"
        "utt-1 rejected"
    ) in output
    assert (
        "reason=still_unmatched text='space' text_length=0 text_classes=-\n\n"
        "utt-2 rejected"
    ) in output


def test_run_commands_waits_for_diagnostic_copy_after_public_queue_wakeup() -> None:
    diagnostic_events = queue.Queue()
    runtime_events = queue.Queue()
    event = CommandRejected("utt-1", "right", "unmatched")

    runtime_events.put(event)
    assert _next_diagnostic_event(diagnostic_events, runtime_events) is None

    diagnostic_events.put(event)
    assert _next_diagnostic_event(diagnostic_events, runtime_events) is event


def test_offline_context_json_runs_window_activation_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text("", encoding="utf-8")
    _write_window_pack(tmp_path)
    fixture = FIXTURES / "m12-window-context.json"

    command_repl.main(
        packs_dir=tmp_path,
        utterance="switch to chrome",
        live=False,
        config_path=config_path,
        app=None,
        window_title=None,
        context_json=fixture,
    )

    output = capsys.readouterr().out
    assert "window.switch_to" in output
    assert "Resolved window:" in output
    assert "score=3" in output
    assert "activate_window" in output
    assert "Execution: success" in output

    snapshot = command_repl._load_context_fixture(
        fixture,
        command_repl._synthetic_context(
            None,
            None,
            CapabilityReport(can_list_windows=True, can_activate_window=True),
        ),
    )
    assert snapshot.windows.active_info() is not None
    assert snapshot.focus is not None and snapshot.focus.role == "edit"
    assert snapshot.selection is not None and snapshot.selection.text == "player"
    assert snapshot.document is not None and snapshot.document.full_text == "player count"


def test_context_fixture_capabilities_are_the_offline_static_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text("", encoding="utf-8")
    _write_window_pack(tmp_path)
    fixture = tmp_path / "context.json"
    fixture.write_text(
        json.dumps(
            {
                "capabilities": {
                    "can_list_windows": True,
                },
                "catalog": [
                    {
                        "ref": {"backend": "fixture", "opaque_id": "chrome"},
                        "app_name": "Chrome",
                        "title": "Docs",
                        "is_visible": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    command_repl.main(
        packs_dir=tmp_path,
        utterance="switch to chrome",
        live=False,
        config_path=config_path,
        app=None,
        window_title=None,
        context_json=fixture,
    )

    output = capsys.readouterr().out
    assert "Rejected: unsupported" in output
    assert "missing capability: can_activate_window" in output


def test_m14a_preview_prints_target_metadata_and_never_executes_backend(
    capsys: pytest.CaptureFixture[str],
) -> None:
    command_repl.main(
        packs_dir=Path("config/commands"),
        utterance="select hit",
        live=False,
        config_path=Path("config/default.toml"),
        app=None,
        window_title=None,
        context_json=FIXTURES / "m14a-document-tie-context.json",
        preview_m14a_text_contracts=True,
    )

    output = capsys.readouterr().out
    assert "edit.select_text" in output
    assert "source=document:document" in output
    assert "target=[7,10)" in output
    assert "direction=forward distance=2 occurrence=1/2" in output
    assert "staged semantic plan was not sent to a backend" in output
    assert "Execution:" not in output


def test_m131_correction_preview_uses_supplied_record_without_execution(
    capsys: pytest.CaptureFixture[str],
) -> None:
    command_repl.main(
        packs_dir=Path("config/commands"),
        utterance="correct that",
        live=False,
        config_path=Path("config/default.toml"),
        app=None,
        window_title=None,
        correction_record_text="Write",
    )
    output = capsys.readouterr().out
    assert "Selected command: text.correct_that" in output
    assert "Correction preview only: text='Write'" in output
    assert "applied_text='Right'" in output
    assert "resulting_text='Right'" in output
    assert "(zero effects)" in output
    assert "Execution:" not in output


def test_m131_correction_preview_uses_fixture_selection(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture = tmp_path / "selection.json"
    fixture.write_text(
        '{"selection":{"text":"write","is_collapsed":false}}', encoding="utf-8",
    )
    command_repl.main(
        packs_dir=Path("config/commands"),
        utterance="correct that",
        live=False,
        config_path=Path("config/default.toml"),
        app="notepad",
        window_title="Untitled - Notepad",
        context_json=fixture,
        correction_record_text="ignored record",
    )
    output = capsys.readouterr().out
    assert "Correction preview only: text='write'" in output
    assert "resulting_text='right'" in output
    assert "(zero effects)" in output


def test_offline_context_json_executes_activated_selection_dry_run(
    capsys: pytest.CaptureFixture[str],
) -> None:
    command_repl.main(
        packs_dir=Path("config/commands"),
        utterance="select hit",
        live=False,
        config_path=Path("config/default.toml"),
        app=None,
        window_title=None,
        context_json=FIXTURES / "m14a-document-tie-context.json",
    )

    output = capsys.readouterr().out
    assert "edit.select_text" in output
    assert "source=document:document" in output
    assert "context_chars=(" in output
    assert "context_truncated=(" in output
    assert "Execution: success" in output
    assert "effects=1/1 evidence=not_applicable" in output


def test_offline_context_json_executes_a_gap_safe_surrounding_target(
    capsys: pytest.CaptureFixture[str],
) -> None:
    command_repl.main(
        packs_dir=Path("config/commands"),
        utterance="select alpha",
        live=False,
        config_path=Path("config/default.toml"),
        app=None,
        window_title=None,
        context_json=FIXTURES / "m14a-gap-context.json",
    )

    output = capsys.readouterr().out
    assert "source=surrounding:before" in output
    assert "gaps=(false,true)" in output
    assert "Execution: success" in output
    assert "effects=1/1 evidence=not_applicable" in output


@pytest.mark.parametrize(
    ("utterance", "edge"),
    [
        ("cursor before hit", "before"),
        ("cursor after hit", "after"),
    ],
)
def test_offline_context_json_executes_both_caret_edges_with_diagnostics(
    utterance: str,
    edge: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    command_repl.main(
        packs_dir=Path("config/commands"),
        utterance=utterance,
        live=False,
        config_path=Path("config/default.toml"),
        app=None,
        window_title=None,
        context_json=FIXTURES / "m14a-document-tie-context.json",
    )

    output = capsys.readouterr().out
    assert f"edit.cursor_{edge}_text" in output
    assert "move_caret_to_text" in output
    assert f"requested_edge={edge}" in output
    assert "Execution: success" in output
    assert "effects=1/1 evidence=not_applicable" in output


@pytest.mark.parametrize(
    (
        "status",
        "executed_ops",
        "effect_evidence",
        "semantic_disposition",
        "semantic_effect_boundary",
    ),
    [
        (
            "unsupported",
            0,
            "not_applicable",
            "direct_unavailable",
            "proven_pre_effect",
        ),
        ("success", 1, "verified", "selected", "invoked"),
        ("success", 1, "provider_acknowledged", "selected", "invoked"),
        ("success", 1, "input_delivered", "selected", "invoked"),
        ("error", 1, "indeterminate", "effect_invoked", "invoked"),
    ],
)
def test_context_fixture_forces_every_typed_semantic_evidence_tier(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    status: str,
    executed_ops: int,
    effect_evidence: str,
    semantic_disposition: str,
    semantic_effect_boundary: str,
) -> None:
    fixture_payload = json.loads(
        (FIXTURES / "m14a-document-tie-context.json").read_text(encoding="utf-8")
    )
    fixture_payload["semantic_result"] = {
        "status": status,
        "details": "forced_fixture_result",
        "executed_ops": executed_ops,
        "total_ops": 1,
        "effect_evidence": effect_evidence,
        "semantic_disposition": semantic_disposition,
        "semantic_effect_boundary": semantic_effect_boundary,
        "chosen_strategy": "uia",
    }
    fixture = tmp_path / "semantic-context.json"
    fixture.write_text(json.dumps(fixture_payload), encoding="utf-8")
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        '[actions]\nsemantic_text_strategy = "best_available"\n',
        encoding="utf-8",
    )

    command_repl.main(
        packs_dir=Path("config/commands"),
        utterance="select hit",
        live=False,
        config_path=config_path,
        app=None,
        window_title=None,
        context_json=fixture,
    )

    output = capsys.readouterr().out
    assert f"Execution: {status}" in output
    assert f"effects={executed_ops}/1 evidence={effect_evidence}" in output
    assert f"disposition={semantic_disposition}" in output
    assert f"boundary={semantic_effect_boundary}" in output
    assert "forced_fixture_result" in output
    assert "configured_strategy=best_available" in output
    assert "chosen_strategy=uia" in output


def test_context_fixture_forces_window_state_result(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    packs = tmp_path / "packs"
    packs.mkdir()
    (packs / "core.windows.yaml").write_text(
        Path("config/commands/core.windows.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    fixture = tmp_path / "window-state-context.json"
    fixture.write_text(
        json.dumps(
            {
                "capabilities": {"can_set_window_state": True},
                "active_window": "editor",
                "catalog": [
                    {
                        "ref": {"backend": "fixture", "opaque_id": "editor"},
                        "app_name": "Editor",
                        "title": "Window-state fixture",
                        "is_active": True,
                        "is_visible": True,
                    }
                ],
                "semantic_result": {
                    "status": "permission_denied",
                    "details": "forced_window_state_refusal",
                    "executed_ops": 0,
                    "total_ops": 1,
                },
            }
        ),
        encoding="utf-8",
    )

    command_repl.main(
        packs_dir=packs,
        utterance="maximize window",
        live=False,
        config_path=Path("config/default.toml"),
        app=None,
        window_title=None,
        context_json=fixture,
    )

    output = capsys.readouterr().out
    assert "Selected command: window.maximize" in output
    assert "Execution: permission_denied" in output
    assert "effects=0/1" in output
    assert "forced_window_state_refusal" in output
    assert "operation=set_window_state" in output
    assert "requested_state=maximize" in output


def test_context_fixture_forced_semantic_result_requires_one_total_op(
    tmp_path: Path,
) -> None:
    fixture = tmp_path / "semantic-context.json"
    fixture.write_text(
        json.dumps({"semantic_result": {"total_ops": 2}}),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="semantic_result.total_ops must be 1",
    ):
        command_repl._load_semantic_result_fixture(fixture)


def test_live_repl_reuses_one_backend_and_captures_windows_before_each_utterance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text("", encoding="utf-8")
    _write_window_pack(tmp_path)
    backend = _CountingDryRunBackend()
    factory_calls = 0

    def make_backend(*args: object, **kwargs: object) -> DryRunBackend:
        nonlocal factory_calls
        del args, kwargs
        factory_calls += 1
        return backend

    monkeypatch.setattr(command_repl, "_make_backend", make_backend)
    monkeypatch.setattr(command_repl.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(
        command_repl.sys,
        "stdin",
        io.StringIO("switch to dryrun\nswitch two dry\n"),
    )

    command_repl.main(
        packs_dir=tmp_path,
        utterance=None,
        live=True,
        config_path=config_path,
        app=None,
        window_title=None,
        context_json=None,
    )

    assert factory_calls == 1
    assert backend.info_calls == 1
    assert len(backend.capture_requests) == 2
    assert backend.requested_groups == [
        frozenset({CaptureGroup.WINDOWS}),
        frozenset({CaptureGroup.WINDOWS}),
    ]
    assert len(backend.plans) == 2


@pytest.mark.parametrize(
    ("utterance", "command_id"),
    [
        ("select target", "edit.select_text"),
        ("cursor before target", "edit.cursor_before_text"),
        ("cursor after target", "edit.cursor_after_text"),
    ],
)
def test_live_repl_rejects_document_text_before_target_resolution_or_execution(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    utterance: str,
    command_id: str,
) -> None:
    backend = _CountingDryRunBackend()
    monkeypatch.setattr(command_repl, "_make_backend", lambda *args, **kwargs: backend)

    def unexpected_sleep(seconds: float) -> None:
        raise AssertionError(f"live semantic REPL reached execution delay: {seconds}")

    monkeypatch.setattr(command_repl.time, "sleep", unexpected_sleep)

    command_repl.main(
        packs_dir=Path("config/commands"),
        utterance=utterance,
        live=True,
        config_path=Path("config/default.toml"),
        app=None,
        window_title=None,
        context_json=None,
    )

    output = capsys.readouterr().out
    assert command_id in output
    assert "semantic_live_requires_session" in output
    assert backend.plans == []


class _CountingDryRunBackend(DryRunBackend):
    def __init__(self) -> None:
        super().__init__()
        self.info_calls = 0

    def info(self):  # type: ignore[no-untyped-def]
        self.info_calls += 1
        return super().info()


def _write_window_pack(path: Path) -> None:
    (path / "commands.yaml").write_text(
        """
schema_version: 1
category:
  id: test_2
  label: Test 2
commands:
  window.switch_to:
    spoken: ["switch to <target>", "switch two <target>"]
    slots: { target: { type: open_window } }
    risk: medium
    window_precondition: false
    auto_release: false
    do: [{ activate_window: target }]
""",
        encoding="utf-8",
    )
