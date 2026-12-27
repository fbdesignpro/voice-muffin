# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_offline_render_inspection_reports_smart_proposal_and_provenance() -> None:
    completed = run_inspection(
        "m18-smart-context.json",
        "--payload",
        "world",
        "--show-text",
    )
    result = json.loads(completed.stdout)

    assert result["status"] == "text_proposal"
    assert result["policy"]["name"] == "smart"
    assert result["render"]["rendered_text"] == " World "
    assert [
        value["status"]
        for value in result["render"]["boundary_decisions"]
    ] == ["insert", "insert"]
    assert {
        value["kind"]
        for value in result["render"]["implicit_changes"]
    } == {"boundary_insert", "sentence_capitalization"}
    assert result["platform_effects"] == 0
    assert not result["state_mutated"]
    assert not result["committed"]


def test_offline_render_inspection_reports_truncated_quote_evidence() -> None:
    result = json.loads(
        run_inspection(
            "m18-truncated-quote-context.json",
            "--payload",
            "next",
            "--show-text",
        ).stdout
    )

    insertion_context = result["insertion_context"]
    assert insertion_context["left_text_reaches_document_start"] is False
    assert insertion_context["right_text_reaches_document_end"] is True
    assert result["render"]["rendered_text"] == " next"
    left, right = result["render"]["boundary_decisions"]
    assert (left["side"], left["status"], left["characters"], left["rule_id"]) == (
        "left",
        "insert",
        " ",
        "spacing.ambiguous_quote_boundary",
    )
    assert (right["side"], right["rule_id"]) == (
        "right",
        "context.document_edge",
    )
    insertion = next(
        value
        for value in result["render"]["implicit_changes"]
        if value["kind"] == "boundary_insert"
    )
    assert (insertion["side"], insertion["rule_id"]) == (
        "left",
        "spacing.ambiguous_quote_boundary",
    )


def test_offline_render_inspection_exact_policy_is_character_exact() -> None:
    result = json.loads(
        run_inspection(
            "m18-exact-context.json",
            "--payload",
            "hello world",
            "--show-text",
        ).stdout
    )

    assert result["policy"]["name"] == "exact"
    assert result["render"]["rendered_text"] == "hello world"
    assert result["render"]["implicit_changes"] == []
    assert result["plan"]["intrinsic_length"] == len("hello world")


def test_offline_render_inspection_reports_object_barrier_projection() -> None:
    cases = (
        (
            "m20a-object-barrier-empty-context.json",
            "hello",
            "Hello",
            {
                "left_edge": "document_edge",
                "right_edge": "document_edge",
                "left_length": 0,
                "right_length": 0,
                "left_object_barrier_applied": True,
                "right_object_barrier_applied": True,
                "left_text_reaches_document_start": False,
                "right_text_reaches_document_end": False,
                "replacing_selection": False,
            },
        ),
        (
            "m20a-object-barrier-local-context.json",
            "world",
            " world",
            {
                "left_edge": "contiguous",
                "right_edge": "document_edge",
                "left_length": len("Hello"),
                "right_length": 0,
                "left_object_barrier_applied": True,
                "right_object_barrier_applied": True,
                "left_text_reaches_document_start": False,
                "right_text_reaches_document_end": False,
                "replacing_selection": False,
            },
        ),
        (
            "m20a-object-barrier-replacement-context.json",
            "hello",
            "Hello",
            {
                "left_edge": "document_edge",
                "right_edge": "document_edge",
                "left_length": 0,
                "right_length": 0,
                "left_object_barrier_applied": True,
                "right_object_barrier_applied": True,
                "left_text_reaches_document_start": False,
                "right_text_reaches_document_end": False,
                "replacing_selection": True,
            },
        ),
    )

    for fixture, payload, rendered_text, insertion_context in cases:
        result = json.loads(
            run_inspection(
                fixture,
                "--payload",
                payload,
                "--show-text",
            ).stdout
        )

        assert result["status"] == "text_proposal"
        assert result["render"]["rendered_text"] == rendered_text
        assert result["insertion_context"] == insertion_context
        assert all(
            decision["context_provenance"].startswith("endpoint:")
            for decision in result["render"]["boundary_decisions"]
        )
        assert result["platform_effects"] == 0
        assert not result["state_mutated"]
        assert not result["committed"]


def test_offline_render_inspection_no_space_is_proposed_not_committed() -> None:
    result = json.loads(
        run_inspection(
            "m18-smart-context.json",
            "--payload",
            "world",
            "--directives",
            "no_space",
            "--show-text",
        ).stdout
    )

    assert result["render"]["rendered_text"] == "World "
    assert [
        value["status"]
        for value in result["render"]["boundary_decisions"]
    ] == ["suppressed_by_no_space", "insert"]
    assert result["render"][
        "one_shot_slots_to_consume_on_success"
    ] == ["next_boundary_spacing"]
    assert not result["render"]["successor_state_after_success"][
        "suppress_next_boundary"
    ]
    assert not result["state_mutated"]


def test_offline_plain_payload_uses_previously_pending_no_space() -> None:
    result = json.loads(
        run_inspection(
            "m18-smart-context.json",
            "--payload",
            "world",
            "--before-directives",
            "no_space",
            "--show-text",
        ).stdout
    )

    assert result["payload"]["owner"] == "plain"
    assert result["directive_state"]["current_directive_ids"] == []
    assert result["render"]["rendered_text"] == "World "
    assert result["render"]["boundary_decisions"][0]["status"] == (
        "suppressed_by_no_space"
    )
    assert result["render"][
        "one_shot_slots_to_consume_on_success"
    ] == ["next_boundary_spacing"]
    assert not result["state_mutated"]


def test_offline_state_only_and_overflow_paths_are_distinct() -> None:
    directive_only = json.loads(
        run_inspection(
            "m17-missing-target-context.json",
            "--form",
            "directive_only",
            "--directives",
            "no_space",
        ).stdout
    )
    overflow = json.loads(
        run_inspection(
            "m18-smart-context.json",
            "--payload",
            "hello",
            "--max-render-chars",
            "3",
        ).stdout
    )

    assert directive_only["status"] == "state_only_proposal"
    assert directive_only["kind"] == "directive_only"
    assert directive_only["successor_state"]["suppress_next_boundary"]
    assert not directive_only["rendered"]
    assert overflow["status"] == "compile_failure"
    assert overflow["failure"]["code"] == "overflow"
    assert not overflow["rendered"]


def test_offline_render_text_is_redacted_without_explicit_show_flag() -> None:
    completed = run_inspection(
        "m18-gap-context.json",
        "--payload",
        "private payload",
    )
    result = json.loads(completed.stdout)

    assert result["render"]["rendered_text"] is None
    assert not result["render"]["rendered_text_visible"]
    assert "private payload" not in completed.stdout
    assert result["insertion_context"]["replacing_selection"]
    assert result["render"]["boundary_decisions"][0]["status"] == (
        "unknown_adjacent_context"
    )


def run_inspection(
    fixture_name: str,
    *arguments: str,
) -> subprocess.CompletedProcess[str]:
    repository = Path(__file__).resolve().parents[1]
    fixture = repository / "tests" / "fixtures" / fixture_name
    return subprocess.run(
        (
            sys.executable,
            "-m",
            "voice_muffin.devtools.inspect_rendering",
            "--context-json",
            str(fixture),
            *arguments,
        ),
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
        # The devtool emits UTF-8 whenever PYTHONIOENCODING or UTF-8 mode is
        # set, while text=True would otherwise decode with the Windows ANSI
        # codepage and drop the captured stream.
        encoding="utf-8",
        errors="replace",
    )
