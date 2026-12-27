# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


def test_offline_formatting_diagnostic_reports_policy_and_provenance() -> None:
    result = inspect_fixture("m17-observed-target-context.json")

    assert result["status"] == "resolved"
    assert result["context_source"] == "execution_observation"
    assert result["policy"]["name"] == "exact"
    assert result["policy"]["matched_rule_id"] is None
    assert result["policy"]["matched_application_id"] == "windows_terminal"
    assert result["guidelines"]["directive_state"]["caps"] == "upper"
    assert result["guidelines"]["directive_state"][
        "suppress_next_boundary"
    ]
    assert "directive-state" in result["guidelines"]["applied_overlays"]
    assert "endpoint-code" not in result["guidelines"]["applied_overlays"]
    assert not result["committed"]
    assert not result["rendered"]


def test_offline_diagnostic_rejects_missing_safety_target_without_fallback() -> None:
    result = inspect_fixture("m17-missing-target-context.json")

    assert result == {
        "status": "unavailable_target",
        "reason": "focus_owner_unavailable",
        "failed_required_fields": ["focus.owner_window"],
        "committed": False,
        "rendered": False,
    }


def test_offline_diagnostic_contains_no_document_uri_or_payload_text() -> None:
    completed = run_fixture("m17-markdown-context.json")
    result = json.loads(completed.stdout)

    assert result["policy"]["matched_rule_id"] == (
        "markdown-in-code-editor"
    )
    assert "redacted://present" not in completed.stdout
    assert "payload" not in completed.stdout.casefold()


@pytest.mark.parametrize(
    ("fixture", "application_id", "policy"),
    [
        (
            "m17-visual-studio-context.json",
            "visual_studio",
            "exact",
        ),
    ],
)
def test_offline_diagnostic_exercises_configured_exact_application_typing(
    fixture: str,
    application_id: str,
    policy: str,
) -> None:
    result = inspect_fixture(fixture)

    assert result["policy"]["name"] == policy
    assert result["policy"]["matched_application_id"] == application_id
    assert result["context_source"] == "endpoint"
    assert not result["rendered"]
    assert not result["committed"]


def test_offline_diagnostic_uses_smart_default_for_code_editor() -> None:
    result = inspect_fixture("m17-code-context.json")

    assert result["policy"]["name"] == "smart"
    assert result["policy"]["matched_rule_id"] is None
    assert result["policy"]["source"] == "configured_default"
    assert result["context_source"] == "endpoint"
    assert not result["rendered"]
    assert not result["committed"]


def test_offline_diagnostic_shows_degraded_advisory_fallback() -> None:
    result = inspect_fixture("m17-degraded-advisory-context.json")

    assert result["status"] == "resolved"
    assert result["target_reliability"] == "reliable"
    assert result["policy"]["name"] == "smart"
    assert result["policy"]["source"] == "configured_default"
    assert result["policy"]["fallback_reason"] == (
        "predicate_inputs_unavailable:app,document_language"
    )
    evidence = {
        value["field"]: value["status"]
        for value in result["target"]["field_evidence"]
    }
    assert evidence["windows.active_app"] == "unavailable"
    assert evidence["surrounding_text.content"] == "unavailable"


def test_offline_diagnostic_exposes_all_pure_overlay_layers() -> None:
    endpoint = inspect_fixture("m17-code-context.json")
    observed = inspect_fixture("m17-observed-markdown-context.json")

    assert endpoint["guidelines"]["applied_overlays"] == [
        "en-us-baseline",
        "user-defaults",
        "profile-default",
        "endpoint-code",
    ]
    assert observed["guidelines"]["applied_overlays"] == [
        "en-us-baseline",
        "user-defaults",
        "profile-default",
        "observed-markdown",
        "directive-state",
        "operation-literal",
    ]
    assert observed["guidelines"]["explicit_operation"] == {
        "id": "operation-literal",
        "force_exact_spelling": False,
        "literal": True,
    }
    assert observed["guidelines"]["directive_state"][
        "suppress_next_boundary"
    ]


def test_offline_fixture_rejects_open_quality_field_names(
    tmp_path: Path,
) -> None:
    fixture = tmp_path / "private.json"
    fixture.write_text(
        json.dumps(
            {
                "source": "endpoint",
                "unavailable_fields": ["payload.secret"],
            }
        ),
        encoding="utf-8",
    )

    completed = run_path(fixture, check=False)

    assert completed.returncode != 0
    assert "unknown observation leaves" in completed.stderr


def inspect_fixture(name: str):  # type: ignore[no-untyped-def]
    return json.loads(run_fixture(name).stdout)


def run_fixture(name: str) -> subprocess.CompletedProcess[str]:
    repository = Path(__file__).resolve().parents[1]
    fixture = repository / "tests" / "fixtures" / name
    return run_path(fixture)


def run_path(
    fixture: Path,
    *,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    repository = Path(__file__).resolve().parents[1]
    return subprocess.run(
        (
            sys.executable,
            "-m",
            "voice_muffin.devtools.inspect_formatting",
            "--context-json",
            str(fixture),
        ),
        cwd=repository,
        check=check,
        capture_output=True,
        text=True,
        # The devtool emits UTF-8 whenever PYTHONIOENCODING or UTF-8 mode is
        # set, while text=True would otherwise decode with the Windows ANSI
        # codepage and drop the captured stream.
        encoding="utf-8",
        errors="replace",
    )
