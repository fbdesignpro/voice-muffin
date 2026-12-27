# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from voice_muffin.core.config import (
    ExplanationConfig,
    load_config,
    locate_default_config,
)
from voice_muffin.devtools.explain_utterance import (
    normalize_explanation_view,
    render_last_explanations,
    render_post_effect_dry_runs,
)
from voice_muffin.devtools.run_commands import (
    _format_event,
    _normalize_optional_explanation_args,
    _select_explanation_mode,
)
from voice_muffin.runtime.events import (
    CommandRejected,
    EffectiveInsertionContextResolved,
    RecognitionArbitrated,
    UtteranceOutcome,
)
from voice_muffin.runtime.explanation import ExplanationCollector


@pytest.mark.parametrize(
    ("args", "expected"),
    (
        (["--explain"], ["--explain=concise"]),
        (
            ["--explain", "--live"],
            ["--explain=concise", "--live"],
        ),
        (
            ["--explain-only"],
            ["--explain-only=concise"],
        ),
        (
            ["--explain-only", "detailed", "--live"],
            ["--explain-only", "detailed", "--live"],
        ),
        (
            ["--explain=detailed"],
            ["--explain=detailed"],
        ),
    ),
)
def test_documented_optional_explanation_flags_normalize_for_click(
    args: list[str],
    expected: list[str],
) -> None:
    assert _normalize_optional_explanation_args(args) == expected


@pytest.mark.parametrize(
    ("explain", "explain_only", "expected"),
    (
        (None, None, (None, "concise")),
        ("concise", None, ("append", "concise")),
        ("detailed", None, ("append", "detailed")),
        (None, "concise", ("only", "concise")),
        (None, "detailed", ("only", "detailed")),
        ("gui", None, ("append", "gui")),
        (None, "gui", ("only", "gui")),
    ),
)
def test_run_commands_selects_raw_append_and_only_modes(
    explain: str | None,
    explain_only: str | None,
    expected: tuple[str | None, str],
) -> None:
    assert _select_explanation_mode(explain, explain_only) == expected


def test_run_commands_rejects_conflicting_or_unsupported_explanation_modes() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        _select_explanation_mode("concise", "detailed")
    with pytest.raises(ValueError, match="concise, detailed, or gui"):
        _select_explanation_mode("json", None)
    with pytest.raises(ValueError, match="concise, detailed, json, or gui"):
        normalize_explanation_view("unknown")


def test_explain_devtool_renders_last_n_and_json_without_an_export_file() -> None:
    collector = ExplanationCollector(retention_count=3)
    collector.start()
    for utterance_id in ("first", "second"):
        assert collector.submit(_outcome(utterance_id))
    assert collector.flush(timeout=1)

    rendered = render_last_explanations(
        collector,
        last=1,
        view="json",
    )
    payload = json.loads(rendered)

    assert payload["utterance_id"] == "second"
    assert payload["terminal"]["finalized"]
    assert payload["terminal"]["status"] == "success"
    assert collector.shutdown(timeout=1)


def test_both_explanation_entry_points_accept_and_render_gui_view() -> None:
    collector = ExplanationCollector(retention_count=1)
    collector.start()
    assert normalize_explanation_view(" GUI ") == "gui"
    assert collector.submit(_outcome("gui-view"))
    assert collector.flush(timeout=1)

    rendered = render_last_explanations(collector, view="gui")

    assert "utterance gui-view (revision 1, success)" in rendered
    assert "Authoritative outcome and explanation integrity" in rendered
    assert "Outcome: success" in rendered
    assert collector.shutdown(timeout=1)


def test_terminal_event_has_raw_formatter_support_for_default_mode() -> None:
    output = _format_event(_outcome("raw-default"))

    assert "raw-default utterance_outcome status=success" in output
    assert "stage=complete" in output
    assert "state_epoch=1" in output


def test_enriched_runtime_events_have_explicit_raw_formatter_evidence() -> None:
    context = _format_event(
        EffectiveInsertionContextResolved(
            "raw",
            "program",
            "target",
            "endpoint",
            "left ",
            "right",
            "contiguous",
            "gapped",
            False,
            True,
            False,
            "captured",
            "captured",
            False,
            False,
            True,
            False,
            None,
            True,
            "reliable",
        )
    )
    arbitration = _format_event(
        RecognitionArbitrated(
            "raw",
            "selected",
            "command_bias",
            "command_bias_closed_preferred",
            1,
            selected_shape="closed",
        )
    )
    rejected = _format_event(
        CommandRejected(
            "raw",
            "select missing text",
            "text_not_found",
            command_id="selection.select_text",
            rejected_slot_name="text",
            rejected_slot_value="missing text",
        )
    )

    assert "effective_insertion_context" in context
    assert "left='left '" in context
    assert "right_barrier=True" in context
    assert "is_password=-" in context
    assert "shape=closed" in arbitration
    assert "rejected_slot=text" in rejected
    assert "rejected_value='missing text'" in rejected
    assert "rejected_value_length=12" in rejected


def test_post_effect_dry_runs_show_uncertain_document_state_and_cleared_record() -> None:
    rendered = render_post_effect_dry_runs()
    flat = " ".join(rendered.split())

    assert "effect_failed" in rendered
    assert "state_publication_failed" in rendered
    assert flat.count("document may have been modified") == 2
    assert flat.count("last-dictation record was cleared") == 2
    assert "made no document change" not in rendered

    gui = render_post_effect_dry_runs(view="gui")
    assert "utterance dry-run-effect_failed" in gui
    assert "utterance dry-run-state_publication_failed" in gui
    assert gui.count("target may already have changed") == 2
    assert gui.count("last-dictation record was cleared") == 2


def test_explanation_omitted_settings_use_fallbacks(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("", encoding="utf-8")

    assert load_config(path).explanation == ExplanationConfig()


def test_shipped_explanation_config_honors_authored_preferences() -> None:
    # Shipped retention tuning may differ from the omitted-setting fallback.
    with locate_default_config().open("rb") as handle:
        authored_explanation = tomllib.load(handle).get("explanation", {})

    assert load_config().explanation == ExplanationConfig(**authored_explanation)


def test_explanation_config_bounds_validate() -> None:
    for name in (
        "retention_count",
        "entry_cap",
        "pending_event_queue_bound",
    ):
        values = {
            "retention_count": 50,
            "entry_cap": 256,
            "pending_event_queue_bound": 1024,
        }
        values[name] = 0
        with pytest.raises(ValueError, match=f"explanation.{name}"):
            ExplanationConfig(**values)


def _outcome(utterance_id: str) -> UtteranceOutcome:
    return UtteranceOutcome(
        utterance_id,
        "up",
        "success",
        "ctx",
        total_ops=1,
        executed_ops=1,
        terminal_stage="complete",
        state_transaction_id=f"transaction-{utterance_id}",
        state_commit_disposition="committed",
        state_commit_role="failure_bookkeeping",
        resulting_state_epoch=1,
    )
