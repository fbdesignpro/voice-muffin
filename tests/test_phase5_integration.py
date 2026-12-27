# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tests.test_command_session_m23a import (
    SelectingLiveBackend,
    _place_caret_after_record,
)
from tests.test_command_session_m23b import _run
from tests.test_explanation_m24 import _explanation_from_events, _outcome
from tests.test_mixed_programs import config
from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.model import (
    CorrectLastDictationStep,
    DeleteLastDictationStep,
    SelectLastDictationStep,
    TransformLastDictationStep,
)
from voice_muffin.context.model import (
    SelectionContext,
    SurroundingTextContext,
)
from voice_muffin.context.state_store import StateStore
from voice_muffin.runtime.events import (
    PreviousDictationCommandResolved,
    RuntimeEvent,
)
from voice_muffin.runtime.explanation import EXPLANATION_LAYERS, ExplanationCollector
from voice_muffin.runtime.live_mixed_text import LiveMixedTextConsumer
from voice_muffin.runtime.session import CommandSession

_ROOT = Path(__file__).resolve().parents[1]
_PACKS = _ROOT / "config" / "commands"
_TRANSFORM_CASES = (
    ("cap", "nasa report", "Nasa Report"),
    ("upper", "mixed Case", "MIXED CASE"),
    ("lower", "Mixed CASE", "mixed case"),
    ("quote", "alpha beta", '"alpha beta"'),
    ("snake", "player count", "player_count"),
    ("kebab", "player count", "player-count"),
    ("camel", "player count", "playerCount"),
    ("pascal", "player count", "PlayerCount"),
    ("title", "player count", "Player Count"),
)


@pytest.mark.parametrize("source", ("record", "selection"))
@pytest.mark.parametrize(
    ("transform", "source_text", "expected"),
    _TRANSFORM_CASES,
)
def test_shipped_transform_matrix_runs_end_to_end_in_both_target_branches(
    source: str,
    transform: str,
    source_text: str,
    expected: str,
) -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    if source == "record":
        _run(session, "dictation", source_text)
        record = session.last_dictation
        assert record is not None
        _place_caret_after_record(backend, record.visible_text)
        backend.selection_readback = record.visible_text
    else:
        _select_by_hand(backend, source_text)

    outcome, events = _run(
        session,
        f"{source}-{transform}",
        f"{transform} that",
    )

    resolved = _one(events, PreviousDictationCommandResolved)
    record = session.last_dictation
    assert outcome.status == "success"
    assert resolved.resolved
    assert resolved.target_source == source
    assert resolved.stage == "publish"
    assert resolved.reason_code is None
    assert backend.selection_mutations[-1] == ("replace", expected)
    assert record is not None
    assert record.visible_text == expected


@pytest.mark.parametrize("source", ("record", "selection"))
def test_shipped_delete_runs_end_to_end_in_both_target_branches(
    source: str,
) -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    if source == "record":
        _run(session, "dictation", "remove this sample")
        record = session.last_dictation
        assert record is not None
        _place_caret_after_record(backend, record.visible_text)
        backend.selection_readback = record.visible_text
    else:
        _select_by_hand(backend, "remove this sample")

    outcome, events = _run(
        session,
        f"{source}-delete",
        "delete that",
    )

    resolved = _one(events, PreviousDictationCommandResolved)
    assert outcome.status == "success"
    assert resolved.resolved
    assert resolved.target_source == source
    assert resolved.stage == "publish"
    assert backend.selection_mutations[-1] == ("delete", None)
    assert session.last_dictation is None


def test_shipped_select_then_transform_crosses_from_record_to_selection() -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    _run(session, "dictation", "alpha sample")
    record = session.last_dictation
    assert record is not None
    _place_caret_after_record(backend, record.visible_text)
    backend.selection_readback = record.visible_text

    selected, select_events = _run(session, "select", "select that")
    transformed, transform_events = _run(session, "cap", "cap that")

    select_resolution = _one(
        select_events,
        PreviousDictationCommandResolved,
    )
    transform_resolution = _one(
        transform_events,
        PreviousDictationCommandResolved,
    )
    assert selected.status == transformed.status == "success"
    assert select_resolution.target_source == "record"
    assert select_resolution.stage == "verified"
    assert transform_resolution.target_source == "selection"
    assert transform_resolution.stage == "publish"
    assert backend.selection_mutations[-1] == ("replace", "Alpha Sample")


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("all caps that", "MIXED CASE"),
        ("uppercase that", "MIXED CASE"),
        # "no caps that" must not become the "no caps" directive plus a typed
        # "that" payload.
        ("no caps that", "mixed case"),
        ("lowercase that", "mixed case"),
        ("capitalize that", "Mixed Case"),
    ],
)
def test_case_aliases_transform_a_hand_made_selection(
    phrase: str,
    expected: str,
) -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    _select_by_hand(backend, "mixed Case")

    outcome, events = _run(session, "alias", phrase)

    resolved = _one(events, PreviousDictationCommandResolved)
    assert outcome.status == "success"
    assert resolved.resolved
    assert resolved.target_source == "selection"
    assert resolved.stage == "publish"
    assert backend.selection_mutations[-1] == ("replace", expected)
    assert backend.text_calls == 0


def test_repeated_identical_integration_scenarios_have_deterministic_explanations() -> None:
    first_concise, first_json = _explanation_scenario()
    second_concise, second_json = _explanation_scenario()

    assert first_concise == second_concise
    assert _without_ids_and_timings(first_json) == _without_ids_and_timings(
        second_json
    )


def test_explanation_retention_stays_bounded_across_hundreds_of_utterances() -> None:
    collector = ExplanationCollector(
        retention_count=50,
        entry_cap=256,
        pending_event_queue_bound=1_024,
    )
    collector.start()
    for index in range(500):
        assert collector.submit(_outcome(f"m25-{index:03d}"))
    assert collector.flush(timeout=2)

    retained = collector.last(500)
    assert len(retained) == 50
    assert retained[0].utterance_id == "m25-450"
    assert retained[-1].utterance_id == "m25-499"
    assert collector.get("m25-000") is None
    assert collector.shutdown(timeout=1)


def test_shipped_that_commands_use_only_current_action_names() -> None:
    loaded = load_command_packs(_PACKS)
    assert not loaded.has_errors
    expected = {
        "text.select_that": SelectLastDictationStep,
        "text.correct_that": CorrectLastDictationStep,
        "text.cap_that": TransformLastDictationStep,
        "text.upper_that": TransformLastDictationStep,
        "text.lower_that": TransformLastDictationStep,
        "text.quote_that": TransformLastDictationStep,
        "text.snake_that": TransformLastDictationStep,
        "text.kebab_that": TransformLastDictationStep,
        "text.camel_that": TransformLastDictationStep,
        "text.pascal_that": TransformLastDictationStep,
        "text.title_that": TransformLastDictationStep,
        "text.delete_that": DeleteLastDictationStep,
    }
    selected = {
        spec.id: type(spec.steps[0])
        for spec in loaded.specs
        if spec.id in expected
    }

    assert selected == expected
    for spec in loaded.specs:
        if spec.id not in expected:
            continue
        assert len(spec.steps) == 1
        assert not spec.auto_release
        assert spec.window_precondition
        assert spec.composition.sequence_policy == "single_only"


def test_current_pack_and_architecture_omit_superseded_action_names() -> None:
    for path in (
        _ROOT / "config" / "commands" / "core.text.yaml",
        _ROOT / "docs" / "architecture-overview.md",
    ):
        text = path.read_text(encoding="utf-8")
        for old_name in (
            "select_dictation_commit",
            "delete_dictation_commit",
            "transform_previous_dictation",
        ):
            assert old_name not in text, f"{path}: {old_name}"


def test_manual_documents_complete_that_command_target_rule() -> None:
    text = (_ROOT / "manual" / "editing.md").read_text(encoding="utf-8")
    prose = " ".join(text.split())

    for phrase in (
        "select that",
        "cap that",
        "capitalize that",
        "upper that",
        "all caps that",
        "uppercase that",
        "lower that",
        "no caps that",
        "lowercase that",
        "quote that",
        "snake that",
        "kebab that",
        "camel that",
        "pascal that",
        "title that",
        "delete that",
    ):
        assert f"`{phrase}`" in text
    assert "“that” means your selection" in prose
    assert "otherwise it means what you just dictated" in prose.lower()
    assert "select the application's actual text by hand" in prose


def test_current_user_documentation_has_no_broken_local_markdown_links() -> None:
    # M100 keeps root-level docs current and leaves archived link graphs
    # immutable, including any historical broken relative links.
    current_docs = (
        _ROOT / "README.md",
        _ROOT / "BUILDING.md",
        _ROOT / "RELEASING.md",
        *sorted((_ROOT / "manual").rglob("*.md")),
        *sorted((_ROOT / "docs").glob("*.md")),
    )
    for path in current_docs:
        text = path.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)#]+\.md)(?:#[^)]+)?\)", text):
            if "://" in target:
                continue
            resolved = path.parent / target
            assert resolved.is_file(), f"{path}: missing {target}"


def _session(
    backend: SelectingLiveBackend,
    *,
    diagnostic_event_sink=None,  # type: ignore[no-untyped-def]
) -> CommandSession:
    app_config = config()
    loaded = load_command_packs(_PACKS)
    assert not loaded.has_errors
    return CommandSession(
        app_config,
        loaded.specs,
        backend,
        mixed_text_consumer=LiveMixedTextConsumer(
            app_config,
            backend.info(),
        ),
        state_store=StateStore(),
        diagnostic_event_sink=diagnostic_event_sink,
    )


def _select_by_hand(
    backend: SelectingLiveBackend,
    text: str,
) -> None:
    backend.platform_context = replace(
        backend.platform_context,
        selection=SelectionContext(
            text=text,
            is_collapsed=False,
        ),
        surrounding_text=SurroundingTextContext(
            before="prefix ",
            selected=text,
            after=" suffix",
            before_edge="contiguous",
            after_edge="contiguous",
        ),
    )


def _one(
    events: list[RuntimeEvent],
    event_type: type[PreviousDictationCommandResolved],
) -> PreviousDictationCommandResolved:
    selected = [
        event for event in events if isinstance(event, event_type)
    ]
    assert len(selected) == 1
    return selected[0]


def _explanation_scenario() -> tuple[str, str]:
    backend = SelectingLiveBackend()
    diagnostic_events: list[RuntimeEvent] = []
    session = _session(
        backend,
        diagnostic_event_sink=diagnostic_events.append,
    )
    _run(session, "dictation", "alpha sample")
    record = session.last_dictation
    assert record is not None
    _place_caret_after_record(backend, record.visible_text)
    backend.selection_readback = record.visible_text
    _run(session, "cap", "cap that")
    selected = [
        event
        for event in diagnostic_events
        if event.utterance_id == "cap"
    ]
    explanation = _explanation_from_events(*selected)
    # The timing line is measured wall-clock; the masked JSON still compares
    # its categorical fields (route, statuses, capture source).
    return (
        explanation.render_concise(
            layers=frozenset(EXPLANATION_LAYERS) - {"timing"},
        ),
        explanation.to_json(),
    )


def _without_ids_and_timings(value: str) -> Any:
    payload = json.loads(value)
    variable_names = {
        # Measured wall-clock barrier wait; renders to 3 decimals, so two runs
        # of the same scenario differ by a microsecond.
        "barrier_wait_ms",
        "candidate_id",
        "chain_id",
        "created_at",
        "deadline_lateness_ms",
        "decode_duration_ms",
        "elapsed_ms",
        "execute_ms",
        "latency_ms",
        "plan_ms",
        "program_id",
        "proposal_id",
        "snapshot_id",
        "state_transaction_id",
        "target_evidence_id",
        "transaction_id",
    }
    payload["terminal"]["snapshot_id"] = "<variable>"
    for entry in payload["entries"]:
        for field in entry["fields"]:
            if (
                field["name"] in variable_names
                or field["name"].endswith("_duration_ms")
                or (
                    entry["code"] == "timing.ledger"
                    and field["name"].endswith(("_ms", "_ms_total"))
                )
            ):
                field["value"] = "<variable>"
    return payload
