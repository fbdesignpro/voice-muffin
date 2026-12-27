# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from dataclasses import replace
from pathlib import Path

import pytest

from voice_muffin.commands.loader import load_command_packs, load_pack_file
from voice_muffin.commands.model import (
    ActionPreconditions,
    Chord,
    MoveCaretToTextStep,
    OpKeyTap,
    OpMoveCaretToText,
)
from voice_muffin.commands.plan_validation import (
    INVALID_SEMANTIC_PLAN,
    validate_action_plan,
)
from voice_muffin.commands.resolver import CommandResolver, TextResolution
from voice_muffin.context.model import (
    CapabilityReport,
    ContextSnapshot,
    SelectionContext,
    SurroundingTextContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.core.config import ContextConfig
from voice_muffin.platform.base import (
    EffectEvidence,
    ExecutionResult,
    WindowRefComparison,
)
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.platform.effects import (
    _is_platform_affecting,
    _requires_active_window_preflight,
)
from voice_muffin.platform.windows.executor import WindowsBackend
from voice_muffin.platform.windows.keyboard import KeyboardController
from voice_muffin.platform.windows.uia import UnavailableUiaCapture
from voice_muffin.recognition.arbitration import Phase3CandidateArbitrator
from voice_muffin.recognition.model import RecognitionCandidate

ACTIVE_REF = WindowRef("test", "active")
PACKS = Path("config/commands")


def test_caret_pack_entries_are_active_with_the_settled_contract() -> None:
    loaded = load_command_packs(PACKS)
    by_id = {spec.id: spec for spec in loaded.specs}

    before = by_id["edit.cursor_before_text"]
    after = by_id["edit.cursor_after_text"]
    assert before.steps == (MoveCaretToTextStep("phrase", "before"),)
    assert after.steps == (MoveCaretToTextStep("phrase", "after"),)
    for spec in (before, after):
        assert spec.active
        assert spec.inactive_reason is None
        assert spec.risk == "medium"
        assert not spec.auto_release
        assert spec.window_precondition


@pytest.mark.parametrize(
    ("command_id", "utterance", "edge"),
    [
        ("edit.cursor_before_text", "cursor before target", "before"),
        ("edit.cursor_before_text", "cursor at target", "before"),
        ("edit.cursor_before_text", "insert at target", "before"),
        ("edit.cursor_after_text", "cursor after target", "after"),
    ],
)
def test_active_caret_contract_builds_one_guarded_operation(
    command_id: str,
    utterance: str,
    edge: str,
) -> None:
    loaded = load_command_packs(PACKS)
    spec = next(value for value in loaded.specs if value.id == command_id)
    resolver = CommandResolver(
        (replace(spec, active=True, inactive_reason=None),),
        capabilities=CapabilityReport(can_move_caret_to_text=True),
    )

    result = resolver.resolve(utterance, "utt", _snapshot())

    assert result.plan is not None
    assert len(result.plan.ops) == 1
    op = result.plan.ops[0]
    assert isinstance(op, OpMoveCaretToText)
    assert op.edge == edge
    assert op.target.text == "target"
    assert result.plan.preconditions == ActionPreconditions(
        expected_active_window=ACTIVE_REF
    )
    assert validate_action_plan(result.plan) is None
    assert _is_platform_affecting(op)
    assert _requires_active_window_preflight(op)


@pytest.mark.parametrize(
    ("command_id", "utterance"),
    [
        ("edit.cursor_before_text", "cursor before target"),
        ("edit.cursor_before_text", "cursor at target"),
        ("edit.cursor_before_text", "insert at target"),
        ("edit.cursor_after_text", "cursor after target"),
    ],
)
def test_caret_phrases_are_general_owned_open_tails_without_navigation_collision(
    command_id: str,
    utterance: str,
) -> None:
    loaded = load_command_packs(PACKS)
    specs = tuple(
        replace(spec, active=True, inactive_reason=None)
        if spec.id == command_id
        else spec
        for spec in loaded.specs
    )
    resolver = CommandResolver(
        specs,
        capabilities=CapabilityReport(can_move_caret_to_text=True),
    )
    candidate = RecognitionCandidate(
        source="general",
        text=utterance,
        tokens=tuple(utterance.split()),
    )

    result = Phase3CandidateArbitrator().resolve(
        (candidate,),
        resolver,
        "utt",
        _snapshot(),
    )

    assert result.status == "selected"
    assert result.selected_source == "general"
    assert result.selected is not None
    assert result.selected.shape == "free_text"
    assert result.selected.resolution.target_resolution_deferred
    assert result.selected.program is not None
    assert result.selected.program.form == "open_tail_command_payload"
    assert result.selected.program.open_tail_command is not None
    assert result.selected.program.open_tail_command.command_id == command_id


def test_caret_plan_validation_rejects_mixed_or_unguarded_shapes() -> None:
    result = _active_caret_resolution()
    assert result.plan is not None
    op = result.plan.ops[0]

    unguarded = replace(result.plan, preconditions=ActionPreconditions())
    mixed = replace(result.plan, ops=(op, OpKeyTap(chord=_up_chord())))
    invalid_edge = replace(
        result.plan,
        ops=(replace(op, edge="middle"),),  # type: ignore[arg-type]
    )

    assert validate_action_plan(unguarded) == INVALID_SEMANTIC_PLAN
    assert validate_action_plan(mixed) == INVALID_SEMANTIC_PLAN
    assert validate_action_plan(invalid_edge) == INVALID_SEMANTIC_PLAN


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ("{ target: phrase, edge: middle }", "Input should be 'before' or 'after'"),
        ("{ edge: before }", "Field required"),
    ],
)
def test_loader_rejects_invalid_caret_payloads(
    tmp_path: Path,
    payload: str,
    message: str,
) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        f"""
schema_version: 1
category:
  id: test_1
  label: Test 1
commands:
  bad.caret:
    spoken: ["cursor before <phrase>"]
    slots: {{ phrase: {{ type: document_text }} }}
    auto_release: false
    do: [ {{ move_caret_to_text: {payload} }} ]
""",
        encoding="utf-8",
    )

    loaded = load_pack_file(path)

    assert loaded.has_errors
    assert any(message in diagnostic.message for diagnostic in loaded.diagnostics)


def test_caret_capability_and_dry_run_execution_are_active() -> None:
    def insert_all(count: int, records: object, size: int) -> int:
        del records, size
        return count

    dryrun = DryRunBackend(current_foreground_stamp=ACTIVE_REF)
    windows = _PreflightWindowsBackend(
        keyboard=KeyboardController(send_input=insert_all),
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
    )
    result = _active_caret_resolution()
    assert result.plan is not None

    assert dryrun.info().capabilities.can_move_caret_to_text
    assert windows.info().capabilities.can_move_caret_to_text
    executed = dryrun.execute(result.plan)
    assert executed.status == "success"
    assert executed.executed_ops == executed.total_ops == 1
    assert "operation=move_caret_to_text" in executed.details


def test_effect_evidence_is_typed_and_dry_run_forced_results_preserve_it() -> None:
    assert ExecutionResult("success").effect_evidence is EffectEvidence.NOT_APPLICABLE
    with pytest.raises(TypeError, match="EffectEvidence"):
        ExecutionResult("success", effect_evidence="verified")  # type: ignore[arg-type]

    result = _active_caret_resolution()
    assert result.plan is not None
    op = result.plan.ops[0]
    assert isinstance(op, OpMoveCaretToText)
    backend = DryRunBackend(current_foreground_stamp=ACTIVE_REF)
    backend.set_semantic_outcome(
        (op.target, op.edge),
        "success",
        executed_ops=1,
        effect_evidence=EffectEvidence.VERIFIED,
    )

    executed = backend.execute(result.plan)

    assert executed.effect_evidence is EffectEvidence.VERIFIED
    assert executed.executed_ops == executed.total_ops == 1


def _active_caret_resolution() -> TextResolution:
    loaded = load_command_packs(PACKS)
    spec = next(
        value for value in loaded.specs if value.id == "edit.cursor_before_text"
    )
    resolver = CommandResolver(
        (replace(spec, active=True, inactive_reason=None),),
        capabilities=CapabilityReport(can_move_caret_to_text=True),
    )
    return resolver.resolve("cursor before target", "utt", _snapshot())


def _snapshot() -> ContextSnapshot:
    info = WindowInfo(
        ACTIVE_REF,
        title="Editor",
        app_name="Code",
        is_active=True,
        is_visible=True,
    )
    return ContextSnapshot(
        snapshot_id="endpoint",
        windows=WindowCatalog(active_window=ACTIVE_REF, windows=(info,)),
        selection=SelectionContext(text="", is_collapsed=True),
        surrounding_text=SurroundingTextContext(before="left target", after=" right"),
    )


def _up_chord() -> Chord:
    return Chord("up")


class _PreflightWindowsBackend(WindowsBackend):
    def read_foreground_stamp(self) -> WindowRef | None:
        return ACTIVE_REF

    def compare_window_refs(
        self,
        expected: WindowRef,
        current: WindowRef,
    ) -> WindowRefComparison:
        return WindowRefComparison(
            matches=expected == current,
            strength="full",
            compared_components=("test",),
        )
