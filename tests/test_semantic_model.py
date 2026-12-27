# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from dataclasses import FrozenInstanceError

import pytest

from voice_muffin.commands.model import (
    ActionPlan,
    ActionPreconditions,
    ActivateWindowStep,
    Chord,
    CommandMatch,
    CommandSpec,
    OpActivateWindow,
    OpKeyTap,
    OpSelectText,
    ResolvedTextTarget,
    ResolvedWindowTarget,
    SelectTextRangeStep,
    SlotSpec,
)
from voice_muffin.commands.plan_validation import (
    INVALID_SEMANTIC_PLAN,
    validate_action_plan,
)
from voice_muffin.commands.planner import build_plan
from voice_muffin.context.model import ElementRef, WindowRef
from voice_muffin.platform.base import BackendInfo
from voice_muffin.platform.effects import (
    _is_platform_affecting,
    _requires_active_window_preflight,
)

WINDOW_REF = WindowRef("test", "window")


def window_target() -> ResolvedWindowTarget:
    return ResolvedWindowTarget(
        ref=WINDOW_REF,
        title="Voice Muffin",
        app_name="Code",
        score=42,
        spoken_tokens=("voice", "muffin"),
    )


def text_target() -> ResolvedTextTarget:
    return ResolvedTextTarget(
        text="player count",
        source="document",
        start_offset=6,
        end_offset=18,
        context_before="alpha ",
        context_after=" omega",
        occurrence_index=0,
        total_occurrences=1,
        focus_ref=ElementRef("test", "editor"),
    )


def test_semantic_targets_and_backend_capability_defaults_are_frozen() -> None:
    target = window_target()

    with pytest.raises(FrozenInstanceError):
        target.title = "changed"  # type: ignore[misc]

    assert BackendInfo().capabilities.can_activate_window is False
    assert BackendInfo().capabilities.can_select_text_range is False


def test_planner_builds_semantic_ops_from_resolved_targets() -> None:
    activate_spec = CommandSpec(
        id="window.activate",
        spoken_patterns=("switch",),
        slots={"target": SlotSpec("target", "open_window")},
        steps=(ActivateWindowStep("target"),),
        auto_release=False,
        window_precondition=False,
    )
    select_spec = CommandSpec(
        id="text.select",
        spoken_patterns=("select",),
        slots={"phrase": SlotSpec("phrase", "document_text")},
        steps=(SelectTextRangeStep("phrase"),),
        auto_release=False,
    )

    activate = build_plan(
        CommandMatch("window.activate", {"target": window_target()}, 1, 0),
        activate_spec,
        "utt",
    )
    select = build_plan(
        CommandMatch("text.select", {"phrase": text_target()}, 1, 0),
        select_spec,
        "utt",
    )

    assert activate.ops == (OpActivateWindow(window_target()),)
    assert select.ops == (OpSelectText(text_target()),)


def test_complete_plan_validation_fails_closed_for_semantic_shapes() -> None:
    activation = OpActivateWindow(window_target())
    selection = OpSelectText(text_target())

    assert validate_action_plan(_plan((activation,))) is None
    assert (
        validate_action_plan(
            _plan(
                (selection,),
                ActionPreconditions(expected_active_window=WINDOW_REF),
            )
        )
        is None
    )
    assert validate_action_plan(_plan((activation, OpKeyTap(Chord("a"))))) == (
        INVALID_SEMANTIC_PLAN
    )
    assert validate_action_plan(_plan((selection,))) == INVALID_SEMANTIC_PLAN
    assert (
        validate_action_plan(
            _plan(
                (activation,),
                ActionPreconditions(expected_active_window=WINDOW_REF),
            )
        )
        == INVALID_SEMANTIC_PLAN
    )


def test_platform_effect_and_preflight_predicates_are_independent() -> None:
    ordinary = OpKeyTap(Chord("a"))
    activation = OpActivateWindow(window_target())
    selection = OpSelectText(text_target())

    assert _is_platform_affecting(ordinary)
    assert _requires_active_window_preflight(ordinary)
    assert _is_platform_affecting(activation)
    assert not _requires_active_window_preflight(activation)
    assert _is_platform_affecting(selection)
    assert _requires_active_window_preflight(selection)


def _plan(
    ops: tuple[object, ...],
    preconditions: ActionPreconditions = ActionPreconditions(),
) -> ActionPlan:
    return ActionPlan(
        plan_id="semantic",
        ops=ops,  # type: ignore[arg-type]
        source_utterance_id="utt",
        risk="low",
        preconditions=preconditions,
    )
