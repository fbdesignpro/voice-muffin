# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from voice_muffin.commands.loader import load_pack_file
from voice_muffin.commands.model import (
    ActionPlan,
    ActionPreconditions,
    Chord,
    CommandSpec,
    OpKeyTap,
    OpSetWindowState,
)
from voice_muffin.commands.plan_validation import (
    INVALID_SEMANTIC_PLAN,
    contains_semantic_op,
    validate_action_plan,
)
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.context.model import (
    CapabilityReport,
    ContextSnapshot,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.platform.dryrun import DryRunBackend, describe_op
from voice_muffin.platform.effects import (
    _is_platform_affecting,
    _requires_active_window_preflight,
)

PACKS = Path("config/commands")
ACTIVE_REF = WindowRef("fixture", "active")


@pytest.mark.parametrize(
    ("utterance", "command_id", "state"),
    [
        ("maximize window", "window.maximize", "maximize"),
        ("minimize window", "window.minimize", "minimize"),
        ("restore window", "window.restore", "restore"),
    ],
)
def test_shipped_window_state_commands_bind_the_reliable_active_window(
    utterance: str,
    command_id: str,
    state: str,
) -> None:
    resolver = CommandResolver(
        _window_state_specs(),
        capabilities=CapabilityReport(can_set_window_state=True),
    )

    result = resolver.resolve(utterance, "utt", _snapshot())

    assert result.rejection_reason is None
    assert result.matches[0].command_id == command_id
    spec = next(spec for spec in _window_state_specs() if spec.id == command_id)
    assert spec.spoken_patterns == (utterance,)
    assert spec.risk == "medium"
    assert not spec.auto_release
    assert spec.window_precondition
    assert spec.composition.sequence_policy == "single_only"
    assert spec.slots == {}
    assert result.plan is not None
    assert result.plan.ops == (OpSetWindowState(state),)
    assert result.plan.preconditions == ActionPreconditions(
        expected_active_window=ACTIVE_REF
    )
    assert validate_action_plan(result.plan) is None
    assert contains_semantic_op(result.plan)
    assert _is_platform_affecting(result.plan.ops[0])
    assert _requires_active_window_preflight(result.plan.ops[0])


def test_window_state_resolution_reports_capability_and_context_failures() -> None:
    spec = _window_state_specs()[0]
    unsupported = CommandResolver((spec,)).resolve(
        "maximize window",
        "unsupported",
        _snapshot(),
    )
    unavailable = CommandResolver(
        (spec,),
        capabilities=CapabilityReport(can_set_window_state=True),
    ).resolve(
        "maximize window",
        "unavailable",
        _snapshot(include_active=False),
    )
    torn = CommandResolver(
        (spec,),
        capabilities=CapabilityReport(can_set_window_state=True),
    ).resolve(
        "maximize window",
        "torn",
        _snapshot(torn_active=True),
    )

    assert unsupported.rejection_reason == "unsupported"
    assert unsupported.rejection_details == "missing capability: can_set_window_state"
    assert unsupported.plan is None
    assert unavailable.rejection_reason == "context_unavailable"
    assert unavailable.rejection_details == "reliable active window is unavailable"
    assert unavailable.plan is None
    assert torn.rejection_reason == "context_unavailable"
    assert torn.rejection_details == "reliable active window is unavailable"
    assert torn.plan is None


@pytest.mark.parametrize(
    ("command_body", "message"),
    [
        (
            """
    spoken: ["state window"]
    window_precondition: true
    do: [{set_window_state: maximize}]
""",
            "semantic commands must set auto_release: false",
        ),
        (
            """
    spoken: ["state window"]
    auto_release: false
    window_precondition: false
    do: [{set_window_state: maximize}]
""",
            "must retain window_precondition: true",
        ),
        (
            """
    spoken: ["state <target>"]
    slots: {target: {type: choice, choices: {window: window}}}
    auto_release: false
    window_precondition: true
    do: [{set_window_state: maximize}]
""",
            "set_window_state takes no slots",
        ),
        (
            """
    spoken: ["state window"]
    auto_release: false
    window_precondition: true
    sequence_policy: sequence_safe
    do: [{set_window_state: maximize}]
""",
            "set_window_state is single_only",
        ),
        (
            """
    spoken: ["state window"]
    auto_release: false
    window_precondition: true
    do: [{set_window_state: maximize}, {key: up}]
""",
            "semantic action must be the command's only step",
        ),
    ],
)
def test_loader_rejects_unsafe_window_state_command_shapes(
    tmp_path: Path,
    command_body: str,
    message: str,
) -> None:
    pack = tmp_path / "window-state.yaml"
    pack.write_text(
        f"""
schema_version: 1
category:
  id: test_1
  label: Test 1
commands:
  unsafe.window:
{command_body}
""",
        encoding="utf-8",
    )

    result = load_pack_file(pack)

    assert result.has_errors
    assert message in "\n".join(item.message for item in result.diagnostics)


def test_loader_rejects_unknown_window_state_action(tmp_path: Path) -> None:
    pack = tmp_path / "window-state.yaml"
    pack.write_text(
        """
schema_version: 1
category:
  id: test_2
  label: Test 2
commands:
  unsafe.window:
    spoken: ["tile window"]
    auto_release: false
    window_precondition: true
    do: [{set_window_state: tile}]
""",
        encoding="utf-8",
    )

    result = load_pack_file(pack)

    assert result.has_errors
    assert "maximize" in result.diagnostics[0].message
    assert "minimize" in result.diagnostics[0].message
    assert "restore" in result.diagnostics[0].message


def test_plan_validation_rejects_unguarded_mixed_and_unknown_window_states() -> None:
    valid = _plan(OpSetWindowState("maximize"))
    unguarded = replace(valid, preconditions=ActionPreconditions())
    mixed = replace(valid, ops=(*valid.ops, OpKeyTap(Chord("up"))))
    unknown = replace(
        valid,
        ops=(OpSetWindowState("tile"),),  # type: ignore[arg-type]
    )

    assert validate_action_plan(valid) is None
    assert validate_action_plan(unguarded) == INVALID_SEMANTIC_PLAN
    assert validate_action_plan(mixed) == INVALID_SEMANTIC_PLAN
    assert validate_action_plan(unknown) == INVALID_SEMANTIC_PLAN


def test_dryrun_advertises_renders_and_forces_window_state_outcomes() -> None:
    backend = DryRunBackend()
    active = backend.platform_context.windows.active_window
    assert active is not None
    plan = ActionPlan(
        plan_id="state",
        ops=(OpSetWindowState("maximize"),),
        source_utterance_id="utt",
        risk="medium",
        preconditions=ActionPreconditions(expected_active_window=active),
    )

    success = backend.execute(plan)
    backend.set_semantic_outcome(
        ("set_window_state", "maximize"),
        "permission_denied",
        "forced state refusal",
    )
    refused = backend.execute(plan)

    assert backend.info().capabilities.can_set_window_state
    assert success.status == "success"
    assert success.executed_ops == success.total_ops == 1
    assert "operation=set_window_state" in success.details
    assert describe_op(plan.ops[0]) == ("set_window_state", "maximize")
    assert refused.status == "permission_denied"
    assert refused.details == "forced state refusal"
    assert refused.executed_ops == 0
    assert refused.total_ops == 1


def _window_state_specs() -> tuple[CommandSpec, ...]:
    loaded = load_pack_file(PACKS / "core.windows.yaml")
    assert not loaded.has_errors
    command_ids = {"window.maximize", "window.minimize", "window.restore"}
    return tuple(spec for spec in loaded.specs if spec.id in command_ids)


def _snapshot(
    *,
    include_active: bool = True,
    torn_active: bool = False,
) -> ContextSnapshot:
    windows = (
        (
            WindowInfo(
                ref=ACTIVE_REF,
                title="Active",
                app_name="fixture",
                is_active=True,
                is_visible=True,
            ),
        )
        if include_active
        else ()
    )
    return ContextSnapshot(
        snapshot_id="context",
        environment_generation=1,
        windows=WindowCatalog(
            active_window=ACTIVE_REF if include_active or torn_active else None,
            windows=() if torn_active else windows,
        ),
        capabilities=CapabilityReport(can_set_window_state=True),
    )


def _plan(op: OpSetWindowState) -> ActionPlan:
    return ActionPlan(
        plan_id="state",
        ops=(op,),
        source_utterance_id="utt",
        risk="medium",
        preconditions=ActionPreconditions(expected_active_window=ACTIVE_REF),
    )
