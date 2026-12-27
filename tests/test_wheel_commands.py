# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from voice_muffin.commands.loader import PackLoadResult, load_command_packs, load_pack_file
from voice_muffin.commands.matcher import CommandMatcher
from voice_muffin.commands.model import (
    MAX_MOUSE_WHEEL_NOTCHES,
    ActionPlan,
    CommandSpec,
    MouseWheelDirection,
    OpKeyTap,
    OpMouseWheel,
)
from voice_muffin.commands.planner import PlanBuildError, build_plan
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.context.model import ContextSnapshot
from voice_muffin.platform.base import EffectEvidence
from voice_muffin.platform.dryrun import DryRunBackend, format_op, summarize_ops
from voice_muffin.recognition.grammar import grammar_words_for_specs
from voice_muffin.recognition.model import RecognitionCandidate

NAVIGATION_PACK = Path("config/commands/core.navigation.yaml")


@pytest.fixture(scope="module")
def navigation_specs() -> dict[str, CommandSpec]:
    loaded = load_pack_file(NAVIGATION_PACK)
    assert not loaded.has_errors, loaded.diagnostics
    return {spec.id: spec for spec in loaded.specs}


@pytest.mark.parametrize("direction", ["up", "down"])
def test_shipped_wheel_commands_honor_authored_defaults(
    navigation_specs: dict[str, CommandSpec], direction: MouseWheelDirection
) -> None:
    authored = yaml.safe_load(NAVIGATION_PACK.read_text(encoding="utf-8"))
    command_id = f"core.navigation.wheel_{direction}"
    default = authored["commands"][command_id]["slots"]["n"]["default"]
    spec = navigation_specs[command_id]
    backend = DryRunBackend()
    snapshot = ContextSnapshot(
        snapshot_id="wheel-context",
        windows=backend.platform_context.windows,
        capabilities=backend.info().capabilities,
    )

    result = CommandResolver(
        tuple(navigation_specs.values()), capabilities=backend.info().capabilities
    ).resolve(f"wheel {direction}", "wheel-default", snapshot)

    assert type(default) is int and 1 <= default <= MAX_MOUSE_WHEEL_NOTCHES
    assert spec.slots["n"].default == default
    assert result.rejection_reason is None
    assert result.matches[0].command_id == command_id
    assert result.matches[0].slot_values == {"n": default}
    assert result.plan is not None
    assert result.plan.ops == (OpMouseWheel(direction, default),)
    assert spec.window_precondition
    assert not spec.auto_release
    assert spec.composition.sequence_policy == "single_only"


@pytest.mark.parametrize("direction", ["up", "down"])
def test_shipped_scroll_commands_center_the_live_foreground_with_wheel_defaults(
    navigation_specs: dict[str, CommandSpec], direction: MouseWheelDirection
) -> None:
    authored = yaml.safe_load(NAVIGATION_PACK.read_text(encoding="utf-8"))
    command_id = f"core.navigation.scroll_{direction}"
    wheel_id = f"core.navigation.wheel_{direction}"
    default = authored["commands"][command_id]["slots"]["n"]["default"]
    wheel_default = authored["commands"][wheel_id]["slots"]["n"]["default"]
    spec = navigation_specs[command_id]

    plan = _plan_for(spec, f"scroll {direction}")

    # Matching wheel defaults are part of the scroll-command compatibility contract.
    assert default == wheel_default
    assert spec.slots["n"].default == default
    assert plan.ops == (OpMouseWheel(direction, default, "active_window_center"),)
    assert not spec.window_precondition
    assert not spec.auto_release
    assert spec.composition.sequence_policy == "single_only"


@pytest.mark.parametrize("direction", ["up", "down"])
@pytest.mark.parametrize(("spoken_count", "count"), [("one", 1), ("five", 5), ("99", 99)])
def test_explicit_scroll_counts_map_directly_to_centered_wheel_notches(
    navigation_specs: dict[str, CommandSpec],
    direction: MouseWheelDirection,
    spoken_count: str,
    count: int,
) -> None:
    spec = navigation_specs[f"core.navigation.scroll_{direction}"]
    assert _plan_for(spec, f"scroll {direction} {spoken_count}").ops == (
        OpMouseWheel(direction, count, "active_window_center"),
    )


@pytest.mark.parametrize("direction", ["up", "down"])
@pytest.mark.parametrize(
    ("spoken_count", "count"), [("one", 1), ("five", 5), ("27", 27), ("ninety nine", 99)]
)
def test_explicit_wheel_counts_are_not_multiplied_by_the_default(
    navigation_specs: dict[str, CommandSpec],
    direction: MouseWheelDirection,
    spoken_count: str,
    count: int,
) -> None:
    spec = navigation_specs[f"core.navigation.wheel_{direction}"]
    assert _plan_for(spec, f"wheel {direction} {spoken_count}").ops == (
        OpMouseWheel(direction, count),
    )


@pytest.mark.parametrize("direction", ["up", "down"])
@pytest.mark.parametrize(
    ("family", "pointer_target"), [("wheel", "current"), ("scroll", "active_window_center")]
)
def test_full_wheel_and_scroll_commands_send_the_maximum_count(
    navigation_specs: dict[str, CommandSpec],
    direction: MouseWheelDirection,
    family: str,
    pointer_target: str,
) -> None:
    command_id = f"core.navigation.{family}_{direction}_full"
    spec = navigation_specs[command_id]
    backend = DryRunBackend()
    snapshot = ContextSnapshot(
        snapshot_id="wheel-full-context",
        windows=backend.platform_context.windows,
        capabilities=backend.info().capabilities,
    )

    # Resolve against the whole pack: "full" must not fall to the counted command
    # or to "full <n>" (word right).
    result = CommandResolver(
        tuple(navigation_specs.values()), capabilities=backend.info().capabilities
    ).resolve(f"{family} {direction} full", "wheel-full", snapshot)

    assert result.rejection_reason is None
    assert result.matches[0].command_id == command_id
    assert result.plan is not None
    # "full" is defined as the largest count a wheel action accepts.
    assert result.plan.ops == (
        OpMouseWheel(direction, MAX_MOUSE_WHEEL_NOTCHES, pointer_target),  # type: ignore[arg-type]
    )
    # Each "full" command keeps its counted family's targeting and composition.
    counted = navigation_specs[f"core.navigation.{family}_{direction}"]
    assert spec.window_precondition == counted.window_precondition
    assert not spec.auto_release
    assert spec.composition.sequence_policy == "single_only"


@pytest.mark.parametrize("direction", ["up", "down"])
@pytest.mark.parametrize("count", ["zero", "0", "100", "one hundred", "minus one"])
def test_out_of_range_spoken_counts_do_not_match_a_wheel_command(
    navigation_specs: dict[str, CommandSpec], direction: str, count: str
) -> None:
    spec = navigation_specs[f"core.navigation.wheel_{direction}"]
    assert not CommandMatcher((spec,)).match(f"wheel {direction} {count}")


@pytest.mark.parametrize("direction", ["up", "down"])
def test_shipped_page_commands_still_honor_their_own_authored_defaults(
    navigation_specs: dict[str, CommandSpec], direction: str
) -> None:
    authored = yaml.safe_load(NAVIGATION_PACK.read_text(encoding="utf-8"))
    command_id = f"core.navigation.page_{direction}"
    slot = authored["commands"][command_id].get("slots", {}).get(
        "n", authored["slot_defaults"]["n"]
    )

    plan = _plan_for(navigation_specs[command_id], f"page {direction}")

    assert len(plan.ops) == 1
    op = plan.ops[0]
    assert isinstance(op, OpKeyTap)
    assert op.repeat == slot["default"]
    assert op.chord.key == ("pgup" if direction == "up" else "pgdown")


@pytest.mark.parametrize("default", [1, 3, 7])
def test_wheel_slot_overrides_are_local_and_explicit_counts_override_them(
    tmp_path: Path, default: int
) -> None:
    pack = _fixture_pack()
    pack["slot_defaults"] = {"n": {"type": "integer", "min": 1, "max": 99, "default": 2}}
    pack["commands"]["fixture.wheel"]["slots"]["n"]["default"] = default
    pack["commands"]["fixture.page"] = {
        "spoken": ["page down [<n>]"],
        "auto_release": False,
        "do": [{"key": {"chord": "pgdown", "repeat": "{n}"}}],
    }
    loaded = _load_fixture(tmp_path, pack)
    assert not loaded.has_errors, loaded.diagnostics
    specs = {spec.id: spec for spec in loaded.specs}

    assert _plan_for(specs["fixture.wheel"], "wheel down").ops == (OpMouseWheel("down", default),)
    assert _plan_for(specs["fixture.wheel"], "wheel down five").ops == (OpMouseWheel("down", 5),)
    page_op = _plan_for(specs["fixture.page"], "page down").ops[0]
    assert isinstance(page_op, OpKeyTap)
    assert page_op.repeat == 2


def test_omitted_action_count_defaults_to_one_independently_of_the_spoken_slot(
    tmp_path: Path,
) -> None:
    pack = _fixture_pack()
    pack["commands"]["fixture.wheel"]["do"] = [{"wheel": {"direction": "down"}}]
    loaded = _load_fixture(tmp_path, pack)
    assert not loaded.has_errors

    assert _plan_for(loaded.specs[0], "wheel down").ops == (OpMouseWheel("down", 1),)


@pytest.mark.parametrize("notches", [1, "7", 99])
def test_literal_action_counts_load_and_plan(tmp_path: Path, notches: int | str) -> None:
    pack = _fixture_pack()
    pack["commands"]["fixture.wheel"]["do"][0]["wheel"]["notches"] = notches
    loaded = _load_fixture(tmp_path, pack)
    assert not loaded.has_errors

    assert _plan_for(loaded.specs[0], "wheel down").ops == (OpMouseWheel("down", int(notches)),)


@pytest.mark.parametrize(
    "payload",
    [
        {"direction": "left", "notches": 1},
        {"notches": 1},
        {"direction": "down", "notches": 0},
        {"direction": "down", "notches": -1},
        {"direction": "down", "notches": 100},
        {"direction": "down", "notches": "100"},
        {"direction": "down", "notches": True},
        {"direction": "down", "notches": 1.5},
        {"direction": "down", "notches": None},
        {"direction": "down", "notches": "{missing}"},
        {"direction": "down", "notches": "{text}"},
        {"direction": "down", "notches": 1, "pointer_target": "focused_control"},
        {"direction": "down", "notches": 1, "button": "left"},
    ],
)
def test_loader_rejects_invalid_wheel_actions(tmp_path: Path, payload: dict[str, Any]) -> None:
    pack = _fixture_pack()
    pack["commands"]["fixture.wheel"]["do"] = [{"wheel": payload}]
    pack["commands"]["fixture.wheel"]["slots"]["text"] = {"type": "dictation"}

    loaded = _load_fixture(tmp_path, pack)

    assert loaded.has_errors
    assert not loaded.specs
    assert any(diagnostic.severity == "error" for diagnostic in loaded.diagnostics)


@pytest.mark.parametrize("notches", [0, 100, True, 1.5, "100", None])
def test_planning_rechecks_resolved_slot_counts_before_input(
    navigation_specs: dict[str, CommandSpec], notches: Any
) -> None:
    spec = navigation_specs["core.navigation.wheel_down"]
    match = CommandMatcher((spec,)).match("wheel down")[0]
    malformed_match = replace(match, slot_values={"n": notches})

    with pytest.raises(PlanBuildError):
        build_plan(malformed_match, spec, "invalid-count")


@pytest.mark.parametrize("notches", [0, -1, 100, True, 1.5, "2"])
def test_wheel_operations_reject_invalid_counts(notches: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        OpMouseWheel("down", notches)


def test_wheel_operations_reject_horizontal_directions() -> None:
    with pytest.raises(ValueError, match="direction"):
        OpMouseWheel("left", 1)  # type: ignore[arg-type]


def test_wheel_operations_reject_unknown_pointer_targets() -> None:
    with pytest.raises(ValueError, match="pointer target"):
        OpMouseWheel("down", 1, "focused_control")  # type: ignore[arg-type]


def test_wheel_commands_remain_standalone() -> None:
    loaded = load_command_packs("config/commands")
    assert not loaded.has_errors, loaded.diagnostics

    text = "wheel down three up"
    result = CommandResolver(loaded.specs).resolve_program(
        RecognitionCandidate(
            source="general", text=text, tokens=tuple(text.split()), utterance_id="wheel-chain"
        ),
        "wheel-chain",
        ContextSnapshot(snapshot_id="context"),
    )

    assert result.program is None
    assert result.reason == "program_step_not_sequence_safe"
    assert result.fatal


def test_wheel_words_enter_the_existing_recognition_grammar(
    navigation_specs: dict[str, CommandSpec],
) -> None:
    wheels = tuple(spec for name, spec in navigation_specs.items() if ".wheel_" in name)
    words = grammar_words_for_specs(wheels, directive_specs=())

    assert {"wheel", "up", "down", "one", "ninety"} <= set(words)


def test_scroll_words_enter_the_existing_recognition_grammar(
    navigation_specs: dict[str, CommandSpec],
) -> None:
    scrolls = tuple(spec for name, spec in navigation_specs.items() if ".scroll_" in name)
    words = grammar_words_for_specs(scrolls, directive_specs=())

    assert {"scroll", "up", "down", "one", "ninety"} <= set(words)


def test_dryrun_records_and_describes_wheel_input_without_claiming_delivery() -> None:
    backend = DryRunBackend()
    before = backend.platform_context
    op = OpMouseWheel("down", 7)
    plan = ActionPlan("wheel-dryrun", (op,), "utterance", "low")

    result = backend.execute(plan)

    assert result.status == "success"
    assert (result.executed_ops, result.total_ops) == (1, 1)
    assert result.effect_evidence is EffectEvidence.NOT_APPLICABLE
    assert "notches=7; simulated=true" in result.details
    assert backend.ops == [op]
    assert backend.platform_context == before
    assert format_op(op) == "mouse_wheel(direction=down, notches=7)"
    assert summarize_ops(plan.ops) == format_op(op)


def test_dryrun_describes_centered_scroll_without_claiming_pointer_movement() -> None:
    backend = DryRunBackend()
    op = OpMouseWheel("up", 5, "active_window_center")
    plan = ActionPlan("scroll-dryrun", (op,), "utterance", "low")

    result = backend.execute(plan)

    assert result.status == "success"
    assert (result.executed_ops, result.total_ops) == (1, 1)
    assert result.effect_evidence is EffectEvidence.NOT_APPLICABLE
    assert "pointer_target=active_window_center" in result.details
    assert "simulated=true" in result.details
    assert format_op(op) == (
        "mouse_wheel(direction=up, notches=5, pointer_target=active_window_center)"
    )


def _plan_for(spec: CommandSpec, utterance: str) -> ActionPlan:
    matches = CommandMatcher((spec,)).match(utterance)
    assert len(matches) == 1
    return build_plan(matches[0], spec, "wheel-fixture")


def _fixture_pack() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "category": {"id": "wheel", "label": "Wheel"},
        "commands": {
            "fixture.wheel": {
                "spoken": ["wheel down [<n>]"],
                "slots": {"n": {"type": "integer", "min": 1, "max": 99, "default": 7}},
                "auto_release": False,
                "do": [{"wheel": {"direction": "down", "notches": "{n}"}}],
            },
        },
    }


def _load_fixture(tmp_path: Path, pack: dict[str, Any]) -> PackLoadResult:
    path = tmp_path / "wheel.yaml"
    path.write_text(yaml.safe_dump(pack), encoding="utf-8")
    return load_pack_file(path)
