# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from typing import Any

import pytest

from voice_muffin.commands.matcher import CommandMatcher
from voice_muffin.commands.model import (
    Chord,
    CommandMatch,
    CommandSpec,
    DeleteLastDictationStep,
    IdentifierStyle,
    InsertDictationStep,
    InsertIdentifierStep,
    KeysStep,
    KeyStep,
    ModifierStep,
    OpKeyTap,
    OpModifierDown,
    OpModifierUp,
    OpSetMicState,
    OpSleep,
    OpText,
    ReservedStep,
    SelectLastDictationStep,
    SetMicStateStep,
    SlotSpec,
    SlotType,
    SnippetStep,
    TextStep,
    TransformLastDictationStep,
)
from voice_muffin.commands.planner import PlanBuildError, build_plan


def slot(name: str, slot_type: SlotType, **kwargs: Any) -> SlotSpec:
    return SlotSpec(name=name, type=slot_type, **kwargs)


def plan_for(spec: CommandSpec, utterance: str) -> tuple[Any, ...]:
    matches = CommandMatcher([spec]).match(utterance)
    assert len(matches) == 1
    return build_plan(matches[0], spec, "utt-1").ops


def test_delete_three_lines_expands_shifted_key_sequence_with_auto_release() -> None:
    spec = CommandSpec(
        id="edit.delete_lines",
        spoken_patterns=("delete [<n> | this] (line | lines)",),
        slots={"n": slot("n", "integer", min=1, max=99)},
        steps=(KeysStep(sequence="home, s-down:{n}, del"),),
        risk="medium",
    )

    ops = plan_for(spec, "delete three lines")

    assert ops == (
        OpModifierUp("shift"),
        OpModifierUp("ctrl"),
        OpKeyTap(Chord(key="home")),
        OpModifierDown("shift"),
        OpKeyTap(Chord(key="down"), repeat=3),
        OpModifierUp("shift"),
        OpKeyTap(Chord(key="del")),
    )


def test_right_five_preserves_auto_release_false_for_selection_composition() -> None:
    spec = CommandSpec(
        id="cursor.right",
        spoken_patterns=("right [<n>]",),
        slots={"n": slot("n", "integer", min=1, max=99, default=1)},
        steps=(KeyStep(Chord(key="right"), repeat_expr="{n}"),),
        auto_release=False,
    )

    assert plan_for(spec, "right five") == (OpKeyTap(Chord(key="right"), repeat=5),)


def test_snippet_places_cursor_at_marker_after_text_insert() -> None:
    spec = CommandSpec(
        id="code.ec_assert",
        spoken_patterns=("e c assert",),
        slots={},
        steps=(SnippetStep(template="EC_ASSERT($0);"),),
    )

    ops = plan_for(spec, "e c assert")

    assert ops == (
        OpModifierUp("shift"),
        OpModifierUp("ctrl"),
        OpText("EC_ASSERT();"),
        OpKeyTap(Chord(key="left"), repeat=2),
    )


def test_identifier_formatters_render_camel_and_prefixed_pascal() -> None:
    var_spec = CommandSpec(
        id="format.var",
        spoken_patterns=("var <dictation>",),
        slots={"dictation": slot("dictation", "dictation")},
        steps=(InsertIdentifierStep(slot="dictation", style=IdentifierStyle(case="camel")),),
        auto_release=False,
    )
    mps_spec = CommandSpec(
        id="format.mps",
        spoken_patterns=("m p s <dictation>",),
        slots={"dictation": slot("dictation", "dictation")},
        steps=(
            InsertIdentifierStep(
                slot="dictation",
                style=IdentifierStyle(case="pascal", prefix="mp_s"),
            ),
        ),
        auto_release=False,
    )

    assert plan_for(var_spec, "var player count") == (OpText("playerCount"),)
    assert plan_for(mps_spec, "m p s test value") == (OpText("mp_sTestValue"),)


def test_hold_shift_plan_contains_no_auto_release() -> None:
    spec = CommandSpec(
        id="mod.hold_shift",
        spoken_patterns=("[hold] shift",),
        slots={},
        steps=(ModifierStep(hold="shift"),),
        auto_release=False,
    )

    assert plan_for(spec, "hold shift") == (OpModifierDown("shift"),)


def test_swap_uses_explicit_modifier_sequence_without_auto_release() -> None:
    spec = CommandSpec(
        id="window.swap",
        spoken_patterns=("swap [<n>]",),
        slots={"n": slot("n", "integer", min=1, max=99, default=1)},
        steps=(KeysStep(sequence="ctrl:down/50ms, tab:{n}/50ms, ctrl:up"),),
        auto_release=False,
    )

    assert plan_for(spec, "swap") == (
        OpModifierDown("ctrl"),
        OpSleep(50),
        OpKeyTap(Chord(key="tab"), repeat=1, interval_ms=50),
        OpModifierUp("ctrl"),
    )


def test_optional_dictation_insert_emits_no_op_when_absent() -> None:
    spec = CommandSpec(
        id="edit.semi_continue",
        spoken_patterns=("semi [<text>]",),
        slots={"text": slot("text", "dictation")},
        steps=(TextStep(text=";"), InsertDictationStep(slot="text")),
    )

    assert plan_for(spec, "semi") == (
        OpModifierUp("shift"),
        OpModifierUp("ctrl"),
        OpText(";"),
    )
    assert plan_for(spec, "semi continue processing") == (
        OpModifierUp("shift"),
        OpModifierUp("ctrl"),
        OpText(";"),
        OpText("continue processing"),
    )


def test_key_chord_slot_substitutes_directly_without_string_round_trip() -> None:
    spec = CommandSpec(
        id="key.press",
        spoken_patterns=("press <keys>",),
        slots={"keys": slot("keys", "key_chord")},
        steps=(KeyStep(chord="{keys}"),),
        auto_release=False,
    )

    assert plan_for(spec, "press control zed") == (
        OpKeyTap(Chord(key="z", mods=frozenset({"ctrl"}))),
    )


def test_internal_only_mic_state_plan_has_no_auto_release_prefix() -> None:
    spec = CommandSpec(
        id="meta.sleep",
        spoken_patterns=("go to sleep",),
        slots={},
        steps=(SetMicStateStep(state="asleep"),),
    )

    assert plan_for(spec, "go to sleep") == (OpSetMicState(state="asleep"),)


def test_build_plan_rejects_mismatched_match_and_spec() -> None:
    spec = CommandSpec(
        id="cursor.up",
        spoken_patterns=("up",),
        slots={},
        steps=(KeyStep(Chord(key="up")),),
    )
    match = CommandMatch(
        command_id="cursor.down",
        slot_values={},
        literal_tokens_matched=1,
        priority=0,
    )

    with pytest.raises(PlanBuildError, match="does not match"):
        build_plan(match, spec, "utt-1")


def test_build_plan_rejects_missing_and_non_integer_repeat_slots() -> None:
    spec = CommandSpec(
        id="cursor.up",
        spoken_patterns=("up",),
        slots={"n": slot("n", "integer")},
        steps=(KeyStep(Chord(key="up"), repeat_expr="{n}"),),
    )

    with pytest.raises(PlanBuildError, match="Missing required slot"):
        build_plan(
            CommandMatch("cursor.up", {}, literal_tokens_matched=1, priority=0),
            spec,
            "utt-1",
        )

    with pytest.raises(PlanBuildError, match="must resolve to an integer"):
        build_plan(
            CommandMatch("cursor.up", {"n": ("five",)}, literal_tokens_matched=1, priority=0),
            spec,
            "utt-1",
        )


def test_build_plan_rejects_reserved_steps() -> None:
    spec = CommandSpec(
        id="future.command",
        spoken_patterns=("future",),
        slots={},
        steps=(ReservedStep(verb="transform_last_dictation"),),
    )

    with pytest.raises(PlanBuildError, match="reserved verb"):
        build_plan(
            CommandMatch("future.command", {}, literal_tokens_matched=1, priority=0),
            spec,
            "utt-1",
        )


def test_build_plan_creates_closed_last_dictation_intent_without_ops() -> None:
    spec = CommandSpec(
        id="text.select_that",
        spoken_patterns=("select that",),
        slots={},
        steps=(SelectLastDictationStep(),),
        auto_release=False,
    )
    match = CommandMatch(
        command_id=spec.id,
        slot_values={},
        literal_tokens_matched=2,
        priority=0,
    )

    plan = build_plan(match, spec, "utterance")

    assert plan.ops == ()
    assert plan.last_dictation_verb == "select"
    assert plan.guarded_text_intent is None


@pytest.mark.parametrize(
    ("step", "verb"),
    [
        (TransformLastDictationStep("cap"), "cap"),
        (TransformLastDictationStep("title"), "title"),
        (DeleteLastDictationStep(), "delete"),
    ],
)
def test_build_plan_creates_closed_last_dictation_mutation_without_ops(
    step: TransformLastDictationStep | DeleteLastDictationStep,
    verb: str,
) -> None:
    spec = CommandSpec(
        id="text.mutate_that",
        spoken_patterns=("mutate that",),
        slots={},
        steps=(step,),
        auto_release=False,
    )

    plan = build_plan(
        CommandMatch(
            command_id=spec.id,
            slot_values={},
            literal_tokens_matched=2,
            priority=0,
        ),
        spec,
        "utterance",
    )

    assert plan.ops == ()
    assert plan.last_dictation_verb == verb
    assert plan.guarded_text_intent is None


def test_build_plan_rejects_last_dictation_mixed_with_other_actions() -> None:
    spec = CommandSpec(
        id="invalid.select_that",
        spoken_patterns=("select that",),
        slots={},
        steps=(SelectLastDictationStep(), TextStep("unsafe")),
        auto_release=False,
    )
    match = CommandMatch(
        command_id=spec.id,
        slot_values={},
        literal_tokens_matched=2,
        priority=0,
    )

    with pytest.raises(PlanBuildError, match="only action"):
        build_plan(match, spec, "utterance")
