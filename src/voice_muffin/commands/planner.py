# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from hashlib import sha256
from typing import Any, cast

from voice_muffin.commands.characters import render_character_sequence
from voice_muffin.commands.chords import format_chord, parse_key_sequence
from voice_muffin.commands.model import (
    ActionPlan,
    ActivateWindowStep,
    CharacterSequence,
    Chord,
    CommandMatch,
    CommandSpec,
    CorrectLastDictationStep,
    DeleteLastDictationStep,
    EmitTokenStep,
    ExecutionOp,
    GuardedTextIntent,
    InsertCharactersStep,
    InsertDictationStep,
    InsertIdentifierStep,
    KeySegment,
    KeysStep,
    KeyStep,
    LastDictationVerb,
    ModifierName,
    ModifierStep,
    MouseStep,
    MouseWheelStep,
    MoveCaretToTextStep,
    OpActivateWindow,
    OpKeyTap,
    OpModifierDown,
    OpModifierUp,
    OpMouseClick,
    OpMouseWheel,
    OpMoveCaretToText,
    OpRememberApplication,
    OpSelectText,
    OpSetGridMode,
    OpSetMicState,
    OpSetShowMode,
    OpSetWindowState,
    OpSleep,
    OpText,
    PauseStep,
    ProgramExecutionIdentity,
    RememberApplicationStep,
    ReservedStep,
    ResolvedTextTarget,
    ResolvedWindowTarget,
    SelectLastDictationStep,
    SelectTextRangeStep,
    SetGridModeStep,
    SetMicStateStep,
    SetShowModeStep,
    SetWindowStateStep,
    SnippetStep,
    TextStep,
    TransformLastDictationStep,
)
from voice_muffin.commands.render import render_identifier, render_plain
from voice_muffin.context.directive_state import directive_state_fingerprint
from voice_muffin.context.model import ContextSnapshot

_PLACEHOLDER_RE = re.compile(r"\{([^{}]+)\}")
_EXACT_PLACEHOLDER_RE = re.compile(r"^\{([^{}]+)\}$")
_MODIFIER_ORDER: tuple[ModifierName, ...] = ("ctrl", "shift", "alt", "win")
_MODIFIER_KEYS = frozenset(_MODIFIER_ORDER)


class PlanBuildError(ValueError):
    pass


def build_plan(
    match: CommandMatch,
    spec: CommandSpec,
    utterance_id: str,
    auto_release_modifiers: Sequence[ModifierName] = ("shift", "ctrl"),
    *,
    identity: ProgramExecutionIdentity | None = None,
    snapshot: ContextSnapshot | None = None,
    configuration_generation: str | None = None,
) -> ActionPlan:
    if match.command_id != spec.id:
        raise PlanBuildError(
            f"Match command id {match.command_id!r} does not match spec id {spec.id!r}"
        )

    ops: list[ExecutionOp] = []
    guarded_text_intent: GuardedTextIntent | None = None
    last_dictation_verb: LastDictationVerb | None = None
    for step in spec.steps:
        if isinstance(step, KeyStep):
            ops.append(_plan_key_step(step, match.slot_values))
        elif isinstance(step, KeysStep):
            ops.extend(_plan_keys_step(step, match.slot_values))
        elif isinstance(step, TextStep):
            text = _interpolate_text(step.text, match.slot_values)
            ops.append(OpText(text))
        elif isinstance(step, SnippetStep):
            ops.extend(_plan_snippet_step(step))
        elif isinstance(step, PauseStep):
            ops.append(OpSleep(step.ms))
        elif isinstance(step, MouseStep):
            if step.action != "click":
                raise PlanBuildError(f"Unsupported mouse action: {step.action!r}")
            ops.append(OpMouseClick(step.button, step.click_count))
        elif isinstance(step, MouseWheelStep):
            ops.append(_plan_wheel_step(step, match.slot_values))
        elif isinstance(step, ModifierStep):
            ops.append(_plan_modifier_step(step))
        elif isinstance(step, InsertDictationStep):
            ops.extend(_plan_insert_dictation(step, match.slot_values))
        elif isinstance(step, InsertIdentifierStep):
            ops.extend(_plan_insert_identifier(step, match.slot_values))
        elif isinstance(step, InsertCharactersStep):
            if guarded_text_intent is not None:
                raise PlanBuildError("a plan cannot contain multiple guarded text intents")
            character_op, guarded_text_intent = _plan_insert_characters(
                step,
                match.slot_values,
                identity=identity,
                snapshot=snapshot,
                configuration_generation=configuration_generation,
            )
            ops.append(character_op)
        elif isinstance(step, EmitTokenStep):
            ops.append(OpText(_render_token(step)))
        elif isinstance(step, SetMicStateStep):
            ops.append(OpSetMicState(step.state))
        elif isinstance(step, SetShowModeStep):
            ops.append(OpSetShowMode(step.mode))
        elif isinstance(step, SetGridModeStep):
            ops.append(OpSetGridMode(step.mode))
        elif isinstance(step, RememberApplicationStep):
            ops.append(OpRememberApplication())
        elif isinstance(step, ActivateWindowStep):
            ops.append(
                OpActivateWindow(_require_resolved_window_target(step.slot, match.slot_values))
            )
        elif isinstance(step, SetWindowStateStep):
            ops.append(OpSetWindowState(step.state))
        elif isinstance(step, SelectTextRangeStep):
            ops.append(OpSelectText(_require_resolved_text_target(step.slot, match.slot_values)))
        elif isinstance(step, MoveCaretToTextStep):
            ops.append(
                OpMoveCaretToText(
                    _require_resolved_text_target(step.slot, match.slot_values),
                    step.edge,
                )
            )
        elif isinstance(step, SelectLastDictationStep):
            if (
                last_dictation_verb is not None
                or ops
                or guarded_text_intent is not None
            ):
                raise PlanBuildError(
                    "a last-dictation action must be the plan's only action"
                )
            last_dictation_verb = "select"
        elif isinstance(step, CorrectLastDictationStep):
            if last_dictation_verb is not None or ops or guarded_text_intent is not None:
                raise PlanBuildError("a last-dictation action must be the plan's only action")
            last_dictation_verb = "correct"
        elif isinstance(step, TransformLastDictationStep):
            if (
                last_dictation_verb is not None
                or ops
                or guarded_text_intent is not None
            ):
                raise PlanBuildError(
                    "a last-dictation action must be the plan's only action"
                )
            last_dictation_verb = step.transform
        elif isinstance(step, DeleteLastDictationStep):
            if (
                last_dictation_verb is not None
                or ops
                or guarded_text_intent is not None
            ):
                raise PlanBuildError(
                    "a last-dictation action must be the plan's only action"
                )
            last_dictation_verb = "delete"
        elif isinstance(step, ReservedStep):
            raise PlanBuildError(f"Cannot build an executable plan for reserved verb {step.verb!r}")
        else:
            raise PlanBuildError(f"Unsupported action step: {step!r}")

    if spec.auto_release and _has_platform_ops(ops):
        releases = [OpModifierUp(modifier) for modifier in auto_release_modifiers]
        ops = [*releases, *ops]

    if last_dictation_verb is not None and (
        ops or guarded_text_intent is not None
    ):
        raise PlanBuildError(
            "a last-dictation action must be the plan's only action"
        )
    return ActionPlan(
        plan_id=f"{utterance_id}:{spec.id}",
        ops=tuple(ops),
        source_utterance_id=utterance_id,
        risk=spec.risk,
        guarded_text_intent=guarded_text_intent,
        last_dictation_verb=last_dictation_verb,
    )


def _plan_key_step(step: KeyStep, slot_values: Mapping[str, Any]) -> OpKeyTap:
    chord = _resolve_chord(step.chord, slot_values)
    return OpKeyTap(
        chord=chord,
        repeat=_resolve_repeat(step.repeat_expr, slot_values),
        interval_ms=step.interval_ms,
    )


def _plan_wheel_step(step: MouseWheelStep, slot_values: Mapping[str, Any]) -> OpMouseWheel:
    """Resolve the count before any input and enforce the bounded wheel contract."""
    notches = _resolve_repeat(step.notches_expr, slot_values)
    try:
        return OpMouseWheel(
            direction=step.direction,
            notches=notches,
            pointer_target=step.pointer_target,
        )
    except (TypeError, ValueError) as exc:
        raise PlanBuildError(str(exc)) from exc


def _plan_keys_step(step: KeysStep, slot_values: Mapping[str, Any]) -> tuple[ExecutionOp, ...]:
    ops: list[ExecutionOp] = []
    for segment in parse_key_sequence(_interpolate_key_sequence(step.sequence, slot_values)):
        ops.extend(_plan_key_segment(segment, slot_values))
    return tuple(ops)


def _plan_key_segment(
    segment: KeySegment,
    slot_values: Mapping[str, Any],
) -> tuple[ExecutionOp, ...]:
    ops: list[ExecutionOp] = []

    if segment.direction == "down":
        ops.append(OpModifierDown(_modifier_key(segment.chord.key)))
        if segment.interval_ms is not None:
            ops.append(OpSleep(segment.interval_ms))
        return tuple(ops)

    if segment.direction == "up":
        ops.append(OpModifierUp(_modifier_key(segment.chord.key)))
        if segment.interval_ms is not None:
            ops.append(OpSleep(segment.interval_ms))
        return tuple(ops)

    for modifier in _ordered_modifiers(segment.chord.mods):
        ops.append(OpModifierDown(modifier))

    ops.append(
        OpKeyTap(
            chord=Chord(key=segment.chord.key),
            repeat=_resolve_repeat(segment.repeat, slot_values),
            interval_ms=segment.interval_ms or 0,
        )
    )

    for modifier in reversed(_ordered_modifiers(segment.chord.mods)):
        ops.append(OpModifierUp(modifier))

    return tuple(ops)


def _plan_snippet_step(step: SnippetStep) -> tuple[ExecutionOp, ...]:
    marker_index = step.template.find("$0")
    if marker_index < 0:
        return (OpText(step.template),)

    before = step.template[:marker_index]
    after = step.template[marker_index + 2 :]
    text = f"{before}{after}"
    ops: list[ExecutionOp] = []
    if text:
        ops.append(OpText(text))
    if after:
        ops.append(OpKeyTap(Chord(key="left"), repeat=len(after)))
    return tuple(ops)


def _plan_modifier_step(step: ModifierStep) -> ExecutionOp:
    if step.hold is not None and step.release is None:
        return OpModifierDown(step.hold)
    if step.release is not None and step.hold is None:
        return OpModifierUp(step.release)
    raise PlanBuildError("Modifier steps must set exactly one of hold or release")


def _plan_insert_dictation(
    step: InsertDictationStep,
    slot_values: Mapping[str, Any],
) -> tuple[ExecutionOp, ...]:
    value = slot_values.get(step.slot)
    if value is None:
        return ()
    text = render_plain(_tokens_from_slot_value(step.slot, value))
    if not text:
        return ()
    return (OpText(text),)


def _plan_insert_identifier(
    step: InsertIdentifierStep,
    slot_values: Mapping[str, Any],
) -> tuple[ExecutionOp, ...]:
    value = slot_values.get(step.slot)
    if value is None:
        return ()
    text = render_identifier(_tokens_from_slot_value(step.slot, value), step.style)
    if not text:
        return ()
    return (OpText(text),)


def _plan_insert_characters(
    step: InsertCharactersStep,
    slot_values: Mapping[str, Any],
    *,
    identity: ProgramExecutionIdentity | None,
    snapshot: ContextSnapshot | None,
    configuration_generation: str | None,
) -> tuple[OpText, GuardedTextIntent]:
    value = slot_values.get(step.slot)
    if not isinstance(value, CharacterSequence):
        raise PlanBuildError(f"Slot {step.slot!r} must resolve to CharacterSequence")
    if identity is None or snapshot is None:
        raise PlanBuildError("insert_characters requires endpoint-bound planning context")
    if (
        snapshot.snapshot_id != identity.endpoint_context_id
        or snapshot.utterance_id != identity.utterance_id
        or snapshot.environment_generation != identity.endpoint_generation
    ):
        raise PlanBuildError("insert_characters planning identity differs from endpoint context")
    if not isinstance(configuration_generation, str) or not configuration_generation:
        raise PlanBuildError("insert_characters requires a configuration generation")
    persistent_caps = (
        snapshot.voice_muffin.directive_state.caps if step.apply_persistent_caps else "normal"
    )
    text = render_character_sequence(
        value,
        # Acronym casing overrides retained caps for this insertion only.
        persistent_caps="upper" if step.all_caps else persistent_caps,
    )
    if not text:
        raise PlanBuildError("insert_characters rendered empty output")
    fingerprint = directive_state_fingerprint(snapshot.voice_muffin.directive_state)
    intent = GuardedTextIntent(
        intent_id=_guarded_spell_intent_id(
            identity,
            configuration_generation,
            snapshot.voice_muffin_state_epoch,
            fingerprint,
        ),
        identity=identity,
        purpose="spell",
        endpoint_capture_id=snapshot.snapshot_id,
        configuration_generation=configuration_generation,
        expected_state_epoch=snapshot.voice_muffin_state_epoch,
        directive_state_fingerprint=fingerprint,
    )
    return OpText(text), intent


def _guarded_spell_intent_id(
    identity: ProgramExecutionIdentity,
    configuration_generation: str,
    state_epoch: int,
    state_fingerprint: str,
) -> str:
    canonical = {
        "candidate_id": identity.candidate_id,
        "configuration_generation": configuration_generation,
        "endpoint_context_id": identity.endpoint_context_id,
        "endpoint_generation": identity.endpoint_generation,
        "program_id": identity.program_id,
        "program_source": identity.program_source,
        "state_epoch": state_epoch,
        "state_fingerprint": state_fingerprint,
        "utterance_id": identity.utterance_id,
    }
    encoded = json.dumps(
        canonical,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return "spell-intent:" + sha256(b"voice-muffin.spell-intent.v1\0" + encoded).hexdigest()


def _render_token(step: EmitTokenStep) -> str:
    if step.kind == "operator":
        return f" {step.value} "
    if step.kind == "punctuation":
        return step.value
    if step.kind == "literal":
        return step.value
    raise PlanBuildError(f"Unsupported emit_token kind: {step.kind!r}")


def _resolve_chord(chord: Chord | str, slot_values: Mapping[str, Any]) -> Chord:
    if isinstance(chord, Chord):
        return chord

    slot_name = _exact_placeholder(chord)
    if slot_name is None:
        raise PlanBuildError(f"Unresolved chord expression: {chord!r}")
    value = _require_slot(slot_name, slot_values)
    if not isinstance(value, Chord):
        raise PlanBuildError(f"Slot {slot_name!r} must resolve to a Chord, got {value!r}")
    return value


def _resolve_repeat(value: int | str | None, slot_values: Mapping[str, Any]) -> int:
    if value is None:
        return 1
    if isinstance(value, int):
        return value
    if value.isdecimal():
        return int(value)

    slot_name = _exact_placeholder(value)
    if slot_name is None:
        raise PlanBuildError(f"Repeat expression must be an integer or slot placeholder: {value!r}")

    slot_value = _require_slot(slot_name, slot_values)
    if isinstance(slot_value, int):
        return slot_value
    if isinstance(slot_value, str) and slot_value.isdecimal():
        return int(slot_value)
    raise PlanBuildError(
        f"Repeat slot {slot_name!r} must resolve to an integer, got {slot_value!r}"
    )


def _interpolate_key_sequence(template: str, slot_values: Mapping[str, Any]) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        value = _require_slot(name, slot_values)
        if isinstance(value, int):
            return str(value)
        if isinstance(value, str) and value.isdecimal():
            return value
        raise PlanBuildError(f"Key sequence placeholder {name!r} must resolve to an integer")

    return _PLACEHOLDER_RE.sub(replace, template)


def _interpolate_text(template: str, slot_values: Mapping[str, Any]) -> str:
    def replace(match: re.Match[str]) -> str:
        return _render_slot_value(_require_slot(match.group(1), slot_values))

    return _PLACEHOLDER_RE.sub(replace, template)


def _render_slot_value(value: Any) -> str:
    if isinstance(value, Chord):
        return format_chord(value)
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence):
        return render_plain(cast(Sequence[str], value))
    return str(value)


def _tokens_from_slot_value(name: str, value: Any) -> Sequence[str]:
    if isinstance(value, str):
        return value.split()
    if isinstance(value, Sequence):
        return cast(Sequence[str], value)
    raise PlanBuildError(f"Slot {name!r} must resolve to dictation tokens, got {value!r}")


def _require_slot(name: str, slot_values: Mapping[str, Any]) -> Any:
    if name not in slot_values:
        raise PlanBuildError(f"Missing required slot value {name!r}")
    return slot_values[name]


def _require_resolved_window_target(
    name: str,
    slot_values: Mapping[str, Any],
) -> ResolvedWindowTarget:
    value = _require_slot(name, slot_values)
    if not isinstance(value, ResolvedWindowTarget):
        raise PlanBuildError(f"Slot {name!r} must resolve to a ResolvedWindowTarget, got {value!r}")
    return value


def _require_resolved_text_target(
    name: str,
    slot_values: Mapping[str, Any],
) -> ResolvedTextTarget:
    value = _require_slot(name, slot_values)
    if not isinstance(value, ResolvedTextTarget):
        raise PlanBuildError(f"Slot {name!r} must resolve to a ResolvedTextTarget, got {value!r}")
    return value


def _exact_placeholder(text: str) -> str | None:
    match = _EXACT_PLACEHOLDER_RE.match(text)
    if match is None:
        return None
    return match.group(1)


def _modifier_key(key: str) -> ModifierName:
    if key not in _MODIFIER_KEYS:
        raise PlanBuildError(f"Expected modifier key, got {key!r}")
    return cast(ModifierName, key)


def _ordered_modifiers(modifiers: frozenset[ModifierName]) -> tuple[ModifierName, ...]:
    return tuple(modifier for modifier in _MODIFIER_ORDER if modifier in modifiers)


def _has_platform_ops(ops: Sequence[ExecutionOp]) -> bool:
    return any(not isinstance(op, OpSetMicState | OpSetShowMode | OpSetGridMode | OpRememberApplication) for op in ops)
