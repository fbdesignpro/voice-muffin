# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from voice_muffin.commands.characters import (
    CharacterSequenceParseFailure,
    parse_character_sequence,
)
from voice_muffin.commands.chords import parse_spoken_chord
from voice_muffin.commands.model import (
    Chord,
    CommandMatch,
    CommandSpec,
    InterpretationRepair,
    SlotSpec,
    TokenSpan,
)
from voice_muffin.commands.numbers import integer_readings
from voice_muffin.commands.pattern import (
    Alt,
    CompiledPattern,
    Lit,
    Opt,
    PatternNode,
    Seq,
    SlotRef,
    compile_pattern,
)
from voice_muffin.spoken_normalization import normalize_utterance

_MISSING = object()


@dataclass(frozen=True)
class _PatternEntry:
    spec: CommandSpec
    pattern: CompiledPattern


@dataclass(frozen=True)
class _State:
    index: int
    slot_values: dict[str, Any]
    literal_tokens_matched: int
    repairs: tuple[InterpretationRepair, ...]


@dataclass(frozen=True)
class CommandRangeMatch:
    """One command match beginning at a requested candidate-token boundary."""

    token_span: TokenSpan
    match: CommandMatch


class CommandMatcher:
    def __init__(self, specs: Iterable[CommandSpec]) -> None:
        self._entries = tuple(
            _PatternEntry(spec=spec, pattern=compile_pattern(pattern, spec.slots))
            for spec in specs
            for pattern in spec.spoken_patterns
        )

    def match(self, utterance: str | Sequence[str]) -> list[CommandMatch]:
        tokens = normalize_utterance(utterance)
        return rank_matches(
            ranged.match
            for ranged in self._match_from_tokens(tokens, 0)
            if ranged.token_span.end == len(tokens)
        )

    def match_from(
        self,
        utterance: str | Sequence[str],
        start: int,
        *,
        closed_only: bool = False,
        program_only: bool = False,
    ) -> list[CommandRangeMatch]:
        """Return every nonempty match that begins exactly at ``start``.

        Unlike :meth:`match`, matches need not consume the candidate suffix. The
        same compiled patterns and typed slot handlers drive both APIs.
        ``program_only`` omits ``alone_only`` commands while retaining
        ``single_only`` edges for categorical unsafe-chain refusals.
        """

        tokens = normalize_utterance(utterance)
        if not isinstance(start, int) or isinstance(start, bool):
            raise TypeError("range match start must be an integer")
        if start < 0 or start > len(tokens):
            raise ValueError("range match start is outside the candidate")
        return self._match_from_tokens(
            tokens,
            start,
            closed_only=closed_only,
            program_only=program_only,
        )

    def _match_from_tokens(
        self,
        tokens: tuple[str, ...],
        start_index: int,
        *,
        closed_only: bool = False,
        program_only: bool = False,
    ) -> list[CommandRangeMatch]:
        matches_by_key: dict[
            tuple[int, str, tuple[tuple[str, str], ...]],
            CommandRangeMatch,
        ] = {}

        for entry in self._entries:
            # alone_only commands belong exclusively to whole-utterance matching;
            # using them as parse edges can turn ordinary text into a fatal chain refusal.
            if program_only and entry.spec.composition.sequence_policy == "alone_only":
                continue
            if closed_only and any(
                slot.type in {"dictation", "document_text"} for slot in entry.spec.slots.values()
            ):
                continue
            start = _State(
                index=start_index,
                slot_values={},
                literal_tokens_matched=0,
                repairs=(),
            )
            for state in self._match_node(entry.pattern.ast, tokens, start, entry.spec.slots):
                if state.index <= start_index:
                    continue

                slot_values = _fill_slot_defaults(entry.spec, entry.pattern, state.slot_values)
                match = CommandMatch(
                    command_id=entry.spec.id,
                    slot_values=slot_values,
                    literal_tokens_matched=state.literal_tokens_matched,
                    priority=entry.spec.priority,
                    repairs=state.repairs,
                )
                ranged = CommandRangeMatch(
                    TokenSpan(start_index, state.index),
                    match,
                )
                key = (state.index, *_dedupe_key(match))
                existing = matches_by_key.get(key)
                if existing is None or _match_rank_key(match) < _match_rank_key(existing.match):
                    matches_by_key[key] = ranged

        return sorted(
            matches_by_key.values(),
            key=lambda ranged: (
                ranged.token_span.end,
                *_match_rank_key(ranged.match),
            ),
        )

    def _match_node(
        self,
        node: PatternNode,
        tokens: tuple[str, ...],
        state: _State,
        slots: Mapping[str, SlotSpec],
    ) -> list[_State]:
        if isinstance(node, Lit):
            if state.index >= len(tokens) or tokens[state.index] != node.value:
                return []
            return [
                _State(
                    index=state.index + 1,
                    slot_values=state.slot_values,
                    literal_tokens_matched=state.literal_tokens_matched + 1,
                    repairs=state.repairs,
                )
            ]

        if isinstance(node, SlotRef):
            return self._match_slot(node, tokens, state, slots[node.name])

        if isinstance(node, Seq):
            states = [state]
            for term in node.terms:
                next_states: list[_State] = []
                for current in states:
                    next_states.extend(self._match_node(term, tokens, current, slots))
                states = next_states
                if not states:
                    break
            return states

        if isinstance(node, Alt):
            states = []
            for option in node.options:
                states.extend(self._match_node(option, tokens, state, slots))
            return states

        if isinstance(node, Opt):
            return [state, *self._match_node(node.node, tokens, state, slots)]

        raise TypeError(f"Unknown pattern node: {node!r}")

    def _match_slot(
        self,
        slot_ref: SlotRef,
        tokens: tuple[str, ...],
        state: _State,
        slot: SlotSpec,
    ) -> list[_State]:
        remaining = tokens[state.index :]
        if slot.type == "integer":
            states: list[_State] = []
            for reading in integer_readings(
                remaining,
                allow_homophones=slot.homophone_repair,
            ):
                if slot.min is not None and reading.value < slot.min:
                    continue
                if slot.max is not None and reading.value > slot.max:
                    continue

                end = state.index + reading.tokens_consumed
                repairs: tuple[InterpretationRepair, ...] = ()
                if reading.repairs:
                    observed_tokens = tokens[state.index : end]
                    canonical_tokens = list(observed_tokens)
                    for repair in reading.repairs:
                        canonical_tokens[repair.token_offset] = repair.canonical_token
                    repairs = (
                        InterpretationRepair(
                            kind="integer_homophone",
                            slot_name=slot_ref.name,
                            token_span=TokenSpan(state.index, end),
                            observed_tokens=observed_tokens,
                            canonical_tokens=tuple(canonical_tokens),
                        ),
                    )
                states.extend(
                    self._capture_slot(
                        slot_ref.name,
                        reading.value,
                        end,
                        state,
                        repairs=repairs,
                    )
                )
            return states

        if slot.type == "choice":
            return self._match_choice(slot_ref, tokens, state, slot)

        if slot.type == "key_chord":
            chord_reading = parse_spoken_chord(remaining)
            if chord_reading is None or not _chord_satisfies_slot(chord_reading.chord, slot):
                return []
            end = state.index + chord_reading.tokens_consumed
            observed_tokens = tokens[state.index : end]
            repairs = ()
            if observed_tokens != chord_reading.canonical_tokens:
                # Use the same repair evidence and exact-match precedence as integer slots.
                repairs = (
                    InterpretationRepair(
                        kind="integer_homophone",
                        slot_name=slot_ref.name,
                        token_span=TokenSpan(state.index, end),
                        observed_tokens=observed_tokens,
                        canonical_tokens=chord_reading.canonical_tokens,
                    ),
                )
            return self._capture_slot(slot_ref.name, chord_reading.chord, end, state, repairs=repairs)

        if slot.type == "character_sequence":
            parsed = parse_character_sequence(
                remaining,
                max_items=slot.max_items or 64,
            )
            if isinstance(parsed, CharacterSequenceParseFailure):
                return []
            return self._capture_slot(
                slot_ref.name,
                parsed,
                len(tokens),
                state,
            )

        if slot.type in {"dictation", "open_window", "document_text"}:
            if not remaining:
                return []
            return self._capture_slot(slot_ref.name, remaining, len(tokens), state)

        return []

    def _match_choice(
        self,
        slot_ref: SlotRef,
        tokens: tuple[str, ...],
        state: _State,
        slot: SlotSpec,
    ) -> list[_State]:
        choices = sorted(
            (
                (normalize_utterance(spoken), value)
                for spoken, value in slot.choices.items()
                if normalize_utterance(spoken)
            ),
            key=lambda item: len(item[0]),
            reverse=True,
        )
        for phrase_tokens, value in choices:
            end = state.index + len(phrase_tokens)
            if tokens[state.index : end] == phrase_tokens:
                return self._capture_slot(slot_ref.name, value, end, state)
        return []

    def _capture_slot(
        self,
        name: str,
        value: Any,
        next_index: int,
        state: _State,
        *,
        repairs: tuple[InterpretationRepair, ...] = (),
    ) -> list[_State]:
        existing = state.slot_values.get(name, _MISSING)
        if existing is not _MISSING and existing != value:
            return []

        values = dict(state.slot_values)
        values[name] = value
        return [
            _State(
                index=next_index,
                slot_values=values,
                literal_tokens_matched=state.literal_tokens_matched,
                repairs=(*state.repairs, *repairs),
            )
        ]


def _chord_satisfies_slot(chord: Chord, slot: SlotSpec) -> bool:
    """Apply a key_chord slot's declared key and modifier restrictions."""

    if slot.require_modifier and not chord.mods:
        return False
    if slot.allowed_modifiers is not None and not chord.mods <= slot.allowed_modifiers:
        return False
    return slot.allowed_keys is None or chord.key in slot.allowed_keys


def _fill_slot_defaults(
    spec: CommandSpec,
    pattern: CompiledPattern,
    slot_values: dict[str, Any],
) -> dict[str, Any]:
    values = dict(slot_values)
    for name in pattern.slot_names:
        if name in values:
            continue
        default = spec.slots[name].default
        if default is not None:
            values[name] = default
    return values


def _dedupe_key(match: CommandMatch) -> tuple[str, tuple[tuple[str, str], ...]]:
    values = tuple(
        (name, repr(value))
        for name, value in sorted(match.slot_values.items(), key=lambda item: item[0])
    )
    return match.command_id, values


def rank_matches(matches: Iterable[CommandMatch]) -> list[CommandMatch]:
    """Apply the command matcher's deterministic global ranking."""

    return sorted(
        matches,
        key=_match_rank_key,
    )


def _match_rank_key(match: CommandMatch) -> tuple[int, int, int, str]:
    return (
        match.repair_cost,
        -match.literal_tokens_matched,
        -match.priority,
        match.command_id,
    )
