# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from voice_muffin.commands.matcher import CommandMatcher
from voice_muffin.commands.model import (
    CommandSpec,
    InterpretationRepair,
    TokenSpan,
)
from voice_muffin.directives.model import (
    DirectiveHomophone,
    DirectiveSpec,
    DirectiveStep,
    DirectiveTimeline,
    InlineDirectiveChain,
    PayloadTextSegment,
)
from voice_muffin.spoken_normalization import normalize_utterance

DIRECTIVE_HOMOPHONE_MAX_SUBSTITUTIONS_PER_PHRASE = 1


@dataclass(frozen=True)
class _DirectivePattern:
    spec: DirectiveSpec
    tokens: tuple[str, ...]


@dataclass(frozen=True)
class _DirectivePatternMatch:
    pattern: _DirectivePattern
    repairs: tuple[InterpretationRepair, ...] = ()

    @property
    def spec(self) -> DirectiveSpec:
        return self.pattern.spec

    @property
    def tokens(self) -> tuple[str, ...]:
        return self.pattern.tokens


@dataclass(frozen=True)
class _DirectiveRecognitionSurface:
    pattern: _DirectivePattern
    tokens: tuple[str, ...]
    repaired: bool


@dataclass(frozen=True)
class DirectiveChainMatch:
    """A deterministic leading directive chain or one bounded rejection."""

    steps: tuple[DirectiveStep, ...]
    end: int
    reason: str
    alternatives_considered: int = 0

    @property
    def matched(self) -> bool:
        return bool(self.steps) and self.reason == "directive_chain_complete"


class DirectiveMatcher:
    """Match a bounded chain of literal directive phrases at one boundary."""

    def __init__(
        self,
        specs: Iterable[DirectiveSpec],
        *,
        homophones: Iterable[DirectiveHomophone] = (),
        max_directives: int = 4,
    ) -> None:
        if not isinstance(max_directives, int) or isinstance(max_directives, bool):
            raise TypeError("max_directives must be an integer")
        if max_directives <= 0:
            raise ValueError("max_directives must be positive")
        self.specs = tuple(specs)
        if len({spec.id for spec in self.specs}) != len(self.specs):
            raise ValueError("directive ids must be unique")
        self._patterns = tuple(
            _DirectivePattern(spec, normalize_utterance(pattern))
            for spec in self.specs
            for pattern in spec.spoken_patterns
        )
        self.homophones = tuple(homophones)
        if not all(
            isinstance(homophone, DirectiveHomophone)
            for homophone in self.homophones
        ):
            raise TypeError("directive homophones must be DirectiveHomophone values")
        observed = tuple(
            homophone.observed_token for homophone in self.homophones
        )
        if len(observed) != len(set(observed)):
            raise ValueError("directive homophone observed tokens must be unique")
        self._homophones = {
            homophone.observed_token: homophone.canonical_token
            for homophone in self.homophones
        }
        self._max_directives = max_directives

    def starts_at(self, utterance: str | Sequence[str], start: int) -> bool:
        tokens = normalize_utterance(utterance)
        self._validate_start(tokens, start)
        return bool(self._matches_at(tokens, start))

    def match_chain(
        self,
        utterance: str | Sequence[str],
        start: int,
        *,
        first_step_index: int = 0,
    ) -> DirectiveChainMatch:
        tokens = normalize_utterance(utterance)
        self._validate_start(tokens, start)
        if (
            not isinstance(first_step_index, int)
            or isinstance(first_step_index, bool)
        ):
            raise TypeError("first_step_index must be an integer")
        if first_step_index < 0:
            raise ValueError("first_step_index must be non-negative")

        boundary = start
        steps: list[DirectiveStep] = []
        alternatives_considered = 0
        while boundary < len(tokens):
            matches = self._matches_at(tokens, boundary)
            alternatives_considered += len(matches)
            if not matches:
                break
            if len(steps) >= self._max_directives:
                return DirectiveChainMatch(
                    (),
                    start,
                    "directive_max_steps_exceeded",
                    alternatives_considered,
                )

            longest = max(len(match.tokens) for match in matches)
            coverage_ranked = tuple(
                match for match in matches if len(match.tokens) == longest
            )
            best_priority = max(match.spec.priority for match in coverage_ranked)
            top = tuple(
                match
                for match in coverage_ranked
                if match.spec.priority == best_priority
            )
            semantic_keys = {
                (match.spec.id, match.spec.axis, match.spec.lifetime)
                for match in top
            }
            if len(semantic_keys) != 1:
                return DirectiveChainMatch(
                    (),
                    start,
                    "directive_ambiguous",
                    alternatives_considered,
                )

            selected = min(top, key=lambda match: match.spec.id)
            end = boundary + len(selected.tokens)
            steps.append(
                DirectiveStep(
                    index=first_step_index + len(steps),
                    token_span=TokenSpan(boundary, end),
                    directive_id=selected.spec.id,
                    axis=selected.spec.axis,
                    lifetime=selected.spec.lifetime,
                    repairs=selected.repairs,
                    matched_tokens=tokens[boundary:end],
                )
            )
            boundary = end
            if selected.spec.axis == "literals":
                # Literal owns the next token as payload, even when that token
                # is itself a registered leading directive phrase.
                break

        if not steps:
            return DirectiveChainMatch(
                (),
                start,
                "directive_not_found",
                alternatives_considered,
            )
        return DirectiveChainMatch(
            tuple(steps),
            boundary,
            "directive_chain_complete",
            alternatives_considered,
        )

    def match_one(
        self,
        utterance: str | Sequence[str],
        start: int,
        *,
        step_index: int = 0,
    ) -> DirectiveChainMatch:
        """Match exactly one phrase using the chain matcher's ranking rules."""

        tokens = normalize_utterance(utterance)
        self._validate_start(tokens, start)
        if (
            not isinstance(step_index, int)
            or isinstance(step_index, bool)
            or step_index < 0
        ):
            raise ValueError("directive step index must be non-negative")
        matches = self._matches_at(tokens, start)
        selected, reason = _select_directive_match(matches)
        if selected is None:
            return DirectiveChainMatch(
                (),
                start,
                reason,
                len(matches),
            )
        end = start + len(selected.tokens)
        return DirectiveChainMatch(
            (
                DirectiveStep(
                    index=step_index,
                    token_span=TokenSpan(start, end),
                    directive_id=selected.spec.id,
                    axis=selected.spec.axis,
                    lifetime=selected.spec.lifetime,
                    repairs=selected.repairs,
                    matched_tokens=tokens[start:end],
                ),
            ),
            end,
            "directive_chain_complete",
            len(matches),
        )

    def _matches_at(
        self,
        tokens: tuple[str, ...],
        start: int,
    ) -> tuple[_DirectivePatternMatch, ...]:
        exact = tuple(
            _DirectivePatternMatch(pattern)
            for pattern in self._patterns
            if tokens[start : start + len(pattern.tokens)] == pattern.tokens
        )
        if exact:
            return exact

        repaired: list[_DirectivePatternMatch] = []
        for pattern in self._patterns:
            observed_tokens = tokens[start : start + len(pattern.tokens)]
            if len(observed_tokens) != len(pattern.tokens):
                continue
            substitutions: list[InterpretationRepair] = []
            for offset, (observed, canonical) in enumerate(
                zip(observed_tokens, pattern.tokens, strict=True)
            ):
                if observed == canonical:
                    continue
                if self._homophones.get(observed) != canonical:
                    substitutions = []
                    break
                substitutions.append(
                    InterpretationRepair(
                        kind="directive_homophone",
                        slot_name=None,
                        token_span=TokenSpan(
                            start + offset,
                            start + offset + 1,
                        ),
                        observed_tokens=(observed,),
                        canonical_tokens=(canonical,),
                        directive_id=pattern.spec.id,
                    )
                )
                if (
                    len(substitutions)
                    > DIRECTIVE_HOMOPHONE_MAX_SUBSTITUTIONS_PER_PHRASE
                ):
                    substitutions = []
                    break
            if substitutions:
                repaired.append(
                    _DirectivePatternMatch(
                        pattern,
                        tuple(substitutions),
                    )
                )
        return tuple(repaired)

    @staticmethod
    def _validate_start(tokens: tuple[str, ...], start: int) -> None:
        if not isinstance(start, int) or isinstance(start, bool):
            raise TypeError("directive match start must be an integer")
        if start < 0 or start > len(tokens):
            raise ValueError("directive match start is outside the candidate")


def segment_inline_directives(
    utterance: str | Sequence[str],
    *,
    leading: tuple[DirectiveStep, ...],
    specs: Iterable[DirectiveSpec],
    homophones: Iterable[DirectiveHomophone] = (),
    literal_pending: bool = False,
    literal_directive_ids: frozenset[str] = frozenset({"literal_next"}),
) -> DirectiveTimeline:
    """Split one final owned payload; any inline non-match remains text."""

    tokens = normalize_utterance(utterance)
    if not tokens:
        return DirectiveTimeline(leading=leading, entries=())
    inline_specs = tuple(spec for spec in specs if spec.inline)
    matcher = DirectiveMatcher(
        inline_specs,
        homophones=homophones,
        max_directives=max(1, len(tokens)),
    )
    next_step_index = (
        max((step.index for step in leading), default=-1) + 1
    )
    entries: list[PayloadTextSegment | InlineDirectiveChain] = []
    cursor = 0
    text_start: int | None = 0
    escaped: list[int] = []

    def flush_text(end: int) -> None:
        nonlocal text_start, escaped
        if text_start is not None and text_start < end:
            entries.append(
                PayloadTextSegment(
                    entry_index=len(entries),
                    token_span=TokenSpan(text_start, end),
                    escaped_token_indices=tuple(escaped),
                )
            )
        text_start = None
        escaped = []

    while cursor < len(tokens):
        if literal_pending:
            if text_start is None:
                text_start = cursor
            escaped.append(cursor)
            literal_pending = False
            cursor += 1
            continue

        match = matcher.match_one(
            tokens,
            cursor,
            step_index=next_step_index,
        )
        if not match.matched:
            if text_start is None:
                text_start = cursor
            cursor += 1
            continue

        flush_text(cursor)
        chain_steps: list[DirectiveStep] = []
        while match.matched:
            step = match.steps[0]
            chain_steps.append(step)
            cursor = match.end
            next_step_index += 1
            if step.directive_id in literal_directive_ids:
                literal_pending = True
                break
            if cursor >= len(tokens):
                break
            match = matcher.match_one(
                tokens,
                cursor,
                step_index=next_step_index,
            )
        entries.append(
            InlineDirectiveChain(
                entry_index=len(entries),
                steps=tuple(chain_steps),
            )
        )
        text_start = cursor

    flush_text(len(tokens))
    if not any(isinstance(entry, PayloadTextSegment) for entry in entries):
        # A payload made solely of reserved phrases must still fail toward text
        # instead of becoming an empty insertion or a new control path.
        entries = [
            PayloadTextSegment(
                entry_index=0,
                token_span=TokenSpan(0, len(tokens)),
            )
        ]
    return DirectiveTimeline(leading=leading, entries=tuple(entries))


def _select_directive_match(
    matches: tuple[_DirectivePatternMatch, ...],
) -> tuple[_DirectivePatternMatch | None, str]:
    if not matches:
        return None, "directive_not_found"
    longest = max(len(match.tokens) for match in matches)
    coverage_ranked = tuple(
        match for match in matches if len(match.tokens) == longest
    )
    best_priority = max(match.spec.priority for match in coverage_ranked)
    top = tuple(
        match
        for match in coverage_ranked
        if match.spec.priority == best_priority
    )
    semantic_keys = {
        (match.spec.id, match.spec.axis, match.spec.lifetime)
        for match in top
    }
    if len(semantic_keys) != 1:
        return None, "directive_ambiguous"
    return min(top, key=lambda match: match.spec.id), "directive_chain_complete"


def directive_command_collisions(
    directives: Iterable[DirectiveSpec],
    commands: Iterable[CommandSpec],
    *,
    homophones: Iterable[DirectiveHomophone] = (),
) -> tuple[tuple[str, str, str], ...]:
    """Return effective phrase collisions as directive, command, phrase."""

    directive_specs = tuple(directives)
    retained_homophones = tuple(homophones)
    command_specs = tuple(commands)
    matcher = CommandMatcher(command_specs)
    collisions: set[tuple[str, str, str]] = set()
    for surface in _recognition_surfaces(
        directive_specs,
        retained_homophones,
    ):
        phrase = " ".join(surface.tokens)
        for match in matcher.match(surface.tokens):
            collisions.add((surface.pattern.spec.id, match.command_id, phrase))
    return tuple(sorted(collisions))


def validate_directive_command_collisions(
    directives: Iterable[DirectiveSpec],
    commands: Iterable[CommandSpec],
    *,
    homophones: Iterable[DirectiveHomophone] = (),
) -> None:
    collisions = directive_command_collisions(
        directives,
        commands,
        homophones=homophones,
    )
    if not collisions:
        return
    directive_id, command_id, phrase = collisions[0]
    raise ValueError(
        "directive/command spoken-form collision: "
        f"{directive_id!r} and {command_id!r} both match {phrase!r}"
    )


def validate_directive_recognition_ambiguity(
    directives: Iterable[DirectiveSpec],
    homophones: Iterable[DirectiveHomophone] = (),
) -> None:
    """Reject intrinsic exact or repair-expanded directive ambiguity."""

    specs = tuple(directives)
    retained_homophones = tuple(homophones)
    by_surface: dict[
        tuple[str, ...],
        list[_DirectiveRecognitionSurface],
    ] = {}
    for surface in _recognition_surfaces(specs, retained_homophones):
        by_surface.setdefault(surface.tokens, []).append(surface)

    for tokens, surfaces in by_surface.items():
        semantic_keys = {
            (
                surface.pattern.spec.id,
                surface.pattern.spec.axis,
                surface.pattern.spec.lifetime,
            )
            for surface in surfaces
        }
        if len(semantic_keys) <= 1:
            continue
        phrase = " ".join(tokens)
        if any(surface.repaired for surface in surfaces):
            raise ValueError(
                "non-equivalent directive repair ambiguity for spoken form "
                f"{phrase!r}"
            )

        top_priority = max(
            surface.pattern.spec.priority for surface in surfaces
        )
        top_semantics = {
            (
                surface.pattern.spec.id,
                surface.pattern.spec.axis,
                surface.pattern.spec.lifetime,
            )
            for surface in surfaces
            if surface.pattern.spec.priority == top_priority
        }
        if len(top_semantics) > 1:
            raise ValueError(
                f"non-equivalent directive ambiguity for spoken form {phrase!r}"
            )


def _recognition_surfaces(
    directives: tuple[DirectiveSpec, ...],
    homophones: tuple[DirectiveHomophone, ...],
) -> tuple[_DirectiveRecognitionSurface, ...]:
    patterns = tuple(
        _DirectivePattern(spec, normalize_utterance(pattern))
        for spec in directives
        for pattern in spec.spoken_patterns
    )
    observed_by_canonical: dict[str, list[str]] = {}
    for homophone in homophones:
        observed_by_canonical.setdefault(
            homophone.canonical_token,
            [],
        ).append(homophone.observed_token)

    surfaces: list[_DirectiveRecognitionSurface] = []
    for pattern in patterns:
        surfaces.append(
            _DirectiveRecognitionSurface(
                pattern,
                pattern.tokens,
                repaired=False,
            )
        )
        for offset, canonical in enumerate(pattern.tokens):
            for observed in observed_by_canonical.get(canonical, ()):
                repaired_tokens = list(pattern.tokens)
                repaired_tokens[offset] = observed
                surfaces.append(
                    _DirectiveRecognitionSurface(
                        pattern,
                        tuple(repaired_tokens),
                        repaired=True,
                    )
                )
    return tuple(surfaces)


__all__ = [
    "DIRECTIVE_HOMOPHONE_MAX_SUBSTITUTIONS_PER_PHRASE",
    "DirectiveChainMatch",
    "DirectiveMatcher",
    "directive_command_collisions",
    "segment_inline_directives",
    "validate_directive_command_collisions",
    "validate_directive_recognition_ambiguity",
]
