# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cache

from voice_muffin.commands.matcher import CommandMatcher, normalize_utterance, rank_matches
from voice_muffin.commands.model import CommandMatch, TokenSpan

_MAX_PARSER_STATES = 4096
_MAX_PARSER_WORK = 32768


@dataclass(frozen=True)
class LexicalProgramStep:
    """All ranked command alternatives that consume one exact token range."""

    token_span: TokenSpan
    matches: tuple[CommandMatch, ...]


@dataclass(frozen=True)
class LexicalProgram:
    steps: tuple[LexicalProgramStep, ...]


@dataclass(frozen=True)
class ProgramParseResult:
    programs: tuple[LexicalProgram, ...]
    reason: str
    complete_segmentations: int
    states_explored: int
    path_high_water: int
    work_units: int
    minimum_complete_steps: int | None = None


class BoundedProgramParser:
    """Enumerate complete command-token segmentations with fixed safety caps."""

    def __init__(
        self,
        matcher: CommandMatcher,
        *,
        max_steps: int = 8,
        max_segmentations: int = 64,
        max_states: int = _MAX_PARSER_STATES,
        max_work: int = _MAX_PARSER_WORK,
    ) -> None:
        for name, value in (
            ("max_steps", max_steps),
            ("max_segmentations", max_segmentations),
            ("max_states", max_states),
            ("max_work", max_work),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        self._matcher = matcher
        self._max_steps = max_steps
        self._max_segmentations = max_segmentations
        self._max_states = max_states
        self._max_work = max_work

    def parse(self, utterance: str | Sequence[str]) -> ProgramParseResult:
        tokens = normalize_utterance(utterance)
        if not tokens:
            return ProgramParseResult((), "program_empty", 0, 0, 0, 0)

        work_units = 0
        states_explored = 0
        path_high_water = 0
        budget_reason: str | None = None
        edges_by_start: dict[int, tuple[LexicalProgramStep, ...]] = {}

        def spend(units: int = 1) -> bool:
            nonlocal work_units, budget_reason
            work_units += units
            if work_units > self._max_work:
                budget_reason = "program_work_budget_exhausted"
                return False
            return True

        def edges(start: int) -> tuple[LexicalProgramStep, ...]:
            nonlocal budget_reason
            cached = edges_by_start.get(start)
            if cached is not None:
                return cached
            if not spend():
                return ()
            ranged = self._matcher.match_from(
                tokens,
                start,
                closed_only=True,
                program_only=True,
            )
            grouped: dict[int, list[CommandMatch]] = {}
            for value in ranged:
                if not spend():
                    return ()
                grouped.setdefault(value.token_span.end, []).append(value.match)
            result = tuple(
                LexicalProgramStep(
                    TokenSpan(start, end),
                    tuple(rank_matches(matches)),
                )
                for end, matches in sorted(grouped.items())
            )
            edges_by_start[start] = result
            return result

        # Discover the reachable boundary DAG once. This also distinguishes a
        # genuine ninth-step program from an ordinary unmatched suffix.
        minimum_steps: dict[int, int] = {0: 0}
        for boundary in range(len(tokens)):
            if boundary not in minimum_steps or budget_reason is not None:
                continue
            states_explored += 1
            if states_explored > self._max_states:
                budget_reason = "program_state_budget_exhausted"
                break
            if not spend():
                break
            for edge in edges(boundary):
                count = minimum_steps[boundary] + 1
                previous = minimum_steps.get(edge.token_span.end)
                if previous is None or count < previous:
                    minimum_steps[edge.token_span.end] = count

        if budget_reason is not None:
            return ProgramParseResult(
                (),
                budget_reason,
                0,
                states_explored,
                path_high_water,
                work_units,
                minimum_steps.get(len(tokens)),
            )

        minimum_complete_steps = minimum_steps.get(len(tokens))
        if minimum_complete_steps is None:
            return ProgramParseResult(
                (),
                "program_no_full_coverage",
                0,
                states_explored,
                path_high_water,
                work_units,
            )
        if minimum_complete_steps > self._max_steps:
            return ProgramParseResult(
                (),
                "program_max_steps_exceeded",
                0,
                states_explored,
                path_high_water,
                work_units,
                minimum_complete_steps,
            )

        @cache
        def suffixes(
            boundary: int,
            steps_left: int,
        ) -> tuple[tuple[LexicalProgramStep, ...], ...]:
            nonlocal states_explored, path_high_water, budget_reason
            states_explored += 1
            if states_explored > self._max_states:
                budget_reason = "program_state_budget_exhausted"
                return ()
            if not spend():
                return ()

            completed: list[tuple[LexicalProgramStep, ...]] = []
            for edge in edges(boundary):
                if budget_reason is not None or not spend():
                    break
                end = edge.token_span.end
                if end == len(tokens):
                    completed.append((edge,))
                elif steps_left > 1:
                    for suffix in suffixes(end, steps_left - 1):
                        if not spend():
                            break
                        completed.append((edge, *suffix))
                        if len(completed) > self._max_segmentations:
                            budget_reason = "program_segmentation_budget_exhausted"
                            break
                if len(completed) > self._max_segmentations:
                    budget_reason = "program_segmentation_budget_exhausted"
                    break
            path_high_water = max(path_high_water, len(completed))
            return tuple(completed[: self._max_segmentations + 1])

        complete = suffixes(0, self._max_steps)
        if budget_reason is not None:
            return ProgramParseResult(
                (),
                budget_reason,
                min(len(complete), self._max_segmentations + 1),
                states_explored,
                path_high_water,
                work_units,
                minimum_complete_steps,
            )

        programs = tuple(
            LexicalProgram(path)
            for path in complete
            if len(path) >= 2
        )
        if not programs:
            return ProgramParseResult(
                (),
                "program_requires_multiple_steps",
                len(complete),
                states_explored,
                path_high_water,
                work_units,
                minimum_complete_steps,
            )
        return ProgramParseResult(
            programs,
            "program_complete",
            len(complete),
            states_explored,
            path_high_water,
            work_units,
            minimum_complete_steps,
        )

    def parse_prefixes(
        self,
        utterance: str | Sequence[str],
        terminal_boundaries: Iterable[int],
    ) -> ProgramParseResult:
        """Enumerate command paths ending exactly at registered boundaries.

        Unlike :meth:`parse`, a one-command path is meaningful here because a
        following directive makes it a multi-control program. The empty prefix
        is intentionally owned by the directive resolver rather than this
        command parser.
        """

        tokens = normalize_utterance(utterance)
        terminals = frozenset(terminal_boundaries)
        if not tokens:
            return ProgramParseResult((), "program_empty", 0, 0, 0, 0)
        for boundary in terminals:
            if not isinstance(boundary, int) or isinstance(boundary, bool):
                raise TypeError("terminal boundaries must be integers")
            if boundary <= 0 or boundary >= len(tokens):
                raise ValueError("terminal boundary must be inside the candidate")
        if not terminals:
            return ProgramParseResult(
                (),
                "program_no_directive_boundary",
                0,
                0,
                0,
                0,
            )

        work_units = 0
        states_explored = 0
        path_high_water = 0
        budget_reason: str | None = None
        edges_by_start: dict[int, tuple[LexicalProgramStep, ...]] = {}

        def spend(units: int = 1) -> bool:
            nonlocal work_units, budget_reason
            work_units += units
            if work_units > self._max_work:
                budget_reason = "program_work_budget_exhausted"
                return False
            return True

        def edges(start: int) -> tuple[LexicalProgramStep, ...]:
            cached = edges_by_start.get(start)
            if cached is not None:
                return cached
            if not spend():
                return ()
            ranged = self._matcher.match_from(
                tokens,
                start,
                closed_only=True,
                program_only=True,
            )
            grouped: dict[int, list[CommandMatch]] = {}
            for value in ranged:
                if not spend():
                    return ()
                grouped.setdefault(value.token_span.end, []).append(value.match)
            result = tuple(
                LexicalProgramStep(
                    TokenSpan(start, end),
                    tuple(rank_matches(matches)),
                )
                for end, matches in sorted(grouped.items())
            )
            edges_by_start[start] = result
            return result

        minimum_steps: dict[int, int] = {0: 0}
        for boundary in range(len(tokens)):
            if boundary not in minimum_steps or budget_reason is not None:
                continue
            states_explored += 1
            if states_explored > self._max_states:
                budget_reason = "program_state_budget_exhausted"
                break
            if not spend():
                break
            for edge in edges(boundary):
                count = minimum_steps[boundary] + 1
                previous = minimum_steps.get(edge.token_span.end)
                if previous is None or count < previous:
                    minimum_steps[edge.token_span.end] = count

        reachable_steps = tuple(
            minimum_steps[boundary]
            for boundary in terminals
            if boundary in minimum_steps
        )
        minimum_complete_steps = min(reachable_steps, default=None)
        if budget_reason is not None:
            return ProgramParseResult(
                (),
                budget_reason,
                0,
                states_explored,
                path_high_water,
                work_units,
                minimum_complete_steps,
            )
        if minimum_complete_steps is None:
            return ProgramParseResult(
                (),
                "program_no_directive_prefix",
                0,
                states_explored,
                path_high_water,
                work_units,
            )
        if minimum_complete_steps > self._max_steps:
            return ProgramParseResult(
                (),
                "program_max_steps_exceeded",
                0,
                states_explored,
                path_high_water,
                work_units,
                minimum_complete_steps,
            )

        complete: list[LexicalProgram] = []
        pending: list[tuple[int, tuple[LexicalProgramStep, ...]]] = [(0, ())]
        cursor = 0
        while cursor < len(pending) and budget_reason is None:
            boundary, path = pending[cursor]
            cursor += 1
            states_explored += 1
            if states_explored > self._max_states:
                budget_reason = "program_state_budget_exhausted"
                break
            if not spend():
                break
            for edge in edges(boundary):
                if not spend():
                    break
                next_path = (*path, edge)
                end = edge.token_span.end
                if end in terminals:
                    complete.append(LexicalProgram(next_path))
                    path_high_water = max(path_high_water, len(complete))
                    if len(complete) > self._max_segmentations:
                        budget_reason = "program_segmentation_budget_exhausted"
                        break
                if len(next_path) < self._max_steps and end < len(tokens):
                    pending.append((end, next_path))

        if budget_reason is not None:
            return ProgramParseResult(
                (),
                budget_reason,
                len(complete),
                states_explored,
                path_high_water,
                work_units,
                minimum_complete_steps,
            )
        return ProgramParseResult(
            tuple(complete),
            "program_directive_prefix_complete",
            len(complete),
            states_explored,
            path_high_water,
            work_units,
            minimum_complete_steps,
        )


__all__ = [
    "BoundedProgramParser",
    "LexicalProgram",
    "LexicalProgramStep",
    "ProgramParseResult",
]
