# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Replay effect checks, suppression units, and exact contiguous edit extraction."""

from __future__ import annotations

from dataclasses import dataclass

from voice_muffin.transcription.model import DecisionProvenance, TextInsertionProposal


@dataclass(frozen=True)
class UndoUnit:
    suppressed: frozenset[str]
    kind: str
    spans: tuple[tuple[int, int], ...]


def suppression_closure(ids: frozenset[str], provenance: tuple[DecisionProvenance, ...]) -> frozenset[str]:
    """A consumed occurrence can only be removed together with all its consumers."""
    result = set(ids)
    by_id = {value.decision_id: value for value in provenance if not value.is_vetoed}
    pending = list(ids)
    while pending:
        value = by_id[pending.pop()]
        for consumer in value.consumed_by:
            if consumer not in result:
                result.add(consumer)
                pending.append(consumer)
    return frozenset(result)


def overlapping_suppression(segment: int, span: tuple[int, int], provenance: tuple[DecisionProvenance, ...]) -> frozenset[str]:
    ids = frozenset(value.decision_id for value in provenance
                    if not value.is_vetoed and value.segment_index == segment
                    and value.source_span[0] < span[1] and span[0] < value.source_span[1])
    return suppression_closure(ids, provenance)


def undo_units(provenance: tuple[DecisionProvenance, ...]) -> tuple[UndoUnit, ...]:
    """Offer standing occurrences and whole connected components, including branches."""
    records = {value.decision_id: value for value in provenance if not value.is_vetoed}
    adjacency = {key: set(value.consumed_by) for key, value in records.items()}
    for key, value in records.items():
        for consumer in value.consumed_by:
            adjacency[consumer].add(key)
    units: dict[frozenset[str], str] = {
        frozenset((key,)): "occurrence" for key, value in records.items()
        if not value.consumed_by
    }
    unseen = set(records)
    while unseen:
        pending = [min(unseen)]
        component: set[str] = set()
        while pending:
            key = pending.pop()
            if key in component:
                continue
            component.add(key)
            pending.extend(adjacency[key] - component)
        unseen -= component
        if len(component) > 1:
            units[frozenset(component)] = "component"
    result = tuple(UndoUnit(ids, kind, tuple(records[key].final_span for key in sorted(ids)))
                   for ids, kind in units.items())
    return tuple(sorted(result, key=lambda unit: (
        min(span[0] for span in unit.spans), max(span[1] for span in unit.spans),
        unit.kind, tuple(sorted(unit.suppressed)),
    )))


def intrinsic_text(proposal: TextInsertionProposal) -> str:
    start, end = proposal.intrinsic_span
    return proposal.rendered_text[start:end]


def changed_effect(recorded: TextInsertionProposal, replayed: TextInsertionProposal) -> str | None:
    """Text-only edits cannot replay external spacing operations or directive effects."""
    a, b = recorded.intrinsic_span
    c, d = replayed.intrinsic_span
    if (recorded.rendered_text[:a] != replayed.rendered_text[:c]
            or recorded.rendered_text[b:] != replayed.rendered_text[d:]
            or recorded.boundary_decisions != replayed.boundary_decisions
            or recorded.space_adjustment != replayed.space_adjustment):
        return "boundary_changed"
    if (recorded.successor_state_after_success != replayed.successor_state_after_success
            or recorded.one_shot_slots_to_consume_on_success != replayed.one_shot_slots_to_consume_on_success
            or recorded.consumed_origins != replayed.consumed_origins):
        return "directive_effect_changed"
    return None


@dataclass(frozen=True)
class ContiguousEdit:
    final_span: tuple[int, int]
    expected_visible: str
    applied_text: str
    resulting_span: tuple[int, int]


def extract_edit(old: str, new: str, required: tuple[tuple[int, int], ...] = ()) -> ContiguousEdit | None:
    """Widen the actual difference using only shared prefix/suffix characters."""
    if old == new:
        return None
    prefix = 0
    while prefix < min(len(old), len(new)) and old[prefix] == new[prefix]:
        prefix += 1
    suffix = 0
    while (suffix < min(len(old), len(new)) - prefix
           and old[len(old) - 1 - suffix] == new[len(new) - 1 - suffix]):
        suffix += 1
    if required:
        prefix = min(prefix, min(span[0] for span in required))
        suffix = min(suffix, len(old) - max(span[1] for span in required))
    # Both endpoints must surround whole whitespace tokens in both coordinate spaces.
    while prefix and (not old[prefix - 1].isspace() or not new[prefix - 1].isspace()):
        prefix -= 1
    while suffix and (
        not old[len(old) - suffix].isspace() or not new[len(new) - suffix].isspace()
    ):
        suffix -= 1
    old_end, new_end = len(old) - suffix, len(new) - suffix
    edit = ContiguousEdit((prefix, old_end), old[prefix:old_end], new[prefix:new_end], (prefix, new_end))
    assert new == old[:prefix] + edit.applied_text + old[old_end:]
    return edit
