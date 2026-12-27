# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Iterable, Mapping
from types import MappingProxyType

from voice_muffin.commands.model import UtteranceProgram
from voice_muffin.context.app_rules import ContextPredicate, PredicateKey
from voice_muffin.context.execution_observation import (
    ObservationField,
    ObservationFieldRequest,
)
from voice_muffin.insertion.model import InsertionPolicyConfiguration
from voice_muffin.platform.effects import platform_effect_count
from voice_muffin.transcription.model import (
    TranscriptionGuidelineConfiguration,
)

# Observe-only: focus.is_password is requested as advisory evidence but is
# never a safety requirement (see AGENTS.md core design decision).
_SAFETY_FIELDS: frozenset[ObservationField] = frozenset(
    {
        "windows.active_window",
        "focus.owner_window",
        "focus.is_editable",
    }
)
_PREDICATE_FIELDS: Mapping[
    PredicateKey, frozenset[ObservationField]
] = MappingProxyType(
    {
        "app": frozenset({"windows.active_app"}),
        "document_language": frozenset({"document.language"}),
        "document_uri_present": frozenset({"document.uri_present"}),
        "focus_role": frozenset({"focus.role"}),
        "focus_editable": frozenset({"focus.is_editable"}),
        "selection": frozenset({"selection.state"}),
        "syntax_language": frozenset({"syntax.language"}),
        "surrounding_available": frozenset(
            {
                "surrounding_text.content",
                "surrounding_text.left_edge",
                "surrounding_text.right_edge",
            }
        ),
        "profile_id": frozenset(),
        "locale": frozenset(),
    }
)


def observation_request_for_program(
    program: UtteranceProgram,
    insertion_policy: InsertionPolicyConfiguration,
    guidelines: TranscriptionGuidelineConfiguration,
) -> ObservationFieldRequest:
    """Compute the bounded immutable M17 leaf union before any effects."""

    if not isinstance(program, UtteranceProgram):
        raise TypeError(
            "observation request analysis needs an UtteranceProgram"
        )
    if not isinstance(insertion_policy, InsertionPolicyConfiguration):
        raise TypeError("observation request insertion policy is invalid")
    if not isinstance(guidelines, TranscriptionGuidelineConfiguration):
        raise TypeError("observation request guideline configuration is invalid")
    has_preceding_effects = any(
        platform_effect_count(step.action_plan.ops)
        for step in program.closed_commands
    )
    if program.payload is None or not has_preceding_effects:
        return ObservationFieldRequest(frozenset(), frozenset())

    predicates = [
        *(rule.when for rule in insertion_policy.rules),
        *(value.when for value in guidelines.observation_overlays),
    ]
    advisory = set(_fields_for_predicates(predicates))
    # Preserve a targetable focus element when available. Smart policy also
    # declares the adjacent and selection-safety evidence continuity consumes.
    advisory.add("focus.element_ref")
    # Keep password state observable in field evidence without letting its
    # unavailability fail the observation.
    advisory.add("focus.is_password")
    if insertion_policy.default == "smart" or any(
        rule.use == "smart" for rule in insertion_policy.rules
    ):
        advisory.update(
            {
                "selection.state",
                "surrounding_text.content",
                "surrounding_text.left_edge",
                "surrounding_text.right_edge",
            }
        )
    return ObservationFieldRequest(
        required_fields=_SAFETY_FIELDS,
        advisory_fields=frozenset(advisory) - _SAFETY_FIELDS,
    )


def predicate_observation_fields(
    predicate: ContextPredicate,
) -> frozenset[ObservationField]:
    if not isinstance(predicate, ContextPredicate):
        raise TypeError("predicate observation analysis needs ContextPredicate")
    return frozenset(
        field
        for key in predicate.configured_keys
        for field in _PREDICATE_FIELDS[key]
    )


def _fields_for_predicates(
    predicates: Iterable[ContextPredicate],
) -> frozenset[ObservationField]:
    return frozenset(
        field
        for predicate in predicates
        for field in predicate_observation_fields(predicate)
    )


__all__ = [
    "observation_request_for_program",
    "predicate_observation_fields",
]
