# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace
from typing import cast

import pytest

from voice_muffin.commands.model import (
    InterpretationRepair,
    ProgramExecutionIdentity,
    TokenSpan,
)
from voice_muffin.context.directive_state import (
    AppliedDirectiveStateOrigin,
    DirectiveAxis,
    DirectiveState,
)
from voice_muffin.directives.catalog import load_default_directive_catalog
from voice_muffin.directives.interpreter import DirectiveStateInterpreter
from voice_muffin.directives.model import DirectiveLifetime, DirectiveStep


def _interpreter() -> DirectiveStateInterpreter:
    return DirectiveStateInterpreter(load_default_directive_catalog())


def _identity() -> ProgramExecutionIdentity:
    return ProgramExecutionIdentity(
        utterance_id="utt",
        program_id="program",
        candidate_id="candidate",
        program_source="general",
        endpoint_context_id="context",
        endpoint_generation=3,
    )


def _step(
    index: int,
    directive_id: str,
    axis: DirectiveAxis,
    lifetime: DirectiveLifetime,
) -> DirectiveStep:
    return DirectiveStep(
        index=index,
        token_span=TokenSpan(index * 2, index * 2 + 2),
        directive_id=directive_id,
        axis=axis,
        lifetime=lifetime,
    )


def test_all_caps_on_and_caps_off_apply_in_spoken_order_with_bounded_provenance() -> None:
    interpreter = _interpreter()
    steps = (
        _step(0, "all_caps_on", "capitalization", "persistent"),
        _step(1, "caps_off", "capitalization", "persistent"),
    )

    proposal = interpreter.prepare(
        before=DirectiveState(),
        directives=steps,
        form="directive_only",
        has_payload=False,
        identity=_identity(),
        configuration_generation="config:test",
    )

    assert proposal.applied_directive_ids == ("all_caps_on", "caps_off")
    assert proposal.effective_for_text.caps == "normal"
    assert proposal.state_only_successor == proposal.effective_for_text
    assert proposal.changed_axes == frozenset({"capitalization"})
    assert len(proposal.effective_for_text.provenance) == 1
    origin = proposal.effective_for_text.provenance[0]
    assert isinstance(origin, AppliedDirectiveStateOrigin)
    assert origin.directive_id == "caps_off"
    assert origin.original_step_index == 1
    assert origin.active_value == "normal"
    assert steps[0].directive_id == "all_caps_on"
    assert steps[1].directive_id == "caps_off"


@pytest.mark.parametrize(
    ("ids", "expected"),
    [
        (("caps_off", "all_caps_on"), "upper"),
        (("all_caps_on", "all_caps_on"), "upper"),
        (("all_caps_on", "caps_off"), "normal"),
    ],
)
def test_order_and_idempotent_steps_are_retained(
    ids: tuple[str, str],
    expected: str,
) -> None:
    proposal = _interpreter().prepare(
        before=DirectiveState(),
        directives=tuple(
            _step(index, directive_id, "capitalization", "persistent")
            for index, directive_id in enumerate(ids)
        ),
        form="directive_only",
        has_payload=False,
        identity=_identity(),
        configuration_generation="config:test",
    )

    assert proposal.effective_for_text.caps == expected
    assert proposal.applied_directive_ids == ids
    assert len(proposal.applied) == 2


def test_caps_and_no_space_change_independent_slots() -> None:
    proposal = _interpreter().prepare(
        before=DirectiveState(),
        directives=(
            _step(0, "all_caps_on", "capitalization", "persistent"),
            _step(1, "no_space", "spacing", "one_shot"),
        ),
        form="directive_only",
        has_payload=False,
        identity=_identity(),
        configuration_generation="config:test",
    )

    state = proposal.effective_for_text
    assert state.caps == "upper"
    assert state.suppress_next_boundary
    assert proposal.pending_one_shot_slots == frozenset(
        {"next_boundary_spacing"}
    )
    assert {origin.state_slot for origin in state.provenance} == {
        "persistent_capitalization",
        "next_boundary_spacing",
    }
    assert proposal.state_only_successor == state


def test_directive_only_no_space_remains_pending_and_is_not_consumed() -> None:
    interpreter = _interpreter()
    proposal = interpreter.prepare(
        before=DirectiveState(),
        directives=(_step(0, "no_space", "spacing", "one_shot"),),
        form="directive_only",
        has_payload=False,
        identity=_identity(),
        configuration_generation="config:test",
    )

    assert proposal.state_only_successor is not None
    assert proposal.state_only_successor.suppress_next_boundary
    with pytest.raises(ValueError, match="payload-bearing"):
        interpreter.successor_after_text(
            proposal,
            one_shot_slots_to_consume=frozenset({"next_boundary_spacing"}),
        )


def test_payload_proposal_has_no_state_only_escape_and_consumes_only_declared_slot() -> None:
    interpreter = _interpreter()
    proposal = interpreter.prepare(
        before=DirectiveState(),
        directives=(_step(0, "no_space", "spacing", "one_shot"),),
        form="directive_payload",
        has_payload=True,
        identity=_identity(),
        configuration_generation="config:test",
    )

    assert proposal.state_only_successor is None
    assert proposal.effective_for_text.suppress_next_boundary
    unchanged = interpreter.successor_after_text(
        proposal,
        one_shot_slots_to_consume=frozenset(),
    )
    consumed = interpreter.successor_after_text(
        proposal,
        one_shot_slots_to_consume=frozenset({"next_boundary_spacing"}),
    )
    assert unchanged.suppress_next_boundary
    assert not consumed.suppress_next_boundary
    assert consumed.origin_for("next_boundary_spacing") is None
    with pytest.raises(ValueError, match="undeclared or nonpending"):
        interpreter.successor_after_text(
            proposal,
            one_shot_slots_to_consume=frozenset({"next_literal"}),
        )


def test_plain_payload_zero_directive_proposal_is_unchanged_and_stable() -> None:
    interpreter = _interpreter()
    identity = _identity()
    first = interpreter.prepare(
        before=DirectiveState(),
        directives=(),
        form="plain_payload",
        has_payload=True,
        identity=identity,
        configuration_generation="config:test",
    )
    second = interpreter.prepare(
        before=DirectiveState(),
        directives=(),
        form="plain_payload",
        has_payload=True,
        identity=identity,
        configuration_generation="config:test",
    )

    assert first.effective_for_text == first.before
    assert first.applied == ()
    assert first.state_only_successor is None
    assert first.transition_id == second.transition_id


@pytest.mark.parametrize(
    ("form", "has_payload", "directives", "message"),
    [
        ("plain_payload", False, (), "payload presence"),
        (
            "directive_payload",
            True,
            (),
            "requires payload presence and directives",
        ),
        (
            "directive_only",
            True,
            (_step(0, "all_caps_on", "capitalization", "persistent"),),
            "forbids payload",
        ),
        (
            "persistent_payload_failure",
            False,
            (_step(0, "no_space", "spacing", "one_shot"),),
            "only persistent",
        ),
    ],
)
def test_form_and_payload_presence_fail_closed(
    form: str,
    has_payload: bool,
    directives: tuple[DirectiveStep, ...],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _interpreter().prepare(
            before=DirectiveState(),
            directives=directives,
            form=cast(object, form),  # type: ignore[arg-type]
            has_payload=has_payload,
            identity=_identity(),
            configuration_generation="config:test",
        )


def test_persistent_payload_failure_applies_filtered_steps_only() -> None:
    proposal = _interpreter().prepare(
        before=DirectiveState(),
        directives=(
            _step(0, "all_caps_on", "capitalization", "persistent"),
            _step(2, "caps_off", "capitalization", "persistent"),
        ),
        form="persistent_payload_failure",
        has_payload=False,
        identity=_identity(),
        configuration_generation="config:test",
    )

    assert proposal.applied_directive_ids == ("all_caps_on", "caps_off")
    assert proposal.effective_for_text.caps == "normal"
    assert proposal.pending_one_shot_slots == frozenset()
    assert proposal.state_only_successor == proposal.effective_for_text


def test_unknown_or_catalog_mismatched_step_rejects_before_proposal() -> None:
    interpreter = _interpreter()
    unknown = _step(0, "not_registered", "spacing", "one_shot")
    mismatch = replace(
        _step(0, "all_caps_on", "capitalization", "persistent"),
        lifetime="one_shot",
    )

    for step, message in (
        (unknown, "unknown"),
        (mismatch, "differs from catalog"),
    ):
        with pytest.raises(ValueError, match=message):
            interpreter.prepare(
                before=DirectiveState(),
                directives=(step,),
                form="directive_only",
                has_payload=False,
                identity=_identity(),
                configuration_generation="config:test",
            )


def test_interpreter_accepts_only_catalog_approved_directive_repair_evidence() -> None:
    approved = InterpretationRepair(
        kind="directive_homophone",
        slot_name=None,
        token_span=TokenSpan(0, 1),
        observed_tokens=("know",),
        canonical_tokens=("no",),
        directive_id="caps_off",
    )
    approved_step = replace(
        _step(0, "caps_off", "capitalization", "persistent"),
        repairs=(approved,),
    )

    proposal = _interpreter().prepare(
        before=DirectiveState(),
        directives=(approved_step,),
        form="directive_only",
        has_payload=False,
        identity=_identity(),
        configuration_generation="config:test",
    )

    assert approved_step.repairs == (approved,)
    assert proposal.applied_directive_ids == ("caps_off",)

    unapproved = replace(
        approved,
        observed_tokens=("knew",),
        canonical_tokens=("new",),
    )
    unapproved_step = replace(approved_step, repairs=(unapproved,))
    with pytest.raises(ValueError, match="not approved"):
        _interpreter().prepare(
            before=DirectiveState(),
            directives=(unapproved_step,),
            form="directive_only",
            has_payload=False,
            identity=_identity(),
            configuration_generation="config:test",
        )


def test_directive_step_enforces_one_single_token_repair_per_phrase() -> None:
    first = InterpretationRepair(
        kind="directive_homophone",
        slot_name=None,
        token_span=TokenSpan(0, 1),
        observed_tokens=("know",),
        canonical_tokens=("no",),
        directive_id="caps_off",
    )
    second = InterpretationRepair(
        kind="directive_homophone",
        slot_name=None,
        token_span=TokenSpan(1, 2),
        observed_tokens=("kaps",),
        canonical_tokens=("caps",),
        directive_id="caps_off",
    )
    base = _step(0, "caps_off", "capitalization", "persistent")

    with pytest.raises(ValueError, match="at most one"):
        replace(base, repairs=(first, second))

    phrase_repair = replace(
        first,
        token_span=TokenSpan(0, 2),
        observed_tokens=("know", "caps"),
        canonical_tokens=("no", "caps"),
    )
    with pytest.raises(ValueError, match="exactly one token"):
        replace(base, repairs=(phrase_repair,))
