# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from voice_muffin.commands.model import (
    ActionPlan,
    Chord,
    ClosedCommandStep,
    DeclaredPayload,
    OpKeyTap,
    TokenSpan,
    UtteranceProgram,
)
from voice_muffin.directives.model import DirectiveStep
from voice_muffin.insertion.policy import load_default_insertion_policy
from voice_muffin.insertion.requirements import (
    observation_request_for_program,
)
from voice_muffin.transcription.guidelines import (
    load_default_transcription_guidelines,
)


def test_payload_after_effects_declares_safety_and_bounded_advisory_union() -> None:
    request = observation_request_for_program(
        directive_payload_program(with_command=True),
        load_default_insertion_policy(),
        load_default_transcription_guidelines(),
    )

    # Observe-only: focus.is_password is advisory evidence, never a safety
    # requirement (see AGENTS.md core design decision).
    assert request.required_fields == frozenset(
        {
            "windows.active_window",
            "focus.owner_window",
            "focus.is_editable",
        }
    )
    assert request.advisory_fields == frozenset(
        {
            "windows.active_app",
            "focus.is_password",
            "focus.element_ref",
            "document.language",
            "selection.state",
            "surrounding_text.content",
            "surrounding_text.left_edge",
            "surrounding_text.right_edge",
        }
    )
    assert not (
        request.required_fields & request.advisory_fields
    )
    assert not hasattr(request, "payload")


def test_directive_only_and_no_effect_payload_request_no_fresh_platform_data() -> None:
    policy = load_default_insertion_policy()
    guidelines = load_default_transcription_guidelines()

    directive_only = observation_request_for_program(
        directive_only_program(),
        policy,
        guidelines,
    )
    no_effect_payload = observation_request_for_program(
        directive_payload_program(with_command=False),
        policy,
        guidelines,
    )

    assert directive_only.required_fields == frozenset()
    assert directive_only.advisory_fields == frozenset()
    assert no_effect_payload.required_fields == frozenset()
    assert no_effect_payload.advisory_fields == frozenset()


def directive_payload_program(*, with_command: bool) -> UtteranceProgram:
    command_count = int(with_command)
    directive_start = command_count
    payload_start = directive_start + 1
    controls = (
        (
            ClosedCommandStep(
                index=0,
                token_span=TokenSpan(0, 1),
                command_id="up",
                slot_values={},
                action_plan=ActionPlan(
                    plan_id="program:up",
                    ops=(OpKeyTap(Chord("up")),),
                    source_utterance_id="utterance",
                    risk="low",
                    endpoint_context_id="endpoint",
                    endpoint_generation=1,
                ),
                risk="low",
            ),
        )
        if with_command
        else ()
    )
    directive = DirectiveStep(
        index=directive_start,
        token_span=TokenSpan(directive_start, directive_start + 1),
        directive_id="no_space",
        axis="spacing",
        lifetime="one_shot",
    )
    return UtteranceProgram(
        program_id="program",
        utterance_id="utterance",
        candidate_id="candidate",
        source="command_bias",
        endpoint_context_id="endpoint",
        endpoint_generation=1,
        normalized_tokens=tuple(
            f"token-{index}" for index in range(payload_start + 1)
        ),
        closed_commands=controls,
        directives=(directive,),
        payload=DeclaredPayload(
            owner="directive_prefix",
            slot_name=None,
            token_span=TokenSpan(payload_start, payload_start + 1),
            fallback_text="payload",
        ),
    )


def directive_only_program() -> UtteranceProgram:
    return UtteranceProgram(
        program_id="program",
        utterance_id="utterance",
        candidate_id="candidate",
        source="command_bias",
        endpoint_context_id="endpoint",
        endpoint_generation=1,
        normalized_tokens=("directive",),
        directives=(
            DirectiveStep(
                index=0,
                token_span=TokenSpan(0, 1),
                directive_id="no_space",
                axis="spacing",
                lifetime="one_shot",
            ),
        ),
    )
