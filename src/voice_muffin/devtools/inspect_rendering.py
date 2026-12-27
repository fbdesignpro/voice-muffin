# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Literal, cast

import typer

from voice_muffin.applications.effective import ApplicationCatalog
from voice_muffin.commands.model import (
    DeclaredPayload,
    ProgramExecutionIdentity,
    TokenSpan,
)
from voice_muffin.context.directive_state import (
    DirectiveAxis,
    DirectiveState,
)
from voice_muffin.core.config import DEFAULT_CONFIG_PATH, load_config
from voice_muffin.devtools.inspect_formatting import (
    _bool,
    _endpoint_basis,
    _load_fixture,
    _observation,
    _source,
)
from voice_muffin.devtools.render_evidence import (
    lexicon_decision_evidence,
    number_decision_evidence,
    replacement_decision_evidence,
)
from voice_muffin.directives.interpreter import DirectiveStateInterpreter
from voice_muffin.directives.model import (
    DirectiveLifetime,
    DirectiveStep,
    InlineDirectiveChain,
)
from voice_muffin.insertion.context_view import (
    UnavailableFinalContext,
    build_final_context,
    derive_effective_insertion_context,
)
from voice_muffin.insertion.policy import InsertionPolicyResolver
from voice_muffin.lexicon.proposal import LexiconProposer
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.phonetics.pronunciation import PronunciationService
from voice_muffin.recognition.payload import PayloadRecognition
from voice_muffin.runtime.lexicon_context import scoring_context_for
from voice_muffin.transcription.compiler import TextPlanCompiler
from voice_muffin.transcription.guidelines import (
    TranscriptionGuidelineResolver,
)
from voice_muffin.transcription.model import (
    DirectiveOnlyStateProposal,
    PersistentFailureStateProposal,
    StateOnlyPreparationFailure,
    TextCompileFailure,
    TextRenderFailure,
    TextRenderRequest,
)
from voice_muffin.transcription.numbers import NumberRenderDecision
from voice_muffin.transcription.renderer import (
    TextRenderer,
    prepare_state_only,
)

InspectionForm = Literal[
    "text",
    "directive_only",
    "persistent_payload_failure",
]


def main(
    context_json: Path = typer.Option(
        ...,
        "--context-json",
        exists=True,
        dir_okay=False,
        readable=True,
        help="Offline M18 final-context fixture.",
    ),
    payload: str | None = typer.Option(
        None,
        "--payload",
        help="Canonical selected payload for a text proposal.",
    ),
    directives: str = typer.Option(
        "",
        "--directives",
        help=(
            "Comma-separated current directive ids, including "
            "initial_cap_next, initial_caps_on, all_caps_next, "
            "all_caps_on, no_caps_next, no_caps_on, caps_off, "
            "no_space, numeral_next, and literal_next."
        ),
    ),
    before_directives: str = typer.Option(
        "",
        "--before-directives",
        help=(
            "Comma-separated directives already active before this utterance; "
            "use this to inspect persistent or pending state."
        ),
    ),
    form: str = typer.Option(
        "text",
        "--form",
        help="text, directive_only, or persistent_payload_failure.",
    ),
    max_render_chars: int | None = typer.Option(
        None,
        "--max-render-chars",
        min=1,
        help="Optional pure-render bound override for failure testing.",
    ),
    show_text: bool = typer.Option(
        False,
        "--show-text",
        help=(
            "Display rendered text only when local sensitive-text policy "
            "permits it."
        ),
    ),
    config_path: Path = typer.Option(
        DEFAULT_CONFIG_PATH,
        "--config",
        exists=True,
        dir_okay=False,
        readable=True,
    ),
    lexicon_data_dir: Path | None = typer.Option(
        None,
        "--lexicon-data-dir",
        help=(
            "Lexicon folder: its vocabulary.json is proposed phonetically and "
            "its replacements.json is laid over the shipped catalog; defaults "
            "to [lexicon] data_dir."
        ),
    ),
    punctuation_data_dir: Path | None = typer.Option(
        None,
        "--punctuation-data-dir",
        help=(
            "Folder holding punctuation.json, resolved over the base catalog; "
            "defaults to [transcription] punctuation_user_dir."
        ),
    ),
) -> None:
    selected_form = _form(form)
    config = load_config(config_path, punctuation_data_dir=punctuation_data_dir)
    fixture = _load_fixture(context_json)
    identity = ProgramExecutionIdentity(
        utterance_id="m18-offline",
        program_id="m18-offline:program",
        candidate_id="m18-offline:candidate",
        program_source="general",
        endpoint_context_id="m18-offline:endpoint",
        endpoint_generation=18,
    )
    steps = _directive_steps(directives)
    prior_steps = _directive_steps(before_directives)
    interpreter = DirectiveStateInterpreter(config.directive_catalog)
    before_state = _before_state(
        identity,
        interpreter,
        prior_steps,
        config.configuration_generation,
    )
    endpoint, receipt = _endpoint_basis(identity, fixture)
    endpoint = replace(
        endpoint,
        voice_muffin=replace(
            endpoint.voice_muffin,
            directive_state=before_state,
        ),
    )
    if selected_form == "text" and payload is None:
        raise ValueError("text inspection requires --payload")
    timeline = interpreter.build_timeline(
        payload_text=(payload if selected_form == "text" else None),
        leading=steps,
        before=before_state,
    )
    transition = interpreter.prepare(
        before=before_state,
        directives=steps,
        form=(
            "directive_payload"
            if selected_form == "text" and steps
            else (
                "plain_payload"
                if selected_form == "text"
                else selected_form
            )
        ),
        has_payload=selected_form == "text",
        identity=identity,
        configuration_generation=config.configuration_generation,
        timeline=timeline,
    )
    if selected_form != "text":
        application = prepare_state_only(transition)
        _emit(_state_only_evidence(application))
        return
    assert payload is not None

    source = _source(fixture.get("source", "endpoint"))
    observation = (
        None
        if source == "endpoint"
        else _observation(identity, fixture, endpoint.capabilities)
    )
    final_context = build_final_context(
        identity,
        endpoint,
        receipt,
        had_preceding_effects=source == "execution_observation",
        observation=observation,
        allow_unknown_editability=_bool(
            fixture.get("allow_unknown_editability", False),
            "allow_unknown_editability",
        ),
    )
    if isinstance(final_context, UnavailableFinalContext):
        _emit(
            {
                "status": "unavailable_target",
                "reason": final_context.reason,
                "failed_required_fields": sorted(
                    final_context.failed_required_fields
                ),
                "platform_effects": 0,
                "state_mutated": False,
                "committed": False,
            }
        )
        return

    selected_payload = _payload(identity, payload, steps)
    policy = InsertionPolicyResolver(config.insertion_policy).resolve(
        final_context,
        configuration_generation=config.configuration_generation,
        # The built-in entries as shipped; the user's own are not read here.
        applications=ApplicationCatalog.from_builtin(config.application_catalog),
    )
    guidelines = TranscriptionGuidelineResolver(
        config.transcription_guidelines
    ).resolve(
        final_context,
        transition,
        configuration_generation=config.configuration_generation,
    )
    insertion_context = derive_effective_insertion_context(final_context)
    render_bound = (
        config.transcription.max_render_chars
        if max_render_chars is None
        else max_render_chars
    )
    compiled = TextPlanCompiler(
        render_bound,
        spoken_punctuation_catalog=config.spoken_punctuation_catalog,
    ).compile(
        payload=selected_payload,
        directive_transition=transition,
        guidelines=guidelines,
        configuration_generation=config.configuration_generation,
    )
    common = {
        "context_source": insertion_context.source,
        "target_evidence_id": (
            insertion_context.final_target_evidence_id
        ),
        "policy": {
            "name": policy.name,
            "source": policy.source,
            "matched_rule_id": policy.matched_rule_id,
            "matched_application_id": policy.matched_application_id,
            "resolution_id": policy.resolution_id,
        },
        "guidelines": {
            "resolution_id": guidelines.resolution_id,
            "locale": guidelines.values.locale,
            "applied_overlays": list(guidelines.applied_overlays),
            "property_sources": {
                source.property_path: source.overlay_id
                for source in guidelines.property_sources
            },
        },
        "insertion_context": {
            "left_edge": insertion_context.left_edge,
            "right_edge": insertion_context.right_edge,
            "left_length": len(insertion_context.left_text),
            "right_length": len(insertion_context.right_text),
            "left_object_barrier_applied": (
                insertion_context.left_object_barrier_applied
            ),
            "right_object_barrier_applied": (
                insertion_context.right_object_barrier_applied
            ),
            "left_text_reaches_document_start": (
                insertion_context.left_text_reaches_document_start
            ),
            "right_text_reaches_document_end": (
                insertion_context.right_text_reaches_document_end
            ),
            "replacing_selection": (
                insertion_context.replacing_selection
            ),
        },
        "payload": {
            "owner": selected_payload.declared_payload.owner,
            "source": selected_payload.source,
            "length": len(selected_payload.text),
        },
        "transition_id": transition.transition_id,
        "timeline": {
            "chains": [
                {
                    "entry_index": entry.entry_index,
                    "steps": [
                        {
                            "directive_id": step.directive_id,
                            "matched_phrase": (
                                step.matched_phrase
                                or step.directive_id
                            ),
                            "token_span": [
                                step.token_span.start,
                                step.token_span.end,
                            ],
                            "repairs": [
                                {
                                    "observed": list(
                                        repair.observed_tokens
                                    ),
                                    "canonical": list(
                                        repair.canonical_tokens
                                    ),
                                }
                                for repair in step.repairs
                            ],
                        }
                        for step in entry.steps
                    ],
                }
                for entry in timeline.entries
                if isinstance(entry, InlineDirectiveChain)
            ],
            "segments": [
                {
                    "entry_index": segment.entry_index,
                    "token_span": [
                        segment.token_span.start,
                        segment.token_span.end,
                    ],
                    "escaped_token_indices": list(
                        segment.escaped_token_indices
                    ),
                    "effective_state_fingerprint": (
                        segment.effective_state_fingerprint
                    ),
                    "caps": segment.effective.caps,
                    "next_token_case": segment.effective.next_token_case,
                    "suppress_next_boundary": (
                        segment.effective.suppress_next_boundary
                    ),
                    "next_number_style": (
                        segment.effective.next_number_style
                    ),
                    "literal_next": segment.effective.literal_next,
                }
                for segment in transition.effective_for_segments
            ],
            "final_state_fingerprint": (
                transition.final_state_fingerprint
            ),
        },
        "directive_state": {
            "before_caps": transition.before.caps,
            "effective_caps": transition.effective_for_text.caps,
            "suppress_next_boundary": (
                transition.effective_for_text.suppress_next_boundary
            ),
            "current_directive_ids": list(
                transition.applied_directive_ids
            ),
            "origins": [
                {
                    "state_slot": origin.state_slot,
                    "origin_id": origin.origin_id,
                }
                for origin in transition.effective_for_text.provenance
            ],
        },
        "configuration_generation": config.configuration_generation,
        "platform_effects": 0,
        "state_mutated": False,
        "committed": False,
    }
    if isinstance(compiled, TextCompileFailure):
        _emit(
            {
                **common,
                "status": "compile_failure",
                "failure": {
                    "stage": compiled.stage,
                    "code": compiled.code,
                    "details_code": compiled.details_code,
                },
                "rendered": False,
            }
        )
        return

    lexicon = LexiconStore.from_app_config(
        config, data_dir=lexicon_data_dir,
    ).snapshot()
    # This tool owns its compile-to-render seam, so it calls the pure proposer
    # directly and without a deadline; the runtime always goes through the
    # bounded worker. The scoring context comes from the fixture's effective
    # insertion context, exactly as a consumer would derive it.
    (lexicon_proposal,) = LexiconProposer(
        config.lexicon,
        common_words=config.common_words,
        stopwords=config.stopwords.words,
    ).propose(
        compiled,
        lexicon,
        (scoring_context_for(insertion_context),),
        service=PronunciationService(config.phonetics),
        proposal_id=f"lexicon:{identity.utterance_id}:inspect",
    )
    lexicon_evidence = {
        "status": lexicon_proposal.status,
        "generation": lexicon_proposal.lexicon_generation,
        "context_source": lexicon_proposal.context_source,
        "elapsed_ms": round(lexicon_proposal.elapsed_ms, 3),
        "phones_identity": lexicon_proposal.phones_identity,
        "detail": lexicon_proposal.detail,
    }
    rendered = TextRenderer(
        render_bound,
        spoken_punctuation_catalog=config.spoken_punctuation_catalog,
        number_catalog=config.number_catalog,
        replacement_catalog=config.replacement_catalog,
    ).render(
        TextRenderRequest(
            identity=identity,
            plan=compiled,
            directive_transition=transition,
            insertion_policy=policy,
            guidelines=guidelines,
            insertion_context=insertion_context,
            configuration_generation=config.configuration_generation,
            lexicon=lexicon,
            lexicon_proposal=lexicon_proposal,
        )
    )
    plan_evidence = {
        "part_count": len(compiled.parts),
        "roles": [part.role for part in compiled.parts],
        "transform_intents": [
            part.transform for part in compiled.parts
        ],
        "intrinsic_length": len(compiled.intrinsic_text),
    }
    if isinstance(rendered, TextRenderFailure):
        _emit(
            {
                **common,
                "status": "render_failure",
                "plan": plan_evidence,
                "lexicon": lexicon_evidence,
                "failure": {
                    "stage": rendered.stage,
                    "code": rendered.code,
                    "details_code": rendered.details_code,
                    "number_code": rendered.number_code,
                },
                "number_decisions": _number_decision_evidence(
                    rendered.number_decisions
                ),
                "rendered": False,
            }
        )
        return

    # Observe-only: password state never hides rendered text
    # (see AGENTS.md core design decision).
    text_visible = (
        show_text
        and config.debug.allow_sensitive_transcript_text
    )
    _emit(
        {
            **common,
            "status": "text_proposal",
            "proposal_id": rendered.proposal_id,
            "plan": plan_evidence,
            "lexicon": lexicon_evidence,
            "render": {
                "output_length": rendered.output_length,
                "rendered_text_visible": text_visible,
                "rendered_text": (
                    rendered.rendered_text if text_visible else None
                ),
                "boundary_decisions": [
                    {
                        "side": decision.side,
                        "status": decision.status,
                        "character_count": len(decision.characters),
                        "characters": decision.characters,
                        "rule_id": decision.rule_id,
                        "guideline_property_source": (
                            decision.guideline_property_source
                        ),
                        "context_provenance": (
                            decision.context_provenance
                        ),
                    }
                    for decision in rendered.boundary_decisions
                ],
                "space_adjustment": {
                    "requested": rendered.space_adjustment.requested,
                    "planned_left": rendered.space_adjustment.left.remove_count,
                    "planned_right": rendered.space_adjustment.right.remove_count,
                    "replacing_selection": (
                        rendered.space_adjustment.replacing_selection
                    ),
                    "selection_text": (
                        rendered.space_adjustment.selection_text
                        if text_visible
                        else None
                    ),
                    "selection_text_hash": (
                        rendered.space_adjustment.selection_text_hash
                    ),
                    "sides": [
                        {
                            "side": side.side,
                            "status": side.status,
                            "reason": side.reason,
                            "adjacent_space_count": side.adjacent_space_count,
                            "required_space_count": side.required_space_count,
                            "remove_count": side.remove_count,
                            "guard": side.guard if text_visible else None,
                            "provenance": side.provenance,
                        }
                        for side in (
                            rendered.space_adjustment.left,
                            rendered.space_adjustment.right,
                        )
                    ],
                },
                "implicit_changes": [
                    {
                        "kind": change.kind,
                        "rule_id": change.rule_id,
                        "character_count": change.character_count,
                        "side": change.side,
                        "source_id": change.source_id,
                    }
                    for change in rendered.implicit_changes
                ],
                "applied_transforms": [
                    {
                        "transform": transform.transform,
                        "origin_id": transform.origin_id,
                        "changed": transform.changed,
                        "input_length": transform.input_length,
                        "output_length": transform.output_length,
                        "character_index": transform.character_index,
                        "target_kind": transform.target_kind,
                    }
                    for transform in rendered.applied_transforms
                ],
                "number_decisions": _number_decision_evidence(
                    rendered.number_decisions
                ),
                "replacement_decisions": replacement_decision_evidence(
                    rendered.replacement_decisions
                ),
                "lexicon_decisions": lexicon_decision_evidence(
                    rendered.lexicon_decisions
                ),
                "one_shot_slots_to_consume_on_success": sorted(
                    rendered.one_shot_slots_to_consume_on_success
                ),
                "successor_state_after_success": {
                    "caps": (
                        rendered.successor_state_after_success.caps
                    ),
                    "suppress_next_boundary": (
                        rendered.successor_state_after_success
                        .suppress_next_boundary
                    ),
                },
            },
            "rendered": True,
        }
    )


def _number_decision_evidence(
    decisions: tuple[NumberRenderDecision, ...],
) -> list[dict[str, object]]:
    return number_decision_evidence(decisions)


def _payload(
    identity: ProgramExecutionIdentity,
    text: str,
    directives: tuple[DirectiveStep, ...],
) -> PayloadRecognition:
    token_count = text.count(" ") + 1
    token_start = len(directives) * 2
    return PayloadRecognition(
        text=text,
        source="general_fallback",
        quality_outcome=None,
        declared_payload=DeclaredPayload(
            owner=(
                "directive_prefix" if directives else "plain"
            ),
            slot_name=None,
            token_span=TokenSpan(
                token_start,
                token_start + token_count,
            ),
            fallback_text=text,
        ),
        identity=identity,
        fallback_reason="provider_unavailable",
        fallback_disposition="provider_absent",
    )


def _directive_steps(raw: str) -> tuple[DirectiveStep, ...]:
    if not isinstance(raw, str):
        raise TypeError("directives must be a string")
    ids = tuple(
        value.strip().casefold().replace("-", "_")
        for value in raw.split(",")
        if value.strip()
    )
    steps: list[DirectiveStep] = []
    for index, directive_id in enumerate(ids):
        axis: DirectiveAxis
        lifetime: DirectiveLifetime
        if directive_id in {
            "initial_caps_on",
            "all_caps_on",
            "no_caps_on",
            "caps_off",
        }:
            axis = "capitalization"
            lifetime = "persistent"
        elif directive_id in {
            "initial_cap_next",
            "all_caps_next",
            "no_caps_next",
        }:
            axis = "capitalization"
            lifetime = "one_shot"
        elif directive_id == "no_space":
            axis = "spacing"
            lifetime = "one_shot"
        elif directive_id == "numeral_next":
            axis = "numbers"
            lifetime = "one_shot"
        elif directive_id == "literal_next":
            axis = "literals"
            lifetime = "one_shot"
        else:
            raise ValueError(
                f"unsupported M18 inspection directive: {directive_id!r}"
            )
        steps.append(
            DirectiveStep(
                index,
                TokenSpan(index * 2, index * 2 + 2),
                directive_id,
                axis,
                lifetime,
            )
        )
    return tuple(steps)


def _before_state(
    identity: ProgramExecutionIdentity,
    interpreter: DirectiveStateInterpreter,
    directives: tuple[DirectiveStep, ...],
    configuration_generation: str,
) -> DirectiveState:
    if not directives:
        return DirectiveState()
    prior_identity = ProgramExecutionIdentity(
        utterance_id="m18-offline:prior",
        program_id="m18-offline:prior-program",
        candidate_id="m18-offline:prior-candidate",
        program_source="general",
        endpoint_context_id="m18-offline:prior-endpoint",
        endpoint_generation=17,
    )
    prior = interpreter.prepare(
        before=DirectiveState(),
        directives=directives,
        form="directive_only",
        has_payload=False,
        identity=prior_identity,
        configuration_generation=configuration_generation,
    )
    if prior.state_only_successor is None:
        raise ValueError(
            "prior inspection directives did not produce a state successor"
        )
    return prior.state_only_successor


def _form(raw: str) -> InspectionForm:
    normalized = raw.strip().casefold().replace("-", "_")
    if normalized not in {
        "text",
        "directive_only",
        "persistent_payload_failure",
    }:
        raise ValueError(
            "form must be text, directive_only, or "
            "persistent_payload_failure"
        )
    return cast(InspectionForm, normalized)


def _state_only_evidence(
    application: (
        DirectiveOnlyStateProposal
        | PersistentFailureStateProposal
        | StateOnlyPreparationFailure
    ),
) -> dict[str, object]:
    common: dict[str, object] = {
        "platform_effects": 0,
        "state_mutated": False,
        "committed": False,
        "rendered": False,
    }
    if isinstance(application, StateOnlyPreparationFailure):
        return {
            **common,
            "status": "state_only_failure",
            "transition_id": application.directive_transition_id,
            "configuration_generation": (
                application.configuration_generation
            ),
            "failure": {
                "stage": application.stage,
                "code": application.code,
                "details_code": application.details_code,
            },
        }
    return {
        **common,
        "status": "state_only_proposal",
        "proposal_id": application.proposal_id,
        "kind": application.kind,
        "transition_id": application.directive_transition_id,
        "directive_state_fingerprint": (
            application.directive_state_fingerprint
        ),
        "configuration_generation": application.configuration_generation,
        "successor_state": {
            "caps": application.successor_state.caps,
            "suppress_next_boundary": (
                application.successor_state.suppress_next_boundary
            ),
        },
        "outer_failure_reason": (
            application.outer_failure_reason
            if isinstance(
                application,
                PersistentFailureStateProposal,
            )
            else None
        ),
    }


def _emit(value: dict[str, object]) -> None:
    typer.echo(json.dumps(value, indent=2, sort_keys=True))


if __name__ == "__main__":
    typer.run(main)
