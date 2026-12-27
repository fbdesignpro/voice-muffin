# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from voice_muffin.commands.model import ProgramExecutionIdentity
from voice_muffin.context.directive_state import (
    AppliedDirectiveStateOrigin,
    DirectiveState,
    directive_state_fingerprint,
)
from voice_muffin.directives.interpreter import DirectiveTransitionProposal
from voice_muffin.recognition.model import is_canonical_recognition_text
from voice_muffin.recognition.payload import PayloadRecognition
from voice_muffin.transcription.model import (
    TEXT_RENDER_HARD_LIMIT,
    EffectiveTranscriptionGuidelines,
    TextCompileFailure,
    TextCompileFailureCode,
    TextPart,
    TextPartProvenance,
    TextPartRole,
    TextPlan,
    TextPlanCompileResult,
    TextPlanSegment,
    TextTransform,
    character_text_part_role,
    contains_cased_character,
)
from voice_muffin.transcription.punctuation import (
    SpokenPunctuationCatalog,
    find_spoken_punctuation,
    load_default_spoken_punctuation_catalog,
)


class TextPlanCompiler:
    """Pure, payload-preserving M18 compiler."""

    def __init__(
        self,
        max_render_chars: int = 16_384,
        *,
        spoken_punctuation_catalog: SpokenPunctuationCatalog | None = None,
    ) -> None:
        self.max_render_chars = _validate_render_bound(max_render_chars)
        self.spoken_punctuation_catalog = (
            spoken_punctuation_catalog or load_default_spoken_punctuation_catalog()
        )

    def compile(
        self,
        *,
        payload: PayloadRecognition,
        directive_transition: DirectiveTransitionProposal,
        guidelines: EffectiveTranscriptionGuidelines,
        configuration_generation: str,
    ) -> TextPlanCompileResult:
        if not isinstance(payload, PayloadRecognition):
            raise TypeError("text compilation requires a PayloadRecognition")
        identity = payload.identity
        if not isinstance(configuration_generation, str):
            return self._failure(
                identity,
                "configuration_mismatch",
                configuration_generation="invalid-configuration-generation",
                directive_transition=(
                    directive_transition
                    if isinstance(
                        directive_transition,
                        DirectiveTransitionProposal,
                    )
                    else None
                ),
                guidelines=(
                    guidelines
                    if isinstance(
                        guidelines,
                        EffectiveTranscriptionGuidelines,
                    )
                    else None
                ),
                details_code="configuration_generation_not_string",
            )
        generation = configuration_generation

        invalid_payload = _payload_validation_code(payload)
        if payload.declared_payload.owner == "open_tail_command":
            return self._failure(
                identity,
                "unsupported_content",
                configuration_generation=generation,
                directive_transition=(
                    directive_transition
                    if isinstance(
                        directive_transition,
                        DirectiveTransitionProposal,
                    )
                    else None
                ),
                guidelines=(
                    guidelines
                    if isinstance(
                        guidelines,
                        EffectiveTranscriptionGuidelines,
                    )
                    else None
                ),
                details_code="open_tail_payload_not_mixed_text",
            )
        if invalid_payload is not None:
            return self._failure(
                identity,
                "invalid_payload",
                configuration_generation=generation,
                directive_transition=(
                    directive_transition
                    if isinstance(
                        directive_transition,
                        DirectiveTransitionProposal,
                    )
                    else None
                ),
                guidelines=(
                    guidelines
                    if isinstance(
                        guidelines,
                        EffectiveTranscriptionGuidelines,
                    )
                    else None
                ),
                details_code=invalid_payload,
            )
        if not isinstance(
            directive_transition,
            DirectiveTransitionProposal,
        ):
            return self._failure(
                identity,
                "transition_basis_mismatch",
                configuration_generation=generation,
                directive_transition=None,
                guidelines=(
                    guidelines
                    if isinstance(
                        guidelines,
                        EffectiveTranscriptionGuidelines,
                    )
                    else None
                ),
                details_code="transition_type_invalid",
            )
        if not isinstance(guidelines, EffectiveTranscriptionGuidelines):
            return self._failure(
                identity,
                "guideline_basis_mismatch",
                configuration_generation=generation,
                directive_transition=directive_transition,
                guidelines=None,
                details_code="guideline_type_invalid",
            )
        if directive_transition.identity is not identity or guidelines.identity is not identity:
            return self._failure(
                identity,
                "identity_mismatch",
                configuration_generation=generation,
                directive_transition=directive_transition,
                guidelines=guidelines,
                details_code="compile_identity_object_mismatch",
            )
        if (
            not generation
            or directive_transition.configuration_generation != generation
            or guidelines.configuration_generation != generation
        ):
            return self._failure(
                identity,
                "configuration_mismatch",
                configuration_generation=generation or "invalid-generation",
                directive_transition=directive_transition,
                guidelines=guidelines,
                details_code="compile_configuration_basis_mismatch",
            )

        transition_basis_error = _transition_basis_error(
            payload,
            directive_transition,
        )
        if transition_basis_error is not None:
            return self._failure(
                identity,
                "transition_basis_mismatch",
                configuration_generation=generation,
                directive_transition=directive_transition,
                guidelines=guidelines,
                details_code=transition_basis_error,
            )
        guideline_basis_error = _guideline_basis_error(
            directive_transition,
            guidelines,
        )
        if guideline_basis_error is not None:
            return self._failure(
                identity,
                "guideline_basis_mismatch",
                configuration_generation=generation,
                directive_transition=directive_transition,
                guidelines=guidelines,
                details_code=guideline_basis_error,
            )
        if (
            guidelines.values.locale.casefold()
            != self.spoken_punctuation_catalog.locale.casefold()
        ):
            return self._failure(
                identity,
                "guideline_basis_mismatch",
                configuration_generation=generation,
                directive_transition=directive_transition,
                guidelines=guidelines,
                details_code="punctuation_catalog_locale_mismatch",
            )
        if len(payload.text) > self.max_render_chars:
            return self._failure(
                identity,
                "overflow",
                configuration_generation=generation,
                directive_transition=directive_transition,
                guidelines=guidelines,
                details_code="intrinsic_payload_exceeds_render_bound",
            )

        try:
            payload_tokens = payload.text.split(" ")
            parts: list[TextPart] = []
            plan_segments: list[TextPlanSegment] = []
            intrinsic_cursor = 0
            for segment_index, segment in enumerate(
                directive_transition.effective_for_segments
            ):
                if segment_index:
                    parts.extend(
                        _compile_plain_text_parts(
                            " ",
                            "none",
                            TextPartProvenance(
                                kind="payload",
                                source_id=f"payload:{payload.source}",
                            ),
                        )
                    )
                    intrinsic_cursor += 1
                segment_text = " ".join(
                    payload_tokens[
                        segment.token_span.start : segment.token_span.end
                    ]
                )
                segment_parts = _compile_parts(
                    segment_text,
                    payload_source=payload.source,
                    state=segment.effective,
                    guidelines=guidelines,
                    punctuation_catalog=self.spoken_punctuation_catalog,
                )
                parts.extend(segment_parts)
                plan_segments.append(
                    TextPlanSegment(
                        entry_index=segment.entry_index,
                        token_span=segment.token_span,
                        character_span=(
                            intrinsic_cursor,
                            intrinsic_cursor + len(segment_text),
                        ),
                    )
                )
                intrinsic_cursor += len(segment_text)
            plan = TextPlan(
                identity=identity,
                parts=tuple(parts),
                payload_source=payload.source,
                declared_payload_owner=payload.declared_payload.owner,
                payload_text_policy=payload.declared_payload.text_policy,
                directive_transition_id=(directive_transition.transition_id),
                directive_state_fingerprint=(
                    directive_transition.timeline_state_fingerprint
                ),
                guideline_resolution_id=guidelines.resolution_id,
                configuration_generation=generation,
                segments=tuple(plan_segments),
                positional_case_candidate=payload.positional_case_candidate,
            )
        except (TypeError, ValueError, UnicodeError):
            return self._failure(
                identity,
                "internal_transform_error",
                configuration_generation=generation,
                directive_transition=directive_transition,
                guidelines=guidelines,
                details_code="compile_plan_construction_failed",
            )
        expected_intrinsic = " ".join(
            " ".join(
                payload.text.split(" ")[
                    segment.token_span.start : segment.token_span.end
                ]
            )
            for segment in directive_transition.effective_for_segments
        )
        if plan.intrinsic_text != expected_intrinsic:
            return self._failure(
                identity,
                "internal_transform_error",
                configuration_generation=generation,
                directive_transition=directive_transition,
                guidelines=guidelines,
                details_code="compiled_intrinsic_text_changed",
            )
        return plan

    @staticmethod
    def _failure(
        identity: ProgramExecutionIdentity,
        code: TextCompileFailureCode,
        *,
        configuration_generation: str,
        directive_transition: DirectiveTransitionProposal | None,
        guidelines: EffectiveTranscriptionGuidelines | None,
        details_code: str,
    ) -> TextCompileFailure:
        selected_generation = configuration_generation
        if not selected_generation or len(selected_generation) > 256:
            selected_generation = "invalid-generation"
        return TextCompileFailure(
            identity=identity,
            code=code,
            configuration_generation=selected_generation,
            directive_transition_id=(
                None if directive_transition is None else directive_transition.transition_id
            ),
            directive_state_fingerprint=(
                None
                if directive_transition is None
                else directive_transition.timeline_state_fingerprint
            ),
            guideline_resolution_id=(None if guidelines is None else guidelines.resolution_id),
            details_code=details_code,
        )


def _validate_render_bound(value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("max_render_chars must be an integer")
    if value <= 0:
        raise ValueError("max_render_chars must be positive")
    if value > TEXT_RENDER_HARD_LIMIT:
        raise ValueError("max_render_chars exceeds the reviewed hard maximum")
    return value


def _payload_validation_code(payload: PayloadRecognition) -> str | None:
    if not isinstance(payload.text, str) or not is_canonical_recognition_text(payload.text):
        return "payload_text_not_canonical"
    declared = payload.declared_payload
    if declared.owner not in {"plain", "directive_prefix"}:
        return "payload_owner_not_mixed_text"
    if declared.text_policy == "quality_required" and payload.source != "quality":
        return "quality_required_source_mismatch"
    if payload.source == "general_fallback" and payload.text != declared.fallback_text:
        return "fallback_text_basis_mismatch"
    # Formatting disputes can settle as plain dictation owned wholly by Q0.
    if declared.owner == "plain" and payload.identity.program_source not in {"general", "quality"}:
        return "plain_payload_source_mismatch"
    return None


def _transition_basis_error(
    payload: PayloadRecognition,
    transition: DirectiveTransitionProposal,
) -> str | None:
    try:
        segment_fingerprints = tuple(
            directive_state_fingerprint(segment.effective)
            for segment in transition.effective_for_segments
        )
    except (TypeError, ValueError):
        return "transition_segment_state_invalid"
    if segment_fingerprints != tuple(
        segment.effective_state_fingerprint
        for segment in transition.effective_for_segments
    ):
        return "transition_segment_fingerprint_mismatch"
    payload_token_count = len(payload.text.split(" "))
    if not transition.effective_for_segments or any(
        segment.token_span.end > payload_token_count
        for segment in transition.effective_for_segments
    ):
        return "transition_segment_span_mismatch"
    owner = payload.declared_payload.owner
    if owner == "plain" and transition.form != "plain_payload":
        return "plain_payload_transition_form_mismatch"
    if owner == "directive_prefix" and transition.form != "directive_payload":
        return "directive_payload_transition_form_mismatch"
    if transition.state_only_successor is not None:
        return "payload_transition_has_state_only_successor"
    return None


def _guideline_basis_error(
    transition: DirectiveTransitionProposal,
    guidelines: EffectiveTranscriptionGuidelines,
) -> str | None:
    if guidelines.directive_transition_id != transition.transition_id:
        return "guideline_transition_id_mismatch"
    if (
        guidelines.directive_state_fingerprint
        != transition.timeline_state_fingerprint
    ):
        return "guideline_state_fingerprint_mismatch"
    state = transition.effective_for_text
    overlay = guidelines.directive_overlay
    if (
        overlay.caps != state.caps
        or overlay.next_token_case != state.next_token_case
        or overlay.word_join != state.word_join
        or (overlay.suppress_next_boundary != state.suppress_next_boundary)
        or overlay.next_number_style != state.next_number_style
        or overlay.literal_next != state.literal_next
    ):
        return "guideline_directive_overlay_mismatch"
    expected_sources = {(origin.state_slot, origin.origin_id) for origin in state.provenance}
    actual_sources = {(source.state_slot, source.origin_id) for source in overlay.sources}
    if actual_sources != expected_sources:
        return "guideline_directive_source_mismatch"
    return None


def _compile_parts(
    text: str,
    *,
    payload_source: str,
    state: DirectiveState,
    guidelines: EffectiveTranscriptionGuidelines,
    punctuation_catalog: SpokenPunctuationCatalog,
) -> tuple[TextPart, ...]:
    payload_provenance = TextPartProvenance(
        kind="payload",
        source_id=f"payload:{payload_source}",
    )
    transform: TextTransform = "none"
    if state.caps == "upper":
        transform = "upper"
    elif state.caps == "lower":
        transform = "lower"
    parts: list[TextPart] = []
    matches = (
        find_spoken_punctuation(text, punctuation_catalog)
        if guidelines.values.punctuation.spoken_punctuation_enabled
        else ()
    )
    cursor = 0
    for match in matches:
        if cursor < match.character_start:
            parts.extend(
                _compile_plain_text_parts(
                    text[cursor : match.character_start],
                    transform,
                    payload_provenance,
                )
            )
        phrase = text[match.character_start : match.character_end]
        parts.append(
            TextPart(
                text=phrase,
                role="punctuation",
                transform=(transform if contains_cased_character(phrase) else "none"),
                join_left=match.entry.join_left,
                join_right=match.entry.join_right,
                provenance=payload_provenance,
            )
        )
        cursor = match.character_end
    if cursor < len(text):
        parts.extend(
            _compile_plain_text_parts(
                text[cursor:],
                transform,
                payload_provenance,
            )
        )
    if state.suppress_next_boundary:
        origin = state.origin_for("next_boundary_spacing")
        if origin is None:
            raise ValueError("pending boundary suppression has no directive-state origin")
        parts.append(
            TextPart(
                text="",
                role="boundary_control",
                transform="none",
                join_left="policy",
                join_right="policy",
                boundary_control="suppress_next_inferred_boundary",
                provenance=TextPartProvenance(
                    kind="directive_state",
                    source_id=origin.origin_id,
                    directive_id=(
                        origin.directive_id
                        if isinstance(
                            origin,
                            AppliedDirectiveStateOrigin,
                        )
                        else None
                    ),
                    state_slot="next_boundary_spacing",
                ),
            )
        )
    return tuple(parts)


def _compile_plain_text_parts(
    text: str,
    transform: TextTransform,
    provenance: TextPartProvenance,
) -> tuple[TextPart, ...]:
    if not text:
        return ()
    runs: list[tuple[TextPartRole, str]] = []
    current_role: TextPartRole | None = None
    current_text: list[str] = []
    for character in text:
        role = character_text_part_role(character)
        if current_role is not None and role != current_role:
            runs.append((current_role, "".join(current_text)))
            current_text = []
        current_role = role
        current_text.append(character)
    if current_role is not None:
        runs.append((current_role, "".join(current_text)))
    return tuple(
        TextPart(
            text=value,
            role=role,
            transform=(transform if contains_cased_character(value) else "none"),
            join_left="preserve",
            join_right="preserve",
            provenance=provenance,
        )
        for role, value in runs
    )


__all__ = ["TextPlanCompiler"]
