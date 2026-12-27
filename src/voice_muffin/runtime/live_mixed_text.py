# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from voice_muffin.applications.effective import ApplicationCatalog
from voice_muffin.commands.model import (
    ProgramExecutionIdentity,
    UtteranceProgram,
)
from voice_muffin.context.state_store import DirectiveStateUpdate
from voice_muffin.core.config import AppConfig
from voice_muffin.insertion.context_view import (
    EffectiveInsertionContext,
    EndpointFinalContext,
    ObservedFinalContext,
    UnavailableFinalContext,
    build_final_context,
    derive_effective_insertion_context,
)
from voice_muffin.insertion.model import ApplicationTypingSource
from voice_muffin.insertion.policy import InsertionPolicyResolver
from voice_muffin.insertion.requirements import (
    observation_request_for_program,
)
from voice_muffin.lexicon.proposal_worker import LexiconProposalWorker
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.platform.base import BackendInfo
from voice_muffin.runtime.dictation_context import (
    exact_boundary_context,
    resolve_dictation_context,
)
from voice_muffin.runtime.guarded_text import (
    CanonicalTextEffectRecord,
    ExecutionMode,
    GuardedLiveTextRequest,
    utf16_units,
)
from voice_muffin.runtime.lexicon_context import (
    lexicon_proposals,
    scoring_context_for,
)
from voice_muffin.runtime.mixed_text import (
    MixedTextConsumerAdmission,
    MixedTextHandoff,
    MixedTextOutcome,
    MixedTextPreparationFailure,
    PreparedContinuityFallback,
    PreparedMixedTextApplication,
    PreparedTextVariant,
)
from voice_muffin.transcription.compiler import TextPlanCompiler
from voice_muffin.transcription.guidelines import (
    TranscriptionGuidelineResolver,
)
from voice_muffin.transcription.model import (
    RenderBasis,
    StateOnlyPreparationFailure,
    TextCompileFailure,
    TextInsertionProposal,
    TextRenderFailure,
    TextRenderRequest,
)
from voice_muffin.transcription.numbers import NumberRenderDecision
from voice_muffin.transcription.renderer import (
    TextRenderer,
    prepare_state_only,
)


@dataclass(frozen=True)
class MixedTextQuarantine:
    transaction_id: str
    identity: ProgramExecutionIdentity
    reason: Literal[
        "canonical_effect_mismatch",
        "post_effect_prepared_root_conflict",
        "commit_receipt_unresolved",
    ]

    def __post_init__(self) -> None:
        if not isinstance(self.transaction_id, str) or not self.transaction_id:
            raise ValueError("mixed-text quarantine transaction id is required")
        if not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError(
                "mixed-text quarantine identity must be ProgramExecutionIdentity"
            )
        if self.reason not in {
            "canonical_effect_mismatch",
            "post_effect_prepared_root_conflict",
            "commit_receipt_unresolved",
        }:
            raise ValueError(
                f"unsupported mixed-text quarantine reason: {self.reason!r}"
            )


class LiveMixedTextConsumer:
    """Pure production M19 mixed-text admission and application preparation."""

    consumer_id = "live_mixed_text"

    def __init__(
        self,
        config: AppConfig,
        backend_info: BackendInfo,
        *,
        execution_mode: ExecutionMode | None = None,
        lexicon_store: LexiconStore | None = None,
        lexicon_worker: LexiconProposalWorker | None = None,
        applications: Callable[[], ApplicationTypingSource] | None = None,
    ) -> None:
        if not isinstance(config, AppConfig):
            raise TypeError("live mixed-text consumer requires AppConfig")
        if applications is None:
            # Without the user's store: the built-in entries as shipped.
            shipped = ApplicationCatalog.from_builtin(config.application_catalog)

            def applications() -> ApplicationTypingSource:
                return shipped

        self._applications = applications
        if not isinstance(backend_info, BackendInfo):
            raise TypeError("live mixed-text consumer requires BackendInfo")
        if backend_info.effect_mode == "unsupported":
            raise ValueError(
                "production mixed text requires a live or simulated backend"
            )
        derived_mode: Literal["live", "simulated"]
        if backend_info.effect_mode == "simulated":
            derived_mode = "simulated"
        else:
            derived_mode = "live"
        selected_mode = derived_mode if execution_mode is None else execution_mode
        if selected_mode == "recording":
            raise ValueError("the production consumer cannot run in recording mode")
        if selected_mode != derived_mode:
            raise ValueError("consumer execution mode differs from backend identity")
        if lexicon_store is not None and not isinstance(lexicon_store, LexiconStore):
            raise TypeError("live mixed-text consumer requires a LexiconStore")
        if lexicon_worker is not None and not isinstance(
            lexicon_worker, LexiconProposalWorker
        ):
            raise TypeError("live mixed-text consumer requires a LexiconProposalWorker")
        self._lexicon_store = lexicon_store
        # The phonetic pass never runs on this path itself: the worker bounds
        # it by proposal_deadline_ms (settled decision 9).
        self._lexicon_worker = lexicon_worker
        self._config = config
        self._backend_info = backend_info
        self._execution_mode = selected_mode
        self._policy_resolver = InsertionPolicyResolver(
            config.insertion_policy
        )
        self._guideline_resolver = TranscriptionGuidelineResolver(
            config.transcription_guidelines
        )
        self._compiler = TextPlanCompiler(
            config.transcription.max_render_chars,
            spoken_punctuation_catalog=config.spoken_punctuation_catalog,
        )
        self._renderer = TextRenderer(
            config.transcription.max_render_chars,
            spoken_punctuation_catalog=config.spoken_punctuation_catalog,
            number_catalog=config.number_catalog,
            replacement_catalog=config.replacement_catalog,
        )

    @property
    def execution_mode(self) -> ExecutionMode:
        return self._execution_mode

    def admit(
        self,
        program: UtteranceProgram,
    ) -> MixedTextConsumerAdmission:
        if not isinstance(program, UtteranceProgram):
            raise TypeError("live mixed-text admission requires UtteranceProgram")
        if not program.requires_mixed_text_consumer:
            return MixedTextConsumerAdmission(
                "unsupported",
                "program_does_not_require_mixed_text",
            )
        if program.open_tail_command is not None:
            return MixedTextConsumerAdmission(
                "unsupported",
                "open_tail_not_supported",
            )
        if program.payload is not None:
            if program.payload.owner not in {"plain", "directive_prefix"}:
                return MixedTextConsumerAdmission(
                    "unsupported",
                    "unsupported_payload_owner",
                )
            if self._backend_info.effect_mode not in {"live", "simulated"}:
                return MixedTextConsumerAdmission(
                    "unsupported",
                    "text_backend_unsupported",
                )
            capabilities = self._backend_info.capabilities
            if not capabilities.can_insert_text:
                return MixedTextConsumerAdmission(
                    "unsupported",
                    "text_insertion_capability_unavailable",
                )
            if not self._backend_info.can_validate_active_window:
                return MixedTextConsumerAdmission(
                    "unsupported",
                    "active_window_validation_capability_unavailable",
                )
            if not self._backend_info.can_report_held_modifiers:
                return MixedTextConsumerAdmission(
                    "unsupported",
                    "modifier_state_capability_unavailable",
                )
        return MixedTextConsumerAdmission("admitted")

    def observation_request(self, program: UtteranceProgram):
        return observation_request_for_program(
            program,
            self._config.insertion_policy,
            self._config.transcription_guidelines,
        )

    def required_observation_fields(
        self,
        program: UtteranceProgram,
    ) -> frozenset[str]:
        request = self.observation_request(program)
        return frozenset(request.required_fields | request.advisory_fields)

    def consume(self, handoff: MixedTextHandoff) -> MixedTextOutcome:
        del handoff
        return MixedTextOutcome(
            "error",
            consumed=False,
            committed=False,
            details=(
                "live mixed text requires session-owned prepare/effect/finalize"
            ),
        )

    def prepare_application(
        self,
        handoff: MixedTextHandoff,
    ) -> PreparedMixedTextApplication | MixedTextPreparationFailure:
        if not isinstance(handoff, MixedTextHandoff):
            raise TypeError("live mixed-text preparation requires a handoff")
        transition = handoff.directive_transition
        if transition is None:
            return self._failure(
                "error",
                "directive_transition_missing",
            )
        # One snapshot for this utterance: the main render and the inferred-left
        # fallback must agree, and a store edit belongs to the next utterance.
        lexicon = None if self._lexicon_store is None else self._lexicon_store.snapshot()
        applications = self._applications()
        state_transaction_id = handoff.state_transaction_id
        if state_transaction_id is None:
            return self._failure(
                "error",
                "state_transaction_id_missing",
                transition.transition_id,
            )
        if (
            transition.identity is not handoff.identity
            or transition.configuration_generation
            != self._config.configuration_generation
            or transition.before
            != handoff.endpoint_context.voice_muffin.directive_state
        ):
            return self._failure(
                "rejected",
                "transition_basis_mismatch",
                transition.transition_id,
            )
        if (
            handoff.endpoint_context.voice_muffin_state_epoch < 0
            or handoff.identity.endpoint_generation
            != handoff.endpoint_context.environment_generation
        ):
            return self._failure(
                "rejected",
                "state_or_environment_basis_mismatch",
                transition.transition_id,
            )

        if handoff.payload is None:
            return self._prepare_state_only(
                handoff,
                state_transaction_id,
            )
        if handoff.endpoint_context.voice_muffin.mic_state != "awake":
            return self._failure(
                "rejected",
                "mic_asleep",
                transition.transition_id,
            )

        try:
            final_context = build_final_context(
                handoff.identity,
                handoff.endpoint_context,
                handoff.endpoint_capture,
                had_preceding_effects=(
                    handoff.execution_observation is not None
                ),
                observation=handoff.execution_observation,
                allow_unknown_editability=(
                    self._config.insertion.allow_unknown_editability
                ),
            )
        except (TypeError, ValueError):
            return self._failure(
                "error",
                "final_target_derivation_failed",
                transition.transition_id,
            )
        if isinstance(final_context, UnavailableFinalContext):
            return self._failure(
                "rejected",
                final_context.reason,
                transition.transition_id,
            )
        target_refusal = _target_refusal(
            final_context,
            allow_unknown_editability=(
                self._config.insertion.allow_unknown_editability
            ),
        )
        if target_refusal is not None:
            return self._failure(
                "rejected",
                target_refusal,
                transition.transition_id,
            )
        try:
            policy = self._policy_resolver.resolve(
                final_context,
                configuration_generation=(
                    self._config.configuration_generation
                ),
                applications=applications,
            )
            guidelines = self._guideline_resolver.resolve(
                final_context,
                transition,
                configuration_generation=(
                    self._config.configuration_generation
                ),
            )
            captured_insertion_context = derive_effective_insertion_context(
                final_context
            )
            selection_available = any(
                evidence.field == "selection.state"
                and evidence.status == "available"
                for evidence in final_context.target.field_evidence
            )
            (
                insertion_context,
                dictation_context_resolution,
            ) = resolve_dictation_context(
                captured_insertion_context,
                smart_policy=policy.name == "smart",
                selection_available=selection_available,
                candidate=handoff.dictation_context_candidate,
            )
        except (TypeError, ValueError):
            return self._failure(
                "error",
                "formatting_resolution_failed",
                transition.transition_id,
                terminal_stage="render",
            )
        compiled = self._compiler.compile(
            payload=handoff.payload,
            directive_transition=transition,
            guidelines=guidelines,
            configuration_generation=self._config.configuration_generation,
        )
        if isinstance(compiled, TextCompileFailure):
            return self._failure(
                "rejected",
                f"text_compile_{compiled.code}",
                transition.transition_id,
                terminal_stage="render",
            )
        fallback_context: EffectiveInsertionContext | None = None
        # Captured characters may also borrow quote intent from the chain.
        # Both uses need a prepared variant if its input lease goes stale.
        if dictation_context_resolution.used_chain:
            fallback_context = (
                captured_insertion_context
                if captured_insertion_context.left_context_source == "app_rule"
                else exact_boundary_context(captured_insertion_context)
            )
        # A replacement justified by inferred context must not survive the
        # switch to the fallback variant, so each variant is scored under its
        # own context. One request pronounces once for both, inside a single
        # deadline, and any non-ok status applies to both.
        scoring_contexts = (
            scoring_context_for(insertion_context),
            *(
                ()
                if fallback_context is None
                else (scoring_context_for(fallback_context),)
            ),
        )
        lexicon_proposals_by_variant = lexicon_proposals(
            self._lexicon_worker,
            compiled,
            lexicon,
            scoring_contexts,
        )
        render_request = TextRenderRequest(
            identity=handoff.identity,
            plan=compiled,
            directive_transition=transition,
            insertion_policy=policy,
            guidelines=guidelines,
            insertion_context=insertion_context,
            configuration_generation=(
                self._config.configuration_generation
            ),
            lexicon=lexicon,
            lexicon_proposal=lexicon_proposals_by_variant[0],
        )
        rendered = self._renderer.render(render_request)
        if isinstance(rendered, TextRenderFailure):
            code = f"text_render_{rendered.code}"
            if rendered.number_code is not None:
                code = f"{code}_{rendered.number_code}"
            return self._failure(
                "rejected",
                code,
                transition.transition_id,
                terminal_stage="render",
                number_decisions=rendered.number_decisions,
            )
        if not isinstance(rendered, TextInsertionProposal):
            return self._failure(
                "error",
                "text_proposal_type_invalid",
                transition.transition_id,
                terminal_stage="render",
            )
        if (
            utf16_units(rendered.rendered_text)
            > self._config.actions.max_live_text_utf16_units
        ):
            return self._failure(
                "rejected",
                "text_delivery_bound_exceeded",
                transition.transition_id,
                terminal_stage="render",
            )

        selected_variant = self._prepare_text_variant(
            handoff,
            rendered,
            insertion_context,
            state_transaction_id,
            self._renderer.render_basis(render_request, rendered),
        )
        continuity_fallback: PreparedContinuityFallback | None = None
        if fallback_context is not None:
            fallback_mode: Literal["exact", "app_rule_seed"] = (
                "app_rule_seed"
                if fallback_context.left_context_source == "app_rule"
                else "exact"
            )
            fallback_request = TextRenderRequest(
                identity=handoff.identity,
                plan=compiled,
                directive_transition=transition,
                insertion_policy=policy,
                guidelines=guidelines,
                insertion_context=fallback_context,
                configuration_generation=(
                    self._config.configuration_generation
                ),
                lexicon=lexicon,
                lexicon_proposal=lexicon_proposals_by_variant[1],
            )
            fallback_rendered = self._renderer.render(fallback_request)
            if isinstance(fallback_rendered, TextRenderFailure):
                code = f"text_render_{fallback_rendered.code}"
                if fallback_rendered.number_code is not None:
                    code = f"{code}_{fallback_rendered.number_code}"
                return self._failure(
                    "rejected",
                    code,
                    transition.transition_id,
                    terminal_stage="render",
                    number_decisions=fallback_rendered.number_decisions,
                )
            if not isinstance(fallback_rendered, TextInsertionProposal):
                return self._failure(
                    "error",
                    "continuity_fallback_proposal_type_invalid",
                    transition.transition_id,
                    terminal_stage="render",
                )
            if (
                utf16_units(fallback_rendered.rendered_text)
                > self._config.actions.max_live_text_utf16_units
            ):
                return self._failure(
                    "rejected",
                    "text_delivery_bound_exceeded",
                    transition.transition_id,
                    terminal_stage="render",
                )
            continuity_fallback = PreparedContinuityFallback(
                variant=self._prepare_text_variant(
                    handoff,
                    fallback_rendered,
                    fallback_context,
                    state_transaction_id,
                    self._renderer.render_basis(fallback_request, fallback_rendered),
                ),
                mode=fallback_mode,
                insertion_context=fallback_context,
            )

        expected = CanonicalTextEffectRecord(
            execution_mode=self._execution_mode,
            effect_evidence=(
                # The closed canonical record never preserves stronger
                # diagnostic evidence.
                _canonical_evidence(self._execution_mode)
            ),
        )
        return PreparedMixedTextApplication(
            state_transaction_id=state_transaction_id,
            identity=handoff.identity,
            proposal_id=selected_variant.proposal.proposal_id,
            final_target_evidence_id=(
                selected_variant.proposal.final_target_evidence_id
            ),
            configuration_generation=(
                selected_variant.proposal.configuration_generation
            ),
            execution_mode=self._execution_mode,
            proposal=selected_variant.proposal,
            guarded_text_request=selected_variant.guarded_text_request,
            directive_state_update=selected_variant.directive_state_update,
            expected_complete_effect=expected,
            insertion_policy=policy,
            transcription_guidelines=guidelines,
            dictation_context_resolution=dictation_context_resolution,
            continuity_fallback=continuity_fallback,
            insertion_context=insertion_context,
            render_basis=selected_variant.render_basis,
            payload_tokens=tuple(handoff.payload.text.split()),
        )

    def _prepare_text_variant(
        self,
        handoff: MixedTextHandoff,
        proposal: TextInsertionProposal,
        insertion_context: EffectiveInsertionContext,
        state_transaction_id: str,
        render_basis: RenderBasis,
    ) -> PreparedTextVariant:
        transition = handoff.directive_transition
        assert transition is not None
        update = DirectiveStateUpdate.from_text_proposal(
            proposal,
            transition,
            state_transaction_id=state_transaction_id,
            expected_state_epoch=(
                handoff.endpoint_context.voice_muffin_state_epoch
            ),
        )
        request = GuardedLiveTextRequest(
            identity=handoff.identity,
            purpose="mixed_text",
            application_id=proposal.proposal_id,
            text=proposal.rendered_text,
            final_target=insertion_context.final_target,
            final_target_evidence_id=(
                proposal.final_target_evidence_id
            ),
            endpoint_context=handoff.endpoint_context,
            execution_mode=self._execution_mode,
            plan_id=f"mixed-text:{proposal.proposal_id}",
            configuration_generation=proposal.configuration_generation,
            insertion_policy_resolution_id=(
                proposal.insertion_policy_resolution_id
            ),
            guideline_resolution_id=proposal.guideline_resolution_id,
            expected_state_epoch=(
                handoff.endpoint_context.voice_muffin_state_epoch
            ),
            directive_state_fingerprint=(
                proposal.directive_state_fingerprint
            ),
            mic_state="awake",
            space_adjustment=proposal.space_adjustment,
        )
        return PreparedTextVariant(proposal, request, update, render_basis)

    def _prepare_state_only(
        self,
        handoff: MixedTextHandoff,
        state_transaction_id: str,
    ) -> PreparedMixedTextApplication | MixedTextPreparationFailure:
        transition = handoff.directive_transition
        assert transition is not None
        proposal = prepare_state_only(transition)
        if isinstance(proposal, StateOnlyPreparationFailure):
            return self._failure(
                "rejected",
                f"state_only_{proposal.code}",
                transition.transition_id,
                terminal_stage="state_commit",
            )
        update = DirectiveStateUpdate.from_state_only_proposal(
            transition,
            state_transaction_id=state_transaction_id,
            expected_state_epoch=(
                handoff.endpoint_context.voice_muffin_state_epoch
            ),
        )
        return PreparedMixedTextApplication(
            state_transaction_id=state_transaction_id,
            identity=handoff.identity,
            proposal_id=proposal.proposal_id,
            final_target_evidence_id=None,
            configuration_generation=proposal.configuration_generation,
            execution_mode=self._execution_mode,
            proposal=proposal,
            guarded_text_request=None,
            directive_state_update=update,
            expected_complete_effect=None,
        )

    @staticmethod
    def _failure(
        status: Literal["rejected", "error", "cancelled"],
        code: str,
        transition_id: str | None = None,
        *,
        terminal_stage: Literal[
            "admission",
            "commands",
            "observation",
            "payload",
            "render",
            "text_effect",
            "state_commit",
            "consumer",
            "complete",
        ] = "consumer",
        number_decisions: tuple[NumberRenderDecision, ...] = (),
    ) -> MixedTextPreparationFailure:
        return MixedTextPreparationFailure(
            status,
            code,
            details=code,
            transition_id=transition_id,
            terminal_stage=terminal_stage,
            number_decisions=number_decisions,
        )


def _target_refusal(
    final_context: EndpointFinalContext | ObservedFinalContext,
    *,
    allow_unknown_editability: bool,
) -> str | None:
    target = final_context.target
    # Observe-only: password evidence never refuses a text effect
    # (see AGENTS.md core design decision).
    if target.editable is False or target.reliability == "known_noneditable":
        return "known_noneditable_target"
    if target.reliability == "conflicting":
        return "conflicting_target_evidence"
    if target.reliability == "reliable":
        return None
    if (
        target.reliability == "insufficient"
        and allow_unknown_editability
        and target.editable is None
    ):
        return None
    return "insufficient_target_evidence"


def _canonical_evidence(mode: ExecutionMode):
    from voice_muffin.platform.base import EffectEvidence

    return (
        EffectEvidence.INPUT_DELIVERED
        if mode == "live"
        else EffectEvidence.NOT_APPLICABLE
    )


__all__ = ["LiveMixedTextConsumer", "MixedTextQuarantine"]
