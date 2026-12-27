# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias

from voice_muffin.commands.model import (
    ProgramExecutionIdentity,
    UtteranceProgram,
)
from voice_muffin.context.execution_observation import (
    ExecutionObservation,
    ObservationFieldRequest,
)
from voice_muffin.context.model import ContextCaptureReceipt, ContextSnapshot
from voice_muffin.directives.model import DirectiveStep, DirectiveTimeline
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.platform.effects import platform_effect_count
from voice_muffin.recognition.payload import PayloadRecognition
from voice_muffin.runtime.dictation_context import (
    DictationContextCandidate,
    DictationContextResolution,
)
from voice_muffin.runtime.events import ProgramTerminalStage
from voice_muffin.transcription.numbers import NumberRenderDecision

if TYPE_CHECKING:
    from voice_muffin.context.state_store import DirectiveStateUpdate
    from voice_muffin.directives.interpreter import (
        DirectiveHandoffForm,
        DirectiveTransitionProposal,
    )
    from voice_muffin.insertion.context_view import (
        EffectiveInsertionContext,
        EndpointFinalContext,
        ObservedFinalContext,
    )
    from voice_muffin.insertion.model import (
        ApplicationTypingSource,
        EffectiveInsertionPolicy,
        InsertionPolicyConfiguration,
    )
    from voice_muffin.lexicon.proposal_worker import LexiconProposalWorker
    from voice_muffin.number_parsing import NumberCatalog
    from voice_muffin.runtime.guarded_text import (
        ExecutionMode,
        ExpectedTextEffectSummary,
        GuardedLiveTextRequest,
    )
    from voice_muffin.transcription.model import (
        EffectiveTranscriptionGuidelines,
        RenderBasis,
        StateOnlyPreparationFailure,
        TextApplicationProposal,
        TextCompileFailure,
        TextInsertionProposal,
        TextPlan,
        TextRenderFailure,
        TranscriptionGuidelineConfiguration,
    )
    from voice_muffin.transcription.punctuation import SpokenPunctuationCatalog
    from voice_muffin.transcription.replacements import ReplacementCatalog


MixedTextStatus: TypeAlias = Literal["success", "rejected", "error", "cancelled"]
ContinuityFallbackMode: TypeAlias = Literal["exact", "app_rule_seed"]
MixedTextHandoffKind: TypeAlias = Literal[
    "complete_program",
    "persistent_after_payload_failure",
]


@dataclass(frozen=True)
class MixedTextHandoff:
    """The complete, field-limited Phase 4 boundary for one mixed program."""

    identity: ProgramExecutionIdentity
    endpoint_context: ContextSnapshot
    endpoint_capture: ContextCaptureReceipt
    execution_observation: ExecutionObservation | None = None
    directives: tuple[DirectiveStep, ...] = ()
    payload: PayloadRecognition | None = None
    handoff_kind: MixedTextHandoffKind = "complete_program"
    directive_timeline: DirectiveTimeline | None = None
    directive_transition: DirectiveTransitionProposal | None = None
    state_transaction_id: str | None = None
    dictation_context_candidate: DictationContextCandidate | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError("mixed-text identity must be a ProgramExecutionIdentity")
        if not isinstance(self.endpoint_context, ContextSnapshot):
            raise TypeError("endpoint_context must be a ContextSnapshot")
        if not isinstance(self.endpoint_capture, ContextCaptureReceipt):
            raise TypeError("endpoint_capture must be a ContextCaptureReceipt")
        if not isinstance(self.directives, tuple):
            raise TypeError("mixed-text directives must be an immutable tuple")
        if not all(isinstance(step, DirectiveStep) for step in self.directives):
            raise TypeError("mixed-text directives must be DirectiveStep values")
        if any(
            current.index >= following.index
            for current, following in zip(
                self.directives,
                self.directives[1:],
                strict=False,
            )
        ):
            raise ValueError("mixed-text directives must retain strict program order")
        if self.handoff_kind not in {
            "complete_program",
            "persistent_after_payload_failure",
        }:
            raise ValueError(f"unsupported mixed-text handoff kind: {self.handoff_kind!r}")
        identity = self.identity
        context = self.endpoint_context
        capture = self.endpoint_capture
        if (
            context.utterance_id != identity.utterance_id
            or context.snapshot_id != identity.endpoint_context_id
            or context.environment_generation != identity.endpoint_generation
        ):
            raise ValueError("endpoint context identity differs from the handoff")
        if (
            capture.snapshot_id != context.snapshot_id
            or capture.environment_generation != context.environment_generation
            or capture.active_window != context.windows.active_window
            or not capture.obtained_groups.issubset(capture.requested_groups)
        ):
            raise ValueError("endpoint capture receipt differs from its context")
        observation = self.execution_observation
        if observation is not None and (
            observation.utterance_id != identity.utterance_id
            or observation.program_id != identity.program_id
            or observation.parent_context_id != context.snapshot_id
        ):
            raise ValueError("execution observation identity differs from the handoff")
        if self.payload is not None:
            declared = self.payload.declared_payload
            if self.payload.identity is not identity:
                raise ValueError(
                    "mixed-text payload must carry the selected identity object"
                )
            if (
                declared.text_policy == "quality_required"
                and self.payload.source != "quality"
            ):
                raise ValueError("a quality-required handoff needs quality payload text")
            if declared.owner == "open_tail_command":
                raise ValueError("open-tail payloads do not use the mixed-text handoff")
        if self.handoff_kind == "persistent_after_payload_failure":
            if self.payload is not None:
                raise ValueError("a persistent failure handoff cannot include a payload")
            if not self.directives:
                raise ValueError("a persistent failure handoff cannot be empty")
            if any(step.lifetime != "persistent" for step in self.directives):
                raise ValueError(
                    "a persistent failure handoff may include only persistent directives"
                )
        elif self.payload is None:
            if not self.directives:
                raise ValueError(
                    "a complete mixed-text handoff needs directives or a plain payload"
                )
        elif self.payload.declared_payload.owner == "plain":
            if self.directives:
                raise ValueError("plain payload handoffs cannot contain directives")
            if identity.program_source not in {"general", "quality"}:
                raise ValueError("plain payload handoffs must use an unconstrained source")
        elif self.payload.declared_payload.owner == "directive_prefix":
            if not self.directives:
                raise ValueError(
                    "directive-prefix payload handoffs require directives"
                )
        else:
            raise ValueError("unsupported mixed-text payload ownership")
        timeline = self.directive_timeline
        if timeline is not None:
            if not isinstance(timeline, DirectiveTimeline):
                raise TypeError(
                    "mixed-text directive_timeline must be a DirectiveTimeline"
                )
            if timeline.leading != self.directives:
                raise ValueError(
                    "mixed-text timeline leading steps differ from the handoff"
                )
            if (self.payload is None) != (not timeline.entries):
                raise ValueError(
                    "mixed-text timeline payload entries differ from payload presence"
                )
            if self.payload is not None:
                token_count = len(self.payload.text.split(" "))
                if (
                    not timeline.entries
                    or timeline.entries[-1].token_span.end != token_count
                ):
                    raise ValueError(
                        "mixed-text timeline must cover all final payload tokens"
                    )
        transition = self.directive_transition
        if transition is not None:
            from voice_muffin.directives.interpreter import (
                DirectiveTransitionProposal,
            )

            if not isinstance(transition, DirectiveTransitionProposal):
                raise TypeError(
                    "mixed-text directive_transition must be a "
                    "DirectiveTransitionProposal"
                )
            if transition.identity is not identity:
                raise ValueError(
                    "mixed-text transition must carry the selected identity object"
                )
            if transition.form != self.directive_form:
                raise ValueError(
                    "mixed-text transition form differs from the handoff form"
                )
            if (
                transition.before
                != self.endpoint_context.voice_muffin.directive_state
            ):
                raise ValueError(
                    "mixed-text transition before-state differs from endpoint context"
                )
        if self.state_transaction_id is not None and (
            not isinstance(self.state_transaction_id, str)
            or not self.state_transaction_id.strip()
        ):
            raise ValueError("mixed-text state transaction id must not be empty")
        if (
            self.dictation_context_candidate is not None
            and not isinstance(
                self.dictation_context_candidate,
                DictationContextCandidate,
            )
        ):
            raise TypeError(
                "mixed-text dictation context candidate must be "
                "DictationContextCandidate"
            )

    @property
    def utterance_id(self) -> str:
        return self.identity.utterance_id

    @property
    def program_id(self) -> str:
        return self.identity.program_id

    @property
    def directive_form(self) -> DirectiveHandoffForm:
        if self.handoff_kind == "persistent_after_payload_failure":
            return "persistent_payload_failure"
        if self.payload is None:
            return "directive_only"
        if self.directives:
            return "directive_payload"
        return "plain_payload"


@dataclass(frozen=True)
class MixedTextOutcome:
    """One bounded consumer result, separating recording from a live commit."""

    status: MixedTextStatus
    consumed: bool
    committed: bool
    details: str = ""
    transition_id: str | None = None
    state_proposed: bool = False
    terminal_stage: ProgramTerminalStage = "consumer"
    failure_code: str | None = None

    def __post_init__(self) -> None:
        if self.status == "success" and not self.consumed:
            raise ValueError("a successful mixed-text outcome must be consumed")
        if self.status != "success" and self.committed:
            raise ValueError("a failed mixed-text outcome cannot report a commit")
        if self.committed and not self.consumed:
            raise ValueError("a mixed-text commit must also be consumed")
        if type(self.state_proposed) is not bool:
            raise TypeError("mixed-text state_proposed must be a boolean")
        if self.state_proposed != (self.transition_id is not None):
            raise ValueError(
                "mixed-text state proposal flag and transition id must agree"
            )
        if self.status == "success" and self.failure_code is not None:
            raise ValueError(
                "a successful mixed-text outcome cannot carry a failure code"
            )
        if self.failure_code is not None and (
            not isinstance(self.failure_code, str) or not self.failure_code
        ):
            raise ValueError("mixed-text failure code must not be empty")


@dataclass(frozen=True)
class MixedTextConsumerAdmission:
    status: Literal["admitted", "unsupported"]
    reason: str = ""

    def __post_init__(self) -> None:
        if self.status not in {"admitted", "unsupported"}:
            raise ValueError(
                f"unsupported mixed-text admission status: {self.status!r}"
            )
        if self.status == "unsupported" and not self.reason:
            raise ValueError("unsupported mixed-text admission requires a reason")

    @property
    def admitted(self) -> bool:
        return self.status == "admitted"


@dataclass(frozen=True)
class MixedTextPreparationFailure:
    status: Literal["rejected", "error", "cancelled"]
    code: str
    details: str = ""
    transition_id: str | None = None
    terminal_stage: ProgramTerminalStage = "consumer"
    number_decisions: tuple[NumberRenderDecision, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in {"rejected", "error", "cancelled"}:
            raise ValueError(
                f"unsupported mixed-text preparation status: {self.status!r}"
            )
        if not isinstance(self.code, str) or not self.code:
            raise ValueError("mixed-text preparation failure code is required")
        if not isinstance(self.number_decisions, tuple) or not all(
            isinstance(value, NumberRenderDecision)
            for value in self.number_decisions
        ):
            raise TypeError("mixed-text number decisions are invalid")

    def as_outcome(self) -> MixedTextOutcome:
        return MixedTextOutcome(
            self.status,
            consumed=False,
            committed=False,
            details=self.details or self.code,
            transition_id=self.transition_id,
            state_proposed=self.transition_id is not None,
            terminal_stage=self.terminal_stage,
            failure_code=self.code,
        )


@dataclass(frozen=True)
class PreparedTextVariant:
    proposal: TextInsertionProposal
    guarded_text_request: GuardedLiveTextRequest
    directive_state_update: DirectiveStateUpdate
    # Everything this variant's render read. It travels with the variant, so
    # a continuity fallback swaps the evidence together with the text: the
    # lexicon decisions, provenance, and near-misses ride on its proposal and
    # the scoring context on its lexicon proposal (M128 detail 5).
    render_basis: RenderBasis | None = None

    def __post_init__(self) -> None:
        from voice_muffin.context.state_store import DirectiveStateUpdate
        from voice_muffin.runtime.guarded_text import GuardedLiveTextRequest
        from voice_muffin.transcription.model import RenderBasis, TextInsertionProposal

        if not isinstance(self.proposal, TextInsertionProposal):
            raise TypeError(
                "prepared text variant proposal must be TextInsertionProposal"
            )
        if self.render_basis is not None and (
            not isinstance(self.render_basis, RenderBasis)
            or self.render_basis.proposal is not self.proposal
        ):
            raise ValueError("prepared text variant render basis differs")
        if not isinstance(
            self.guarded_text_request,
            GuardedLiveTextRequest,
        ):
            raise TypeError(
                "prepared text variant request must be GuardedLiveTextRequest"
            )
        if not isinstance(
            self.directive_state_update,
            DirectiveStateUpdate,
        ):
            raise TypeError(
                "prepared text variant update must be DirectiveStateUpdate"
            )
        if (
            self.guarded_text_request.application_id
            != self.proposal.proposal_id
            or self.guarded_text_request.text
            != self.proposal.rendered_text
            or self.directive_state_update.identity
            is not self.proposal.identity
            or self.directive_state_update.transition_id
            != self.proposal.directive_transition_id
            or self.directive_state_update.after
            != self.proposal.successor_state_after_success
        ):
            raise ValueError("prepared text variant basis differs")


@dataclass(frozen=True)
class PreparedContinuityFallback:
    variant: PreparedTextVariant
    mode: ContinuityFallbackMode
    insertion_context: EffectiveInsertionContext

    def __post_init__(self) -> None:
        from voice_muffin.insertion.context_view import EffectiveInsertionContext

        if not isinstance(self.variant, PreparedTextVariant):
            raise TypeError(
                "prepared continuity fallback must carry a text variant"
            )
        if self.mode not in {"exact", "app_rule_seed"}:
            raise ValueError(
                f"unsupported continuity fallback mode: {self.mode!r}"
            )
        if not isinstance(self.insertion_context, EffectiveInsertionContext):
            raise TypeError(
                "prepared continuity fallback must carry its effective context"
            )
        if (
            self.insertion_context.identity is not self.variant.proposal.identity
            or self.insertion_context.final_target_evidence_id
            != self.variant.proposal.final_target_evidence_id
            or self.insertion_context.final_target
            is not self.variant.guarded_text_request.final_target
        ):
            raise ValueError(
                "prepared continuity fallback context differs from its variant"
            )


@dataclass(frozen=True)
class PreparedMixedTextApplication:
    state_transaction_id: str
    identity: ProgramExecutionIdentity
    proposal_id: str
    final_target_evidence_id: str | None
    configuration_generation: str
    execution_mode: ExecutionMode
    proposal: TextApplicationProposal
    guarded_text_request: GuardedLiveTextRequest | None
    directive_state_update: DirectiveStateUpdate | None
    expected_complete_effect: ExpectedTextEffectSummary | None
    insertion_policy: EffectiveInsertionPolicy | None = None
    transcription_guidelines: EffectiveTranscriptionGuidelines | None = None
    dictation_context_resolution: DictationContextResolution | None = None
    continuity_fallback: PreparedContinuityFallback | None = None
    insertion_context: EffectiveInsertionContext | None = None
    # The selected variant's render basis; swapped by select_continuity_fallback.
    render_basis: RenderBasis | None = None
    # The recognized payload tokens, directive words included, retained as
    # last-dictation lexicon evidence.
    payload_tokens: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        from voice_muffin.context.state_store import DirectiveStateUpdate
        from voice_muffin.insertion.context_view import EffectiveInsertionContext
        from voice_muffin.insertion.model import EffectiveInsertionPolicy
        from voice_muffin.runtime.guarded_text import (
            CanonicalTextEffectRecord,
            GuardedLiveTextRequest,
        )
        from voice_muffin.transcription.model import (
            DirectiveOnlyStateProposal,
            EffectiveTranscriptionGuidelines,
            PersistentFailureStateProposal,
            RenderBasis,
            TextInsertionProposal,
        )

        if not isinstance(self.payload_tokens, tuple) or not all(
            isinstance(token, str) and token for token in self.payload_tokens
        ):
            raise TypeError("prepared payload tokens must be nonempty strings")
        if self.render_basis is not None and (
            not isinstance(self.render_basis, RenderBasis)
            or self.render_basis.proposal is not self.proposal
        ):
            # Also rules a basis out for state-only proposals, which render nothing.
            raise ValueError("prepared render basis differs from the selected proposal")

        for name in (
            "state_transaction_id",
            "proposal_id",
            "configuration_generation",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"prepared mixed text {name} must not be empty")
        if not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError(
                "prepared mixed text identity must be ProgramExecutionIdentity"
            )
        if self.execution_mode not in {"live", "simulated", "recording"}:
            raise ValueError(
                f"unsupported prepared execution mode: {self.execution_mode!r}"
            )
        if (
            self.dictation_context_resolution is not None
            and not isinstance(
                self.dictation_context_resolution,
                DictationContextResolution,
            )
        ):
            raise TypeError(
                "prepared dictation context must be "
                "DictationContextResolution"
            )
        if self.continuity_fallback is not None and not isinstance(
            self.continuity_fallback,
            PreparedContinuityFallback,
        ):
            raise TypeError(
                "prepared continuity fallback is invalid"
            )
        if self.insertion_context is not None and not isinstance(
            self.insertion_context,
            EffectiveInsertionContext,
        ):
            raise TypeError("prepared effective insertion context is invalid")
        proposal = self.proposal
        if not isinstance(
            proposal,
            (
                TextInsertionProposal,
                DirectiveOnlyStateProposal,
                PersistentFailureStateProposal,
            ),
        ):
            raise TypeError("prepared mixed text proposal is invalid")
        if (
            proposal.proposal_id != self.proposal_id
            or proposal.identity is not self.identity
            or proposal.configuration_generation
            != self.configuration_generation
        ):
            raise ValueError("prepared mixed text proposal basis differs")
        if self.directive_state_update is not None and not isinstance(
            self.directive_state_update,
            DirectiveStateUpdate,
        ):
            raise TypeError("prepared directive-state update is invalid")
        update = self.directive_state_update
        if update is not None and (
            update.state_transaction_id != self.state_transaction_id
            or update.identity is not self.identity
            or update.configuration_generation
            != self.configuration_generation
            or update.transition_id != proposal.directive_transition_id
        ):
            raise ValueError("prepared directive-state update basis differs")
        if isinstance(proposal, TextInsertionProposal):
            if not isinstance(
                self.insertion_context,
                EffectiveInsertionContext,
            ):
                raise TypeError(
                    "text preparation requires its effective insertion context"
                )
            if (
                self.insertion_context.identity is not self.identity
                or self.insertion_context.final_target_evidence_id
                != proposal.final_target_evidence_id
            ):
                raise ValueError(
                    "prepared insertion context differs from text proposal"
                )
            if (
                self.insertion_policy is not None
                and not isinstance(
                    self.insertion_policy,
                    EffectiveInsertionPolicy,
                )
            ):
                raise TypeError("prepared insertion policy is invalid")
            if (
                self.transcription_guidelines is not None
                and not isinstance(
                    self.transcription_guidelines,
                    EffectiveTranscriptionGuidelines,
                )
            ):
                raise TypeError("prepared transcription guidelines are invalid")
            if (
                self.insertion_policy is not None
                and self.insertion_policy.resolution_id
                != proposal.insertion_policy_resolution_id
            ):
                raise ValueError("prepared insertion policy differs from proposal")
            if (
                self.transcription_guidelines is not None
                and self.transcription_guidelines.resolution_id
                != proposal.guideline_resolution_id
            ):
                raise ValueError(
                    "prepared transcription guidelines differ from proposal"
                )
            if self.final_target_evidence_id != proposal.final_target_evidence_id:
                raise ValueError("prepared text target id differs from proposal")
            if self.execution_mode == "recording":
                if (
                    self.guarded_text_request is not None
                    or self.expected_complete_effect is not None
                    or self.directive_state_update is not None
                    or self.dictation_context_resolution is not None
                    or self.continuity_fallback is not None
                ):
                    raise ValueError(
                        "recording text preparation cannot authorize effects or state"
                    )
                return
            if not isinstance(
                self.guarded_text_request,
                GuardedLiveTextRequest,
            ):
                raise TypeError(
                    "live/simulated text preparation requires a guarded request"
                )
            if not isinstance(
                self.expected_complete_effect,
                CanonicalTextEffectRecord,
            ):
                raise TypeError(
                    "live/simulated text preparation requires canonical expectation"
                )
            if update is None:
                raise ValueError(
                    "live/simulated text preparation requires a state update"
                )
            request = self.guarded_text_request
            if (
                proposal.plan.identity is not self.identity
                or proposal.plan.directive_transition_id
                != proposal.directive_transition_id
                or proposal.plan.directive_state_fingerprint
                != proposal.directive_state_fingerprint
                or proposal.plan.guideline_resolution_id
                != proposal.guideline_resolution_id
                or proposal.plan.configuration_generation
                != self.configuration_generation
                or request.identity is not self.identity
                or request.final_target is not self.insertion_context.final_target
                or request.purpose != "mixed_text"
                or request.application_id != self.proposal_id
                or request.text != proposal.rendered_text
                or request.plan_id
                != f"mixed-text:{self.proposal_id}"
                or request.final_target_evidence_id
                != self.final_target_evidence_id
                or request.configuration_generation
                != self.configuration_generation
                or request.insertion_policy_resolution_id
                != proposal.insertion_policy_resolution_id
                or request.guideline_resolution_id
                != proposal.guideline_resolution_id
                or request.execution_mode != self.execution_mode
                or self.expected_complete_effect.execution_mode
                != self.execution_mode
                or request.expected_state_epoch
                != update.expected_state_epoch
                or request.endpoint_context.voice_muffin_state_epoch
                != update.expected_state_epoch
                or request.endpoint_context.voice_muffin.directive_state
                != update.before
                or request.directive_state_fingerprint
                != proposal.directive_state_fingerprint
                or update.after
                != proposal.successor_state_after_success
                or update.one_shot_slots_consumed
                != proposal.one_shot_slots_to_consume_on_success
            ):
                raise ValueError("prepared guarded text basis differs")
            fallback = self.continuity_fallback
            resolution = self.dictation_context_resolution
            fallback_variant = None if fallback is None else fallback.variant
            if fallback is not None and (
                resolution is None
                or not resolution.used_chain
                or fallback_variant is None
                or fallback_variant.proposal.identity is not self.identity
                or fallback_variant.proposal.plan is not proposal.plan
                or fallback_variant.proposal.final_target_evidence_id
                != self.final_target_evidence_id
                or fallback_variant.proposal.insertion_policy_resolution_id
                != proposal.insertion_policy_resolution_id
                or fallback_variant.proposal.guideline_resolution_id
                != proposal.guideline_resolution_id
                or fallback_variant.proposal.directive_transition_id
                != proposal.directive_transition_id
                or fallback_variant.guarded_text_request.final_target
                is not request.final_target
                or fallback.insertion_context.final_target
                is not request.final_target
                or fallback_variant.directive_state_update.state_transaction_id
                != self.state_transaction_id
                or fallback_variant.directive_state_update.before != update.before
            ):
                raise ValueError(
                    "prepared continuity fallback differs from chain-dependent application"
                )
        else:
            if (
                self.insertion_policy is not None
                or self.transcription_guidelines is not None
                or self.dictation_context_resolution is not None
                or self.continuity_fallback is not None
            ):
                raise ValueError(
                    "state-only preparation cannot carry text formatting results"
                )
            if any(
                value is not None
                for value in (
                    self.final_target_evidence_id,
                    self.guarded_text_request,
                    self.expected_complete_effect,
                )
            ):
                raise ValueError(
                    "state-only preparation cannot manufacture target/effect evidence"
                )
            if self.execution_mode == "recording":
                if update is not None:
                    raise ValueError(
                        "recording state preparation cannot authorize a state update"
                    )
            elif update is None:
                raise ValueError(
                    "live/simulated state preparation requires a state update"
                )
            elif update.after != proposal.successor_state:
                raise ValueError(
                    "prepared state-only update successor differs"
                )

    def select_continuity_fallback(
        self,
        reason: str,
        *,
        unavailable_reason: str | None = None,
    ) -> PreparedMixedTextApplication:
        fallback = self.continuity_fallback
        resolution = self.dictation_context_resolution
        if fallback is None or resolution is None:
            return self
        if not isinstance(reason, str) or not reason:
            raise ValueError(
                "continuity fallback selection reason must not be empty"
            )
        fallback_resolution = replace(
            resolution,
            mode=fallback.mode,
            reason=reason,
            target_match="none",
            effective_left="",
            seed_eligible=False,
            used_chain=False,
            unavailable_reason=unavailable_reason,
        )
        variant = fallback.variant
        return replace(
            self,
            proposal_id=variant.proposal.proposal_id,
            proposal=variant.proposal,
            guarded_text_request=variant.guarded_text_request,
            directive_state_update=variant.directive_state_update,
            dictation_context_resolution=fallback_resolution,
            continuity_fallback=None,
            # Rendering and diagnostics must switch together when a dictation
            # continuity lease goes stale after preparation.
            insertion_context=fallback.insertion_context,
            # So must the lexicon evidence: a replacement justified only by the
            # inferred context must not survive the switch in any record.
            render_basis=variant.render_basis,
        )


class MixedTextConsumer(Protocol):
    def admit(
        self,
        program: UtteranceProgram,
    ) -> MixedTextConsumerAdmission: ...

    def observation_request(
        self,
        program: UtteranceProgram,
    ) -> ObservationFieldRequest | None: ...

    def required_observation_fields(
        self,
        program: UtteranceProgram,
    ) -> frozenset[str]: ...

    def consume(self, handoff: MixedTextHandoff) -> MixedTextOutcome: ...

    def prepare_application(
        self,
        handoff: MixedTextHandoff,
    ) -> PreparedMixedTextApplication | MixedTextPreparationFailure: ...


@dataclass(frozen=True)
class FormattingResolutionRecord:
    """One non-live M17 policy/guideline result retained for diagnostics."""

    final_context: EndpointFinalContext | ObservedFinalContext
    insertion_policy: EffectiveInsertionPolicy
    guidelines: EffectiveTranscriptionGuidelines


@dataclass(frozen=True)
class TextProposalRecord:
    """One non-live M18 application proposal or tagged preparation failure."""

    kind: Literal[
        "text_insertion",
        "directive_only",
        "persistent_payload_failure",
        "compile_failure",
        "render_failure",
        "state_only_failure",
    ]
    application: (
        TextApplicationProposal
        | TextCompileFailure
        | TextRenderFailure
        | StateOnlyPreparationFailure
    )
    plan: TextPlan | None = None
    insertion_context: EffectiveInsertionContext | None = None
    render_basis: RenderBasis | None = None


class RecordingMixedTextConsumer:
    """Deterministic recording consumer for pure M17/M18 proposals."""

    consumer_id = "recording_mixed_text"

    def __init__(
        self,
        observation_fields: frozenset[str] = frozenset(
            {"focus", "selection", "document", "surrounding_text"}
        ),
        *,
        outcome: MixedTextOutcome | None = None,
        outcome_factory: Callable[[MixedTextHandoff], MixedTextOutcome] | None = None,
        insertion_policy: InsertionPolicyConfiguration | None = None,
        transcription_guidelines: TranscriptionGuidelineConfiguration | None = None,
        configuration_generation: str | None = None,
        max_render_chars: int = 16_384,
        spoken_punctuation_catalog: SpokenPunctuationCatalog | None = None,
        number_catalog: NumberCatalog | None = None,
        replacement_catalog: ReplacementCatalog | None = None,
        lexicon_store: LexiconStore | None = None,
        lexicon_worker: LexiconProposalWorker | None = None,
        applications: Callable[[], ApplicationTypingSource] | None = None,
    ) -> None:
        if outcome is not None and outcome_factory is not None:
            raise ValueError("recording consumer accepts one outcome source")
        if applications is None:
            from voice_muffin.insertion.model import NO_APPLICATION_TYPING

            def applications() -> ApplicationTypingSource:
                return NO_APPLICATION_TYPING

        self._applications = applications
        self._observation_fields = observation_fields
        self._outcome = outcome or MixedTextOutcome(
            "success",
            consumed=True,
            committed=False,
            details="handoff recorded; no live insertion or directive commit",
        )
        self._outcome_factory = outcome_factory
        self._lock = threading.Lock()
        self._handoffs: list[MixedTextHandoff] = []
        self._formatting_records: list[FormattingResolutionRecord] = []
        self._proposal_records: list[TextProposalRecord] = []
        supplied = (
            insertion_policy is not None,
            transcription_guidelines is not None,
            configuration_generation is not None,
        )
        if any(supplied) and not all(supplied):
            raise ValueError(
                "M17 recording requires policy, guidelines, and configuration "
                "generation together"
            )
        self._insertion_policy = insertion_policy
        self._transcription_guidelines = transcription_guidelines
        self._configuration_generation = configuration_generation
        if (
            not isinstance(max_render_chars, int)
            or isinstance(max_render_chars, bool)
        ):
            raise TypeError("recording max_render_chars must be an integer")
        if max_render_chars <= 0 or max_render_chars > 1_000_000:
            raise ValueError(
                "recording max_render_chars must be within the reviewed bound"
            )
        self._max_render_chars = max_render_chars
        self._spoken_punctuation_catalog = spoken_punctuation_catalog
        self._number_catalog = number_catalog
        self._replacement_catalog = replacement_catalog
        if lexicon_store is not None and not isinstance(lexicon_store, LexiconStore):
            raise TypeError("recording mixed-text consumer requires a LexiconStore")
        self._lexicon_store = lexicon_store
        # The same bounded worker the live consumer uses; None skips the
        # phonetic pass as `disabled`.
        self._lexicon_worker = lexicon_worker
        self.application_preparation_enabled = (
            self._insertion_policy is not None
            and outcome is None
            and outcome_factory is None
        )

    @property
    def handoffs(self) -> tuple[MixedTextHandoff, ...]:
        with self._lock:
            return tuple(self._handoffs)

    @property
    def formatting_records(self) -> tuple[FormattingResolutionRecord, ...]:
        with self._lock:
            return tuple(self._formatting_records)

    @property
    def proposal_records(self) -> tuple[TextProposalRecord, ...]:
        with self._lock:
            return tuple(self._proposal_records)

    def admit(
        self,
        program: UtteranceProgram,
    ) -> MixedTextConsumerAdmission:
        if not isinstance(program, UtteranceProgram):
            raise TypeError("recording admission requires UtteranceProgram")
        if not program.requires_mixed_text_consumer:
            return MixedTextConsumerAdmission(
                "unsupported",
                "program_does_not_require_mixed_text",
            )
        return MixedTextConsumerAdmission("admitted")

    def observation_request(
        self,
        program: UtteranceProgram,
    ) -> ObservationFieldRequest | None:
        """Expose the M17 exact request seam only when explicitly configured."""

        if (
            self._insertion_policy is None
            or self._transcription_guidelines is None
        ):
            return None
        from voice_muffin.insertion.requirements import (
            observation_request_for_program,
        )

        return observation_request_for_program(
            program,
            self._insertion_policy,
            self._transcription_guidelines,
        )

    def required_observation_fields(
        self,
        program: UtteranceProgram,
    ) -> frozenset[str]:
        has_preceding_effects = any(
            platform_effect_count(step.action_plan.ops)
            for step in program.closed_commands
        )
        return (
            self._observation_fields
            if (
                program.payload is not None
                and program.payload.owner == "directive_prefix"
                and has_preceding_effects
            )
            else frozenset()
        )

    def consume(self, handoff: MixedTextHandoff) -> MixedTextOutcome:
        with self._lock:
            self._handoffs.append(handoff)
        if self._outcome_factory is not None:
            return self._outcome_factory(handoff)
        if self._insertion_policy is not None:
            return self._record_application(handoff)
        transition = handoff.directive_transition
        if transition is None:
            return self._outcome
        return replace(
            self._outcome,
            transition_id=transition.transition_id,
            state_proposed=True,
        )

    def prepare_application(
        self,
        handoff: MixedTextHandoff,
    ) -> PreparedMixedTextApplication | MixedTextPreparationFailure:
        """Prepare an isolated recording proposal for the M19 session seam."""

        if not self.application_preparation_enabled:
            return MixedTextPreparationFailure(
                "error",
                "recording_preparation_not_configured",
                details="recording application preparation is not configured",
            )
        state_transaction_id = handoff.state_transaction_id
        transition = handoff.directive_transition
        if state_transaction_id is None or transition is None:
            return MixedTextPreparationFailure(
                "error",
                "recording_preparation_basis_missing",
                details="recording preparation requires transaction and transition",
            )
        with self._lock:
            self._handoffs.append(handoff)
            proposal_count = len(self._proposal_records)
        outcome = self._record_application(handoff)
        if outcome.status != "success":
            from voice_muffin.transcription.model import TextRenderFailure

            with self._lock:
                failed_application = (
                    self._proposal_records[-1].application
                    if len(self._proposal_records) == proposal_count + 1
                    else None
                )
            number_decisions = (
                failed_application.number_decisions
                if isinstance(failed_application, TextRenderFailure)
                else ()
            )
            return MixedTextPreparationFailure(
                outcome.status,
                outcome.failure_code or "recording_application_failed",
                details=outcome.details,
                transition_id=outcome.transition_id,
                terminal_stage=outcome.terminal_stage,
                number_decisions=number_decisions,
            )
        with self._lock:
            if len(self._proposal_records) != proposal_count + 1:
                return MixedTextPreparationFailure(
                    "error",
                    "recording_proposal_missing",
                    details="recording preparation produced no unique proposal",
                    transition_id=transition.transition_id,
                )
            proposal_record = self._proposal_records[-1]
            proposal = proposal_record.application
            formatting = (
                self._formatting_records[-1]
                if self._formatting_records
                else None
            )

        from voice_muffin.transcription.model import (
            DirectiveOnlyStateProposal,
            PersistentFailureStateProposal,
            TextInsertionProposal,
        )

        if not isinstance(
            proposal,
            (
                TextInsertionProposal,
                DirectiveOnlyStateProposal,
                PersistentFailureStateProposal,
            ),
        ):
            return MixedTextPreparationFailure(
                "error",
                "recording_proposal_invalid",
                details="recording preparation produced an invalid proposal",
                transition_id=transition.transition_id,
            )
        final_target_evidence_id = (
            proposal.final_target_evidence_id
            if isinstance(proposal, TextInsertionProposal)
            else None
        )
        return PreparedMixedTextApplication(
            state_transaction_id=state_transaction_id,
            identity=handoff.identity,
            proposal_id=proposal.proposal_id,
            final_target_evidence_id=final_target_evidence_id,
            configuration_generation=proposal.configuration_generation,
            execution_mode="recording",
            proposal=proposal,
            guarded_text_request=None,
            directive_state_update=None,
            expected_complete_effect=None,
            insertion_policy=(
                None if formatting is None else formatting.insertion_policy
            ),
            transcription_guidelines=(
                None if formatting is None else formatting.guidelines
            ),
            insertion_context=proposal_record.insertion_context,
            render_basis=proposal_record.render_basis,
            payload_tokens=(
                () if handoff.payload is None else tuple(handoff.payload.text.split())
            ),
        )

    def _record_application(
        self,
        handoff: MixedTextHandoff,
    ) -> MixedTextOutcome:
        transition = handoff.directive_transition
        if transition is None:
            return MixedTextOutcome(
                "error",
                consumed=False,
                committed=False,
                details="M18 proposal preparation requires a directive transition",
            )
        if handoff.payload is None:
            from voice_muffin.transcription.model import (
                StateOnlyPreparationFailure,
            )
            from voice_muffin.transcription.renderer import prepare_state_only

            application = prepare_state_only(transition)
            kind: Literal[
                "directive_only",
                "persistent_payload_failure",
                "state_only_failure",
            ]
            if isinstance(application, StateOnlyPreparationFailure):
                kind = "state_only_failure"
            elif application.kind == "directive_only":
                kind = "directive_only"
            else:
                kind = "persistent_payload_failure"
            with self._lock:
                self._proposal_records.append(
                    TextProposalRecord(kind, application)
                )
            if isinstance(application, StateOnlyPreparationFailure):
                return MixedTextOutcome(
                    "error",
                    consumed=False,
                    committed=False,
                    details=(
                        "M18 state-only preparation failed; "
                        f"code={application.code}"
                    ),
                    transition_id=transition.transition_id,
                    state_proposed=True,
                )
            return MixedTextOutcome(
                "success",
                consumed=True,
                committed=False,
                details=(
                    f"M18 {application.kind} state proposal recorded; "
                    "no directive commit"
                ),
                transition_id=transition.transition_id,
                state_proposed=True,
            )

        resolved = self._resolve_formatting(handoff)
        if isinstance(resolved, MixedTextOutcome):
            return resolved
        with self._lock:
            self._formatting_records.append(resolved)

        from voice_muffin.insertion.context_view import (
            derive_effective_insertion_context,
        )
        from voice_muffin.transcription.compiler import TextPlanCompiler
        from voice_muffin.transcription.model import (
            TextCompileFailure,
            TextRenderFailure,
            TextRenderRequest,
        )
        from voice_muffin.transcription.renderer import TextRenderer

        try:
            insertion_context = derive_effective_insertion_context(
                resolved.final_context
            )
        except (TypeError, ValueError):
            return MixedTextOutcome(
                "error",
                consumed=False,
                committed=False,
                details="M18 insertion-context derivation failed",
                transition_id=transition.transition_id,
                state_proposed=True,
            )
        assert self._configuration_generation is not None
        compile_result = TextPlanCompiler(
            self._max_render_chars,
            spoken_punctuation_catalog=self._spoken_punctuation_catalog,
        ).compile(
            payload=handoff.payload,
            directive_transition=transition,
            guidelines=resolved.guidelines,
            configuration_generation=self._configuration_generation,
        )
        if isinstance(compile_result, TextCompileFailure):
            with self._lock:
                self._proposal_records.append(
                    TextProposalRecord(
                        "compile_failure",
                        compile_result,
                        insertion_context=insertion_context,
                    )
                )
            return MixedTextOutcome(
                "rejected",
                consumed=False,
                committed=False,
                details=(
                    "M18 text compilation failed; "
                    f"code={compile_result.code}"
                ),
                transition_id=transition.transition_id,
                state_proposed=True,
                terminal_stage="render",
                failure_code=f"text_compile_{compile_result.code}",
            )
        from voice_muffin.runtime.lexicon_context import (
            lexicon_proposals,
            scoring_context_for,
        )

        # Read once per render, so an edit belongs to the next utterance.
        lexicon = None if self._lexicon_store is None else self._lexicon_store.snapshot()
        # Recording derives no continuity chain, so it submits the one context
        # it rendered against (captured, or none).
        (lexicon_proposal,) = lexicon_proposals(
            self._lexicon_worker,
            compile_result,
            lexicon,
            (scoring_context_for(insertion_context),),
        )
        renderer = TextRenderer(
            self._max_render_chars,
            spoken_punctuation_catalog=self._spoken_punctuation_catalog,
            number_catalog=self._number_catalog,
            replacement_catalog=self._replacement_catalog,
        )
        render_request = TextRenderRequest(
            identity=handoff.identity,
            plan=compile_result,
            directive_transition=transition,
            insertion_policy=resolved.insertion_policy,
            guidelines=resolved.guidelines,
            insertion_context=insertion_context,
            configuration_generation=(
                self._configuration_generation
            ),
            lexicon=lexicon,
            lexicon_proposal=lexicon_proposal,
        )
        render_result = renderer.render(render_request)
        if isinstance(render_result, TextRenderFailure):
            failure_code = f"text_render_{render_result.code}"
            if render_result.number_code is not None:
                failure_code = f"{failure_code}_{render_result.number_code}"
            with self._lock:
                self._proposal_records.append(
                    TextProposalRecord(
                        "render_failure",
                        render_result,
                        plan=compile_result,
                        insertion_context=insertion_context,
                    )
                )
            return MixedTextOutcome(
                "rejected",
                consumed=False,
                committed=False,
                details=(
                    "M18 text rendering failed; "
                    f"code={render_result.code}"
                    + (
                        ""
                        if render_result.number_code is None
                        else f"; number_code={render_result.number_code}"
                    )
                ),
                transition_id=transition.transition_id,
                state_proposed=True,
                terminal_stage="render",
                failure_code=failure_code,
            )
        with self._lock:
            self._proposal_records.append(
                TextProposalRecord(
                    "text_insertion",
                    render_result,
                    plan=compile_result,
                    insertion_context=insertion_context,
                    render_basis=renderer.render_basis(render_request, render_result),
                )
            )
        return MixedTextOutcome(
            "success",
            consumed=True,
            committed=False,
            details=(
                "M18 text proposal recorded; no live insertion or "
                "directive commit; "
                f"policy={resolved.insertion_policy.name}; "
                f"parts={len(compile_result.parts)}; "
                f"output_length={render_result.output_length}"
            ),
            transition_id=transition.transition_id,
            state_proposed=True,
        )

    def _resolve_formatting(
        self,
        handoff: MixedTextHandoff,
    ) -> FormattingResolutionRecord | MixedTextOutcome:
        if handoff.payload is None:
            raise ValueError(
                "state-only handoffs bypass formatting resolution"
            )
        transition = handoff.directive_transition
        if transition is None:
            return MixedTextOutcome(
                "error",
                consumed=False,
                committed=False,
                details="M17 formatting requires the exact directive transition",
            )
        assert self._insertion_policy is not None
        assert self._transcription_guidelines is not None
        assert self._configuration_generation is not None
        from voice_muffin.insertion.context_view import (
            EndpointFinalContext,
            ObservedFinalContext,
            build_final_context,
        )
        from voice_muffin.insertion.policy import InsertionPolicyResolver
        from voice_muffin.transcription.guidelines import (
            TranscriptionGuidelineResolver,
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
            )
            if not isinstance(
                final_context,
                EndpointFinalContext | ObservedFinalContext,
            ):
                return MixedTextOutcome(
                    "rejected",
                    consumed=False,
                    committed=False,
                    details=(
                        "M17 required target evidence unavailable: "
                        f"{final_context.reason}"
                    ),
                )
            policy = InsertionPolicyResolver(
                self._insertion_policy
            ).resolve(
                final_context,
                configuration_generation=self._configuration_generation,
                applications=self._applications(),
            )
            guidelines = TranscriptionGuidelineResolver(
                self._transcription_guidelines
            ).resolve(
                final_context,
                transition,
                configuration_generation=self._configuration_generation,
            )
        except (TypeError, ValueError) as exc:
            return MixedTextOutcome(
                "error",
                consumed=False,
                committed=False,
                details=f"M17 formatting resolution failed: {type(exc).__name__}",
            )
        return FormattingResolutionRecord(
            final_context,
            policy,
            guidelines,
        )


def consumer_identity(consumer: MixedTextConsumer) -> str:
    identity = getattr(consumer, "consumer_id", None)
    if isinstance(identity, str) and identity.strip():
        return identity.strip()
    return type(consumer).__name__


__all__ = [
    "ContinuityFallbackMode",
    "FormattingResolutionRecord",
    "MixedTextConsumer",
    "MixedTextConsumerAdmission",
    "MixedTextHandoff",
    "MixedTextHandoffKind",
    "MixedTextOutcome",
    "MixedTextPreparationFailure",
    "MixedTextStatus",
    "PreparedContinuityFallback",
    "PreparedMixedTextApplication",
    "PreparedTextVariant",
    "RecordingMixedTextConsumer",
    "TextProposalRecord",
    "consumer_identity",
]
