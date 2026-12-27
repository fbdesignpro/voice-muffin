# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from hashlib import sha256
from typing import TYPE_CHECKING, Literal, TypeAlias

from voice_muffin.commands.model import ProgramExecutionIdentity, TokenSpan
from voice_muffin.context.directive_state import (
    AppliedDirectiveStateOrigin,
    DirectiveAxis,
    DirectiveAxisProvenance,
    DirectiveState,
    DirectiveStateSlot,
    DirectiveStateValue,
    DirectiveTransitionKind,
    directive_state_fingerprint,
    validate_directive_state,
)
from voice_muffin.directives.catalog import (
    DirectiveCatalog,
    DirectiveCatalogIdentity,
    DirectiveEffect,
    SetLiteralNextEffect,
    SetNextNumberStyleEffect,
    SetNextTokenCaseEffect,
    SetPersistentCapsEffect,
    SuppressNextBoundaryEffect,
)
from voice_muffin.directives.matcher import segment_inline_directives
from voice_muffin.directives.model import (
    DirectiveLifetime,
    DirectiveStep,
    DirectiveTimeline,
    PayloadTextSegment,
)

if TYPE_CHECKING:
    from voice_muffin.runtime.mixed_text import MixedTextHandoff


DirectiveHandoffForm: TypeAlias = Literal[
    "plain_payload",
    "directive_payload",
    "directive_only",
    "persistent_payload_failure",
]
DirectiveTransitionValue: TypeAlias = DirectiveStateValue | bool | None

_TRANSITION_ID_RE = re.compile(r"^directive-transition:[0-9a-f]{64}$")
_ONE_SHOT_SLOTS = frozenset(
    {
        "next_token_capitalization",
        "next_boundary_spacing",
        "next_number",
        "next_literal",
    }
)


@dataclass(frozen=True)
class DirectiveTransitionRequest:
    before: DirectiveState
    timeline: DirectiveTimeline
    form: DirectiveHandoffForm
    has_payload: bool
    identity: ProgramExecutionIdentity
    configuration_generation: str

    def __post_init__(self) -> None:
        validate_directive_state(self.before)
        if not isinstance(self.timeline, DirectiveTimeline):
            raise TypeError(
                "directive transition timeline must be a DirectiveTimeline"
            )
        if self.form not in {
            "plain_payload",
            "directive_payload",
            "directive_only",
            "persistent_payload_failure",
        }:
            raise ValueError(f"unsupported directive handoff form: {self.form!r}")
        if type(self.has_payload) is not bool:
            raise TypeError("directive transition has_payload must be a boolean")
        if not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError("directive transition identity must be a ProgramExecutionIdentity")
        if (
            not isinstance(self.configuration_generation, str)
            or not self.configuration_generation.strip()
        ):
            raise ValueError("directive transition configuration_generation must not be empty")
        object.__setattr__(
            self,
            "configuration_generation",
            self.configuration_generation.strip(),
        )
        _validate_form(
            self.form,
            has_payload=self.has_payload,
            timeline=self.timeline,
        )

    @classmethod
    def from_handoff(
        cls,
        handoff: MixedTextHandoff,
        *,
        configuration_generation: str,
    ) -> DirectiveTransitionRequest:
        from voice_muffin.runtime.mixed_text import MixedTextHandoff

        if not isinstance(handoff, MixedTextHandoff):
            raise TypeError("directive transition handoff must be a MixedTextHandoff")
        if handoff.directive_timeline is None:
            raise ValueError(
                "directive transition handoff has no payload timeline"
            )
        return cls(
            before=handoff.endpoint_context.voice_muffin.directive_state,
            timeline=handoff.directive_timeline,
            form=handoff.directive_form,
            has_payload=handoff.payload is not None,
            identity=handoff.identity,
            configuration_generation=configuration_generation,
        )


@dataclass(frozen=True)
class AppliedDirectiveTransition:
    applied_order: int
    directive_id: str
    original_step_index: int
    axis: DirectiveAxis
    lifetime: DirectiveLifetime
    transition_kind: DirectiveTransitionKind
    state_slot: DirectiveStateSlot
    before_value: DirectiveTransitionValue
    after_value: DirectiveStateValue

    def __post_init__(self) -> None:
        if (
            not isinstance(self.applied_order, int)
            or isinstance(self.applied_order, bool)
            or self.applied_order < 0
        ):
            raise ValueError("applied directive order must be non-negative")
        if not isinstance(self.directive_id, str) or not self.directive_id:
            raise ValueError("applied directive id must not be empty")
        if (
            not isinstance(self.original_step_index, int)
            or isinstance(self.original_step_index, bool)
            or self.original_step_index < 0
        ):
            raise ValueError("applied directive original index must be non-negative")

    @property
    def changed(self) -> bool:
        return self.before_value != self.after_value


@dataclass(frozen=True)
class PayloadSegmentState:
    """The state effective for one payload text segment."""

    entry_index: int
    token_span: TokenSpan
    escaped_token_indices: tuple[int, ...]
    effective: DirectiveState
    effective_state_fingerprint: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.entry_index, int)
            or isinstance(self.entry_index, bool)
            or self.entry_index < 0
        ):
            raise ValueError("payload segment state entry_index must be non-negative")
        if not isinstance(self.token_span, TokenSpan):
            raise TypeError("payload segment state token_span must be a TokenSpan")
        validate_directive_state(self.effective)
        if self.effective_state_fingerprint != directive_state_fingerprint(
            self.effective
        ):
            raise ValueError(
                "payload segment effective-state fingerprint differs"
            )
        if (
            not isinstance(self.escaped_token_indices, tuple)
            or not all(
                isinstance(index, int)
                and not isinstance(index, bool)
                and self.token_span.start <= index < self.token_span.end
                for index in self.escaped_token_indices
            )
        ):
            raise ValueError(
                "payload segment escaped token indices must be immutable and in-span"
            )
        if tuple(sorted(set(self.escaped_token_indices))) != (
            self.escaped_token_indices
        ):
            raise ValueError(
                "payload segment escaped token indices must be unique and ordered"
            )


@dataclass(frozen=True)
class DirectiveTransitionProposal:
    transition_id: str
    identity: ProgramExecutionIdentity
    form: DirectiveHandoffForm
    before: DirectiveState
    before_state_fingerprint: str
    effective_for_segments: tuple[PayloadSegmentState, ...]
    final_state: DirectiveState
    final_state_fingerprint: str
    timeline_state_fingerprint: str
    configuration_generation: str
    catalog_identity: DirectiveCatalogIdentity
    state_only_successor: DirectiveState | None
    applied: tuple[AppliedDirectiveTransition, ...]
    pending_one_shot_slots: frozenset[DirectiveStateSlot]

    def __post_init__(self) -> None:
        if not isinstance(self.transition_id, str) or not _TRANSITION_ID_RE.fullmatch(
            self.transition_id
        ):
            raise ValueError("directive transition id is invalid")
        if not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError("directive transition identity must be a ProgramExecutionIdentity")
        before = validate_directive_state(self.before)
        if self.before_state_fingerprint != directive_state_fingerprint(before):
            raise ValueError("directive transition before-state fingerprint differs")
        if not isinstance(self.effective_for_segments, tuple) or not all(
            isinstance(value, PayloadSegmentState)
            for value in self.effective_for_segments
        ):
            raise TypeError(
                "payload segment states must be an immutable typed tuple"
            )
        final = validate_directive_state(self.final_state)
        if self.final_state_fingerprint != directive_state_fingerprint(final):
            raise ValueError("directive transition final-state fingerprint differs")
        if self.timeline_state_fingerprint != _timeline_state_fingerprint(
            self.effective_for_segments,
            final_state_fingerprint=self.final_state_fingerprint,
        ):
            raise ValueError(
                "directive transition timeline-state fingerprint differs"
            )
        if not isinstance(self.configuration_generation, str) or not self.configuration_generation:
            raise ValueError("directive transition configuration_generation must not be empty")
        if not isinstance(self.catalog_identity, DirectiveCatalogIdentity):
            raise TypeError("directive transition catalog identity is invalid")
        if not isinstance(self.applied, tuple) or not all(
            isinstance(value, AppliedDirectiveTransition) for value in self.applied
        ):
            raise TypeError("applied directive transitions must be an immutable tuple")
        if tuple(value.applied_order for value in self.applied) != tuple(range(len(self.applied))):
            raise ValueError("applied directive transition order must be contiguous")
        if not isinstance(self.pending_one_shot_slots, frozenset):
            raise TypeError("pending one-shot slots must be a frozenset")
        if not self.pending_one_shot_slots.issubset(_ONE_SHOT_SLOTS):
            raise ValueError("proposal contains an unsupported pending one-shot slot")
        expected_pending = _pending_one_shot_slots(final)
        if self.pending_one_shot_slots != expected_pending:
            raise ValueError("proposal pending one-shot slots differ from its state")
        if self.form in {"plain_payload", "directive_payload"}:
            if self.state_only_successor is not None:
                raise ValueError("payload-bearing directive proposals have no state-only successor")
        else:
            if self.state_only_successor is None:
                raise ValueError("state-only directive proposals require a state-only successor")
            if validate_directive_state(self.state_only_successor) != final:
                raise ValueError("state-only directive successor must equal the final state")

    @property
    def effective_for_text(self) -> DirectiveState:
        """Compatibility view for the first segment or a state-only proposal."""

        if self.effective_for_segments:
            return self.effective_for_segments[0].effective
        return self.final_state

    @property
    def effective_state_fingerprint(self) -> str:
        """Compatibility fingerprint for ``effective_for_text``."""

        if self.effective_for_segments:
            return self.effective_for_segments[0].effective_state_fingerprint
        return self.final_state_fingerprint

    @property
    def applied_directive_ids(self) -> tuple[str, ...]:
        return tuple(value.directive_id for value in self.applied)

    @property
    def applied_axes(self) -> frozenset[DirectiveAxis]:
        return frozenset(value.axis for value in self.applied)

    @property
    def changed_axes(self) -> frozenset[DirectiveAxis]:
        return frozenset(value.axis for value in self.applied if value.changed)


class DirectiveStateInterpreter:
    """Pure, ordered interpreter for already-selected directive evidence."""

    def __init__(self, catalog: DirectiveCatalog) -> None:
        if not isinstance(catalog, DirectiveCatalog):
            raise TypeError("directive interpreter requires a DirectiveCatalog")
        self.catalog = catalog

    def prepare(
        self,
        *,
        before: DirectiveState,
        directives: tuple[DirectiveStep, ...],
        form: DirectiveHandoffForm,
        has_payload: bool,
        identity: ProgramExecutionIdentity,
        configuration_generation: str,
        timeline: DirectiveTimeline | None = None,
    ) -> DirectiveTransitionProposal:
        selected_timeline = timeline
        if selected_timeline is None:
            selected_timeline = DirectiveTimeline(
                leading=directives,
                entries=(
                    (
                        PayloadTextSegment(
                            entry_index=0,
                            token_span=TokenSpan(0, 1),
                        ),
                    )
                    if has_payload
                    else ()
                ),
            )
        request = DirectiveTransitionRequest(
            before=before,
            timeline=selected_timeline,
            form=form,
            has_payload=has_payload,
            identity=identity,
            configuration_generation=configuration_generation,
        )
        return self.prepare_request(request)

    def prepare_handoff(
        self,
        handoff: MixedTextHandoff,
        *,
        configuration_generation: str,
    ) -> DirectiveTransitionProposal:
        timeline = handoff.directive_timeline
        if timeline is None:
            timeline = self.build_timeline(
                payload_text=(
                    None if handoff.payload is None else handoff.payload.text
                ),
                leading=handoff.directives,
                before=(
                    handoff.endpoint_context.voice_muffin.directive_state
                ),
                allow_inline=(
                    handoff.payload is None
                    or handoff.payload.declared_payload.owner
                    in {"plain", "directive_prefix"}
                ),
            )
        return self.prepare_request(
            DirectiveTransitionRequest(
                before=handoff.endpoint_context.voice_muffin.directive_state,
                timeline=timeline,
                form=handoff.directive_form,
                has_payload=handoff.payload is not None,
                identity=handoff.identity,
                configuration_generation=configuration_generation,
            )
        )

    def build_timeline(
        self,
        *,
        payload_text: str | None,
        leading: tuple[DirectiveStep, ...],
        before: DirectiveState,
        allow_inline: bool = True,
    ) -> DirectiveTimeline:
        """Build the payload timeline after final payload ownership is settled."""

        if type(allow_inline) is not bool:
            raise TypeError("timeline inline eligibility must be a boolean")
        if payload_text is None:
            return DirectiveTimeline(leading=leading, entries=())
        literal_directive_ids = frozenset(
            spec.directive_id
            for spec in self.catalog.effects
            if isinstance(spec.effect, SetLiteralNextEffect)
        )
        return segment_inline_directives(
            payload_text,
            leading=leading,
            # Open-tail command slots remain command-owned and must not gain
            # inline payload semantics at this rendering-layer boundary.
            specs=(
                self.catalog.recognition_specs
                if allow_inline
                else ()
            ),
            homophones=self.catalog.homophones,
            literal_pending=(
                before.literal_next
                or any(
                    step.directive_id in literal_directive_ids
                    for step in leading
                )
            ),
            literal_directive_ids=literal_directive_ids,
        )

    def prepare_request(
        self,
        request: DirectiveTransitionRequest,
    ) -> DirectiveTransitionProposal:
        if not isinstance(request, DirectiveTransitionRequest):
            raise TypeError("directive interpreter request is invalid")

        working = validate_directive_state(request.before)
        applied: list[AppliedDirectiveTransition] = []
        approved_repairs = {
            (homophone.observed_token, homophone.canonical_token)
            for homophone in self.catalog.homophones
        }
        segment_states: list[PayloadSegmentState] = []
        timeline_steps: list[DirectiveStep | PayloadTextSegment] = [
            *request.timeline.leading
        ]
        for entry in request.timeline.entries:
            if isinstance(entry, PayloadTextSegment):
                timeline_steps.append(entry)
            else:
                timeline_steps.extend(entry.steps)

        for value in timeline_steps:
            if isinstance(value, PayloadTextSegment):
                segment_states.append(
                    PayloadSegmentState(
                        entry_index=value.entry_index,
                        token_span=value.token_span,
                        escaped_token_indices=value.escaped_token_indices,
                        effective=working,
                        effective_state_fingerprint=(
                            directive_state_fingerprint(working)
                        ),
                    )
                )
                continue
            step = value
            applied_order = len(applied)
            try:
                recognition = self.catalog.recognition_for(step.directive_id)
                effect_spec = self.catalog.effect_for(step.directive_id)
            except (KeyError, StopIteration) as exc:
                raise ValueError(f"unknown directive step id: {step.directive_id!r}") from exc
            if (
                step.axis != recognition.axis
                or step.axis != effect_spec.axis
                or step.lifetime != recognition.lifetime
                or step.lifetime != effect_spec.lifetime
            ):
                raise ValueError(
                    f"directive step metadata differs from catalog for {step.directive_id!r}"
                )
            for repair in step.repairs:
                repair_pair = (
                    repair.observed_tokens[0],
                    repair.canonical_tokens[0],
                )
                if repair_pair not in approved_repairs:
                    raise ValueError(
                        "directive repair is not approved by the configured "
                        f"catalog: {repair_pair[0]!r} -> {repair_pair[1]!r}"
                    )
            working, transition = _apply_effect(
                working,
                step,
                applied_order=applied_order,
                identity=request.identity,
                effect=effect_spec.effect,
            )
            applied.append(transition)

        before_fingerprint = directive_state_fingerprint(request.before)
        final_fingerprint = directive_state_fingerprint(working)
        segment_states_tuple = tuple(segment_states)
        timeline_fingerprint = _timeline_state_fingerprint(
            segment_states_tuple,
            final_state_fingerprint=final_fingerprint,
        )
        transition_id = _transition_id(
            request,
            catalog_identity=self.catalog.identity,
            before_state_fingerprint=before_fingerprint,
        )
        state_only = (
            working if request.form in {"directive_only", "persistent_payload_failure"} else None
        )
        return DirectiveTransitionProposal(
            transition_id=transition_id,
            identity=request.identity,
            form=request.form,
            before=request.before,
            before_state_fingerprint=before_fingerprint,
            effective_for_segments=segment_states_tuple,
            final_state=working,
            final_state_fingerprint=final_fingerprint,
            timeline_state_fingerprint=timeline_fingerprint,
            configuration_generation=request.configuration_generation,
            catalog_identity=self.catalog.identity,
            state_only_successor=state_only,
            applied=tuple(applied),
            pending_one_shot_slots=_pending_one_shot_slots(working),
        )

    def successor_after_text(
        self,
        proposal: DirectiveTransitionProposal,
        *,
        one_shot_slots_to_consume: frozenset[DirectiveStateSlot],
    ) -> DirectiveState:
        if not isinstance(proposal, DirectiveTransitionProposal):
            raise TypeError("text successor requires a DirectiveTransitionProposal")
        if proposal.catalog_identity != self.catalog.identity:
            raise ValueError("proposal belongs to a different directive catalog")
        return successor_after_text(
            proposal,
            one_shot_slots_to_consume=one_shot_slots_to_consume,
        )


def successor_after_text(
    proposal: DirectiveTransitionProposal,
    *,
    one_shot_slots_to_consume: frozenset[DirectiveStateSlot],
) -> DirectiveState:
    """Compute a pure post-success state without requiring a state store."""

    if not isinstance(proposal, DirectiveTransitionProposal):
        raise TypeError("text successor requires a DirectiveTransitionProposal")
    if proposal.form not in {"plain_payload", "directive_payload"}:
        raise ValueError("only a payload-bearing proposal can have a text successor")
    if not isinstance(one_shot_slots_to_consume, frozenset):
        raise TypeError("one-shot slots to consume must be a frozenset")
    if not one_shot_slots_to_consume.issubset(proposal.pending_one_shot_slots):
        raise ValueError("cannot consume an undeclared or nonpending directive-state slot")

    state = proposal.final_state
    provenance = tuple(
        origin for origin in state.provenance if origin.state_slot not in one_shot_slots_to_consume
    )
    return replace(
        state,
        next_token_case=(
            None
            if "next_token_capitalization" in one_shot_slots_to_consume
            else state.next_token_case
        ),
        suppress_next_boundary=(
            False
            if "next_boundary_spacing" in one_shot_slots_to_consume
            else state.suppress_next_boundary
        ),
        next_number_style=(
            None if "next_number" in one_shot_slots_to_consume else state.next_number_style
        ),
        literal_next=(False if "next_literal" in one_shot_slots_to_consume else state.literal_next),
        provenance=provenance,
    )


def _validate_form(
    form: DirectiveHandoffForm,
    *,
    has_payload: bool,
    timeline: DirectiveTimeline,
) -> None:
    directives = timeline.leading
    if form == "plain_payload":
        if not has_payload or directives:
            raise ValueError("plain_payload requires payload presence and zero directives")
    elif form == "directive_payload":
        if not has_payload or not directives:
            raise ValueError("directive_payload requires payload presence and directives")
    elif form == "directive_only":
        if has_payload or not directives:
            raise ValueError("directive_only forbids payload and requires directives")
    elif form == "persistent_payload_failure":
        if has_payload or not directives:
            raise ValueError("persistent_payload_failure forbids payload and requires directives")
        if any(step.lifetime != "persistent" for step in directives):
            raise ValueError("persistent_payload_failure accepts only persistent directives")
    if has_payload and not timeline.text_segments:
        raise ValueError(
            "payload-bearing directive timelines require at least one text segment"
        )
    if not has_payload and timeline.entries:
        raise ValueError(
            "state-only directive timelines cannot contain payload entries"
        )


def _apply_effect(
    state: DirectiveState,
    step: DirectiveStep,
    *,
    applied_order: int,
    identity: ProgramExecutionIdentity,
    effect: DirectiveEffect,
) -> tuple[DirectiveState, AppliedDirectiveTransition]:
    if isinstance(effect, SetPersistentCapsEffect):
        state_slot: DirectiveStateSlot = "persistent_capitalization"
        transition_kind: DirectiveTransitionKind = "set_persistent_caps"
        before_value: DirectiveTransitionValue = state.caps
        after_value: DirectiveStateValue = effect.value
        origin = AppliedDirectiveStateOrigin(
            directive_id=step.directive_id,
            utterance_id=identity.utterance_id,
            program_id=identity.program_id,
            original_step_index=step.index,
            transition_kind=transition_kind,
            axis=step.axis,
            state_slot=state_slot,
            active_value=after_value,
        )
        successor = replace(
            state,
            caps=effect.value,
            provenance=_replace_slot_origin(state, origin),
        )
    elif isinstance(effect, SuppressNextBoundaryEffect):
        state_slot = "next_boundary_spacing"
        transition_kind = "suppress_next_boundary"
        before_value = state.suppress_next_boundary
        after_value = True
        origin = AppliedDirectiveStateOrigin(
            directive_id=step.directive_id,
            utterance_id=identity.utterance_id,
            program_id=identity.program_id,
            original_step_index=step.index,
            transition_kind=transition_kind,
            axis=step.axis,
            state_slot=state_slot,
            active_value=after_value,
        )
        successor = replace(
            state,
            suppress_next_boundary=True,
            provenance=_replace_slot_origin(state, origin),
        )
    elif isinstance(effect, SetNextTokenCaseEffect):
        state_slot = "next_token_capitalization"
        transition_kind = "set_next_token_case"
        before_value = state.next_token_case
        after_value = effect.value
        origin = AppliedDirectiveStateOrigin(
            directive_id=step.directive_id,
            utterance_id=identity.utterance_id,
            program_id=identity.program_id,
            original_step_index=step.index,
            transition_kind=transition_kind,
            axis=step.axis,
            state_slot=state_slot,
            active_value=after_value,
        )
        successor = replace(
            state,
            next_token_case=effect.value,
            provenance=_replace_slot_origin(state, origin),
        )
    elif isinstance(effect, SetNextNumberStyleEffect):
        state_slot = "next_number"
        transition_kind = "set_next_number_style"
        before_value = state.next_number_style
        after_value = effect.value
        origin = AppliedDirectiveStateOrigin(
            directive_id=step.directive_id,
            utterance_id=identity.utterance_id,
            program_id=identity.program_id,
            original_step_index=step.index,
            transition_kind=transition_kind,
            axis=step.axis,
            state_slot=state_slot,
            active_value=after_value,
        )
        successor = replace(
            state,
            next_number_style=effect.value,
            provenance=_replace_slot_origin(state, origin),
        )
    elif isinstance(effect, SetLiteralNextEffect):
        state_slot = "next_literal"
        transition_kind = "set_literal_next"
        before_value = state.literal_next
        after_value = True
        origin = AppliedDirectiveStateOrigin(
            directive_id=step.directive_id,
            utterance_id=identity.utterance_id,
            program_id=identity.program_id,
            original_step_index=step.index,
            transition_kind=transition_kind,
            axis=step.axis,
            state_slot=state_slot,
            active_value=after_value,
        )
        successor = replace(
            state,
            literal_next=True,
            provenance=_replace_slot_origin(state, origin),
        )
    else:
        raise TypeError("unsupported directive effect")
    return successor, AppliedDirectiveTransition(
        applied_order=applied_order,
        directive_id=step.directive_id,
        original_step_index=step.index,
        axis=step.axis,
        lifetime=step.lifetime,
        transition_kind=transition_kind,
        state_slot=state_slot,
        before_value=before_value,
        after_value=after_value,
    )


def _replace_slot_origin(
    state: DirectiveState,
    origin: AppliedDirectiveStateOrigin,
) -> tuple[DirectiveAxisProvenance, ...]:
    return (
        *(current for current in state.provenance if current.state_slot != origin.state_slot),
        origin,
    )


def _pending_one_shot_slots(
    state: DirectiveState,
) -> frozenset[DirectiveStateSlot]:
    pending: set[DirectiveStateSlot] = set()
    if state.next_token_case is not None:
        pending.add("next_token_capitalization")
    if state.suppress_next_boundary:
        pending.add("next_boundary_spacing")
    if state.next_number_style is not None:
        pending.add("next_number")
    if state.literal_next:
        pending.add("next_literal")
    return frozenset(pending)


def _transition_id(
    request: DirectiveTransitionRequest,
    *,
    catalog_identity: DirectiveCatalogIdentity,
    before_state_fingerprint: str,
) -> str:
    identity = request.identity
    canonical = {
        "utterance_id": identity.utterance_id,
        "program_id": identity.program_id,
        "candidate_id": identity.candidate_id,
        "program_source": identity.program_source,
        "endpoint_context_id": identity.endpoint_context_id,
        "endpoint_generation": identity.endpoint_generation,
        "form": request.form,
        "has_payload": request.has_payload,
        "timeline": {
            "leading": [
                _canonical_step(step)
                for step in request.timeline.leading
            ],
            "entries": [
                (
                    {
                        "kind": "text",
                        "entry_index": entry.entry_index,
                        "token_span": [
                            entry.token_span.start,
                            entry.token_span.end,
                        ],
                        "escaped_token_indices": list(
                            entry.escaped_token_indices
                        ),
                    }
                    if isinstance(entry, PayloadTextSegment)
                    else {
                        "kind": "inline_chain",
                        "entry_index": entry.entry_index,
                        "steps": [
                            _canonical_step(step)
                            for step in entry.steps
                        ],
                    }
                )
                for entry in request.timeline.entries
            ],
        },
        "before_state_fingerprint": before_state_fingerprint,
        "configuration_generation": request.configuration_generation,
        "catalog_schema_version": catalog_identity.schema_version,
        "catalog_locale": catalog_identity.locale,
        "catalog_semantic_digest": catalog_identity.semantic_digest,
    }
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    digest = sha256(b"voice-muffin.directive-transition.v2\0" + encoded).hexdigest()
    return f"directive-transition:{digest}"


def _canonical_step(step: DirectiveStep) -> dict[str, object]:
    return {
        "index": step.index,
        "token_span": [step.token_span.start, step.token_span.end],
        "directive_id": step.directive_id,
        "axis": step.axis,
        "lifetime": step.lifetime,
        "matched_tokens": list(step.matched_tokens),
        "repairs": [
            {
                "token_span": [
                    repair.token_span.start,
                    repair.token_span.end,
                ],
                "observed": list(repair.observed_tokens),
                "canonical": list(repair.canonical_tokens),
            }
            for repair in step.repairs
        ],
    }


def _timeline_state_fingerprint(
    segments: tuple[PayloadSegmentState, ...],
    *,
    final_state_fingerprint: str,
) -> str:
    canonical = {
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
            }
            for segment in segments
        ],
        "final_state_fingerprint": final_state_fingerprint,
    }
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return sha256(
        b"voice-muffin.directive-timeline-state.v1\0" + encoded
    ).hexdigest()


__all__ = [
    "AppliedDirectiveTransition",
    "DirectiveHandoffForm",
    "DirectiveStateInterpreter",
    "DirectiveTransitionProposal",
    "DirectiveTransitionRequest",
    "PayloadSegmentState",
    "successor_after_text",
]
