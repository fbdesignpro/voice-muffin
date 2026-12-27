# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import dataclass

from voice_muffin.commands.model import ActionPlan, CommandSpec, UtteranceProgram
from voice_muffin.commands.reserved import RESERVED_SPELL_COMMAND_IDS
from voice_muffin.commands.resolver import (
    CommandResolver,
    ProgramResolution,
    TextResolution,
)
from voice_muffin.context.model import ContextSnapshot
from voice_muffin.recognition.model import (
    ArbitrationStatus,
    CommandShape,
    RecognitionCandidate,
    RecognitionSource,
)
from voice_muffin.recognition.window_vocabulary import PreparedBiasVocabulary


@dataclass(frozen=True)
class CandidateEvaluation:
    candidate: RecognitionCandidate
    resolution: TextResolution
    command: CommandSpec | None
    shape: CommandShape | None
    eligible: bool
    ineligible_reason: str | None = None
    program_resolution: ProgramResolution | None = None

    @property
    def program_supersedes_exact(self) -> bool:
        return self.program_resolution is not None and self.program_resolution.supersedes_exact

    @property
    def quality_payload_required(self) -> bool:
        program = self.classified_program
        return (
            program is not None
            and program.payload is not None
            and program.payload.text_policy == "quality_required"
        )

    @property
    def plan(self) -> ActionPlan | None:
        if (
            not self.eligible
            or self.quality_payload_required
            or self.program_supersedes_exact
            or self.terminal_control_refusal
        ):
            return None
        return self.resolution.plan

    @property
    def program(self) -> UtteranceProgram | None:
        if not self.eligible or self.program_resolution is None:
            return None
        program = self.program_resolution.program
        if program is None:
            return None
        # Keep the original lexical evidence without letting it hide the chosen chain.
        if self.resolution.lexical_match and not self.program_supersedes_exact and not (
            (self.resolution.target_resolution_deferred or self.quality_payload_required)
            and program.open_tail_command is not None
        ):
            return None
        return program

    @property
    def classified_program(self) -> UtteranceProgram | None:
        if self.program_resolution is None:
            return None
        return self.program_resolution.program

    @property
    def actionable(self) -> bool:
        return self.plan is not None or self.program is not None

    @property
    def actionable_plain(self) -> bool:
        return self.program is not None and self.program.form == "plain_payload"

    @property
    def actionable_control(self) -> bool:
        return self.actionable and not self.actionable_plain

    @property
    def formatting_only(self) -> bool:
        # Exact command matches and refusals must never enter formatting recovery.
        program = self.program
        return (
            program is not None
            and not self.resolution.lexical_match
            and not self.terminal_control_refusal
            and not program.closed_commands
            and program.open_tail_command is None
        )

    @property
    def actionable_closed_command(self) -> bool:
        return self.shape == "closed" and (
            self.plan is not None
            or (self.program is not None and self.program.form == "closed_commands")
        )

    @property
    def open_tail_interpretation(self) -> bool:
        return (
            self.resolution.lexical_match
            and self.shape == "free_text"
            and not self.program_supersedes_exact
        )

    @property
    def terminal_control_refusal(self) -> bool:
        # A retained preliminary plan cannot override an authoritative program refusal.
        resolved_refusal = (
            self.program_resolution is not None
            and self.program_resolution.program is None
            and self.program_resolution.terminal_control_refusal
            and (
                self.resolution.plan is None
                or self.program_supersedes_exact
                or self.program_resolution.reserved_refusal is not None
                or self.program_resolution.reason
                in {"program_candidate_token_mismatch", "program_constrained_unknown"}
            )
        )
        return resolved_refusal

    def action_signature(self) -> tuple[object, ...] | None:
        if self.program is not None:
            return ("program", *self.program.equivalence_key())
        if self.plan is not None:
            return ("single", self.plan)
        return None


@dataclass(frozen=True)
class ArbitrationResult:
    status: ArbitrationStatus
    reason: str
    selected: CandidateEvaluation | None
    evaluations: tuple[CandidateEvaluation, ...]
    deduplicated: bool = False

    @property
    def selected_source(self) -> RecognitionSource | None:
        return None if self.selected is None else self.selected.candidate.source

    @property
    def formatting_dispute_general(self) -> CandidateEvaluation | None:
        # Include plain-versus-directive disputes: a biased prefix can coerce literal words.
        if self.status not in {"selected", "recognition_ambiguous"} or len(self.evaluations) != 2:
            return None
        by_source = {value.candidate.source: value for value in self.evaluations}
        general = by_source.get("general")
        bias = by_source.get("command_bias")
        if general is None or bias is None or not all(
            value.formatting_only for value in (general, bias)
        ):
            return None
        left, right = general.program, bias.program
        assert left is not None and right is not None
        if (
            tuple(step.directive_id for step in left.directives)
            == tuple(step.directive_id for step in right.directives)
            and (left.payload is None) == (right.payload is None)
        ):
            return None
        return general


class CandidateArbitrator:
    """Resolve source-labelled candidates with one shared CommandResolver."""

    def resolve(
        self,
        candidates: tuple[RecognitionCandidate, ...],
        resolver: CommandResolver,
        utterance_id: str,
        snapshot: ContextSnapshot,
        *,
        bias_vocabulary: PreparedBiasVocabulary | None = None,
        endpoint_source_candidate_words: tuple[str, ...] | None = None,
    ) -> ArbitrationResult:
        evaluations = tuple(
            self._evaluate(
                candidate,
                resolver,
                utterance_id,
                snapshot,
                bias_vocabulary,
                endpoint_source_candidate_words,
            )
            for candidate in candidates
        )
        duplicate_program_ids = _duplicate_program_ids(evaluations)
        if duplicate_program_ids:
            selected = _best_non_actionable(evaluations)
            return ArbitrationResult(
                "program_rejected",
                "program_identity_reused",
                selected,
                evaluations,
            )

        closed_available = any(value.actionable_closed_command for value in evaluations)
        # Only generic open tails yield; malformed evidence and closed refusals
        # still participate in the existing terminal-refusal checks below.
        superseded_open_tails = {
            id(value)
            for value in evaluations
            if closed_available and _open_tail_can_yield(value)
        }
        suppressed_quality_triggers = {
            id(bias)
            for general in evaluations
            if general.actionable_control
            and general.candidate.source == "general"
            and general.classified_program is not None
            and general.classified_program.payload is not None
            for bias in evaluations
            if bias.quality_payload_required and _equivalent_explicit_payload_family(general, bias)
        }
        actionable_controls = tuple(
            value
            for value in evaluations
            if value.actionable_control
            and id(value) not in suppressed_quality_triggers | superseded_open_tails
        )
        terminal_refusals = tuple(
            value
            for value in evaluations
            if value.terminal_control_refusal
            and id(value) not in superseded_open_tails
            and not _reserved_refusal_superseded_by_exact_control(
                value,
                actionable_controls,
            )
            and not _missing_window_superseded_by_exact_control(
                value,
                actionable_controls,
            )
        )
        if terminal_refusals:
            preferred_refusal = _preferred_terminal_refusal(terminal_refusals)
            assert preferred_refusal.program_resolution is not None
            return ArbitrationResult(
                "program_rejected",
                (
                    preferred_refusal.ineligible_reason
                    or preferred_refusal.program_resolution.reason
                ),
                preferred_refusal,
                evaluations,
            )

        if len(actionable_controls) == 1:
            sole = actionable_controls[0]
            return ArbitrationResult(
                "selected",
                "closed_over_open_tail_preferred"
                if superseded_open_tails
                else _selection_reason(sole),
                sole,
                evaluations,
            )
        if len(actionable_controls) > 1:
            shapes = {value.shape for value in actionable_controls}
            if len(shapes) != 1:
                return ArbitrationResult(
                    "recognition_ambiguous",
                    "incompatible_actionable_command_families",
                    None,
                    evaluations,
                )
            shape = actionable_controls[0].shape
            assert shape is not None
            preferred = _preferred_for_shape(actionable_controls, shape)
            if preferred is None:
                return ArbitrationResult(
                    "recognition_ambiguous",
                    "no_source_policy_for_actionable_candidates",
                    None,
                    evaluations,
                )
            signatures = tuple(value.action_signature() for value in actionable_controls)
            equivalent = all(signature == signatures[0] for signature in signatures[1:])
            if any(value.program is not None for value in actionable_controls) and not equivalent:
                return ArbitrationResult(
                    "recognition_ambiguous",
                    "incompatible_actionable_programs",
                    None,
                    evaluations,
                )
            return ArbitrationResult(
                "selected",
                "equivalent_programs_deduplicated"
                if equivalent and preferred.program is not None
                else "equivalent_plans_deduplicated"
                if equivalent
                else "closed_over_open_tail_preferred"
                if superseded_open_tails
                else _selection_reason(preferred),
                preferred,
                evaluations,
                deduplicated=equivalent,
            )

        stale = tuple(
            value for value in evaluations if value.ineligible_reason == "recognition_context_stale"
        )
        if stale:
            return ArbitrationResult(
                "recognition_context_stale",
                "command_bias_window_vocabulary_changed",
                None,
                evaluations,
            )

        actionable_plain = tuple(value for value in evaluations if value.actionable_plain)
        if actionable_plain:
            general_plain = tuple(
                value for value in actionable_plain if value.candidate.source in {"general", "quality"}
            )
            if len(general_plain) != 1:
                return ArbitrationResult(
                    "recognition_ambiguous",
                    "multiple_general_plain_payloads",
                    None,
                    evaluations,
                )
            return ArbitrationResult(
                "selected",
                f"{general_plain[0].candidate.source}_plain_payload_preferred",
                general_plain[0],
                evaluations,
            )

        non_actionable = _best_non_actionable(evaluations)
        return ArbitrationResult(
            "no_action",
            "no_executable_candidate",
            non_actionable,
            evaluations,
        )

    @staticmethod
    def _evaluate(
        candidate: RecognitionCandidate,
        resolver: CommandResolver,
        utterance_id: str,
        snapshot: ContextSnapshot,
        bias_vocabulary: PreparedBiasVocabulary | None,
        endpoint_source_candidate_words: tuple[str, ...] | None,
    ) -> CandidateEvaluation:
        resolution = resolver.resolve(
            candidate.text,
            utterance_id,
            snapshot,
            defer_document_text=True,
            program_source=candidate.source,
            source_candidate_id=candidate.candidate_id,
        )
        command = resolution.command
        if command is None and resolution.matches:
            command = resolver.spec_for(resolution.matches[0].command_id)
        program_resolution = resolver.resolve_program(
            candidate,
            utterance_id,
            snapshot,
            exact_resolution=resolution,
            allow_quality_required_bias_payload=True,
        )
        classified_program = program_resolution.program
        if program_resolution.supersedes_exact:
            # The chain owns routing; the losing capture remains only in resolution evidence.
            command = None
        shape = (
            "closed"
            if program_resolution.supersedes_exact
            else "free_text"
            if command is None and resolver.is_open_tail_resolution(resolution)
            else None
            if command is None and resolution.lexical_match
            else _command_shape(command)
            if command is not None and resolution.lexical_match
            else "closed"
            if classified_program is not None
            and classified_program.has_controls
            and classified_program.payload is None
            else "free_text"
            if classified_program is not None and classified_program.payload is not None
            else None
            if command is None
            else _command_shape(command)
        )

        if classified_program is not None and classified_program.form == "plain_payload":
            if candidate.source not in {"general", "quality"}:
                return CandidateEvaluation(
                    candidate,
                    resolution,
                    command,
                    "free_text",
                    False,
                    "plain_payload_requires_general",
                    program_resolution,
                )
            if snapshot.voice_muffin.mic_state != "awake":
                return CandidateEvaluation(
                    candidate,
                    resolution,
                    command,
                    "free_text",
                    False,
                    "mic_asleep",
                    program_resolution,
                )

        if (
            snapshot.voice_muffin.mic_state == "asleep"
            and program_resolution.reserved_refusal is not None
            and not resolution.lexical_match
        ):
            # Sleep-filtered reserved commands keep their mic_asleep refusal;
            # they must not return through a discarded exact-command plan.
            return CandidateEvaluation(
                candidate,
                resolution,
                command,
                shape,
                False,
                "mic_asleep",
                program_resolution,
            )

        if (
            candidate.source == "command_bias"
            and shape == "free_text"
            and classified_program is not None
            and classified_program.payload is not None
            and classified_program.payload.text_policy == "quality_required"
        ):
            return CandidateEvaluation(
                candidate,
                resolution,
                command,
                shape,
                True,
                program_resolution=program_resolution,
            )

        if candidate.source == "command_bias" and command is not None:
            has_free_capture = any(
                slot.type in {"dictation", "open_window", "document_text"}
                for slot in command.slots.values()
            )
            if candidate.contains_unknown and has_free_capture:
                return CandidateEvaluation(
                    candidate,
                    resolution,
                    command,
                    shape,
                    False,
                    "constrained_unknown_in_free_text",
                    program_resolution,
                )
            if shape == "free_text":
                return CandidateEvaluation(
                    candidate,
                    resolution,
                    command,
                    shape,
                    False,
                    "free_text_requires_general",
                    program_resolution,
                )
            if (
                shape == "open_window"
                and candidate.bias_vocabulary_mode == "command_plus_context"
                and endpoint_source_candidate_words is not None
            ):
                vocabulary_matches = (
                    bias_vocabulary is not None
                    and candidate.bias_vocabulary_version == bias_vocabulary.version
                    and endpoint_source_candidate_words == bias_vocabulary.source_candidate_words
                )
                if not vocabulary_matches:
                    return CandidateEvaluation(
                        candidate,
                        resolution,
                        command,
                        shape,
                        False,
                        "recognition_context_stale",
                        program_resolution,
                    )

        return CandidateEvaluation(
            candidate,
            resolution,
            command,
            shape,
            True,
            program_resolution=program_resolution,
        )


def _open_tail_can_yield(evaluation: CandidateEvaluation) -> bool:
    """Demote only open-tail availability refusals, never invalid candidate evidence."""

    if not evaluation.open_tail_interpretation:
        return False
    if not evaluation.terminal_control_refusal:
        return True
    assert evaluation.program_resolution is not None
    return evaluation.program_resolution.reason in {
        "exact_single_precedence",
        "program_explicit_payload_requires_general",
    }


def _command_shape(command: CommandSpec) -> CommandShape:
    slot_types = {slot.type for slot in command.slots.values()}
    if "document_text" in slot_types or "dictation" in slot_types:
        return "free_text"
    if "open_window" in slot_types:
        return "open_window"
    return "closed"


def _preferred_for_shape(
    evaluations: tuple[CandidateEvaluation, ...],
    shape: CommandShape,
) -> CandidateEvaluation | None:
    primary: RecognitionSource = "general" if shape == "free_text" else "command_bias"
    return next(
        (value for value in evaluations if value.candidate.source == primary),
        None,
    )


def _selection_reason(
    selected: CandidateEvaluation,
) -> str:
    if selected.program_supersedes_exact:
        return "closed_over_open_tail_preferred"
    if selected.quality_payload_required:
        program = selected.classified_program
        if (
            program is not None
            and program.payload is not None
            and program.payload.owner == "directive_prefix"
        ):
            return "command_bias_directive_payload_quality_required"
        return "command_bias_free_text_quality_required"
    shape = selected.shape or "unmatched"
    primary: RecognitionSource = "general" if shape == "free_text" else "command_bias"
    suffix = "preferred" if selected.candidate.source == primary else "fallback"
    return f"{selected.candidate.source}_{shape}_{suffix}"


def _best_non_actionable(
    evaluations: tuple[CandidateEvaluation, ...],
) -> CandidateEvaluation | None:
    eligible = tuple(value for value in evaluations if value.eligible)
    matched = tuple(value for value in eligible if value.resolution.matches)
    pool = matched or eligible or evaluations
    if not pool:
        return None
    for shape in ("free_text", "open_window", "closed"):
        shaped = tuple(value for value in pool if value.shape == shape)
        if shaped:
            return _preferred_for_shape(shaped, shape) or shaped[0]
    return next(
        (value for value in pool if value.candidate.source == "general"),
        pool[0],
    )


def _duplicate_program_ids(
    evaluations: tuple[CandidateEvaluation, ...],
) -> frozenset[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for evaluation in evaluations:
        program = evaluation.classified_program
        if program is None:
            continue
        if program.program_id in seen:
            duplicates.add(program.program_id)
        seen.add(program.program_id)
    return frozenset(duplicates)


def _preferred_terminal_refusal(
    evaluations: tuple[CandidateEvaluation, ...],
) -> CandidateEvaluation:
    exact = tuple(value for value in evaluations if value.resolution.lexical_match)
    pool = exact or evaluations
    return next(
        (value for value in pool if value.candidate.source == "command_bias"),
        pool[0],
    )


def _reserved_refusal_superseded_by_exact_control(
    refusal: CandidateEvaluation,
    actionable_controls: tuple[CandidateEvaluation, ...],
) -> bool:
    program_resolution = refusal.program_resolution
    reserved_refusal = (
        None if program_resolution is None else program_resolution.reserved_refusal
    )
    if reserved_refusal is None:
        return False
    # Spell and acronym share one refusal family across recognition sources.
    return any(
        value.candidate.source != refusal.candidate.source
        and value.resolution.lexical_match
        and value.command is not None
        and (
            value.command.id == reserved_refusal.command_id
            or (
                value.command.id in RESERVED_SPELL_COMMAND_IDS
                and reserved_refusal.command_id in RESERVED_SPELL_COMMAND_IDS
            )
        )
        for value in actionable_controls
    )


def _missing_window_superseded_by_exact_control(
    refusal: CandidateEvaluation,
    actionable_controls: tuple[CandidateEvaluation, ...],
) -> bool:
    program_resolution = refusal.program_resolution
    if (
        refusal.shape != "open_window"
        or refusal.resolution.rejection_reason != "window_not_found"
        or program_resolution is None
        or program_resolution.reason != "exact_single_precedence"
        or refusal.command is None
    ):
        return False

    # An open-window slot accepts any lexical tail; a nonexistent target from
    # one lane must not veto the other lane's resolved instance of the same command.
    return any(
        value.candidate.source != refusal.candidate.source
        and value.shape == "open_window"
        and value.resolution.lexical_match
        and value.command is not None
        and value.command.id == refusal.command.id
        and value.plan is not None
        for value in actionable_controls
    )


def _equivalent_explicit_payload_family(
    general: CandidateEvaluation,
    bias: CandidateEvaluation,
) -> bool:
    left = general.classified_program
    right = bias.classified_program
    if left is None or right is None or left.payload is None or right.payload is None:
        return False
    if left.payload.owner != right.payload.owner:
        return False
    if left.open_tail_command is not None or right.open_tail_command is not None:
        if left.open_tail_command is None or right.open_tail_command is None:
            return False
        return (
            left.open_tail_command.command_id == right.open_tail_command.command_id
            and left.open_tail_command.payload_slot_name
            == right.open_tail_command.payload_slot_name
        )
    return tuple(step.command_id for step in left.closed_commands) == tuple(
        step.command_id for step in right.closed_commands
    ) and tuple(step.directive_id for step in left.directives) == tuple(
        step.directive_id for step in right.directives
    )


# Compatibility for Phase 3 callers. This arbitrator now also owns the Phase 4
# plain/directive selection boundary, so new code uses the phase-neutral name.
Phase3CandidateArbitrator = CandidateArbitrator


__all__ = [
    "ArbitrationResult",
    "ArbitrationStatus",
    "CandidateArbitrator",
    "CandidateEvaluation",
    "CommandShape",
    "Phase3CandidateArbitrator",
]
