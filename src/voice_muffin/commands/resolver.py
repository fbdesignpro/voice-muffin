# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol, TypeAlias, cast

from voice_muffin.commands.application_preferences import (
    ApplicationPreferenceSnapshot,
    ApplicationResolution,
)
from voice_muffin.commands.characters import (
    CharacterSequenceParseFailure,
    parse_character_sequence,
)
from voice_muffin.commands.conditions import evaluate_conditions
from voice_muffin.commands.matcher import CommandMatcher, normalize_utterance, rank_matches
from voice_muffin.commands.model import (
    ActionPlan,
    ActivateWindowStep,
    ClosedCommandStep,
    CommandMatch,
    CommandSpec,
    DeclaredPayload,
    DictationContinuityLease,
    KeyStep,
    ListensWhen,
    ModifierName,
    MoveCaretToTextStep,
    OpenTailCommandStep,
    ProgramExecutionIdentity,
    ResolvedTextTarget,
    ResolvedWindowTarget,
    SelectTextRangeStep,
    SetWindowStateStep,
    TokenSpan,
    UtteranceProgram,
)
from voice_muffin.commands.planner import PlanBuildError, build_plan
from voice_muffin.commands.program import (
    BoundedProgramParser,
    LexicalProgram,
    ProgramParseResult,
)
from voice_muffin.commands.reserved import (
    RESERVED_SPELL_COMMAND_IDS,
    reserved_spell_prefix,
)
from voice_muffin.commands.slots import (
    REJECTION_DETAILS_MAX_CHARS as REJECTION_DETAILS_MAX_CHARS,  # noqa: PLC0414
)
from voice_muffin.commands.slots import (
    REJECTION_DETAILS_TRUNCATION_SUFFIX as REJECTION_DETAILS_TRUNCATION_SUFFIX,  # noqa: PLC0414
)
from voice_muffin.commands.slots import (
    ContextSlotResolution,
    ContextSlotResolver,
    SlotResolutionFailure,
    TextSlotResolver,
    WindowSlotResolver,
    adjudicate_text_target_evidence,
    bound_rejection_details,
    resolve_context_slot,
    resolve_continuity_text_target,
)
from voice_muffin.commands.text_target_diagnostics import (
    TextSearchStatus,
    TextTargetDiagnostics,
    capture_text_target_diagnostics,
)
from voice_muffin.context.model import CapabilityReport, ContextSnapshot
from voice_muffin.directives.catalog import (
    DirectiveCatalog,
    load_default_directive_catalog,
)
from voice_muffin.directives.matcher import (
    DirectiveMatcher,
    validate_directive_command_collisions,
)
from voice_muffin.directives.model import (
    DirectiveSpec,
    DirectiveStep,
)
from voice_muffin.phonetics.pronunciation import PronunciationService
from voice_muffin.recognition.model import (
    RecognitionCandidate,
    RecognitionSource,
    candidate_id,
    is_canonical_recognition_text,
)


class LegacyContextSlotResolver(Protocol):
    def __call__(
        self,
        match: CommandMatch,
        command: CommandSpec,
        snapshot: ContextSnapshot | None,
    ) -> CommandMatch | SlotResolutionFailure: ...


@dataclass(frozen=True)
class TextResolution:
    matches: tuple[CommandMatch, ...]
    plan: ActionPlan | None
    command: CommandSpec | None = None
    rejection_reason: str | None = None
    filtered_command_ids: tuple[str, ...] = ()
    rejection_details: str = ""
    lexical_match: bool = False
    target_resolution_deferred: bool = False
    rejected_slot_name: str | None = None
    rejected_slot_value: str | None = None
    text_target_diagnostics: TextTargetDiagnostics | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "rejection_details",
            bound_rejection_details(self.rejection_details),
        )

    def __iter__(self) -> Iterator[object]:
        yield self.matches
        yield self.plan


ReservedSpellDetailCode: TypeAlias = Literal[
    "missing_characters",
    "unknown_item",
    "unknown_token",
    "dangling_modifier",
    "repeated_modifier",
    "ambiguous_item",
    "item_bound",
    "token_bound",
    "output_bound",
    "plan_unavailable",
]
PROGRAM_FATAL_REASONS = frozenset(
    {
        "program_ambiguous",
        "program_max_steps_exceeded",
        "program_segmentation_budget_exhausted",
        "program_state_budget_exhausted",
        "program_work_budget_exhausted",
        "program_candidate_token_mismatch",
        "program_step_ineligible",
        "program_step_not_sequence_safe",
        "directive_ambiguous",
        "directive_max_steps_exceeded",
        "spell_malformed",
    }
)
PROGRAM_TERMINAL_CONTROL_REFUSAL_REASONS = frozenset(
    {
        "exact_single_precedence",
        "program_candidate_token_mismatch",
        "program_step_ineligible",
        "program_step_not_sequence_safe",
        "program_constrained_unknown",
        "program_explicit_payload_requires_general",
        "program_ambiguous",
        "program_max_steps_exceeded",
        "program_segmentation_budget_exhausted",
        "program_state_budget_exhausted",
        "program_work_budget_exhausted",
        "directive_ambiguous",
        "directive_max_steps_exceeded",
        "spell_malformed",
    }
)
PROGRAM_REFUSAL_REASONS = (
    PROGRAM_FATAL_REASONS | PROGRAM_TERMINAL_CONTROL_REFUSAL_REASONS
)


@dataclass(frozen=True)
class ReservedCommandRefusal:
    identity: ProgramExecutionIdentity
    command_id: str
    reason: str
    detail_code: ReservedSpellDetailCode
    token_count: int
    item_count: int
    output_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError("reserved command refusal identity is invalid")
        if (
            self.command_id not in RESERVED_SPELL_COMMAND_IDS
            or self.reason != "spell_malformed"
        ):
            raise ValueError("reserved command refusal is not the spell contract")
        if self.detail_code not in {
            "missing_characters",
            "unknown_item",
            "unknown_token",
            "dangling_modifier",
            "repeated_modifier",
            "ambiguous_item",
            "item_bound",
            "token_bound",
            "output_bound",
            "plan_unavailable",
        }:
            raise ValueError("reserved spell refusal detail code is invalid")
        for name in ("token_count", "item_count", "output_count"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"reserved spell refusal {name} must be non-negative")


@dataclass(frozen=True)
class ProgramResolution:
    program: UtteranceProgram | None
    reason: str
    parse: ProgramParseResult
    resolved_programs: int = 0
    equivalence_classes: int = 0
    rejection_details: str = ""
    mixed_text_consumer_required: bool = False
    mixed_text_consumer_available: bool = False
    reserved_refusal: ReservedCommandRefusal | None = None
    supersedes_exact: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.supersedes_exact, bool):
            raise TypeError("supersedes_exact must be a boolean")
        if (
            self.supersedes_exact
            and self.program is not None
            and self.program.form != "closed_commands"
        ):
            raise ValueError("only closed-command programs may supersede an exact match")
        object.__setattr__(
            self,
            "rejection_details",
            bound_rejection_details(self.rejection_details),
        )
        if self.program is not None:
            object.__setattr__(
                self,
                "mixed_text_consumer_required",
                self.program.requires_mixed_text_consumer,
            )
        if self.reserved_refusal is not None and (
            self.program is not None or self.reason != "spell_malformed"
        ):
            raise ValueError("reserved refusal requires a terminal program rejection")
        if self.mixed_text_consumer_available and not self.mixed_text_consumer_required:
            raise ValueError("a mixed-text consumer cannot be available when none is required")

    @property
    def directive_consumer_required(self) -> bool:
        """Deprecated M14 compatibility alias."""

        return self.program is not None and self.program.requires_directive_consumer

    @property
    def directive_consumer_available(self) -> bool:
        """Deprecated M14 compatibility alias."""

        return self.directive_consumer_required and self.mixed_text_consumer_available

    @property
    def fatal(self) -> bool:
        return self.reason in PROGRAM_FATAL_REASONS

    @property
    def terminal_control_refusal(self) -> bool:
        """Whether a complete control-shaped candidate failed closed."""

        return self.reason in PROGRAM_TERMINAL_CONTROL_REFUSAL_REASONS


class CommandResolver:
    def __init__(
        self,
        specs: Iterable[CommandSpec],
        auto_release_modifiers: Sequence[ModifierName] = ("shift", "ctrl"),
        capabilities: CapabilityReport | None = None,
        context_slot_resolver: ContextSlotResolver | LegacyContextSlotResolver | None = None,
        *,
        program_max_steps: int = 8,
        program_max_segmentations: int = 64,
        directive_specs: Iterable[DirectiveSpec] | None = None,
        directive_catalog: DirectiveCatalog | None = None,
        directive_max_steps: int = 4,
        target_context_chars: int = 32,
        configuration_generation: str = "standalone",
        pronunciation_service: PronunciationService | None = None,
        reserved_spell_ids: frozenset[str] = RESERVED_SPELL_COMMAND_IDS,
    ) -> None:
        self.specs = tuple(specs)
        # The spelling commands enabled in the whole effective catalog. Passed in,
        # not derived from `specs`: a resolver for one microphone state or one
        # overlay sees only some commands but must still keep their words.
        self.reserved_spell_ids = frozenset(reserved_spell_ids)
        if directive_specs is not None and directive_catalog is not None:
            raise ValueError(
                "CommandResolver accepts either a directive catalog or a recognition-only test view"
            )
        self.directive_catalog = (
            directive_catalog
            if directive_catalog is not None
            else None
            if directive_specs is not None
            else load_default_directive_catalog()
        )
        self.directive_specs = (
            tuple(directive_specs)
            if directive_specs is not None
            else self.directive_catalog.recognition_specs
            if self.directive_catalog is not None
            else ()
        )
        self.directive_homophones = (
            () if self.directive_catalog is None else self.directive_catalog.homophones
        )
        validate_directive_command_collisions(
            self.directive_specs,
            self.specs,
            homophones=self.directive_homophones,
        )
        self.auto_release_modifiers = tuple(auto_release_modifiers)
        self.capabilities = capabilities or CapabilityReport()
        self.application_preferences = ApplicationPreferenceSnapshot()
        self.application_resolution_observer: Callable[[ApplicationResolution, ContextSnapshot], None] | None = None
        self.context_slot_resolver = context_slot_resolver
        self.target_context_chars = target_context_chars
        self.pronunciation_service = pronunciation_service
        if not isinstance(configuration_generation, str) or not configuration_generation:
            raise ValueError("configuration_generation must not be empty")
        self.configuration_generation = configuration_generation
        self._text_slot_resolver = TextSlotResolver(target_context_chars)
        self._spec_by_id = {spec.id: spec for spec in self.specs}
        self._matcher = CommandMatcher(self.specs)
        self._program_max_steps = program_max_steps
        self._program_max_segmentations = program_max_segmentations
        self._directive_max_steps = directive_max_steps
        self._directive_matcher = DirectiveMatcher(
            self.directive_specs,
            homophones=self.directive_homophones,
            max_directives=directive_max_steps,
        )
        self._program_parser = BoundedProgramParser(
            self._matcher,
            max_steps=program_max_steps,
            max_segmentations=program_max_segmentations,
        )

    def for_listens_when(self, allowed: set[ListensWhen]) -> CommandResolver:
        resolver = CommandResolver(
            (spec for spec in self.specs if spec.listens_when in allowed),
            self.auto_release_modifiers,
            self.capabilities,
            self.context_slot_resolver,
            program_max_steps=self._program_max_steps,
            program_max_segmentations=self._program_max_segmentations,
            directive_specs=(self.directive_specs if self.directive_catalog is None else None),
            directive_catalog=self.directive_catalog,
            directive_max_steps=self._directive_max_steps,
            target_context_chars=self.target_context_chars,
            configuration_generation=self.configuration_generation,
            pronunciation_service=self.pronunciation_service,
            reserved_spell_ids=self.reserved_spell_ids,
        )
        resolver.application_preferences = self.application_preferences
        resolver.application_resolution_observer = self.application_resolution_observer
        return resolver

    def resolve(
        self,
        text: str,
        utterance_id: str,
        snapshot: ContextSnapshot | None = None,
        *,
        defer_document_text: bool = False,
        program_source: RecognitionSource = "general",
        source_candidate_id: str | None = None,
    ) -> TextResolution:
        raw_matches = tuple(self._matcher.match(text))
        return self._resolve_matches(
            raw_matches,
            utterance_id,
            snapshot,
            defer_document_text=defer_document_text,
            program_source=program_source,
            source_candidate_id=source_candidate_id,
        )

    def resolve_program(
        self,
        candidate: RecognitionCandidate,
        utterance_id: str,
        snapshot: ContextSnapshot,
        *,
        exact_resolution: TextResolution | None = None,
        allow_quality_required_bias_payload: bool = False,
    ) -> ProgramResolution:
        """Classify one source candidate into the bounded D4a grammar."""

        exact = exact_resolution or self.resolve(
            candidate.text,
            utterance_id,
            snapshot,
            defer_document_text=True,
            program_source=candidate.source,
            source_candidate_id=(
                candidate.candidate_id or candidate_id(utterance_id, candidate.source)
            ),
        )
        text_tokens = normalize_utterance(candidate.text)
        candidate_tokens = normalize_utterance(candidate.tokens)
        if text_tokens != candidate_tokens:
            return ProgramResolution(
                None,
                "program_candidate_token_mismatch",
                ProgramParseResult((), "program_candidate_token_mismatch", 0, 0, 0, 0),
                rejection_details="candidate text and token provenance differ",
            )
        if not candidate_tokens:
            return ProgramResolution(
                None,
                "program_empty",
                ProgramParseResult((), "program_empty", 0, 0, 0, 0),
            )

        endpoint_context_id = snapshot.snapshot_id or f"{utterance_id}:endpoint"
        reserved_spell = reserved_spell_prefix(candidate_tokens, self.reserved_spell_ids)
        if reserved_spell is not None and not (
            exact.lexical_match
            and exact.matches
            and exact.matches[0].command_id == reserved_spell[0]
            and exact.plan is not None
        ):
            return self._reserved_spell_refusal(
                candidate,
                candidate_tokens,
                utterance_id,
                snapshot,
                endpoint_context_id,
                command_id=reserved_spell[0],
                prefix_token_count=reserved_spell[1],
            )
        if self.is_open_tail_resolution(exact):
            # A generic text capture must not hide a complete closed chain,
            # even when the capture itself lacks context or platform support.
            parsed_closed = self._program_parser.parse(candidate_tokens)
            closed = self._resolve_closed_parse(
                parsed_closed,
                candidate,
                candidate_tokens,
                utterance_id,
                snapshot,
                endpoint_context_id,
            )
            if closed is not None:
                if candidate.source == "command_bias" and (
                    candidate.contains_unknown or "[unk]" in candidate_tokens
                ):
                    return ProgramResolution(
                        None,
                        "program_constrained_unknown",
                        parsed_closed,
                        supersedes_exact=True,
                    )
                return replace(
                    closed,
                    reason=(
                        "closed_over_open_tail_preferred"
                        if closed.program is not None
                        else closed.reason
                    ),
                    supersedes_exact=True,
                )
        if exact.lexical_match:
            if not exact.matches:
                return ProgramResolution(
                    None,
                    "exact_single_precedence",
                    ProgramParseResult((), "exact_single_precedence", 0, 0, 0, 0),
                    rejection_details=(
                        exact.rejection_details
                        or exact.rejection_reason
                        or "exact command was not eligible"
                    ),
                )
            command = exact.command or self.spec_for(exact.matches[0].command_id)
            if (
                any(slot.type == "document_text" for slot in command.slots.values())
                and candidate.source not in {"general", "quality"}
                and not (allow_quality_required_bias_payload and candidate.source == "command_bias")
            ):
                return ProgramResolution(
                    None,
                    "program_explicit_payload_requires_general",
                    ProgramParseResult(
                        (),
                        "program_explicit_payload_requires_general",
                        0,
                        0,
                        0,
                        0,
                    ),
                    rejection_details=(
                        "document_text payloads require one complete general candidate"
                    ),
                )
            if exact.plan is None and not exact.target_resolution_deferred:
                return ProgramResolution(
                    None,
                    "exact_single_precedence",
                    ProgramParseResult((), "exact_single_precedence", 0, 0, 0, 0),
                    rejection_details=(
                        exact.rejection_details
                        or exact.rejection_reason
                        or "exact command was not eligible"
                    ),
                )
            if not any(
                slot.type in {"dictation", "document_text"} for slot in command.slots.values()
            ):
                return ProgramResolution(
                    None,
                    "exact_single_precedence",
                    ProgramParseResult((), "exact_single_precedence", 0, 0, 0, 0),
                )
            program = self._exact_program(
                candidate,
                candidate_tokens,
                utterance_id,
                snapshot,
                endpoint_context_id,
                exact,
                command,
                quality_required=(
                    candidate.source == "command_bias" and allow_quality_required_bias_payload
                ),
            )
            if program is None:
                return ProgramResolution(
                    None,
                    "program_candidate_token_mismatch",
                    ProgramParseResult((), "program_candidate_token_mismatch", 0, 0, 0, 0),
                    rejection_details="open-tail slot tokens do not align with candidate",
                )
            assert program.payload is not None
            if not _unknowns_are_confined_to_payload(
                candidate,
                candidate_tokens,
                program.payload.token_span.start,
            ):
                return ProgramResolution(
                    None,
                    "program_constrained_unknown",
                    ProgramParseResult((), "program_constrained_unknown", 0, 0, 0, 0),
                    rejection_details=(
                        "command-bias unknown tokens must be confined to the terminal payload"
                    ),
                )
            return ProgramResolution(
                program,
                "exact_single_selected",
                ProgramParseResult((), "exact_single_selected", 1, 0, 0, 0, 1),
                resolved_programs=1,
                equivalence_classes=1,
            )

        if (
            candidate.source == "command_bias"
            and candidate.contains_unknown
            and "[unk]" not in candidate_tokens
        ):
            return ProgramResolution(
                None,
                "program_constrained_unknown",
                ProgramParseResult((), "program_constrained_unknown", 0, 0, 0, 0),
            )

        parsed = self._program_parser.parse(candidate_tokens)
        closed = self._resolve_closed_parse(
            parsed,
            candidate,
            candidate_tokens,
            utterance_id,
            snapshot,
            endpoint_context_id,
        )
        if closed is not None:
            return closed

        directive_boundaries = tuple(
            boundary
            for boundary in range(len(candidate_tokens))
            if self._directive_matcher.starts_at(candidate_tokens, boundary)
        )
        prefix_parse = self._program_parser.parse_prefixes(
            candidate_tokens,
            (boundary for boundary in directive_boundaries if boundary > 0),
        )
        if prefix_parse.reason in {
            "program_max_steps_exceeded",
            "program_segmentation_budget_exhausted",
            "program_state_budget_exhausted",
            "program_work_budget_exhausted",
        }:
            return ProgramResolution(None, prefix_parse.reason, prefix_parse)

        prefix_paths: list[tuple[LexicalProgram | None, int]] = []
        if 0 in directive_boundaries:
            prefix_paths.append((None, 0))
        prefix_paths.extend(
            (lexical, lexical.steps[-1].token_span.end) for lexical in prefix_parse.programs
        )

        directive_programs: list[UtteranceProgram] = []
        directive_rejections: list[tuple[str, str]] = []
        for prefix_lexical, boundary in prefix_paths:
            if prefix_lexical is None:
                commands: tuple[ClosedCommandStep, ...] = ()
            else:
                commands, rejection = self._resolve_closed_path(
                    prefix_lexical,
                    utterance_id,
                    snapshot,
                    endpoint_context_id,
                    program_source=candidate.source,
                    source_candidate_id=(
                        candidate.candidate_id or candidate_id(utterance_id, candidate.source)
                    ),
                )
                if rejection is not None:
                    directive_rejections.append(rejection)
                    continue

            chain = self._directive_matcher.match_chain(
                candidate_tokens,
                boundary,
                first_step_index=len(commands),
            )
            if chain.reason in {"directive_ambiguous", "directive_max_steps_exceeded"}:
                return ProgramResolution(
                    None,
                    chain.reason,
                    prefix_parse,
                    rejection_details=(f"directive chain at token {boundary}: {chain.reason}"),
                )
            if not chain.matched:
                continue
            if len(commands) + len(chain.steps) > self._program_max_steps:
                return ProgramResolution(
                    None,
                    "program_max_steps_exceeded",
                    prefix_parse,
                    rejection_details="combined command/directive controls exceed the bound",
                )
            payload = None
            if chain.end < len(candidate_tokens):
                quality_required = (
                    candidate.source == "command_bias" and allow_quality_required_bias_payload
                )
                if candidate.source not in {"general", "quality"} and not quality_required:
                    directive_rejections.append(
                        (
                            "program_explicit_payload_requires_general",
                            "directive payloads require one complete general candidate",
                        )
                    )
                    continue
                # The matched chain fixes this boundary; final quality text owns
                # any inline-directive reading in a constrained bias tail.
                payload = DeclaredPayload(
                    owner="directive_prefix",
                    slot_name=None,
                    token_span=TokenSpan(chain.end, len(candidate_tokens)),
                    fallback_text=_canonical_candidate_suffix(candidate, chain.end),
                    text_policy=(
                        "quality_required" if quality_required else "general_fallback_allowed"
                    ),
                    boundary_status="not_computed",
                )
                if not _unknowns_are_confined_to_payload(
                    candidate,
                    candidate_tokens,
                    payload.token_span.start,
                ):
                    directive_rejections.append(
                        (
                            "program_constrained_unknown",
                            (
                                "command-bias unknown tokens must be confined to the "
                                "terminal payload"
                            ),
                        )
                    )
                    continue

            directive_programs.append(
                self._make_program(
                    candidate,
                    candidate_tokens,
                    utterance_id,
                    snapshot,
                    endpoint_context_id,
                    closed_commands=commands,
                    directives=chain.steps,
                    payload=payload,
                )
            )

        if directive_programs:
            diagnostic_parse = (
                prefix_parse
                if prefix_parse.programs
                else ProgramParseResult(
                    (),
                    "directive_chain_complete",
                    len(directive_programs),
                    0,
                    len(directive_programs),
                    0,
                    min(program.control_count for program in directive_programs),
                )
            )
            return self._select_program(
                directive_programs,
                diagnostic_parse,
                "directive_program_selected",
            )

        # Whole-utterance HQ may settle a formatting dispute as ordinary dictation.
        if candidate.source in {"general", "quality"}:
            plain = self._make_program(
                candidate,
                candidate_tokens,
                utterance_id,
                snapshot,
                endpoint_context_id,
                payload=DeclaredPayload(
                    owner="plain",
                    slot_name=None,
                    token_span=TokenSpan(0, len(candidate_tokens)),
                    fallback_text=candidate.text,
                    boundary_status="not_computed",
                ),
            )
            return ProgramResolution(
                plain,
                "plain_payload_selected",
                parsed,
                resolved_programs=1,
                equivalence_classes=1,
            )

        if directive_rejections:
            reason, details = _preferred_program_rejection(directive_rejections)
            return ProgramResolution(
                None,
                reason,
                prefix_parse,
                rejection_details=details,
            )
        return ProgramResolution(None, parsed.reason, parsed)

    def is_open_tail_resolution(self, resolution: TextResolution) -> bool:
        """Classify preliminary captures without losing condition-filtered evidence."""

        if not resolution.lexical_match:
            return False
        commands: tuple[CommandSpec, ...]
        if resolution.command is not None:
            commands = (resolution.command,)
        elif resolution.matches:
            commands = (self.spec_for(resolution.matches[0].command_id),)
        else:
            commands = tuple(self.spec_for(value) for value in resolution.filtered_command_ids)
        return bool(commands) and all(
            any(slot.type in {"dictation", "document_text"} for slot in command.slots.values())
            for command in commands
        )

    def _resolve_closed_parse(
        self,
        parsed: ProgramParseResult,
        candidate: RecognitionCandidate,
        candidate_tokens: tuple[str, ...],
        utterance_id: str,
        snapshot: ContextSnapshot,
        endpoint_context_id: str,
    ) -> ProgramResolution | None:
        if parsed.programs:
            closed_programs: list[UtteranceProgram] = []
            rejections: list[tuple[str, str]] = []
            for lexical in parsed.programs:
                steps, rejection = self._resolve_closed_path(
                    lexical,
                    utterance_id,
                    snapshot,
                    endpoint_context_id,
                    program_source=candidate.source,
                    source_candidate_id=(
                        candidate.candidate_id or candidate_id(utterance_id, candidate.source)
                    ),
                )
                if rejection is not None:
                    rejections.append(rejection)
                    continue
                closed_programs.append(
                    self._make_program(
                        candidate,
                        candidate_tokens,
                        utterance_id,
                        snapshot,
                        endpoint_context_id,
                        closed_commands=steps,
                    )
                )
            if not closed_programs:
                reason, details = _preferred_program_rejection(rejections)
                return ProgramResolution(
                    None,
                    reason,
                    parsed,
                    rejection_details=details,
                )
            return self._select_program(closed_programs, parsed, "program_selected")

        if parsed.reason in {
            "program_max_steps_exceeded",
            "program_segmentation_budget_exhausted",
            "program_state_budget_exhausted",
            "program_work_budget_exhausted",
        }:
            return ProgramResolution(None, parsed.reason, parsed)
        return None

    def _reserved_spell_refusal(
        self,
        candidate: RecognitionCandidate,
        candidate_tokens: tuple[str, ...],
        utterance_id: str,
        snapshot: ContextSnapshot,
        endpoint_context_id: str,
        *,
        command_id: str,
        prefix_token_count: int,
    ) -> ProgramResolution:
        parsed = parse_character_sequence(candidate_tokens[prefix_token_count:], max_items=64)
        detail_code: ReservedSpellDetailCode
        if isinstance(parsed, CharacterSequenceParseFailure):
            detail_code = parsed.code
            token_count = parsed.token_count
            item_count = parsed.item_count
            output_count = parsed.output_count
        else:
            # The sequence itself is valid, so the closed command could not be
            # planned. Report that categorically instead of impersonating a
            # vocabulary failure the speaker did not make.
            detail_code = "plan_unavailable"
            token_count = len(candidate_tokens) - prefix_token_count
            item_count = len(parsed.items)
            output_count = len(parsed.characters)
        selected_candidate_id = candidate.candidate_id or candidate_id(
            utterance_id, candidate.source
        )
        identity = ProgramExecutionIdentity(
            utterance_id=utterance_id,
            program_id=(
                f"{utterance_id}:program:{candidate.source}:{selected_candidate_id}:closed"
            ),
            candidate_id=selected_candidate_id,
            program_source=candidate.source,
            endpoint_context_id=endpoint_context_id,
            endpoint_generation=snapshot.environment_generation,
        )
        refusal = ReservedCommandRefusal(
            identity=identity,
            command_id=command_id,
            reason="spell_malformed",
            detail_code=detail_code,
            token_count=token_count,
            item_count=item_count,
            output_count=output_count,
        )
        parse = ProgramParseResult(
            (),
            "spell_malformed",
            0,
            0,
            0,
            0,
        )
        return ProgramResolution(
            None,
            "spell_malformed",
            parse,
            rejection_details=(
                f"{detail_code}; token_count={token_count}; "
                f"item_count={item_count}; "
                f"output_count={output_count}"
            ),
            reserved_refusal=refusal,
        )

    def _exact_program(
        self,
        candidate: RecognitionCandidate,
        candidate_tokens: tuple[str, ...],
        utterance_id: str,
        snapshot: ContextSnapshot,
        endpoint_context_id: str,
        resolution: TextResolution,
        command: CommandSpec,
        *,
        quality_required: bool,
    ) -> UtteranceProgram | None:
        top_match = resolution.matches[0]
        free_slots = tuple(
            name
            for name, slot in command.slots.items()
            if slot.type in {"dictation", "document_text"}
        )
        if len(free_slots) != 1:
            return None

        slot_name = free_slots[0]
        raw_payload = top_match.slot_values.get(slot_name)
        if not isinstance(raw_payload, tuple) or not raw_payload:
            return None
        normalized_payload = normalize_utterance(cast(Sequence[str], raw_payload))
        prefix_end = len(candidate_tokens) - len(normalized_payload)
        if prefix_end <= 0 or candidate_tokens[prefix_end:] != normalized_payload:
            return None
        payload = DeclaredPayload(
            owner="open_tail_command",
            slot_name=slot_name,
            token_span=TokenSpan(prefix_end, len(candidate_tokens)),
            fallback_text=_canonical_candidate_suffix(candidate, prefix_end),
            text_policy=("quality_required" if quality_required else "general_fallback_allowed"),
            boundary_status="not_computed",
        )
        return self._make_program(
            candidate,
            candidate_tokens,
            utterance_id,
            snapshot,
            endpoint_context_id,
            open_tail_command=OpenTailCommandStep(
                index=0,
                token_span=TokenSpan(0, prefix_end),
                command_id=top_match.command_id,
                payload_slot_name=slot_name,
                slot_values=top_match.slot_values,
                action_plan=resolution.plan,
                risk=command.risk,
                repairs=top_match.repairs,
            ),
            payload=payload,
        )

    def bind_open_tail_payload(
        self,
        resolution: TextResolution,
        program_resolution: ProgramResolution,
        payload_text: str,
        snapshot: ContextSnapshot | None = None,
        *,
        payload_from_quality: bool = False,
        continuity_lease: DictationContinuityLease | None = None,
        continuity_unavailable_reason: str | None = None,
    ) -> tuple[TextResolution, ProgramResolution]:
        """Resolve and build only the final payload after routing is frozen."""

        if not is_canonical_recognition_text(payload_text):
            raise ValueError("selected open-tail payload text must be nonempty and canonical")
        program = program_resolution.program
        if program is None or program.open_tail_command is None or program.payload is None:
            raise ValueError("program resolution is not an open-tail payload program")
        if program.payload.owner != "open_tail_command":
            raise ValueError("program payload is not owned by an open-tail command")
        if not resolution.matches:
            raise ValueError("open-tail resolution has no selected command match")

        step = program.open_tail_command
        selected_match = resolution.matches[0]
        if selected_match.command_id != step.command_id:
            raise ValueError("open-tail command identity changed after routing")
        command = resolution.command or self.spec_for(step.command_id)
        slot_name = step.payload_slot_name
        if program.payload.slot_name != slot_name:
            raise ValueError("open-tail payload slot provenance is inconsistent")
        if program.source == "command_bias" and not payload_from_quality:
            raise ValueError("command-bias open-tail programs require a quality-recognized payload")

        payload_tokens = tuple(payload_text.split(" "))
        slot_values = dict(selected_match.slot_values)
        slot_values[slot_name] = payload_tokens
        selected_match = replace(selected_match, slot_values=slot_values)
        slot = command.slots[slot_name]
        target_diagnostics: TextTargetDiagnostics | None = None
        if slot.type == "document_text":
            if program.source not in {"general", "command_bias", "quality"}:
                raise ValueError("document_text payloads require unconstrained payload recognition")
            semantic_step = _semantic_step(command)
            if not isinstance(
                semantic_step,
                SelectTextRangeStep | MoveCaretToTextStep,
            ):
                raise ValueError("document_text payload has no semantic text action")
            resolved, target_diagnostics = self._resolve_context_slots(
                selected_match,
                command,
                snapshot,
                semantic_step,
            )
            fallback_tokens = _quality_leading_to_fallback_tokens(
                payload_tokens,
                program.payload.fallback_text,
            )
            if (
                payload_from_quality
                and isinstance(resolved, SlotResolutionFailure)
                and resolved.reason == "text_not_found"
                and fallback_tokens is not None
            ):
                # Whisper can invent "to" at the clipped payload boundary. Only
                # trust its removal when fast recognition independently supplies
                # the otherwise identical target and that target matches context.
                fallback_values = dict(selected_match.slot_values)
                fallback_values[slot_name] = fallback_tokens
                fallback_match = replace(selected_match, slot_values=fallback_values)
                fallback_resolved, fallback_diagnostics = self._resolve_context_slots(
                    fallback_match,
                    command,
                    snapshot,
                    semantic_step,
                )
                if not isinstance(fallback_resolved, SlotResolutionFailure):
                    resolved = fallback_resolved
                    target_diagnostics = fallback_diagnostics
                    if target_diagnostics is not None:
                        target_diagnostics = replace(
                            target_diagnostics,
                            detail_code="matched_after_quality_leading_to_repair",
                            details=(
                                "the exact high-accuracy target was absent; the "
                                "otherwise identical fast target matched after "
                                "removing one leading 'to'"
                            ),
                        )
            if (
                isinstance(resolved, SlotResolutionFailure)
                and isinstance(semantic_step, SelectTextRangeStep)
                and snapshot is not None
            ):
                tokens = _context_tokens(slot_values.get(slot_name))
                if tokens is None:
                    raise AssertionError("bound document-text payload lost its tokens")
                adjudication = adjudicate_text_target_evidence(
                    tokens,
                    snapshot,
                    resolved,
                    continuity_tail=(
                        None
                        if continuity_lease is None
                        else continuity_lease.retained_tail
                    ),
                )
                if adjudication.evidence == "definitive_miss":
                    resolved = SlotResolutionFailure(
                        "continuity_complete_miss",
                        "evidence=definitive_miss decision=reject "
                        f"overlap_status={adjudication.overlap_status}; "
                        f"{adjudication.details}",
                    )
                elif adjudication.evidence == "contradiction":
                    resolved = SlotResolutionFailure(
                        "continuity_overlap_contradiction",
                        "evidence=contradiction decision=reject "
                        f"overlap_status={adjudication.overlap_status}; "
                        f"{adjudication.details}",
                    )
                elif continuity_lease is not None:
                    continuity_target = resolve_continuity_text_target(
                        tokens,
                        snapshot,
                        continuity_lease,
                        adjudication,
                        target_context_chars=self.target_context_chars,
                    )
                    if isinstance(continuity_target, SlotResolutionFailure):
                        resolved = replace(
                            continuity_target,
                            details=(
                                f"evidence={adjudication.evidence} decision=continuity "
                                f"overlap_status={adjudication.overlap_status}; "
                                f"{continuity_target.details}"
                            ),
                        )
                    else:
                        continuity_values = dict(selected_match.slot_values)
                        continuity_values[slot_name] = continuity_target
                        resolved = replace(
                            selected_match,
                            slot_values=continuity_values,
                        )
                        if target_diagnostics is not None:
                            target_diagnostics = replace(
                                target_diagnostics, search_status="matched",
                                detail_code="matched_continuity",
                                target_source=continuity_target.source,
                                target_start=continuity_target.start_offset,
                                target_end=continuity_target.end_offset,
                            )
                elif continuity_unavailable_reason:
                    resolved = SlotResolutionFailure(
                        continuity_unavailable_reason,
                        f"evidence={adjudication.evidence} decision=reject "
                        f"overlap_status={adjudication.overlap_status}; "
                        "continuity prerequisites are unavailable",
                    )
            if isinstance(resolved, SlotResolutionFailure):
                resolved, target_diagnostics = self._phonetic_fallback(
                    selected_match, snapshot, semantic_step, resolved, target_diagnostics,
                )
            if isinstance(resolved, SlotResolutionFailure):
                updated_step = replace(
                    step,
                    slot_values=slot_values,
                    action_plan=None,
                )
                updated_program = replace(program, open_tail_command=updated_step)
                return (
                    replace(
                        resolution,
                        matches=(selected_match, *resolution.matches[1:]),
                        plan=None,
                        rejection_reason=resolved.reason,
                        rejection_details=resolved.details,
                        target_resolution_deferred=False,
                        rejected_slot_name=resolved.slot_name,
                        rejected_slot_value=resolved.attempted_value,
                        text_target_diagnostics=target_diagnostics,
                    ),
                    replace(
                        program_resolution,
                        program=updated_program,
                        rejection_details=resolved.details,
                    ),
                )
            selected_match = resolved

        plan = build_plan(
            selected_match,
            command,
            program.utterance_id,
            auto_release_modifiers=self.auto_release_modifiers,
        )
        if slot.type == "document_text":
            active = None if snapshot is None else snapshot.windows.active_info()
            if active is None:
                raise AssertionError("resolved text target lost its reliable active window")
            assert snapshot is not None
            plan = replace(
                plan,
                preconditions=replace(
                    plan.preconditions,
                    expected_active_window=active.ref,
                ),
                endpoint_context_id=(snapshot.snapshot_id or f"{program.utterance_id}:endpoint"),
                endpoint_generation=snapshot.environment_generation,
            )
        else:
            original_plan = resolution.plan
            if original_plan is None:
                raise ValueError("open-tail resolution has no selected executable plan")
            plan = replace(
                plan,
                preconditions=original_plan.preconditions,
                endpoint_context_id=original_plan.endpoint_context_id,
                endpoint_generation=original_plan.endpoint_generation,
            )
        updated_resolution = replace(
            resolution,
            matches=(selected_match, *resolution.matches[1:]),
            plan=plan,
            rejection_reason=None,
            rejection_details="",
            target_resolution_deferred=False,
            text_target_diagnostics=target_diagnostics,
        )
        updated_step = replace(
            step,
            slot_values=selected_match.slot_values,
            action_plan=plan,
        )
        updated_program = replace(program, open_tail_command=updated_step)
        return updated_resolution, replace(
            program_resolution,
            program=updated_program,
        )

    def _resolve_closed_path(
        self,
        lexical: LexicalProgram,
        utterance_id: str,
        snapshot: ContextSnapshot,
        endpoint_context_id: str,
        *,
        program_source: RecognitionSource,
        source_candidate_id: str,
    ) -> tuple[tuple[ClosedCommandStep, ...], tuple[str, str] | None]:
        steps: list[ClosedCommandStep] = []
        for index, lexical_step in enumerate(lexical.steps):
            resolution = self._resolve_matches(
                lexical_step.matches,
                utterance_id,
                snapshot,
                endpoint_context_id=endpoint_context_id,
                program_source=program_source,
                source_candidate_id=source_candidate_id,
            )
            if not resolution.matches or resolution.plan is None:
                reason = resolution.rejection_reason or "rejected"
                details = resolution.rejection_details or reason
                return (), ("program_step_ineligible", f"step {index}: {details}")

            command = resolution.command or self.spec_for(resolution.matches[0].command_id)
            safety_reason = _sequence_safety_rejection(command)
            if safety_reason is not None:
                return (), (
                    "program_step_not_sequence_safe",
                    f"step {index}: {safety_reason}",
                )

            top_match = resolution.matches[0]
            steps.append(
                ClosedCommandStep(
                    index=index,
                    token_span=lexical_step.token_span,
                    command_id=top_match.command_id,
                    slot_values=top_match.slot_values,
                    action_plan=resolution.plan,
                    risk=command.risk,
                    repairs=top_match.repairs,
                )
            )
        return tuple(steps), None

    @staticmethod
    def _make_program(
        candidate: RecognitionCandidate,
        candidate_tokens: tuple[str, ...],
        utterance_id: str,
        snapshot: ContextSnapshot,
        endpoint_context_id: str,
        *,
        closed_commands: tuple[ClosedCommandStep, ...] = (),
        open_tail_command: OpenTailCommandStep | None = None,
        directives: tuple[DirectiveStep, ...] = (),
        payload: DeclaredPayload | None = None,
    ) -> UtteranceProgram:
        selected_candidate_id = candidate.candidate_id or candidate_id(
            utterance_id, candidate.source
        )
        form_id = (
            "open_tail"
            if open_tail_command is not None
            else "directive_payload"
            if directives and payload is not None
            else "directive"
            if directives
            else "closed"
            if closed_commands
            else "plain"
        )
        return UtteranceProgram(
            program_id=(
                f"{utterance_id}:program:{candidate.source}:{selected_candidate_id}:{form_id}"
            ),
            utterance_id=utterance_id,
            candidate_id=selected_candidate_id,
            source=candidate.source,
            endpoint_context_id=endpoint_context_id,
            endpoint_generation=snapshot.environment_generation,
            normalized_tokens=candidate_tokens,
            closed_commands=closed_commands,
            open_tail_command=open_tail_command,
            candidate_timing=candidate.timing,
            directives=directives,
            payload=payload,
        )

    @staticmethod
    def _select_program(
        programs: Sequence[UtteranceProgram],
        parsed: ProgramParseResult,
        selected_reason: str,
    ) -> ProgramResolution:
        equivalence_classes: list[tuple[tuple[object, ...], UtteranceProgram]] = []
        for program in programs:
            key = program.equivalence_key()
            if not any(existing_key == key for existing_key, _ in equivalence_classes):
                equivalence_classes.append((key, program))
        if len(equivalence_classes) != 1:
            return ProgramResolution(
                None,
                "program_ambiguous",
                parsed,
                resolved_programs=len(programs),
                equivalence_classes=len(equivalence_classes),
                rejection_details=(f"{len(equivalence_classes)} non-equivalent complete programs"),
            )
        selected = min(
            (program for _, program in equivalence_classes),
            key=lambda program: (
                tuple(step.token_span.end for step in program.closed_commands),
                tuple(step.directive_id for step in program.directives),
            ),
        )
        return ProgramResolution(
            selected,
            selected_reason,
            parsed,
            resolved_programs=len(programs),
            equivalence_classes=1,
            mixed_text_consumer_required=(selected.requires_mixed_text_consumer),
            mixed_text_consumer_available=False,
        )

    def _resolve_matches(
        self,
        raw_matches: Sequence[CommandMatch],
        utterance_id: str,
        snapshot: ContextSnapshot | None,
        *,
        endpoint_context_id: str | None = None,
        defer_document_text: bool = False,
        program_source: RecognitionSource = "general",
        source_candidate_id: str | None = None,
    ) -> TextResolution:
        if not raw_matches:
            return TextResolution(matches=(), plan=None, rejection_reason="unmatched")

        condition_matches: list[CommandMatch] = []
        filtered_command_ids: list[str] = []
        for match in raw_matches:
            command = self._spec_by_id[match.command_id]
            if evaluate_conditions(command.conditions, snapshot):
                condition_matches.append(match)
            else:
                filtered_command_ids.append(match.command_id)

        matches = tuple(rank_matches(_select_variant_matches(condition_matches, self._spec_by_id)))
        filtered_ids = tuple(dict.fromkeys(filtered_command_ids))
        if not matches:
            return TextResolution(
                matches=(),
                plan=None,
                rejection_reason="conditions_not_met",
                filtered_command_ids=filtered_ids,
                lexical_match=True,
            )

        command = self._spec_by_id[matches[0].command_id]
        if not command.active:
            return TextResolution(
                matches=matches,
                plan=None,
                command=command,
                rejection_reason=command.inactive_reason or "inactive",
                filtered_command_ids=filtered_ids,
                lexical_match=True,
                text_target_diagnostics=_caret_target_diagnostics(
                    matches[0], snapshot, _semantic_step(command), "inactive"
                ),
            )

        semantic_step = _semantic_step(command)
        top_match = matches[0]
        semantic_active_ref = None
        target_diagnostics = None
        if semantic_step is not None:
            capability_name = _required_capability(semantic_step)
            if not getattr(self.capabilities, capability_name):
                return TextResolution(
                    matches=matches,
                    plan=None,
                    command=command,
                    rejection_reason="unsupported",
                    filtered_command_ids=filtered_ids,
                    rejection_details=f"missing capability: {capability_name}",
                    lexical_match=True,
                    text_target_diagnostics=_caret_target_diagnostics(
                        top_match,
                        snapshot,
                        semantic_step,
                        "capability_unavailable",
                        f"missing capability: {capability_name}",
                    ),
                )

            if isinstance(
                semantic_step,
                SetWindowStateStep | SelectTextRangeStep | MoveCaretToTextStep,
            ):
                active = None if snapshot is None else snapshot.windows.active_info()
                if active is None:
                    return TextResolution(
                        matches=matches,
                        plan=None,
                        command=command,
                        rejection_reason="context_unavailable",
                        filtered_command_ids=filtered_ids,
                        rejection_details="reliable active window is unavailable",
                        lexical_match=True,
                        text_target_diagnostics=_caret_target_diagnostics(
                            top_match,
                            snapshot,
                            semantic_step,
                            "snapshot_unavailable"
                            if snapshot is None
                            else "active_window_unavailable",
                            "reliable active window is unavailable",
                        ),
                    )
                semantic_active_ref = active.ref

                if not isinstance(semantic_step, SetWindowStateStep):
                    slot = command.slots[semantic_step.slot]
                    if defer_document_text and slot.type == "document_text":
                        return TextResolution(
                            matches=matches,
                            plan=None,
                            command=command,
                            filtered_command_ids=filtered_ids,
                            lexical_match=True,
                            target_resolution_deferred=True,
                            text_target_diagnostics=_caret_target_diagnostics(
                                top_match, snapshot, semantic_step, "payload_pending"
                            ),
                        )

            if not isinstance(semantic_step, SetWindowStateStep):
                resolved, target_diagnostics = self._resolve_context_slots(
                    top_match,
                    command,
                    snapshot,
                    semantic_step,
                )
                if isinstance(resolved, SlotResolutionFailure) and isinstance(
                    semantic_step, SelectTextRangeStep | MoveCaretToTextStep,
                ):
                    resolved, target_diagnostics = self._phonetic_fallback(
                        top_match, snapshot, semantic_step, resolved, target_diagnostics,
                    )
                if isinstance(resolved, SlotResolutionFailure):
                    return TextResolution(
                        matches=matches,
                        plan=None,
                        command=command,
                        rejection_reason=resolved.reason,
                        filtered_command_ids=filtered_ids,
                        rejection_details=resolved.details,
                        lexical_match=True,
                        rejected_slot_name=resolved.slot_name,
                        rejected_slot_value=resolved.attempted_value,
                        text_target_diagnostics=target_diagnostics,
                    )
                top_match = resolved
                matches = (top_match, *matches[1:])

        try:
            selected_endpoint_id = endpoint_context_id or (
                snapshot.snapshot_id
                if snapshot is not None and snapshot.snapshot_id
                else f"{utterance_id}:endpoint"
            )
            selected_candidate_id = source_candidate_id or candidate_id(
                utterance_id, program_source
            )
            planning_identity = (
                None
                if snapshot is None
                else ProgramExecutionIdentity(
                    utterance_id=utterance_id,
                    program_id=(
                        f"{utterance_id}:program:{program_source}:{selected_candidate_id}:closed"
                    ),
                    candidate_id=selected_candidate_id,
                    program_source=program_source,
                    endpoint_context_id=selected_endpoint_id,
                    endpoint_generation=snapshot.environment_generation,
                )
            )
            plan = build_plan(
                top_match,
                command,
                utterance_id,
                auto_release_modifiers=self.auto_release_modifiers,
                identity=planning_identity,
                snapshot=snapshot,
                configuration_generation=self.configuration_generation,
            )
        except PlanBuildError as exc:
            return TextResolution(
                matches=matches,
                plan=None,
                command=command,
                rejection_reason=f"plan_error: {exc}",
                filtered_command_ids=filtered_ids,
                lexical_match=True,
                text_target_diagnostics=target_diagnostics,
            )

        if semantic_active_ref is not None:
            plan = replace(
                plan,
                preconditions=replace(
                    plan.preconditions,
                    expected_active_window=semantic_active_ref,
                ),
            )

        if snapshot is not None:
            plan = replace(
                plan,
                endpoint_context_id=(
                    endpoint_context_id or snapshot.snapshot_id or f"{utterance_id}:endpoint"
                ),
                endpoint_generation=snapshot.environment_generation,
            )

        return TextResolution(
            matches=matches,
            plan=plan,
            command=command,
            filtered_command_ids=filtered_ids,
            lexical_match=True,
            text_target_diagnostics=target_diagnostics,
        )

    def _resolve_context_slots(
        self,
        match: CommandMatch,
        command: CommandSpec,
        snapshot: ContextSnapshot | None,
        semantic_step: ActivateWindowStep | SelectTextRangeStep | MoveCaretToTextStep,
    ) -> tuple[CommandMatch | SlotResolutionFailure, TextTargetDiagnostics | None]:
        """Bind once, carrying optional evidence without changing custom resolvers."""

        resolver = self.context_slot_resolver
        slot_name = semantic_step.slot
        slot = command.slots[slot_name]
        tokens = _context_tokens(match.slot_values.get(slot_name))
        diagnostics = _caret_target_diagnostics(
            match,
            snapshot,
            semantic_step,
            "not_attempted" if resolver is None else "custom_resolver_unreported",
        )
        if diagnostics is not None and resolver is not None:
            diagnostics = replace(
                diagnostics, search_status="unreported", search_scope="unreported"
            )

        def completed(
            result: CommandMatch | SlotResolutionFailure,
            *,
            detail_code: str | None = None,
            search_status: TextSearchStatus | None = None,
        ) -> tuple[CommandMatch | SlotResolutionFailure, TextTargetDiagnostics | None]:
            evidence = diagnostics
            if evidence is not None:
                evidence = replace(
                    evidence,
                    details=result.details if isinstance(result, SlotResolutionFailure) else "",
                    detail_code=evidence.detail_code if detail_code is None else detail_code,
                    search_status=evidence.search_status if search_status is None else search_status,
                    search_scope=(
                        "none" if search_status == "not_attempted"
                        else "unreported" if search_status == "error"
                        else evidence.search_scope
                    ),
                )
            return result, evidence

        if snapshot is None:
            return completed(
                SlotResolutionFailure(
                    "context_unavailable",
                    "context snapshot is unavailable",
                    slot_name=slot_name,
                    attempted_value=(
                        None if tokens is None else " ".join(tokens)
                    ),
                ),
                detail_code="snapshot_unavailable",
                search_status="not_attempted",
            )

        try:
            if resolver is not None and callable(resolver) and not hasattr(resolver, "resolve"):
                resolved_match = cast(LegacyContextSlotResolver, resolver)(
                    match,
                    command,
                    snapshot,
                )
                if isinstance(resolved_match, SlotResolutionFailure):
                    return completed(
                        replace(
                            resolved_match,
                            slot_name=resolved_match.slot_name or slot_name,
                            attempted_value=(
                                resolved_match.attempted_value
                                if resolved_match.attempted_value is not None
                                else None
                                if tokens is None
                                else " ".join(tokens)
                            ),
                        )
                    )
                if resolved_match.command_id != match.command_id:
                    return completed(
                        SlotResolutionFailure(
                            "context_unavailable",
                            "context slot resolver returned a different command id",
                        ),
                        detail_code="resolver_result_invalid",
                        search_status="error",
                    )
                return completed(resolved_match)

            if tokens is None:
                return completed(
                    SlotResolutionFailure(
                        "context_unavailable",
                        f"context slot {slot_name!r} has no token value",
                        slot_name=slot_name,
                    ),
                    detail_code="slot_value_unavailable",
                    search_status="not_attempted",
                )
            resolved: ContextSlotResolution
            if resolver is None:
                if diagnostics is not None and slot.type == "document_text":
                    resolved, native_diagnostics = self._text_slot_resolver.resolve_with_diagnostics(
                        tokens, snapshot
                    )
                    diagnostics = replace(
                        native_diagnostics,
                        command_id=match.command_id,
                        slot_name=slot_name,
                        edge=diagnostics.edge,
                    )
                else:
                    resolved = (
                        self._text_slot_resolver.resolve(tokens, snapshot)
                        if slot.type == "document_text"
                        else WindowSlotResolver(preferences=self.application_preferences,
                                                observer=self.application_resolution_observer).resolve(tokens, snapshot)
                        if slot.type == "open_window"
                        else resolve_context_slot(slot.type, tokens, snapshot)
                    )
            else:
                resolved = cast(ContextSlotResolver, resolver).resolve(tokens, snapshot)
        except Exception as exc:
            return completed(
                SlotResolutionFailure(
                    "context_unavailable",
                    f"{type(exc).__name__}: {exc}",
                    slot_name=slot_name,
                    attempted_value=(
                        None if tokens is None else " ".join(tokens)
                    ),
                ),
                detail_code="resolver_exception",
                search_status="error",
            )
        if isinstance(resolved, SlotResolutionFailure):
            return completed(
                replace(
                    resolved,
                    slot_name=resolved.slot_name or slot_name,
                    attempted_value=(
                        resolved.attempted_value
                        if resolved.attempted_value is not None
                        else " ".join(tokens)
                    ),
                )
            )

        if isinstance(semantic_step, ActivateWindowStep):
            if not isinstance(resolved, ResolvedWindowTarget):
                return completed(
                    SlotResolutionFailure(
                        "context_unavailable",
                        "open_window resolver returned an incompatible target",
                    )
                )
        elif not isinstance(resolved, ResolvedTextTarget):
            return completed(
                SlotResolutionFailure(
                    "context_unavailable",
                    "document_text resolver returned an incompatible target",
                ),
                detail_code="resolver_result_invalid",
                search_status="error",
            )

        slot_values = dict(match.slot_values)
        slot_values[slot_name] = resolved
        return completed(replace(match, slot_values=slot_values))

    def _phonetic_fallback(
        self, match: CommandMatch, snapshot: ContextSnapshot | None,
        step: SelectTextRangeStep | MoveCaretToTextStep, failure: SlotResolutionFailure,
        diagnostics: TextTargetDiagnostics | None,
    ) -> tuple[CommandMatch | SlotResolutionFailure, TextTargetDiagnostics | None]:
        """Keep custom resolvers authoritative and preserve the original exact failure."""
        service = self.pronunciation_service
        if service is None or self.context_slot_resolver is not None or snapshot is None:
            return failure, diagnostics
        if diagnostics is None or diagnostics.search_status != "not_found":
            return failure, diagnostics
        tokens = _context_tokens(match.slot_values.get(step.slot))
        if tokens is None:
            return failure, diagnostics
        target, diagnostics = self._text_slot_resolver.resolve_phonetic(
            tokens, snapshot, service, diagnostics,
        )
        if target is None:
            return failure, diagnostics
        return replace(match, slot_values={**match.slot_values, step.slot: target}), diagnostics

    def spec_for(self, command_id: str) -> CommandSpec:
        return self._spec_by_id[command_id]


def resolve_text(
    text: str,
    specs: Iterable[CommandSpec],
    utterance_id: str = "utterance",
    auto_release_modifiers: Sequence[ModifierName] = ("shift", "ctrl"),
    snapshot: ContextSnapshot | None = None,
    capabilities: CapabilityReport | None = None,
    context_slot_resolver: ContextSlotResolver | LegacyContextSlotResolver | None = None,
    target_context_chars: int = 32,
) -> TextResolution:
    return CommandResolver(
        specs,
        auto_release_modifiers,
        capabilities,
        context_slot_resolver,
        target_context_chars=target_context_chars,
    ).resolve(text, utterance_id, snapshot)


def _unknowns_are_confined_to_payload(
    candidate: RecognitionCandidate,
    tokens: tuple[str, ...],
    payload_start: int,
) -> bool:
    if candidate.source != "command_bias":
        return True
    unknown_indices = tuple(index for index, token in enumerate(tokens) if token == "[unk]")
    if candidate.contains_unknown and not unknown_indices:
        return False
    return all(index >= payload_start for index in unknown_indices)


def _canonical_candidate_suffix(
    candidate: RecognitionCandidate,
    token_start: int,
) -> str:
    """Slice canonical source text at a token boundary without rebuilding it."""

    if token_start < 0 or token_start >= len(candidate.tokens):
        raise ValueError("payload token start must select a nonempty candidate suffix")
    character_start = token_start + sum(len(token) for token in candidate.tokens[:token_start])
    return candidate.text[character_start:]


def _semantic_step(
    command: CommandSpec,
) -> ActivateWindowStep | SetWindowStateStep | SelectTextRangeStep | MoveCaretToTextStep | None:
    for step in command.steps:
        if isinstance(
            step,
            ActivateWindowStep
            | SetWindowStateStep
            | SelectTextRangeStep
            | MoveCaretToTextStep,
        ):
            return step
    return None


def _required_capability(
    step: ActivateWindowStep | SetWindowStateStep | SelectTextRangeStep | MoveCaretToTextStep,
) -> str:
    if isinstance(step, ActivateWindowStep):
        return "can_activate_window"
    if isinstance(step, SetWindowStateStep):
        return "can_set_window_state"
    if isinstance(step, SelectTextRangeStep):
        return "can_select_text_range"
    return "can_move_caret_to_text"


def _context_tokens(value: Any) -> tuple[str, ...] | None:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Sequence) and all(isinstance(token, str) for token in value):
        return tuple(cast(Sequence[str], value))
    return None


def _quality_leading_to_fallback_tokens(
    quality_tokens: tuple[str, ...],
    fallback_text: str,
) -> tuple[str, ...] | None:
    """Recognize one cross-source leading-"to" insertion without fuzzy matching."""

    fallback_tokens = tuple(fallback_text.split(" "))
    if (
        len(quality_tokens) != len(fallback_tokens) + 1
        or quality_tokens[0].casefold() != "to"
        or tuple(token.casefold() for token in quality_tokens[1:])
        != tuple(token.casefold() for token in fallback_tokens)
    ):
        return None
    return fallback_tokens


def _caret_target_diagnostics(
    match: CommandMatch,
    snapshot: ContextSnapshot | None,
    semantic_step: ActivateWindowStep | SetWindowStateStep | SelectTextRangeStep | MoveCaretToTextStep | None,
    detail_code: str,
    details: str = "",
) -> TextTargetDiagnostics | None:
    """Keep early caret-command refusals distinct from an attempted text search."""

    if not isinstance(semantic_step, SelectTextRangeStep | MoveCaretToTextStep):
        return None
    tokens = _context_tokens(match.slot_values.get(semantic_step.slot))
    return replace(
        capture_text_target_diagnostics(snapshot, None if tokens is None else " ".join(tokens)),
        command_id=match.command_id,
        slot_name=semantic_step.slot,
        edge=semantic_step.edge if isinstance(semantic_step, MoveCaretToTextStep) else "range",
        detail_code=detail_code,
        details=bound_rejection_details(details),
    )


def _select_variant_matches(
    matches: Iterable[CommandMatch],
    specs: Mapping[str, CommandSpec],
) -> tuple[CommandMatch, ...]:
    values = tuple(matches)
    selected_ids: dict[str, tuple[int, str]] = {}
    for match in values:
        spec = specs[match.command_id]
        group = spec.variant_group
        if group is None:
            continue
        candidate = (spec.variant_order, spec.id)
        selected = selected_ids.get(group)
        if selected is None or candidate < selected:
            selected_ids[group] = candidate

    selected_matches: list[CommandMatch] = []
    for match in values:
        group = specs[match.command_id].variant_group
        if group is None or selected_ids[group][1] == match.command_id:
            selected_matches.append(match)
    return tuple(selected_matches)


def _sequence_safety_rejection(command: CommandSpec) -> str | None:
    """Revalidate loader composition claims at the effect-free runtime seam."""

    if command.composition.sequence_policy != "sequence_safe":
        if command.composition.sequence_policy == "alone_only":
            return f"{command.id} is alone_only"
        return f"{command.id} defaults to single_only"
    if command.composition.requires_followup_observation:
        return f"{command.id} requires a follow-up observation"
    if not command.active:
        return f"{command.id} is inactive"
    if command.risk == "high":
        return f"{command.id} is high risk"
    if command.listens_when != "awake":
        return f"{command.id} has a terminal microphone interaction contract"
    if any(slot.type in {"dictation", "document_text"} for slot in command.slots.values()):
        return f"{command.id} has an open-tail slot"
    if not command.steps or any(not isinstance(step, KeyStep) for step in command.steps):
        return f"{command.id} contains an unclassified sequence action"
    return None


def _preferred_program_rejection(
    rejections: Sequence[tuple[str, str]],
) -> tuple[str, str]:
    for reason in (
        "program_step_not_sequence_safe",
        "program_step_ineligible",
    ):
        for candidate_reason, details in rejections:
            if candidate_reason == reason:
                return reason, details
    if rejections:
        return rejections[0]
    return "program_step_ineligible", "complete program could not be resolved"


def specs_by_listens_when(
    specs: Iterable[CommandSpec],
    allowed: set[ListensWhen],
) -> tuple[CommandSpec, ...]:
    return tuple(spec for spec in specs if spec.listens_when in allowed)


def spec_map(specs: Iterable[CommandSpec]) -> Mapping[str, CommandSpec]:
    return {spec.id: spec for spec in specs}
