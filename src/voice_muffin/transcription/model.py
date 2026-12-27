# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, TypeAlias

from voice_muffin.commands.model import (
    PayloadOwner,
    PayloadTextPolicy,
    ProgramExecutionIdentity,
    TokenSpan,
)
from voice_muffin.context.app_rules import ContextPredicate
from voice_muffin.context.directive_state import (
    CapsMode,
    DirectiveAxisProvenance,
    DirectiveState,
    DirectiveStateSlot,
    NextTokenCase,
    NumberStyle,
    WordJoinMode,
    validate_directive_state,
)
from voice_muffin.context.model import QuoteRole
from voice_muffin.number_parsing import MaximumNumberScale, NumberCatalog
from voice_muffin.recognition.model import RecognitionPositionalCaseCandidate
from voice_muffin.recognition.payload import PayloadRecognitionSource
from voice_muffin.transcription.numbers import (
    MalformedNumberCode,
    NumberRenderDecision,
)
from voice_muffin.transcription.punctuation import SpokenPunctuationCatalog
from voice_muffin.transcription.replacements import (
    EffectiveReplacementCatalog,
    ReplacementCapitalization,
    ReplacementJoin,
    ReplacementLayer,
)

if TYPE_CHECKING:
    from voice_muffin.directives.interpreter import DirectiveTransitionProposal
    from voice_muffin.insertion.context_view import EffectiveInsertionContext
    from voice_muffin.insertion.model import EffectiveInsertionPolicy

    # Type-checking only, deliberately: voice_muffin.lexicon.model imports
    # voice_muffin.transcription.replacements, which runs this package's
    # __init__. A module-scope import back would only resolve in one import
    # order. The runtime isinstance check lives in the renderer's request
    # validation, where a function-local import is safe.
    from voice_muffin.lexicon.matcher import LexiconCandidate
    from voice_muffin.lexicon.model import LexiconSnapshot
    from voice_muffin.lexicon.proposal import LexiconProposal
    from voice_muffin.lexicon.scoring import ScoreComponents

CardinalNumberStyle: TypeAlias = Literal["spoken", "mixed", "digits"]
DecimalNumberStyle: TypeAlias = Literal["spoken", "digits"]
YearNumberStyle: TypeAlias = Literal["spoken", "digits"]
# Retain the exported name for downstream imports while schema v2 gives the
# cardinal, decimal, and year categories separate styles.
DefaultNumberStyle: TypeAlias = CardinalNumberStyle
GuidelineContextSource: TypeAlias = Literal[
    "endpoint",
    "execution_observation",
]
GuidelinePropertyPath: TypeAlias = Literal[
    "capitalization.sentence_initial_caps",
    "capitalization.after_terminal_punctuation",
    "spacing.smart_word_boundary",
    "numbers.automatic",
    "numbers.cardinal.style",
    "numbers.cardinal.mixed_minimum",
    "numbers.cardinal.maximum_scale",
    "numbers.decimal.style",
    "numbers.decimal.separator",
    "numbers.decimal.maximum_fraction_digits",
    "numbers.grouping.enabled",
    "numbers.grouping.separator",
    "numbers.grouping.sizes",
    "numbers.grouping.minimum_integer_digits",
    "numbers.year.style",
    "numbers.year.minimum",
    "numbers.year.maximum",
    "numbers.year.grouping",
    "punctuation.spoken_punctuation_enabled",
]

GUIDELINE_PROPERTY_PATHS: frozenset[str] = frozenset(
    {
        "capitalization.sentence_initial_caps",
        "capitalization.after_terminal_punctuation",
        "spacing.smart_word_boundary",
        "numbers.automatic",
        "numbers.cardinal.style",
        "numbers.cardinal.mixed_minimum",
        "numbers.cardinal.maximum_scale",
        "numbers.decimal.style",
        "numbers.decimal.separator",
        "numbers.decimal.maximum_fraction_digits",
        "numbers.grouping.enabled",
        "numbers.grouping.separator",
        "numbers.grouping.sizes",
        "numbers.grouping.minimum_integer_digits",
        "numbers.year.style",
        "numbers.year.minimum",
        "numbers.year.maximum",
        "numbers.year.grouping",
        "punctuation.spoken_punctuation_enabled",
    }
)
_STABLE_ID_RE = re.compile(r"^[a-z][a-z0-9_-]*$")
_LOCALE_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})+$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_STABLE_ID_MAX_CHARS = 64
_LOCALE_MAX_CHARS = 64
TEXT_RENDER_HARD_LIMIT = 1_000_000
_PROVENANCE_ID_MAX_CHARS = 256

TextPartRole: TypeAlias = Literal[
    "content",
    "punctuation",
    "number",
    "literal",
    "boundary_control",
]
TextTransform: TypeAlias = Literal[
    "none",
    "upper",
    "lower",
    "capitalize_initial",
]
TextJoin: TypeAlias = Literal["policy", "preserve", "join"]
BoundaryControlKind: TypeAlias = Literal["suppress_next_inferred_boundary"]
TextPartProvenanceKind: TypeAlias = Literal[
    "payload",
    "insertion_policy",
    "guideline_property",
    "directive_state",
    "explicit_operation",
    "inferred_boundary",
]
BoundarySide: TypeAlias = Literal["left", "right"]
BoundaryDecisionStatus: TypeAlias = Literal[
    "insert",
    "suppressed_by_no_space",
    "no_change",
    "unknown_adjacent_context",
]
BoundarySpaceSideStatus: TypeAlias = Literal[
    "not_requested",
    "planned",
    "protected",
]
BoundarySpaceReason: TypeAlias = Literal[
    "not_requested",
    "punctuation_join",
    "excess_smart_boundary",
    "spacing_already_canonical",
    "no_adjacent_spaces",
    "policy_exact",
    "context_not_captured",
    "selection_unreliable",
    "unknown_adjacent_context",
    "document_edge",
    "run_exceeds_limit",
    "run_extent_unproven",
    "adjacent_whitespace_protected",
    "list_marker_spacing_protected",
    "punctuation_preserve",
    "no_space_directive",
    "unsupported_boundary_spacing",
]
ImplicitTextChangeKind: TypeAlias = Literal[
    "boundary_insert",
    "boundary_suppression",
    "segment_join_suppression",
    "sentence_capitalization",
    "positional_case_reconciliation",
]
AppliedTransformKind: TypeAlias = Literal[
    "upper",
    "lower",
    "capitalize_initial",
    "capitalize_token",
    "number_digits",
    "spoken_punctuation",
    "lexicon",
    "hard_replacement",
    "literal_veto",
    "lowercase_positional_initial",
]
# Every lexical stage that can own rendered text, shared by the transforms, the
# literal-veto evidence, and the runtime events that project them.
LexicalTargetKind: TypeAlias = Literal[
    "punctuation",
    "number",
    "lexicon",
    "hard_replacement",
]
ReplacementDecisionOutcome: TypeAlias = Literal[
    "substituted",
    "unchanged",
    "vetoed_by_literal",
]
# The matcher's dispositions plus the two only rendering can reach: a step-3
# veto (exact beats phonetic), and a near-miss whose span no longer maps
# exactly onto final text, which is kept as evidence and never offered.
LexiconRenderDisposition: TypeAlias = Literal[
    "applied",
    "near_miss",
    "below_offer",
    "offer_only_entry",
    "offer_only_global",
    "suppressed_by_learned_disable",
    "common_word_guard",
    "fuzzy_too_short",
    "lost_overlap",
    "vetoed",
    "near_miss_not_rebasable",
]
LEXICON_RENDER_DISPOSITIONS: frozenset[str] = frozenset(
    {
        "applied",
        "near_miss",
        "below_offer",
        "offer_only_entry",
        "offer_only_global",
        "suppressed_by_learned_disable",
        "common_word_guard",
        "fuzzy_too_short",
        "lost_overlap",
        "vetoed",
        "near_miss_not_rebasable",
    }
)
LexiconVetoSource: TypeAlias = Literal["number", "punctuation", "literal"]
DecisionStage: TypeAlias = Literal["lexicon", "hard_replacement"]
DecisionOutcome: TypeAlias = Literal["substituted", "unchanged", "vetoed_by_literal"]
DecisionConsumption: TypeAlias = Literal["none", "full", "partial", "branching"]
CapitalizationOperation: TypeAlias = Literal[
    "sentence_initial",
    "persistent_upper",
    "persistent_lower",
    "persistent_initial",
    "next_token_upper",
    "next_token_lower",
    "next_token_capitalized",
    "positional_initial_lower",
]
CapitalizationDisposition: TypeAlias = Literal[
    "changed",
    "already_satisfied",
    "skipped",
]
CapitalizationReason: TypeAlias = Literal[
    "document_start",
    "preceding_terminal_punctuation",
    "spoken_terminal_punctuation",
    "continuation",
    "context_unavailable",
    "context_gapped",
    "guideline_disabled",
    "spoken_terminal_punctuation_disabled",
    "persistent_override",
    "no_cased_character",
    "exact_policy",
    "directive",
    "not_applicable",
]
TextCompileFailureCode: TypeAlias = Literal[
    "invalid_payload",
    "identity_mismatch",
    "transition_basis_mismatch",
    "guideline_basis_mismatch",
    "configuration_mismatch",
    "unsupported_content",
    "overflow",
    "internal_transform_error",
]
TextRenderFailureCode: TypeAlias = Literal[
    "invalid_plan",
    "identity_mismatch",
    "target_basis_mismatch",
    "transition_basis_mismatch",
    "guideline_basis_mismatch",
    "configuration_mismatch",
    "unsupported_locale",
    "context_unavailable",
    "malformed_number_phrase",
    "overflow",
    "internal_transform_error",
]
StateOnlyPreparationFailureCode: TypeAlias = Literal[
    "invalid_form",
    "missing_state_only_successor",
    "identity_mismatch",
    "configuration_mismatch",
]


def character_text_part_role(character: str) -> TextPartRole:
    """Classify one payload character into the closed intrinsic role set.

    Compilation and render-time plan validation must share this classifier;
    two copies could drift and reject an otherwise valid plan.
    """

    if character.isspace():
        return "literal"
    category = unicodedata.category(character)
    if category.startswith("P"):
        return "punctuation"
    if category.startswith("N"):
        return "number"
    return "content"


def contains_cased_character(text: str) -> bool:
    """Report whether a persistent caps transform could change this text."""

    return any(character.lower() != character.upper() for character in text)


@dataclass(frozen=True)
class TextPartProvenance:
    """Bounded categorical provenance that never copies user text."""

    kind: TextPartProvenanceKind
    source_id: str
    directive_id: str | None = None
    state_slot: DirectiveStateSlot | None = None
    side: BoundarySide | None = None

    def __post_init__(self) -> None:
        if self.kind not in {
            "payload",
            "insertion_policy",
            "guideline_property",
            "directive_state",
            "explicit_operation",
            "inferred_boundary",
        }:
            raise ValueError(f"unsupported text-part provenance kind: {self.kind!r}")
        _validate_bounded_id(self.source_id, "text-part provenance source")
        if self.directive_id is not None:
            _validate_bounded_id(
                self.directive_id,
                "text-part provenance directive",
            )
        if self.side not in {None, "left", "right"}:
            raise ValueError(f"unsupported text-part provenance side: {self.side!r}")
        if self.kind == "directive_state" and self.state_slot is None:
            raise ValueError("directive-state text provenance requires a state slot")
        if self.kind != "directive_state" and self.state_slot is not None:
            raise ValueError("only directive-state text provenance may name a state slot")
        if self.kind == "inferred_boundary" and self.side is None:
            raise ValueError("inferred-boundary text provenance requires a side")
        if self.kind != "inferred_boundary" and self.side is not None:
            raise ValueError("only inferred-boundary text provenance may name a side")


@dataclass(frozen=True)
class TextPart:
    text: str
    role: TextPartRole
    transform: TextTransform = "none"
    join_left: TextJoin = "preserve"
    join_right: TextJoin = "preserve"
    boundary_control: BoundaryControlKind | None = None
    provenance: TextPartProvenance | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("text part content must be a string")
        if len(self.text) > TEXT_RENDER_HARD_LIMIT:
            raise ValueError("text part exceeds the hard render bound")
        if self.role not in {
            "content",
            "punctuation",
            "number",
            "literal",
            "boundary_control",
        }:
            raise ValueError(f"unsupported text part role: {self.role!r}")
        if self.transform not in {
            "none",
            "upper",
            "lower",
            "capitalize_initial",
        }:
            raise ValueError(f"unsupported text part transform: {self.transform!r}")
        if self.join_left not in {"policy", "preserve", "join"}:
            raise ValueError(f"unsupported text part left join: {self.join_left!r}")
        if self.join_right not in {"policy", "preserve", "join"}:
            raise ValueError(f"unsupported text part right join: {self.join_right!r}")
        if self.provenance is not None and not isinstance(
            self.provenance,
            TextPartProvenance,
        ):
            raise TypeError("text part provenance is invalid")
        if self.role == "boundary_control":
            if self.text:
                raise ValueError("boundary-control text parts cannot contain intrinsic text")
            if self.boundary_control != "suppress_next_inferred_boundary":
                raise ValueError("boundary-control text parts require a known control")
            if self.transform != "none":
                raise ValueError("boundary-control text parts cannot carry a text transform")
            if self.provenance is None:
                raise ValueError("boundary-control text parts require typed provenance")
        else:
            if not self.text:
                raise ValueError("intrinsic text parts must not be empty")
            if self.boundary_control is not None:
                raise ValueError("only boundary-control text parts may carry a control")


@dataclass(frozen=True)
class TextPlanSegment:
    """One directive-timeline segment within ``TextPlan.intrinsic_text``."""

    entry_index: int
    token_span: TokenSpan
    character_span: tuple[int, int]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.entry_index, int)
            or isinstance(self.entry_index, bool)
            or self.entry_index < 0
        ):
            raise ValueError("text plan segment entry_index must be non-negative")
        if not isinstance(self.token_span, TokenSpan):
            raise TypeError("text plan segment token_span must be a TokenSpan")
        if (
            not isinstance(self.character_span, tuple)
            or len(self.character_span) != 2
            or not all(
                isinstance(value, int) and not isinstance(value, bool)
                for value in self.character_span
            )
        ):
            raise TypeError(
                "text plan segment character_span must be an integer pair"
            )
        start, end = self.character_span
        if start < 0 or end <= start:
            raise ValueError("text plan segment character_span must be nonempty")


@dataclass(frozen=True)
class TextPlan:
    identity: ProgramExecutionIdentity
    parts: tuple[TextPart, ...]
    payload_source: PayloadRecognitionSource
    declared_payload_owner: PayloadOwner
    payload_text_policy: PayloadTextPolicy
    directive_transition_id: str
    directive_state_fingerprint: str
    guideline_resolution_id: str
    configuration_generation: str
    segments: tuple[TextPlanSegment, ...] = ()
    positional_case_candidate: RecognitionPositionalCaseCandidate | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError("text plan identity must be ProgramExecutionIdentity")
        if not isinstance(self.parts, tuple) or not all(
            isinstance(part, TextPart) for part in self.parts
        ):
            raise TypeError("text plan parts must be an immutable TextPart tuple")
        if not self.parts:
            raise ValueError("a payload-bearing text plan cannot be empty")
        intrinsic = tuple(part for part in self.parts if part.role != "boundary_control")
        if not intrinsic:
            raise ValueError("a payload-bearing text plan needs intrinsic content")
        if sum(len(part.text) for part in intrinsic) > TEXT_RENDER_HARD_LIMIT:
            raise ValueError("text plan exceeds the hard render bound")
        intrinsic_text = "".join(part.text for part in intrinsic)
        candidate = self.positional_case_candidate
        if candidate is not None:
            if not isinstance(candidate, RecognitionPositionalCaseCandidate):
                raise TypeError(
                    "text plan positional case must be a typed candidate"
                )
            if self.payload_source != "quality":
                raise ValueError(
                    "only a quality text plan may carry positional case evidence"
                )
            if (
                candidate.token_index != 0
                or intrinsic_text.split(" ")[0] != candidate.before
            ):
                raise ValueError(
                    "text plan positional case differs from its first payload token"
                )
        if not isinstance(self.segments, tuple) or not all(
            isinstance(segment, TextPlanSegment)
            for segment in self.segments
        ):
            raise TypeError(
                "text plan segments must be an immutable typed tuple"
            )
        if self.segments:
            if any(
                current.entry_index >= following.entry_index
                for current, following in zip(
                    self.segments,
                    self.segments[1:],
                    strict=False,
                )
            ):
                raise ValueError("text plan segment entry indexes must be ordered")
            previous_character_end = 0
            previous_token_end: int | None = None
            for index, segment in enumerate(self.segments):
                start, end = segment.character_span
                expected_start = (
                    0 if index == 0 else previous_character_end + 1
                )
                if (
                    start != expected_start
                    or end > len(intrinsic_text)
                    or (
                        index > 0
                        and intrinsic_text[previous_character_end:start]
                        != " "
                    )
                ):
                    raise ValueError(
                        "text plan segments must partition intrinsic text "
                        "with one normalized-space join"
                    )
                segment_text = intrinsic_text[start:end]
                if len(segment_text.split(" ")) != (
                    segment.token_span.end - segment.token_span.start
                ):
                    raise ValueError(
                        "text plan segment token and character spans differ"
                    )
                if (
                    previous_token_end is not None
                    and segment.token_span.start <= previous_token_end
                ):
                    raise ValueError(
                        "text plan segment token spans must retain inline gaps"
                    )
                previous_character_end = end
                previous_token_end = segment.token_span.end
            if previous_character_end != len(intrinsic_text):
                raise ValueError(
                    "text plan segments must cover all intrinsic text"
                )
        if self.payload_source not in {"quality", "general_fallback"}:
            raise ValueError(f"unsupported text plan payload source: {self.payload_source!r}")
        if self.declared_payload_owner not in {
            "plain",
            "directive_prefix",
        }:
            raise ValueError("mixed-text plans support plain or directive-prefix payloads")
        if self.payload_text_policy not in {
            "general_fallback_allowed",
            "quality_required",
        }:
            raise ValueError("text plan payload policy is invalid")
        if self.payload_text_policy == "quality_required" and self.payload_source != "quality":
            raise ValueError("quality-required text plans must retain quality provenance")
        for name in (
            "directive_transition_id",
            "directive_state_fingerprint",
            "guideline_resolution_id",
            "configuration_generation",
        ):
            _validate_bounded_id(
                getattr(self, name),
                f"text plan {name}",
            )

    @property
    def intrinsic_text(self) -> str:
        return "".join(part.text for part in self.parts if part.role != "boundary_control")

    @property
    def intrinsic_parts(self) -> tuple[TextPart, ...]:
        return tuple(part for part in self.parts if part.role != "boundary_control")


@dataclass(frozen=True)
class BoundaryDecision:
    side: BoundarySide
    status: BoundaryDecisionStatus
    characters: str
    rule_id: str | None
    guideline_property_source: str | None
    context_provenance: str

    def __post_init__(self) -> None:
        if self.side not in {"left", "right"}:
            raise ValueError(f"unsupported boundary side: {self.side!r}")
        if self.status not in {
            "insert",
            "suppressed_by_no_space",
            "no_change",
            "unknown_adjacent_context",
        }:
            raise ValueError(f"unsupported boundary decision status: {self.status!r}")
        if not isinstance(self.characters, str):
            raise TypeError("boundary decision characters must be a string")
        if len(self.characters) > 4:
            raise ValueError("boundary decision exceeds the reviewed four-character bound")
        if self.status in {"insert", "suppressed_by_no_space"}:
            if not self.characters:
                raise ValueError("inserted or suppressed boundaries must be nonempty")
        elif self.characters:
            raise ValueError("no-change boundary decisions cannot contain characters")
        if self.rule_id is not None:
            _validate_bounded_id(self.rule_id, "boundary rule")
        if self.guideline_property_source is not None:
            _validate_bounded_id(
                self.guideline_property_source,
                "boundary guideline source",
            )
        _validate_bounded_id(
            self.context_provenance,
            "boundary context provenance",
        )


@dataclass(frozen=True)
class BoundarySpaceSideAdjustment:
    """One pure, bounded adjacent-space decision for a document boundary."""

    side: BoundarySide
    status: BoundarySpaceSideStatus = "not_requested"
    reason: BoundarySpaceReason = "not_requested"
    adjacent_space_count: int = 0
    required_space_count: Literal[0, 1] | None = None
    remove_count: int = 0
    guard: str = ""
    provenance: str | None = None

    def __post_init__(self) -> None:
        if self.side not in {"left", "right"}:
            raise ValueError(f"unsupported boundary-space side: {self.side!r}")
        if self.status not in {"not_requested", "planned", "protected"}:
            raise ValueError(
                f"unsupported boundary-space status: {self.status!r}"
            )
        if self.reason not in {
            "not_requested",
            "punctuation_join",
            "excess_smart_boundary",
            "spacing_already_canonical",
            "no_adjacent_spaces",
            "policy_exact",
            "context_not_captured",
            "selection_unreliable",
            "unknown_adjacent_context",
            "document_edge",
            "run_exceeds_limit",
            "run_extent_unproven",
            "adjacent_whitespace_protected",
            "list_marker_spacing_protected",
            "punctuation_preserve",
            "no_space_directive",
            "unsupported_boundary_spacing",
        }:
            raise ValueError(
                f"unsupported boundary-space reason: {self.reason!r}"
            )
        for name, maximum in (
            ("adjacent_space_count", 3),
            ("remove_count", 2),
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or not 0 <= value <= maximum
            ):
                raise ValueError(
                    f"boundary-space {name} must be within 0..{maximum}"
                )
        if self.required_space_count not in {None, 0, 1}:
            raise ValueError(
                "boundary-space required count must be zero, one, or unknown"
            )
        if not isinstance(self.guard, str) or len(self.guard) > 8:
            raise ValueError("boundary-space guard exceeds its reviewed bound")
        if self.status == "planned":
            if self.remove_count <= 0 or not self.guard:
                raise ValueError(
                    "planned boundary-space removal needs a count and exact guard"
                )
        elif self.remove_count != 0 or self.guard:
            raise ValueError(
                "nonplanned boundary-space decisions cannot remove or guard text"
            )
        if self.provenance is not None:
            _validate_bounded_id(
                self.provenance,
                "boundary-space provenance",
            )


@dataclass(frozen=True)
class BoundarySpaceAdjustment:
    """Pure adjacent range-widening intent retained by a text proposal."""

    left: BoundarySpaceSideAdjustment = field(
        default_factory=lambda: BoundarySpaceSideAdjustment("left")
    )
    right: BoundarySpaceSideAdjustment = field(
        default_factory=lambda: BoundarySpaceSideAdjustment("right")
    )
    replacing_selection: bool = False
    selection_text: str = ""
    selection_text_hash: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.left, BoundarySpaceSideAdjustment) or self.left.side != "left":
            raise TypeError("boundary-space adjustment needs its left decision")
        if not isinstance(self.right, BoundarySpaceSideAdjustment) or self.right.side != "right":
            raise TypeError("boundary-space adjustment needs its right decision")
        if type(self.replacing_selection) is not bool:
            raise TypeError("boundary-space selection state must be a boolean")
        if not isinstance(self.selection_text, str):
            raise TypeError("boundary-space selected text must be a string")
        if len(self.selection_text) > TEXT_RENDER_HARD_LIMIT:
            raise ValueError("boundary-space selected text exceeds the hard bound")
        if self.replacing_selection and self.requested and not self.selection_text:
            raise ValueError(
                "a noncollapsed boundary-space adjustment needs selected text"
            )
        if not self.replacing_selection and self.selection_text:
            raise ValueError(
                "a collapsed boundary-space adjustment cannot carry selected text"
            )
        if self.selection_text_hash is not None and (
            len(self.selection_text_hash) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.selection_text_hash
            )
        ):
            raise ValueError("boundary-space selection hash must be SHA-256")
        if self.replacing_selection and self.requested and self.selection_text_hash is None:
            raise ValueError(
                "planned selection widening requires an exact selection hash"
            )

    @property
    def requested(self) -> bool:
        return self.left.status == "planned" or self.right.status == "planned"

    @property
    def planned_counts(self) -> tuple[int, int]:
        return self.left.remove_count, self.right.remove_count


@dataclass(frozen=True)
class ImplicitTextChange:
    kind: ImplicitTextChangeKind
    rule_id: str
    character_count: int
    side: BoundarySide | None = None
    source_id: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in {
            "boundary_insert",
            "boundary_suppression",
            "segment_join_suppression",
            "sentence_capitalization",
            "positional_case_reconciliation",
        }:
            raise ValueError(f"unsupported implicit text change: {self.kind!r}")
        _validate_bounded_id(self.rule_id, "implicit text change rule")
        if (
            not isinstance(self.character_count, int)
            or isinstance(self.character_count, bool)
            or self.character_count < 0
        ):
            raise ValueError("implicit text change character_count must be non-negative")
        if self.side not in {None, "left", "right"}:
            raise ValueError(f"unsupported implicit text change side: {self.side!r}")
        if self.kind.startswith("boundary_") and self.side is None:
            raise ValueError("boundary changes must identify a side")
        if (
            self.kind
            in {
                "segment_join_suppression",
                "sentence_capitalization",
                "positional_case_reconciliation",
            }
            and self.side is not None
        ):
            raise ValueError(
                "non-boundary implicit changes do not identify an outer side"
            )
        if self.source_id is not None:
            _validate_bounded_id(
                self.source_id,
                "implicit text change source",
            )


@dataclass(frozen=True)
class AppliedTextTransform:
    transform: AppliedTransformKind
    origin_id: str
    input_length: int
    output_length: int
    changed: bool
    part_index: int | None = None
    character_index: int | None = None
    target_kind: LexicalTargetKind | None = None
    join_left: TextJoin | None = None
    join_right: TextJoin | None = None
    input_text: str | None = None
    output_text: str | None = None

    def __post_init__(self) -> None:
        if self.transform not in {
            "upper",
            "lower",
            "capitalize_initial",
            "capitalize_token",
            "number_digits",
            "spoken_punctuation",
            "lexicon",
            "hard_replacement",
            "literal_veto",
            "lowercase_positional_initial",
        }:
            raise ValueError(f"unsupported applied text transform: {self.transform!r}")
        _validate_bounded_id(self.origin_id, "text transform origin")
        for name in ("input_length", "output_length"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"text transform {name} must be non-negative")
        if type(self.changed) is not bool:
            raise TypeError("text transform changed must be a boolean")
        for name in ("part_index", "character_index"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value < 0
            ):
                raise ValueError(f"text transform {name} must be non-negative")
        if self.target_kind not in {
            None,
            "punctuation",
            "number",
            "lexicon",
            "hard_replacement",
        }:
            raise ValueError(f"unsupported text transform target kind: {self.target_kind!r}")
        for name in ("join_left", "join_right"):
            value = getattr(self, name)
            if value not in {None, "policy", "preserve", "join"}:
                raise ValueError(f"unsupported text transform {name}: {value!r}")
        if (self.input_text is None) != (self.output_text is None):
            raise ValueError(
                "text transform input/output evidence must be supplied together"
            )
        if self.input_text is not None:
            if not isinstance(self.input_text, str) or not isinstance(
                self.output_text, str
            ):
                raise TypeError("text transform input/output evidence must be text")
            if len(self.input_text) != self.input_length:
                raise ValueError("text transform input evidence length is inconsistent")
            if len(self.output_text) != self.output_length:
                raise ValueError("text transform output evidence length is inconsistent")
        if self.transform == "spoken_punctuation":
            if (
                self.target_kind != "punctuation"
                or self.join_left is None
                or self.join_right is None
                or self.input_text is None
                or self.output_text is None
            ):
                raise ValueError(
                    "spoken-punctuation transforms require exact text, a punctuation "
                    "target, and joins"
                )
        elif self.transform == "number_digits":
            if (
                self.target_kind != "number"
                or self.join_left is not None
                or self.join_right is not None
            ):
                raise ValueError(
                    "number transforms require a number target without join metadata"
                )
        elif self.transform in {"lexicon", "hard_replacement"}:
            # A written target is ordinary text: it supplies no join, quote, or
            # sentence-terminal provenance of its own (join metadata is
            # evidence only and lives on the replacement or lexicon decision).
            if (
                self.target_kind != self.transform
                or self.join_left is not None
                or self.join_right is not None
                or self.input_text is None
                or self.output_text is None
            ):
                raise ValueError(
                    f"{self.transform} transforms require exact text and a "
                    "matching target without joins"
                )
        elif self.transform == "literal_veto":
            if (
                self.target_kind
                not in {"punctuation", "number", "lexicon", "hard_replacement"}
                or self.join_left is not None
                or self.join_right is not None
            ):
                raise ValueError(
                    "literal-veto transforms require a lexical target without joins"
                )
        elif (
            self.target_kind is not None
            or self.join_left is not None
            or self.join_right is not None
        ):
            raise ValueError(
                "case transforms cannot carry punctuation/number target metadata"
            )


@dataclass(frozen=True)
class ReplacementRenderDecision:
    """One hard-replacement catalog match and what rendering did with it."""

    entry_id: str
    form: str
    matched_text: str
    written_text: str
    capitalization: ReplacementCapitalization
    join_left: ReplacementJoin
    join_right: ReplacementJoin
    outcome: ReplacementDecisionOutcome
    rendered_text: str
    character_start: int
    character_end: int
    # The two stores are independent keyspaces, so `entry_id` alone does not
    # identify an entry; this says which layer owns it.
    layer: ReplacementLayer = "shipped"
    # A built-in entry the user overrode: same layer and id, not the default.
    customized: bool = False

    def __post_init__(self) -> None:
        _validate_stable_id(self.entry_id, "replacement decision entry")
        if self.layer not in {"shipped", "user"}:
            raise ValueError(f"unsupported replacement layer: {self.layer!r}")
        if type(self.customized) is not bool or (self.customized and self.layer != "shipped"):
            raise ValueError("only a built-in replacement decision can be customized")
        for name in ("form", "matched_text", "written_text", "rendered_text"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"replacement decision {name} must be nonempty")
        if self.capitalization not in {"normal", "literal"}:
            raise ValueError(
                f"unsupported replacement capitalization: {self.capitalization!r}"
            )
        for name in ("join_left", "join_right"):
            if getattr(self, name) not in {"policy", "join"}:
                raise ValueError(f"unsupported replacement {name}: {getattr(self, name)!r}")
        if self.outcome not in {"substituted", "unchanged", "vetoed_by_literal"}:
            raise ValueError(
                f"unsupported replacement decision outcome: {self.outcome!r}"
            )
        for name in ("character_start", "character_end"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"replacement decision {name} must be non-negative")
        if self.character_end <= self.character_start:
            raise ValueError("replacement decision character span is invalid")
        # The span is always final-intrinsic, so it must select exactly the text
        # this decision reports; a mismatch means a tracked range was lost.
        if len(self.rendered_text) != self.character_end - self.character_start:
            raise ValueError("replacement decision span does not select its text")


@dataclass(frozen=True)
class LexiconRenderDecision:
    """One lexicon candidate and what rendering did with it.

    `candidate` is the matcher's value exactly as proposed, in raw-segment
    coordinates: the recognition-side evidence (heard text and phones, the
    winning pronunciation, every score component, its context buckets). The
    other fields are this render's own outcome. Recognition text and document
    text stay separate: `heard` is what was recognized, `expected_visible` the
    exact final-intrinsic text the decision now occupies.
    """

    candidate: LexiconCandidate
    segment_index: int
    disposition: LexiconRenderDisposition
    # Source coordinates in the plan's intrinsic text, like number decisions.
    character_start: int
    character_end: int
    # The raw segment as the lexicon stage saw it: after Whisper's positional
    # case normalization, so it can differ from `heard` in case only.
    stage_input_text: str
    vetoed_by: LexiconVetoSource | None = None
    decision_id: str | None = None
    final_start: int | None = None
    final_end: int | None = None
    expected_visible: str | None = None

    def __post_init__(self) -> None:
        from voice_muffin.lexicon.matcher import LexiconCandidate

        if not isinstance(self.candidate, LexiconCandidate):
            raise TypeError("lexicon decision candidate must be a LexiconCandidate")
        if self.disposition not in LEXICON_RENDER_DISPOSITIONS:
            raise ValueError(f"unsupported lexicon decision disposition: {self.disposition!r}")
        for name in ("segment_index", "character_start", "character_end"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"lexicon decision {name} must be non-negative")
        if (
            self.character_end <= self.character_start
            or self.character_end - self.character_start
            != self.candidate.end - self.candidate.start
        ):
            raise ValueError("lexicon decision source span differs from its candidate")
        if (
            not isinstance(self.stage_input_text, str)
            or len(self.stage_input_text) != self.character_end - self.character_start
            or self.stage_input_text.casefold() != self.candidate.heard.casefold()
        ):
            raise ValueError("lexicon decision stage input differs from its heard text")
        if (self.disposition == "vetoed") != (self.vetoed_by is not None):
            raise ValueError("only a vetoed lexicon decision names what vetoed it")
        if self.vetoed_by not in {None, "number", "punctuation", "literal"}:
            raise ValueError(f"unsupported lexicon veto source: {self.vetoed_by!r}")
        if (self.disposition == "applied") != (self.decision_id is not None):
            raise ValueError("exactly the applied lexicon decisions carry a decision id")
        if self.decision_id is not None:
            _validate_bounded_id(self.decision_id, "lexicon decision id")
        located = (self.final_start, self.final_end, self.expected_visible)
        if any(value is None for value in located):
            if any(value is not None for value in located):
                raise ValueError("a lexicon decision final span needs its visible text")
            if self.disposition == "applied":
                raise ValueError("an applied lexicon decision must locate its output")
            return
        assert self.final_start is not None and self.final_end is not None
        if (
            not isinstance(self.final_start, int)
            or not isinstance(self.final_end, int)
            or isinstance(self.final_start, bool)
            or isinstance(self.final_end, bool)
            or not 0 <= self.final_start < self.final_end
        ):
            raise ValueError("lexicon decision final span is invalid")
        if not isinstance(self.expected_visible, str) or len(
            self.expected_visible
        ) != self.final_end - self.final_start:
            raise ValueError("lexicon decision final span does not select its text")
        # Only an applied decision or an offerable near-miss is placed in final
        # text; anything else is diagnostic evidence about recognition alone.
        if self.disposition in {"vetoed", "near_miss_not_rebasable"} or (
            self.disposition != "applied" and not self.candidate.is_offered
        ):
            raise ValueError("only applied or offerable lexicon decisions are placed")

    @property
    def source_span(self) -> tuple[int, int]:
        return self.character_start, self.character_end

    @property
    def final_span(self) -> tuple[int, int] | None:
        if self.final_start is None or self.final_end is None:
            return None
        return self.final_start, self.final_end

    @property
    def is_applied(self) -> bool:
        return self.disposition == "applied"

    @property
    def is_offered(self) -> bool:
        """Retained for `correct that`: an offerable near-miss that rebased exactly."""

        return self.disposition != "applied" and self.final_span is not None

    # The candidate's recognition-side evidence, named where consumers read it.
    @property
    def heard(self) -> str:
        return self.candidate.heard

    @property
    def heard_phones(self) -> tuple[str, ...]:
        return self.candidate.heard_phones

    @property
    def phones_identity(self) -> str:
        return self.candidate.phones_identity

    @property
    def written(self) -> str:
        return self.candidate.written

    @property
    def entry_source(self) -> str:
        return self.candidate.entry_source

    @property
    def entry_id(self) -> str:
        return self.candidate.entry_id

    @property
    def learned_id(self) -> str | None:
        return self.candidate.learned_id

    @property
    def matched_phones(self) -> tuple[str, ...]:
        return self.candidate.matched_phones

    @property
    def matched_spelling(self) -> str:
        return self.candidate.matched_spelling

    @property
    def matched_source(self) -> str:
        return self.candidate.matched_source

    @property
    def p(self) -> float:
        return self.candidate.p

    @property
    def components(self) -> ScoreComponents:
        return self.candidate.components

    @property
    def score(self) -> float:
        return self.candidate.score

    @property
    def no_op(self) -> bool:
        return self.candidate.no_op

    @property
    def capitalization(self) -> ReplacementCapitalization:
        return self.candidate.capitalization

    @property
    def join_left(self) -> ReplacementJoin:
        return self.candidate.join_left

    @property
    def join_right(self) -> ReplacementJoin:
        return self.candidate.join_right


@dataclass(frozen=True)
class DecisionProvenance:
    """Where one lexicon or hard-replacement occurrence came from and landed.

    The forward span map encloses overlapping edits, which is right for
    annotations and wrong for inversion, so undo never assembles text from
    mapped spans: it replays the render (M129). These records name what a
    replay may suppress, and `consumed_by` links a lexicon output to every
    hard occurrence that matched over it, defining the chains undone together.
    """

    decision_id: str
    stage: DecisionStage
    # Lexicon: vocabulary, learned, or catalog homophone or variant. Hard replacement:
    # shipped or user layer. Ids are unique only within one source.
    entry_source: str
    entry_id: str
    segment_index: int
    outcome: DecisionOutcome
    # Where `stage_input_text` lies in its own stage's input: the raw segment
    # for a lexicon decision, the post-built-in text for a hard replacement.
    stage_span: tuple[int, int]
    # Raw-segment coordinates. Evidence only; it never places text.
    source_span: tuple[int, int]
    stage_input_text: str
    stage_output_text: str
    final_span: tuple[int, int]
    final_text: str
    consumed_by: tuple[str, ...] = ()
    consumption: DecisionConsumption = "none"
    # Hard replacements only: the catalog form that matched.
    form: str | None = None

    def __post_init__(self) -> None:
        _validate_bounded_id(self.decision_id, "decision provenance id")
        if self.stage not in {"lexicon", "hard_replacement"}:
            raise ValueError(f"unsupported decision stage: {self.stage!r}")
        for name in ("entry_source", "entry_id"):
            _validate_bounded_id(getattr(self, name), f"decision provenance {name}")
        if (
            not isinstance(self.segment_index, int)
            or isinstance(self.segment_index, bool)
            or self.segment_index < 0
        ):
            raise ValueError("decision provenance segment index must be non-negative")
        if self.outcome not in {"substituted", "unchanged", "vetoed_by_literal"}:
            raise ValueError(f"unsupported decision outcome: {self.outcome!r}")
        for name, text in (
            ("stage_span", self.stage_input_text),
            ("source_span", None),
            ("final_span", self.final_text),
        ):
            span = getattr(self, name)
            if (
                not isinstance(span, tuple)
                or len(span) != 2
                or not all(
                    isinstance(value, int) and not isinstance(value, bool)
                    for value in span
                )
                or not 0 <= span[0] < span[1]
            ):
                raise ValueError(f"decision provenance {name} must be a nonempty span")
            if text is not None and (
                not isinstance(text, str) or len(text) != span[1] - span[0]
            ):
                raise ValueError(f"decision provenance {name} does not select its text")
        if not isinstance(self.stage_output_text, str) or not self.stage_output_text:
            raise ValueError("decision provenance stage output must be nonempty")
        if not isinstance(self.consumed_by, tuple) or not all(
            isinstance(value, str) and value for value in self.consumed_by
        ):
            raise TypeError("decision provenance consumers must be a tuple of ids")
        if self.consumption not in {"none", "full", "partial", "branching"}:
            raise ValueError(f"unsupported decision consumption: {self.consumption!r}")
        expected = (
            "none"
            if not self.consumed_by
            else "branching"
            if len(self.consumed_by) > 1
            else self.consumption
        )
        if self.consumption != expected or (
            len(self.consumed_by) == 1 and self.consumption not in {"full", "partial"}
        ):
            raise ValueError("decision provenance consumption differs from its consumers")
        if self.stage == "lexicon":
            # A lexicon literal veto is a vetoed decision, never an occurrence.
            if self.outcome == "vetoed_by_literal" or self.form is not None:
                raise ValueError("a lexicon occurrence cannot be a literal veto or a form")
            if self.entry_source not in {
                "vocabulary", "learned", "homophone", "variant", "sound_alike",
            }:
                raise ValueError(
                    "a lexicon occurrence names a vocabulary, learned, homophone, "
                    "variant, or sound-alike entry"
                )
            if self.source_span != self.stage_span:
                raise ValueError("a lexicon occurrence's source span is its own span")
        else:
            if self.entry_source not in {"shipped", "user"}:
                raise ValueError("a hard replacement occurrence names its layer")
            if not isinstance(self.form, str) or not self.form:
                raise ValueError("a hard replacement occurrence names its form")
            # Hard replacements are the final lexical pass: nothing consumes them.
            if self.consumed_by:
                raise ValueError("nothing consumes a hard replacement occurrence")

    @property
    def is_vetoed(self) -> bool:
        return self.outcome == "vetoed_by_literal"


@dataclass(frozen=True)
class CapitalizationOutcome:
    """One typed casing action or explicit reason that no action ran."""

    operation: CapitalizationOperation
    disposition: CapitalizationDisposition
    reason: CapitalizationReason
    count: int = 1
    origin_id: str | None = None

    def __post_init__(self) -> None:
        if self.operation not in {
            "sentence_initial",
            "persistent_upper",
            "persistent_lower",
            "persistent_initial",
            "next_token_upper",
            "next_token_lower",
            "next_token_capitalized",
            "positional_initial_lower",
        }:
            raise ValueError(
                f"unsupported capitalization operation: {self.operation!r}"
            )
        if self.disposition not in {
            "changed",
            "already_satisfied",
            "skipped",
        }:
            raise ValueError(
                f"unsupported capitalization disposition: {self.disposition!r}"
            )
        if self.reason not in {
            "document_start",
            "preceding_terminal_punctuation",
            "spoken_terminal_punctuation",
            "continuation",
            "context_unavailable",
            "context_gapped",
            "guideline_disabled",
            "spoken_terminal_punctuation_disabled",
            "persistent_override",
            "no_cased_character",
            "exact_policy",
            "directive",
            "not_applicable",
        }:
            raise ValueError(
                f"unsupported capitalization reason: {self.reason!r}"
            )
        if (
            not isinstance(self.count, int)
            or isinstance(self.count, bool)
            or self.count < 1
        ):
            raise ValueError("capitalization outcome count must be positive")
        if self.origin_id is not None:
            _validate_bounded_id(
                self.origin_id,
                "capitalization outcome origin",
            )


@dataclass(frozen=True)
class TextCompileFailure:
    identity: ProgramExecutionIdentity
    code: TextCompileFailureCode
    configuration_generation: str
    directive_transition_id: str | None
    directive_state_fingerprint: str | None
    guideline_resolution_id: str | None
    stage: Literal["compile"] = "compile"
    details_code: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError("text compile failure identity must be ProgramExecutionIdentity")
        if self.code not in {
            "invalid_payload",
            "identity_mismatch",
            "transition_basis_mismatch",
            "guideline_basis_mismatch",
            "configuration_mismatch",
            "unsupported_content",
            "overflow",
            "internal_transform_error",
        }:
            raise ValueError(f"unsupported text compile failure code: {self.code!r}")
        if self.stage != "compile":
            raise ValueError("text compile failure stage must be compile")
        _validate_failure_basis(self)


TextPlanCompileResult: TypeAlias = TextPlan | TextCompileFailure


@dataclass(frozen=True)
class TextRenderRequest:
    identity: ProgramExecutionIdentity
    plan: TextPlan
    directive_transition: DirectiveTransitionProposal
    insertion_policy: EffectiveInsertionPolicy
    guidelines: EffectiveTranscriptionGuidelines
    insertion_context: EffectiveInsertionContext
    configuration_generation: str
    # The per-user stores travel on the render input rather than on AppConfig,
    # so an edit reaches the next utterance without a restart. One render uses
    # exactly one immutable snapshot.
    lexicon: LexiconSnapshot | None = None
    # Phonetic candidates proposed before rendering (settled decision 2: the
    # renderer stays pure and only decides which of them survive). Absent or
    # not `ok` means no lexicon stage runs.
    lexicon_proposal: LexiconProposal | None = None


@dataclass(frozen=True)
class TextInsertionProposal:
    proposal_id: str
    identity: ProgramExecutionIdentity
    plan: TextPlan
    rendered_text: str
    intrinsic_span: tuple[int, int]
    final_target_evidence_id: str
    insertion_policy_resolution_id: str
    directive_transition_id: str
    directive_state_fingerprint: str
    guideline_resolution_id: str
    configuration_generation: str
    successor_state_after_success: DirectiveState
    one_shot_slots_to_consume_on_success: frozenset[DirectiveStateSlot]
    boundary_decisions: tuple[BoundaryDecision, ...]
    implicit_changes: tuple[ImplicitTextChange, ...]
    applied_transforms: tuple[AppliedTextTransform, ...]
    number_decisions: tuple[NumberRenderDecision, ...]
    output_length: int
    space_adjustment: BoundarySpaceAdjustment = field(
        default_factory=BoundarySpaceAdjustment
    )
    capitalization_outcomes: tuple[CapitalizationOutcome, ...] = ()
    replacement_decisions: tuple[ReplacementRenderDecision, ...] = ()
    lexicon_decisions: tuple[LexiconRenderDecision, ...] = ()
    # One record per lexicon or hard-replacement occurrence, for replay.
    decision_provenance: tuple[DecisionProvenance, ...] = ()
    # Every directive origin this render consumed, including the outer
    # no-space suppression, so a replay can prove it consumed the same ones.
    consumed_origins: frozenset[DirectiveAxisProvenance] = frozenset()
    trailing_quote_role: QuoteRole | None = None

    def __post_init__(self) -> None:
        _validate_proposal_id(self.proposal_id)
        if not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError("text insertion proposal identity must be ProgramExecutionIdentity")
        if not isinstance(self.plan, TextPlan):
            raise TypeError("text insertion proposal plan must be TextPlan")
        if not isinstance(self.rendered_text, str) or not self.rendered_text:
            raise ValueError("text insertion proposal rendered_text must be nonempty")
        if self.trailing_quote_role not in {None, "opening", "closing"}:
            raise ValueError("text insertion proposal trailing quote role is invalid")
        if (
            self.trailing_quote_role is not None
            and self.rendered_text[-1] not in {"\"", "'", "’"}
        ):
            raise ValueError("text insertion quote intent needs a trailing quote")
        if (
            not isinstance(self.intrinsic_span, tuple)
            or len(self.intrinsic_span) != 2
        ):
            raise TypeError(
                "text insertion proposal intrinsic_span must be a pair"
            )
        intrinsic_start, intrinsic_end = self.intrinsic_span
        if any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in self.intrinsic_span
        ):
            raise TypeError(
                "text insertion proposal intrinsic span values must be integers"
            )
        if not (
            0
            <= intrinsic_start
            <= intrinsic_end
            <= len(self.rendered_text)
        ):
            raise ValueError(
                "text insertion proposal intrinsic span is outside rendered text"
            )
        for name in (
            "final_target_evidence_id",
            "insertion_policy_resolution_id",
            "directive_transition_id",
            "directive_state_fingerprint",
            "guideline_resolution_id",
            "configuration_generation",
        ):
            _validate_bounded_id(
                getattr(self, name),
                f"text insertion proposal {name}",
            )
        validate_directive_state(self.successor_state_after_success)
        if not isinstance(
            self.one_shot_slots_to_consume_on_success,
            frozenset,
        ):
            raise TypeError("proposal one-shot slots to consume must be a frozenset")
        if not isinstance(self.boundary_decisions, tuple) or not all(
            isinstance(value, BoundaryDecision) for value in self.boundary_decisions
        ):
            raise TypeError("proposal boundary decisions must be an immutable tuple")
        if tuple(value.side for value in self.boundary_decisions) != (
            "left",
            "right",
        ):
            raise ValueError("proposal must retain one ordered decision for each boundary")
        if not isinstance(self.implicit_changes, tuple) or not all(
            isinstance(value, ImplicitTextChange) for value in self.implicit_changes
        ):
            raise TypeError("proposal implicit changes must be an immutable tuple")
        if not isinstance(self.applied_transforms, tuple) or not all(
            isinstance(value, AppliedTextTransform) for value in self.applied_transforms
        ):
            raise TypeError("proposal applied transforms must be an immutable tuple")
        if not isinstance(self.number_decisions, tuple) or not all(
            isinstance(value, NumberRenderDecision) for value in self.number_decisions
        ):
            raise TypeError("proposal number decisions must be an immutable tuple")
        if (
            not isinstance(self.output_length, int)
            or isinstance(self.output_length, bool)
            or self.output_length != len(self.rendered_text)
        ):
            raise ValueError("proposal output_length must equal rendered text length")
        if not isinstance(self.space_adjustment, BoundarySpaceAdjustment):
            raise TypeError("proposal space adjustment must be typed")
        if not isinstance(self.capitalization_outcomes, tuple) or not all(
            isinstance(value, CapitalizationOutcome)
            for value in self.capitalization_outcomes
        ):
            raise TypeError(
                "proposal capitalization outcomes must be an immutable tuple"
            )
        if not isinstance(self.replacement_decisions, tuple) or not all(
            isinstance(value, ReplacementRenderDecision)
            for value in self.replacement_decisions
        ):
            raise TypeError(
                "proposal replacement decisions must be an immutable tuple"
            )
        if not isinstance(self.lexicon_decisions, tuple) or not all(
            isinstance(value, LexiconRenderDecision)
            for value in self.lexicon_decisions
        ):
            raise TypeError("proposal lexicon decisions must be an immutable tuple")
        if not isinstance(self.decision_provenance, tuple) or not all(
            isinstance(value, DecisionProvenance)
            for value in self.decision_provenance
        ):
            raise TypeError("proposal decision provenance must be an immutable tuple")
        identifiers = [value.decision_id for value in self.decision_provenance]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("proposal decision ids must be unique")
        if not isinstance(self.consumed_origins, frozenset) or not all(
            isinstance(value, DirectiveAxisProvenance)
            for value in self.consumed_origins
        ):
            raise TypeError("proposal consumed origins must be a frozenset")


@dataclass(frozen=True)
class DirectiveOnlyStateProposal:
    proposal_id: str
    kind: Literal["directive_only"]
    identity: ProgramExecutionIdentity
    directive_transition_id: str
    directive_state_fingerprint: str
    configuration_generation: str
    successor_state: DirectiveState

    def __post_init__(self) -> None:
        _validate_state_only_proposal(self, expected_kind="directive_only")


@dataclass(frozen=True)
class PersistentFailureStateProposal:
    proposal_id: str
    kind: Literal["persistent_payload_failure"]
    identity: ProgramExecutionIdentity
    directive_transition_id: str
    directive_state_fingerprint: str
    configuration_generation: str
    successor_state: DirectiveState
    outer_failure_reason: Literal["quality_payload_required"]

    def __post_init__(self) -> None:
        _validate_state_only_proposal(
            self,
            expected_kind="persistent_payload_failure",
        )
        if self.outer_failure_reason != "quality_payload_required":
            raise ValueError("persistent failure state proposals need the closed outer reason")


TextApplicationProposal: TypeAlias = (
    TextInsertionProposal | DirectiveOnlyStateProposal | PersistentFailureStateProposal
)


@dataclass(frozen=True)
class TextRenderFailure:
    identity: ProgramExecutionIdentity
    code: TextRenderFailureCode
    configuration_generation: str
    final_target_evidence_id: str | None = None
    insertion_policy_resolution_id: str | None = None
    directive_transition_id: str | None = None
    directive_state_fingerprint: str | None = None
    guideline_resolution_id: str | None = None
    stage: Literal["render"] = "render"
    details_code: str | None = None
    number_code: MalformedNumberCode | None = None
    number_decisions: tuple[NumberRenderDecision, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError("text render failure identity must be ProgramExecutionIdentity")
        if self.code not in {
            "invalid_plan",
            "identity_mismatch",
            "target_basis_mismatch",
            "transition_basis_mismatch",
            "guideline_basis_mismatch",
            "configuration_mismatch",
            "unsupported_locale",
            "context_unavailable",
            "malformed_number_phrase",
            "overflow",
            "internal_transform_error",
        }:
            raise ValueError(f"unsupported text render failure code: {self.code!r}")
        if not isinstance(self.number_decisions, tuple) or not all(
            isinstance(value, NumberRenderDecision) for value in self.number_decisions
        ):
            raise TypeError("text render failure number decisions are invalid")
        if self.stage != "render":
            raise ValueError("text render failure stage must be render")
        if self.code == "malformed_number_phrase":
            if self.number_code not in {
                "mixed_words_digits",
                "number_like_tail",
                "ambiguous",
                "out_of_range",
                "unsupported_form",
                "invalid_arrangement",
                "fraction_too_long",
            }:
                raise ValueError("malformed-number render failures require a number_code")
        elif self.number_code is not None:
            raise ValueError("only malformed-number render failures may carry number_code")
        _validate_failure_basis(self)


TextRenderResult: TypeAlias = TextInsertionProposal | TextRenderFailure


@dataclass(frozen=True)
class RenderBasis:
    """Everything one render read, retained as the objects themselves.

    Undo is defined by replaying the render (M128 detail 6, M129 detail 3), so
    a replay consults no live configuration, store, or catalog. User stores
    carry their own lexicon generation and can change before `correct that`,
    so comparing `configuration_generation` would not be enough. Every field
    is a frozen value, so retention is by reference.
    """

    # The inserted variant's request: plan, transition, policy, guidelines,
    # effective insertion context, lexicon snapshot, and lexicon proposal.
    request: TextRenderRequest
    replacement_catalog: EffectiveReplacementCatalog
    spoken_punctuation_catalog: SpokenPunctuationCatalog
    number_catalog: NumberCatalog
    max_render_chars: int
    # What a replay with nothing suppressed must reproduce.
    proposal: TextInsertionProposal

    def __post_init__(self) -> None:
        if not isinstance(self.request, TextRenderRequest):
            raise TypeError("render basis request must be a TextRenderRequest")
        if not isinstance(self.replacement_catalog, EffectiveReplacementCatalog):
            raise TypeError("render basis needs the effective replacement catalog")
        if not isinstance(self.spoken_punctuation_catalog, SpokenPunctuationCatalog):
            raise TypeError("render basis needs the spoken-punctuation catalog")
        if not isinstance(self.number_catalog, NumberCatalog):
            raise TypeError("render basis needs the number catalog")
        if (
            not isinstance(self.max_render_chars, int)
            or isinstance(self.max_render_chars, bool)
            or not 0 < self.max_render_chars <= TEXT_RENDER_HARD_LIMIT
        ):
            raise ValueError("render basis max_render_chars is out of bounds")
        if not isinstance(self.proposal, TextInsertionProposal):
            raise TypeError("render basis proposal must be a TextInsertionProposal")
        if (
            self.proposal.plan is not self.request.plan
            or self.proposal.identity is not self.request.identity
        ):
            raise ValueError("render basis proposal differs from its request")

    @property
    def lexicon_proposal(self) -> LexiconProposal | None:
        """The proposal exactly as the render received it, status included."""

        return self.request.lexicon_proposal


@dataclass(frozen=True)
class AddedLexiconDecision:
    """A lexicon decision a replay adds at a raw-segment span (M129 detail 2).

    The candidate supplies the span, the written form, its capitalization,
    and its join metadata. It is subject to the ordinary step-3 vetoes; a
    vetoed or overlapping addition fails the replay rather than rendering
    something else.
    """

    segment_index: int
    candidate: LexiconCandidate

    def __post_init__(self) -> None:
        from voice_muffin.lexicon.matcher import LexiconCandidate

        if (
            not isinstance(self.segment_index, int)
            or isinstance(self.segment_index, bool)
            or self.segment_index < 0
        ):
            raise ValueError("added lexicon decision segment must be non-negative")
        if not isinstance(self.candidate, LexiconCandidate):
            raise TypeError("added lexicon decision needs a LexiconCandidate")


REPLAY_MAX_PROBES = 262_144


@dataclass(frozen=True)
class RawRangeProbe:
    """A bounded raw-segment range to track during an unchanged replay."""

    segment_index: int
    source_span: tuple[int, int]

    def __post_init__(self) -> None:
        if type(self.segment_index) is not int or self.segment_index < 0:
            raise ValueError("probe segment must be nonnegative")
        if (not isinstance(self.source_span, tuple) or len(self.source_span) != 2
                or any(type(value) is not int for value in self.source_span)
                or not 0 <= self.source_span[0] < self.source_span[1]):
            raise ValueError("probe must have a nonempty raw span")


@dataclass(frozen=True)
class MappedRangeProbe:
    probe: RawRangeProbe
    final_span: tuple[int, int]
    rebasable: bool


@dataclass(frozen=True)
class RenderReplay:
    """One replay of a render basis: an ordinary render result plus evidence."""

    result: TextRenderResult
    # Diagnostic literal vetoes whose text the counterfactual changed. They
    # are dropped from the replay and named here, so the omission is evidence.
    invalidated_vetoes: tuple[str, ...] = ()
    mapped_probes: tuple[MappedRangeProbe, ...] = ()

    @property
    def proposal(self) -> TextInsertionProposal | None:
        return self.result if isinstance(self.result, TextInsertionProposal) else None


@dataclass(frozen=True)
class StateOnlyPreparationFailure:
    identity: ProgramExecutionIdentity
    code: StateOnlyPreparationFailureCode
    directive_transition_id: str
    configuration_generation: str
    stage: Literal["state_only"] = "state_only"
    details_code: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError("state-only failure identity must be ProgramExecutionIdentity")
        if self.code not in {
            "invalid_form",
            "missing_state_only_successor",
            "identity_mismatch",
            "configuration_mismatch",
        }:
            raise ValueError(f"unsupported state-only failure code: {self.code!r}")
        _validate_bounded_id(
            self.directive_transition_id,
            "state-only failure transition",
        )
        _validate_bounded_id(
            self.configuration_generation,
            "state-only failure configuration generation",
        )
        if self.stage != "state_only":
            raise ValueError("state-only failure stage must be state_only")
        if self.details_code is not None:
            _validate_bounded_id(
                self.details_code,
                "state-only failure details",
            )


StateOnlyPreparationResult: TypeAlias = (
    DirectiveOnlyStateProposal | PersistentFailureStateProposal | StateOnlyPreparationFailure
)


def _validate_bounded_id(value: object, context: str) -> None:
    if not isinstance(value, str) or not value or len(value) > _PROVENANCE_ID_MAX_CHARS:
        raise ValueError(f"{context} must be a bounded nonempty string")


def _validate_failure_basis(
    value: TextCompileFailure | TextRenderFailure,
) -> None:
    _validate_bounded_id(
        value.configuration_generation,
        "text failure configuration generation",
    )
    for name in (
        "final_target_evidence_id",
        "insertion_policy_resolution_id",
        "directive_transition_id",
        "directive_state_fingerprint",
        "guideline_resolution_id",
        "details_code",
    ):
        basis = getattr(value, name, None)
        if basis is not None:
            _validate_bounded_id(basis, f"text failure {name}")


def _validate_proposal_id(value: object) -> None:
    _validate_bounded_id(value, "text proposal id")
    assert isinstance(value, str)
    if not value.startswith("text-proposal:"):
        raise ValueError("text proposal id has an unsupported namespace")


def _validate_state_only_proposal(
    value: DirectiveOnlyStateProposal | PersistentFailureStateProposal,
    *,
    expected_kind: str,
) -> None:
    _validate_proposal_id(value.proposal_id)
    if value.kind != expected_kind:
        raise ValueError(f"state-only proposal kind must be {expected_kind!r}")
    identity = value.identity
    if not isinstance(identity, ProgramExecutionIdentity):
        raise TypeError("state-only proposal identity must be ProgramExecutionIdentity")
    for name in (
        "directive_transition_id",
        "directive_state_fingerprint",
        "configuration_generation",
    ):
        _validate_bounded_id(
            getattr(value, name),
            f"state-only proposal {name}",
        )
    validate_directive_state(value.successor_state)


@dataclass(frozen=True)
class CapitalizationGuidelines:
    sentence_initial_caps: bool = True
    after_terminal_punctuation: bool = True

    def __post_init__(self) -> None:
        _validate_bool_fields(self)


@dataclass(frozen=True)
class SpacingGuidelines:
    smart_word_boundary: str = " "

    def __post_init__(self) -> None:
        if not isinstance(self.smart_word_boundary, str):
            raise TypeError("smart_word_boundary must be a string")
        if len(self.smart_word_boundary) > 4:
            raise ValueError("smart_word_boundary exceeds the reviewed four-character bound")


@dataclass(frozen=True)
class CardinalNumberGuidelines:
    style: CardinalNumberStyle = "mixed"
    mixed_minimum: int = 10
    maximum_scale: MaximumNumberScale = "million"

    def __post_init__(self) -> None:
        if self.style not in {"spoken", "mixed", "digits"}:
            raise ValueError(f"unsupported cardinal number style: {self.style!r}")
        if (
            not isinstance(self.mixed_minimum, int)
            or isinstance(self.mixed_minimum, bool)
            or not 0 <= self.mixed_minimum <= 999_999_999
        ):
            raise ValueError("cardinal mixed_minimum must be between 0 and 999999999")
        if self.maximum_scale not in {"hundred", "thousand", "million"}:
            raise ValueError(
                f"unsupported cardinal maximum scale: {self.maximum_scale!r}"
            )


@dataclass(frozen=True)
class DecimalNumberGuidelines:
    style: DecimalNumberStyle = "digits"
    separator: str = "."
    maximum_fraction_digits: int = 12

    def __post_init__(self) -> None:
        if self.style not in {"spoken", "digits"}:
            raise ValueError(f"unsupported decimal number style: {self.style!r}")
        _validate_number_separator(self.separator, "decimal")
        if (
            not isinstance(self.maximum_fraction_digits, int)
            or isinstance(self.maximum_fraction_digits, bool)
            or not 1 <= self.maximum_fraction_digits <= 12
        ):
            raise ValueError("maximum_fraction_digits must be between 1 and 12")


@dataclass(frozen=True)
class GroupingNumberGuidelines:
    enabled: bool = True
    separator: str = ","
    sizes: tuple[int, ...] = (3,)
    minimum_integer_digits: int = 4

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("number grouping enabled must be a boolean")
        _validate_number_separator(self.separator, "grouping")
        if (
            not isinstance(self.sizes, tuple)
            or not self.sizes
            or len(self.sizes) > 4
            or any(
                not isinstance(value, int)
                or isinstance(value, bool)
                or not 1 <= value <= 4
                for value in self.sizes
            )
        ):
            raise ValueError("number grouping sizes must contain one to four values from 1 to 4")
        if (
            not isinstance(self.minimum_integer_digits, int)
            or isinstance(self.minimum_integer_digits, bool)
            or not 1 <= self.minimum_integer_digits <= 12
        ):
            raise ValueError("grouping minimum_integer_digits must be between 1 and 12")


@dataclass(frozen=True)
class YearNumberGuidelines:
    style: YearNumberStyle = "digits"
    minimum: int = 1900
    maximum: int = 2100
    grouping: bool = False

    def __post_init__(self) -> None:
        if self.style not in {"spoken", "digits"}:
            raise ValueError(f"unsupported year number style: {self.style!r}")
        if any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in (self.minimum, self.maximum)
        ):
            raise TypeError("year number bounds must be integers")
        if not 0 <= self.minimum <= self.maximum <= 999_999_999:
            raise ValueError("year number bounds are invalid")
        if type(self.grouping) is not bool:
            raise TypeError("year number grouping must be a boolean")


@dataclass(frozen=True)
class NumberGuidelines:
    automatic: bool = True
    cardinal: CardinalNumberGuidelines = field(
        default_factory=CardinalNumberGuidelines
    )
    decimal: DecimalNumberGuidelines = field(
        default_factory=DecimalNumberGuidelines
    )
    grouping: GroupingNumberGuidelines = field(
        default_factory=GroupingNumberGuidelines
    )
    year: YearNumberGuidelines = field(default_factory=YearNumberGuidelines)

    def __post_init__(self) -> None:
        if type(self.automatic) is not bool:
            raise TypeError("automatic number conversion must be a boolean")
        expected = {
            "cardinal": CardinalNumberGuidelines,
            "decimal": DecimalNumberGuidelines,
            "grouping": GroupingNumberGuidelines,
            "year": YearNumberGuidelines,
        }
        for name, value_type in expected.items():
            if not isinstance(getattr(self, name), value_type):
                raise TypeError(f"number {name} guidelines are invalid")
        if self.decimal.separator == self.grouping.separator:
            raise ValueError("decimal and grouping separators must differ")


@dataclass(frozen=True)
class PunctuationGuidelines:
    spoken_punctuation_enabled: bool = True

    def __post_init__(self) -> None:
        _validate_bool_fields(self)


@dataclass(frozen=True)
class TranscriptionGuidelines:
    id: str
    locale: str
    capitalization: CapitalizationGuidelines
    spacing: SpacingGuidelines
    numbers: NumberGuidelines
    punctuation: PunctuationGuidelines

    def __post_init__(self) -> None:
        _validate_stable_id(self.id, "guideline baseline")
        if (
            not isinstance(self.locale, str)
            or len(self.locale) > _LOCALE_MAX_CHARS
            or not _LOCALE_RE.fullmatch(self.locale)
        ):
            raise ValueError(f"unsupported transcription-guideline locale: {self.locale!r}")
        if not isinstance(self.capitalization, CapitalizationGuidelines):
            raise TypeError("capitalization guidelines are invalid")
        if not isinstance(self.spacing, SpacingGuidelines):
            raise TypeError("spacing guidelines are invalid")
        if not isinstance(self.numbers, NumberGuidelines):
            raise TypeError("number guidelines are invalid")
        if not isinstance(self.punctuation, PunctuationGuidelines):
            raise TypeError("punctuation guidelines are invalid")


@dataclass(frozen=True)
class CapitalizationOverlay:
    sentence_initial_caps: bool | None = None
    after_terminal_punctuation: bool | None = None

    def __post_init__(self) -> None:
        _validate_optional_bool_fields(self)


@dataclass(frozen=True)
class SpacingOverlay:
    smart_word_boundary: str | None = None

    def __post_init__(self) -> None:
        if self.smart_word_boundary is not None:
            SpacingGuidelines(self.smart_word_boundary)


@dataclass(frozen=True)
class CardinalNumberOverlay:
    style: CardinalNumberStyle | None = None
    mixed_minimum: int | None = None
    maximum_scale: MaximumNumberScale | None = None

    def __post_init__(self) -> None:
        if self.style is not None and self.style not in {"spoken", "mixed", "digits"}:
            raise ValueError(f"unsupported cardinal number style: {self.style!r}")
        if self.mixed_minimum is not None:
            CardinalNumberGuidelines(mixed_minimum=self.mixed_minimum)
        if self.maximum_scale is not None:
            CardinalNumberGuidelines(maximum_scale=self.maximum_scale)


@dataclass(frozen=True)
class DecimalNumberOverlay:
    style: DecimalNumberStyle | None = None
    separator: str | None = None
    maximum_fraction_digits: int | None = None

    def __post_init__(self) -> None:
        if self.style is not None and self.style not in {"spoken", "digits"}:
            raise ValueError(f"unsupported decimal number style: {self.style!r}")
        if self.separator is not None:
            _validate_number_separator(self.separator, "decimal")
        if self.maximum_fraction_digits is not None:
            DecimalNumberGuidelines(
                maximum_fraction_digits=self.maximum_fraction_digits
            )


@dataclass(frozen=True)
class GroupingNumberOverlay:
    enabled: bool | None = None
    separator: str | None = None
    sizes: tuple[int, ...] | None = None
    minimum_integer_digits: int | None = None

    def __post_init__(self) -> None:
        if self.enabled is not None and type(self.enabled) is not bool:
            raise TypeError("number grouping enabled must be a boolean")
        if self.separator is not None:
            _validate_number_separator(self.separator, "grouping")
        if self.sizes is not None:
            GroupingNumberGuidelines(sizes=self.sizes)
        if self.minimum_integer_digits is not None:
            GroupingNumberGuidelines(
                minimum_integer_digits=self.minimum_integer_digits
            )


@dataclass(frozen=True)
class YearNumberOverlay:
    style: YearNumberStyle | None = None
    minimum: int | None = None
    maximum: int | None = None
    grouping: bool | None = None

    def __post_init__(self) -> None:
        if self.style is not None and self.style not in {"spoken", "digits"}:
            raise ValueError(f"unsupported year number style: {self.style!r}")
        if self.minimum is not None and (
            not isinstance(self.minimum, int)
            or isinstance(self.minimum, bool)
            or not 0 <= self.minimum <= 999_999_999
        ):
            raise ValueError("year minimum is invalid")
        if self.maximum is not None and (
            not isinstance(self.maximum, int)
            or isinstance(self.maximum, bool)
            or not 0 <= self.maximum <= 999_999_999
        ):
            raise ValueError("year maximum is invalid")
        if self.grouping is not None and type(self.grouping) is not bool:
            raise TypeError("year grouping must be a boolean")


@dataclass(frozen=True)
class NumberOverlay:
    automatic: bool | None = None
    cardinal: CardinalNumberOverlay | None = None
    decimal: DecimalNumberOverlay | None = None
    grouping: GroupingNumberOverlay | None = None
    year: YearNumberOverlay | None = None

    def __post_init__(self) -> None:
        if self.automatic is not None and type(self.automatic) is not bool:
            raise TypeError("automatic number conversion must be a boolean")
        expected = {
            "cardinal": CardinalNumberOverlay,
            "decimal": DecimalNumberOverlay,
            "grouping": GroupingNumberOverlay,
            "year": YearNumberOverlay,
        }
        for name, value_type in expected.items():
            value = getattr(self, name)
            if value is not None and not isinstance(value, value_type):
                raise TypeError(f"number {name} overlay is invalid")
        if (
            self.decimal is not None
            and self.grouping is not None
            and self.decimal.separator is not None
            and self.decimal.separator == self.grouping.separator
        ):
            raise ValueError("decimal and grouping overlay separators must differ")
        if (
            self.year is not None
            and self.year.minimum is not None
            and self.year.maximum is not None
            and self.year.minimum > self.year.maximum
        ):
            raise ValueError("year number overlay bounds are reversed")


@dataclass(frozen=True)
class PunctuationOverlay:
    spoken_punctuation_enabled: bool | None = None

    def __post_init__(self) -> None:
        _validate_optional_bool_fields(self)


@dataclass(frozen=True)
class TranscriptionGuidelineOverlay:
    capitalization: CapitalizationOverlay | None = None
    spacing: SpacingOverlay | None = None
    numbers: NumberOverlay | None = None
    punctuation: PunctuationOverlay | None = None

    def __post_init__(self) -> None:
        expected = {
            "capitalization": CapitalizationOverlay,
            "spacing": SpacingOverlay,
            "numbers": NumberOverlay,
            "punctuation": PunctuationOverlay,
        }
        for name, value_type in expected.items():
            value = getattr(self, name)
            if value is not None and not isinstance(value, value_type):
                raise TypeError(f"{name} overlay is invalid")
        if not self.property_values:
            raise ValueError("transcription guideline overlay must set at least one property")

    @property
    def property_values(
        self,
    ) -> tuple[tuple[GuidelinePropertyPath, object], ...]:
        values: list[tuple[GuidelinePropertyPath, object]] = []
        capitalization = self.capitalization
        if capitalization is not None and capitalization.sentence_initial_caps is not None:
            values.append(
                (
                    "capitalization.sentence_initial_caps",
                    capitalization.sentence_initial_caps,
                )
            )
        if capitalization is not None and capitalization.after_terminal_punctuation is not None:
            values.append(
                (
                    "capitalization.after_terminal_punctuation",
                    capitalization.after_terminal_punctuation,
                )
            )
        spacing = self.spacing
        if spacing is not None and spacing.smart_word_boundary is not None:
            values.append(
                (
                    "spacing.smart_word_boundary",
                    spacing.smart_word_boundary,
                )
            )
        numbers = self.numbers
        if numbers is not None and numbers.automatic is not None:
            values.append(("numbers.automatic", numbers.automatic))
        if numbers is not None and numbers.cardinal is not None:
            cardinal = numbers.cardinal
            if cardinal.style is not None:
                values.append(("numbers.cardinal.style", cardinal.style))
            if cardinal.mixed_minimum is not None:
                values.append(
                    ("numbers.cardinal.mixed_minimum", cardinal.mixed_minimum)
                )
            if cardinal.maximum_scale is not None:
                values.append(
                    ("numbers.cardinal.maximum_scale", cardinal.maximum_scale)
                )
        if numbers is not None and numbers.decimal is not None:
            decimal = numbers.decimal
            if decimal.style is not None:
                values.append(("numbers.decimal.style", decimal.style))
            if decimal.separator is not None:
                values.append(("numbers.decimal.separator", decimal.separator))
            if decimal.maximum_fraction_digits is not None:
                values.append(
                    (
                        "numbers.decimal.maximum_fraction_digits",
                        decimal.maximum_fraction_digits,
                    )
                )
        if numbers is not None and numbers.grouping is not None:
            grouping = numbers.grouping
            if grouping.enabled is not None:
                values.append(("numbers.grouping.enabled", grouping.enabled))
            if grouping.separator is not None:
                values.append(("numbers.grouping.separator", grouping.separator))
            if grouping.sizes is not None:
                values.append(("numbers.grouping.sizes", grouping.sizes))
            if grouping.minimum_integer_digits is not None:
                values.append(
                    (
                        "numbers.grouping.minimum_integer_digits",
                        grouping.minimum_integer_digits,
                    )
                )
        if numbers is not None and numbers.year is not None:
            year = numbers.year
            if year.style is not None:
                values.append(("numbers.year.style", year.style))
            if year.minimum is not None:
                values.append(("numbers.year.minimum", year.minimum))
            if year.maximum is not None:
                values.append(("numbers.year.maximum", year.maximum))
            if year.grouping is not None:
                values.append(("numbers.year.grouping", year.grouping))
        punctuation = self.punctuation
        if punctuation is not None and punctuation.spoken_punctuation_enabled is not None:
            values.append(
                (
                    "punctuation.spoken_punctuation_enabled",
                    punctuation.spoken_punctuation_enabled,
                )
            )
        return tuple(values)


@dataclass(frozen=True)
class NamedGuidelineOverlay:
    id: str
    values: TranscriptionGuidelineOverlay

    def __post_init__(self) -> None:
        _validate_stable_id(self.id, "guideline overlay")
        if not isinstance(self.values, TranscriptionGuidelineOverlay):
            raise TypeError("named guideline overlay values are invalid")


@dataclass(frozen=True)
class ProfileGuidelineOverlay:
    profile_id: str
    overlay: NamedGuidelineOverlay

    def __post_init__(self) -> None:
        _validate_stable_id(self.profile_id, "profile")
        if not isinstance(self.overlay, NamedGuidelineOverlay):
            raise TypeError("profile guideline overlay is invalid")


@dataclass(frozen=True)
class ContextGuidelineOverlay:
    id: str
    source: GuidelineContextSource
    when: ContextPredicate
    values: TranscriptionGuidelineOverlay

    def __post_init__(self) -> None:
        _validate_stable_id(self.id, "context guideline overlay")
        if self.source not in {
            "endpoint",
            "execution_observation",
        }:
            raise ValueError(f"unsupported guideline context source: {self.source!r}")
        if not isinstance(self.when, ContextPredicate):
            raise TypeError("context guideline predicate is invalid")
        if not self.when.configured_keys:
            raise ValueError("context guideline overlays cannot use an empty predicate")
        if not isinstance(self.values, TranscriptionGuidelineOverlay):
            raise TypeError("context guideline values are invalid")


@dataclass(frozen=True)
class TranscriptionGuidelineConfiguration:
    schema_version: Literal[2]
    baseline: TranscriptionGuidelines
    fallback_locale: str | None
    user_defaults: NamedGuidelineOverlay | None
    profiles: tuple[ProfileGuidelineOverlay, ...]
    endpoint_overlays: tuple[ContextGuidelineOverlay, ...]
    observation_overlays: tuple[ContextGuidelineOverlay, ...]
    semantic_digest: str

    def __post_init__(self) -> None:
        if self.schema_version != 2:
            raise ValueError("transcription-guideline configuration schema_version must be 2")
        if not isinstance(self.baseline, TranscriptionGuidelines):
            raise TypeError("transcription guideline baseline is invalid")
        if self.fallback_locale is not None and (
            not isinstance(self.fallback_locale, str)
            or len(self.fallback_locale) > _LOCALE_MAX_CHARS
            or not _LOCALE_RE.fullmatch(self.fallback_locale)
        ):
            raise ValueError(f"unsupported guideline fallback locale: {self.fallback_locale!r}")
        if (
            self.fallback_locale is not None
            and self.fallback_locale.casefold() != self.baseline.locale.casefold()
        ):
            raise ValueError("the declared guideline fallback must name the loaded baseline locale")
        if self.user_defaults is not None and not isinstance(
            self.user_defaults,
            NamedGuidelineOverlay,
        ):
            raise TypeError("user-default guideline overlay is invalid")
        if not isinstance(self.profiles, tuple) or not all(
            isinstance(value, ProfileGuidelineOverlay) for value in self.profiles
        ):
            raise TypeError("profile guideline overlays must be an immutable tuple")
        if not isinstance(self.endpoint_overlays, tuple) or not all(
            isinstance(value, ContextGuidelineOverlay) and value.source == "endpoint"
            for value in self.endpoint_overlays
        ):
            raise TypeError("endpoint guideline overlays are invalid")
        if not isinstance(self.observation_overlays, tuple) or not all(
            isinstance(value, ContextGuidelineOverlay) and value.source == "execution_observation"
            for value in self.observation_overlays
        ):
            raise TypeError("observation guideline overlays are invalid")
        ids = [
            *([] if self.user_defaults is None else [self.user_defaults.id]),
            *(value.overlay.id for value in self.profiles),
            *(value.id for value in self.endpoint_overlays),
            *(value.id for value in self.observation_overlays),
        ]
        if len(ids) != len(set(ids)):
            raise ValueError("guideline overlay ids must be globally unique")
        profile_ids = tuple(value.profile_id for value in self.profiles)
        if len(profile_ids) != len(set(profile_ids)):
            raise ValueError("guideline profile ids must be unique")
        if not isinstance(self.semantic_digest, str) or not _SHA256_RE.fullmatch(
            self.semantic_digest
        ):
            raise ValueError("guideline semantic digest must be a lowercase SHA-256")


@dataclass(frozen=True)
class GuidelinePropertySource:
    property_path: GuidelinePropertyPath
    overlay_id: str

    def __post_init__(self) -> None:
        if self.property_path not in GUIDELINE_PROPERTY_PATHS:
            raise ValueError(f"unsupported guideline property path: {self.property_path!r}")
        if not isinstance(self.overlay_id, str) or not self.overlay_id:
            raise ValueError("guideline property source overlay_id must not be empty")


@dataclass(frozen=True)
class DirectiveStatePropertySource:
    state_slot: DirectiveStateSlot
    origin_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.origin_id, str) or not self.origin_id:
            raise ValueError("directive guideline origin_id must not be empty")


@dataclass(frozen=True)
class DirectiveGuidelineOverlay:
    caps: CapsMode
    next_token_case: NextTokenCase | None
    word_join: WordJoinMode
    suppress_next_boundary: bool
    next_number_style: NumberStyle | None
    literal_next: bool
    sources: tuple[DirectiveStatePropertySource, ...]

    def __post_init__(self) -> None:
        if self.caps not in {"normal", "initial", "upper", "lower"}:
            raise ValueError("directive guideline caps value is invalid")
        if self.next_token_case not in {
            None,
            "capitalized",
            "upper",
            "lower",
        }:
            raise ValueError("directive guideline next_token_case is invalid")
        if self.word_join not in {"preserve", "join"}:
            raise ValueError("directive guideline word_join is invalid")
        if type(self.suppress_next_boundary) is not bool:
            raise TypeError("directive guideline suppress_next_boundary must be boolean")
        if self.next_number_style not in {None, "digits"}:
            raise ValueError("directive guideline next_number_style is invalid")
        if type(self.literal_next) is not bool:
            raise TypeError("directive guideline literal_next must be boolean")
        if not isinstance(self.sources, tuple) or not all(
            isinstance(value, DirectiveStatePropertySource) for value in self.sources
        ):
            raise TypeError("directive guideline sources must be an immutable tuple")

    @property
    def has_active_override(self) -> bool:
        return (
            self.caps != "normal"
            or self.next_token_case is not None
            or self.word_join != "preserve"
            or self.suppress_next_boundary
            or self.next_number_style is not None
            or self.literal_next
        )


@dataclass(frozen=True)
class ExplicitOperationOverlay:
    id: str
    values: TranscriptionGuidelineOverlay | None = None
    force_exact_spelling: bool = False
    literal: bool = False

    def __post_init__(self) -> None:
        _validate_stable_id(self.id, "explicit operation overlay")
        if self.values is not None and not isinstance(
            self.values,
            TranscriptionGuidelineOverlay,
        ):
            raise TypeError("explicit-operation guideline values are invalid")
        for name in ("force_exact_spelling", "literal"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"explicit-operation {name} must be a boolean")
        if self.values is None and not self.force_exact_spelling and not self.literal:
            raise ValueError("explicit-operation overlay must declare an instruction")


@dataclass(frozen=True)
class EffectiveTranscriptionGuidelines:
    resolution_id: str
    identity: ProgramExecutionIdentity
    final_target_evidence_id: str
    values: TranscriptionGuidelines
    requested_locale: str
    locale_fallback_used: bool
    applied_overlays: tuple[str, ...]
    property_sources: tuple[GuidelinePropertySource, ...]
    directive_overlay: DirectiveGuidelineOverlay
    directive_transition_id: str
    directive_state_fingerprint: str
    configuration_generation: str
    explicit_operation_id: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "resolution_id",
            "final_target_evidence_id",
            "requested_locale",
            "directive_transition_id",
            "directive_state_fingerprint",
            "configuration_generation",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"effective transcription guideline {name} must not be empty")
        if not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError("effective guideline identity must be a ProgramExecutionIdentity")
        if not isinstance(self.values, TranscriptionGuidelines):
            raise TypeError("effective guideline values are invalid")
        if type(self.locale_fallback_used) is not bool:
            raise TypeError("locale_fallback_used must be a boolean")
        if not isinstance(self.applied_overlays, tuple) or not all(
            isinstance(value, str) and value for value in self.applied_overlays
        ):
            raise TypeError("applied guideline overlays must be an immutable tuple")
        if len(self.applied_overlays) != len(set(self.applied_overlays)):
            raise ValueError("applied guideline overlay ids must be unique")
        if not isinstance(self.property_sources, tuple) or not all(
            isinstance(value, GuidelinePropertySource) for value in self.property_sources
        ):
            raise TypeError("guideline property sources must be an immutable tuple")
        paths = tuple(value.property_path for value in self.property_sources)
        if set(paths) != GUIDELINE_PROPERTY_PATHS or len(paths) != len(GUIDELINE_PROPERTY_PATHS):
            raise ValueError("every effective guideline property needs exactly one source")
        if not isinstance(self.directive_overlay, DirectiveGuidelineOverlay):
            raise TypeError("effective directive guideline overlay is invalid")
        if self.explicit_operation_id is not None and (
            not isinstance(self.explicit_operation_id, str) or not self.explicit_operation_id
        ):
            raise ValueError("explicit operation id must not be empty")


def _validate_bool_fields(value: object) -> None:
    for name in value.__dataclass_fields__:  # type: ignore[attr-defined]
        if type(getattr(value, name)) is not bool:
            raise TypeError(f"{name} must be a boolean")


def _validate_number_separator(value: str, context: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 1
        or value not in {".", ",", " ", "\u00a0", "\u202f"}
    ):
        raise ValueError(
            f"{context} number separator must be dot, comma, space, NBSP, or narrow NBSP"
        )


def _validate_optional_bool_fields(value: object) -> None:
    for name in value.__dataclass_fields__:  # type: ignore[attr-defined]
        field_value = getattr(value, name)
        if field_value is not None and type(field_value) is not bool:
            raise TypeError(f"{name} must be a boolean")


def _validate_stable_id(value: str, context: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) > _STABLE_ID_MAX_CHARS
        or not _STABLE_ID_RE.fullmatch(value)
    ):
        raise ValueError(f"{context} id must be stable and nonempty")


__all__ = [
    "GUIDELINE_PROPERTY_PATHS",
    "LEXICON_RENDER_DISPOSITIONS",
    "REPLAY_MAX_PROBES",
    "TEXT_RENDER_HARD_LIMIT",
    "AddedLexiconDecision",
    "AppliedTextTransform",
    "AppliedTransformKind",
    "BoundaryControlKind",
    "BoundaryDecision",
    "BoundaryDecisionStatus",
    "BoundarySide",
    "BoundarySpaceAdjustment",
    "BoundarySpaceReason",
    "BoundarySpaceSideAdjustment",
    "BoundarySpaceSideStatus",
    "CapitalizationDisposition",
    "CapitalizationGuidelines",
    "CapitalizationOperation",
    "CapitalizationOutcome",
    "CapitalizationOverlay",
    "CapitalizationReason",
    "CardinalNumberGuidelines",
    "CardinalNumberOverlay",
    "CardinalNumberStyle",
    "ContextGuidelineOverlay",
    "DecimalNumberGuidelines",
    "DecimalNumberOverlay",
    "DecimalNumberStyle",
    "DecisionConsumption",
    "DecisionOutcome",
    "DecisionProvenance",
    "DecisionStage",
    "DefaultNumberStyle",
    "DirectiveGuidelineOverlay",
    "DirectiveOnlyStateProposal",
    "DirectiveStatePropertySource",
    "EffectiveTranscriptionGuidelines",
    "ExplicitOperationOverlay",
    "GroupingNumberGuidelines",
    "GroupingNumberOverlay",
    "GuidelineContextSource",
    "GuidelinePropertyPath",
    "GuidelinePropertySource",
    "ImplicitTextChange",
    "ImplicitTextChangeKind",
    "LexicalTargetKind",
    "LexiconRenderDecision",
    "LexiconRenderDisposition",
    "LexiconVetoSource",
    "MappedRangeProbe",
    "NamedGuidelineOverlay",
    "NumberGuidelines",
    "NumberOverlay",
    "NumberRenderDecision",
    "PersistentFailureStateProposal",
    "ProfileGuidelineOverlay",
    "PunctuationGuidelines",
    "PunctuationOverlay",
    "RawRangeProbe",
    "RenderBasis",
    "RenderReplay",
    "ReplacementDecisionOutcome",
    "ReplacementRenderDecision",
    "SpacingGuidelines",
    "SpacingOverlay",
    "StateOnlyPreparationFailure",
    "StateOnlyPreparationFailureCode",
    "StateOnlyPreparationResult",
    "TextApplicationProposal",
    "TextCompileFailure",
    "TextCompileFailureCode",
    "TextInsertionProposal",
    "TextJoin",
    "TextPart",
    "TextPartProvenance",
    "TextPartProvenanceKind",
    "TextPartRole",
    "TextPlan",
    "TextPlanCompileResult",
    "TextPlanSegment",
    "TextRenderFailure",
    "TextRenderFailureCode",
    "TextRenderRequest",
    "TextRenderResult",
    "TextTransform",
    "TranscriptionGuidelineConfiguration",
    "TranscriptionGuidelineOverlay",
    "TranscriptionGuidelines",
    "YearNumberGuidelines",
    "YearNumberOverlay",
    "YearNumberStyle",
    "character_text_part_role",
    "contains_cased_character",
]
