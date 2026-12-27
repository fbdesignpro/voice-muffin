# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from hashlib import sha256
from typing import TYPE_CHECKING, Literal

from voice_muffin.commands.model import ProgramExecutionIdentity
from voice_muffin.context.directive_state import (
    AppliedDirectiveStateOrigin,
    DirectiveAxisProvenance,
    DirectiveState,
    DirectiveStateSlot,
    directive_state_fingerprint,
)
from voice_muffin.directives.interpreter import (
    DirectiveTransitionProposal,
    successor_after_text,
)
from voice_muffin.insertion.context_view import EffectiveInsertionContext
from voice_muffin.insertion.model import EffectiveInsertionPolicy
from voice_muffin.number_parsing import (
    NumberCatalog,
    load_default_number_catalog,
)
from voice_muffin.recognition.model import (
    RecognitionPositionalCaseCandidate,
    is_canonical_recognition_text,
)
from voice_muffin.transcription.model import (
    REPLAY_MAX_PROBES,
    TEXT_RENDER_HARD_LIMIT,
    AddedLexiconDecision,
    AppliedTextTransform,
    BoundaryDecision,
    BoundarySide,
    BoundarySpaceAdjustment,
    BoundarySpaceReason,
    BoundarySpaceSideAdjustment,
    CapitalizationDisposition,
    CapitalizationOperation,
    CapitalizationOutcome,
    CapitalizationReason,
    DecisionConsumption,
    DecisionProvenance,
    DecisionStage,
    DirectiveOnlyStateProposal,
    EffectiveTranscriptionGuidelines,
    ImplicitTextChange,
    LexicalTargetKind,
    LexiconRenderDecision,
    LexiconRenderDisposition,
    LexiconVetoSource,
    MappedRangeProbe,
    NumberGuidelines,
    NumberRenderDecision,
    PersistentFailureStateProposal,
    RawRangeProbe,
    RenderBasis,
    RenderReplay,
    ReplacementDecisionOutcome,
    ReplacementRenderDecision,
    StateOnlyPreparationFailure,
    StateOnlyPreparationFailureCode,
    StateOnlyPreparationResult,
    TextInsertionProposal,
    TextJoin,
    TextPart,
    TextPartProvenance,
    TextPlan,
    TextPlanSegment,
    TextRenderFailure,
    TextRenderFailureCode,
    TextRenderRequest,
    TextRenderResult,
    character_text_part_role,
    contains_cased_character,
)
from voice_muffin.transcription.numbers import (
    CanonicalNumberPhrase,
    MalformedNumberCode,
    MalformedNumberPhrase,
    format_number_parse,
    scan_number_phrases,
)
from voice_muffin.transcription.punctuation import (
    SpokenPunctuationCatalog,
    SpokenPunctuationMatch,
    find_spoken_punctuation,
    load_default_spoken_punctuation_catalog,
)
from voice_muffin.transcription.replacements import (
    EffectiveReplacementCatalog,
    ReplacementCatalog,
    ReplacementEntry,
    ReplacementLayer,
    ReplacementMatch,
    find_replacement_matches,
    load_default_replacement_catalog,
)
from voice_muffin.transcription.span_map import SpanEdit, SpanMap

if TYPE_CHECKING:
    # Type-checking only: voice_muffin.lexicon.model imports
    # voice_muffin.transcription.replacements, so a module-scope import back
    # would only resolve in one import order. The runtime checks use
    # function-local imports instead.
    from voice_muffin.lexicon.matcher import LexiconCandidate
    from voice_muffin.lexicon.model import LexiconSnapshot
    from voice_muffin.lexicon.proposal import LexiconProposal

# Google Docs can expose square bullets as U+25AA (▪) or U+25A0 (■);
# both begin a new item for sentence capitalization and smart spacing.
_LIST_ITEM_MARKERS = frozenset("•◦▪■")
_TERMINAL_PUNCTUATION = frozenset(".!?…") | _LIST_ITEM_MARKERS
_OPENING_QUOTE_MARKS = frozenset("“‘«‹")
_CLOSING_QUOTE_MARKS = frozenset("”»›")
# Brackets that begin a word for smart-spacing purposes. "<" is deliberately
# excluded: it appears in comparisons and markup where "a<b" must not gain a
# space.
_OPENING_BRACKETS = frozenset("([{")
_OPENING_PUNCTUATION = frozenset("([{<") | _OPENING_QUOTE_MARKS
_CLOSING_PUNCTUATION = (
    frozenset(")]}>.,!?;:，。！？；：") | _CLOSING_QUOTE_MARKS
)
_CLOSING_BRACKETS = frozenset(")]}")
# Percent joins a preceding number, but a following word still needs a smart
# boundary when the symbol comes from captured context. Equals likewise ends
# an expression operand and needs a boundary before following dictation.
_TRAILING_BOUNDARY_PUNCTUATION = (
    _TERMINAL_PUNCTUATION
    | frozenset(",;:%=")
    | _CLOSING_BRACKETS
    | _CLOSING_QUOTE_MARKS
)
_AMBIGUOUS_QUOTES = frozenset("\"'’")
_AMBIGUOUS_APOSTROPHES = frozenset("'’")

_QuoteRole = Literal["opening", "closing", "ambiguous"]
_KnownQuoteRole = Literal["opening", "closing"]
_BoundaryOutcome = Literal["boundary", "join", "ambiguous_boundary"]


@dataclass(frozen=True)
class _LexicalReplacement:
    start: int
    end: int
    output: str
    join_left: bool
    join_right: bool
    target_kind: LexicalTargetKind
    external_join_left: TextJoin | None = None
    external_join_right: TextJoin | None = None
    origin_id: str | None = None


@dataclass(frozen=True)
class _LexicalRewrite:
    """The built-in lexical pass, with exact positions for what it rewrote."""

    text: str
    sentence_boundaries: tuple[int, ...]
    leading_replacement: _LexicalReplacement | None
    trailing_replacement: _LexicalReplacement | None
    span_map: SpanMap
    # Hard replacements match between these, never across them.
    punctuation_output_spans: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class _ReplacementRecord:
    """One catalog match while its span is carried to final coordinates."""

    entry: ReplacementEntry
    form: str
    matched_text: str
    outcome: ReplacementDecisionOutcome
    start: int
    end: int
    layer: ReplacementLayer = "shipped"
    # Provenance: where the match lay in the post-built-in text it was found
    # in, which segment that was, and the raw-segment range it came from.
    stage_start: int = 0
    stage_end: int = 0
    segment_index: int = 0
    source_start: int = 0
    source_end: int = 0
    decision_id: str = ""

    @property
    def is_protected(self) -> bool:
        return (
            self.outcome != "vetoed_by_literal"
            and self.entry.capitalization == "literal"
        )

    @property
    def origin_id(self) -> str:
        return _replacement_origin_id(self.layer, self.entry.id)


@dataclass(frozen=True)
class _LexiconOutcome:
    """One proposed candidate after pipeline step 3, in raw-segment coordinates."""

    candidate: LexiconCandidate
    disposition: LexiconRenderDisposition
    # The raw segment as this stage saw it, after positional-case normalization.
    stage_input_text: str
    vetoed_by: LexiconVetoSource | None = None
    decision_id: str | None = None


@dataclass(frozen=True)
class _LexiconRecord:
    """One lexicon decision while its span is carried to final coordinates."""

    outcome: _LexiconOutcome
    segment_index: int
    # Where the raw segment starts in the plan's intrinsic text.
    source_offset: int
    disposition: LexiconRenderDisposition
    # The tracked span; None when the decision is not placed in final text.
    start: int | None = None
    end: int | None = None
    protected: bool = False
    consumed_by: tuple[str, ...] = ()
    consumption: DecisionConsumption = "none"


def _decision_id(
    stage: DecisionStage,
    segment_index: int,
    stage_span: tuple[int, int],
    entry_source: str,
    entry_id: str,
) -> str:
    """Name one occurrence from the render basis alone.

    A check replay therefore reproduces it and a suppressed replay can name
    it; an occurrence that suppression shifts keeps its recorded id.
    """

    encoded = json.dumps(
        [stage, segment_index, stage_span[0], stage_span[1], entry_source, entry_id],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return "decision:" + sha256(b"voice-muffin.decision.v1\0" + encoded).hexdigest()[:32]


def _lexicon_origin_id(candidate: LexiconCandidate) -> str:
    """Name one lexicon entry; vocabulary and learned ids are separate keyspaces."""

    return f"lexicon:{candidate.entry_source}:{candidate.entry_id}"


def _replacement_origin_id(layer: ReplacementLayer, entry_id: str) -> str:
    """Name one entry across both stores; ids are unique only within a layer."""

    if layer == "shipped":
        return f"replacement:{entry_id}"
    return f"replacement:user:{entry_id}"


@dataclass(frozen=True)
class _ReplacementStage:
    text: str
    span_map: SpanMap
    transforms: tuple[AppliedTextTransform, ...]
    records: tuple[_ReplacementRecord, ...]
    # Edge ownership, carried only when an entry actually asks for a join. A
    # written target is ordinary text, so "policy" needs no annotation: leaving
    # it out is what lets the boundary layer treat it as it always has.
    leading_join_left: bool = False
    trailing_join_right: bool = False
    leading_external_join: TextJoin | None = None
    trailing_external_join: TextJoin | None = None
    leading_join_origin: str | None = None
    trailing_join_origin: str | None = None


@dataclass(frozen=True)
class _LexicalResult:
    text: str
    transforms: tuple[AppliedTextTransform, ...]
    slots_to_consume: frozenset[DirectiveStateSlot]
    sentence_boundaries: tuple[int, ...]
    leading_join_left: bool
    trailing_join_right: bool
    leading_quote_role: _KnownQuoteRole | None
    trailing_quote_role: _KnownQuoteRole | None
    number_decisions: tuple[NumberRenderDecision, ...]
    leading_external_join: TextJoin | None
    trailing_external_join: TextJoin | None
    leading_join_origin: str | None
    trailing_join_origin: str | None
    span_map: SpanMap
    punctuation_output_spans: tuple[tuple[int, int], ...]
    # The literal-escaped payload token in post-built-in coordinates, so a
    # length-changing number or punctuation rewrite cannot detach it.
    escaped_span: tuple[int, int] | None
    lexicon_outcomes: tuple[_LexiconOutcome, ...] = ()


@dataclass(frozen=True)
class _LexicalNumberFailure:
    phrase: MalformedNumberPhrase
    decision: NumberRenderDecision


@dataclass(frozen=True)
class _StateTransitionView:
    effective_for_text: DirectiveState


_DirectiveStateSource = DirectiveTransitionProposal | _StateTransitionView


@dataclass(frozen=True)
class _SegmentedIntrinsicResult:
    text: str
    transforms: tuple[AppliedTextTransform, ...]
    outer_sentence_state: DirectiveState
    intra_capitalization_outcomes: tuple[CapitalizationOutcome, ...]
    slots_to_consume: frozenset[DirectiveStateSlot]
    implicit_changes: tuple[ImplicitTextChange, ...]
    left_spacing_origin: DirectiveAxisProvenance | None
    right_spacing_origin: DirectiveAxisProvenance | None
    leading_quote_role: _KnownQuoteRole | None
    trailing_quote_role: _KnownQuoteRole | None
    number_decisions: tuple[NumberRenderDecision, ...]
    leading_external_join: TextJoin | None
    trailing_external_join: TextJoin | None
    leading_join_origin: str | None
    trailing_join_origin: str | None
    replacement_decisions: tuple[ReplacementRenderDecision, ...]
    lexicon_decisions: tuple[LexiconRenderDecision, ...] = ()
    decision_provenance: tuple[DecisionProvenance, ...] = ()
    consumed_origins: frozenset[DirectiveAxisProvenance] = frozenset()


@dataclass(frozen=True)
class _SegmentedNumberFailure:
    phrase: MalformedNumberPhrase
    decision: NumberRenderDecision


@dataclass(frozen=True)
class _RenderCatalogs:
    """What one render reads besides its request: a renderer's own catalogs,
    or a retained basis's for a replay."""

    spoken_punctuation: SpokenPunctuationCatalog
    numbers: NumberCatalog
    replacement_locale: str
    # Composed inside the guarded block, like every other transform input.
    replacements: Callable[[], EffectiveReplacementCatalog]
    max_render_chars: int


class _ReplayMismatch(ValueError):
    """A counterfactual replay that cannot be rendered as asked."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class _HardOccurrence:
    """One hard-replacement occurrence to apply: matched now, or recorded."""

    entry: ReplacementEntry
    form: str
    layer: ReplacementLayer
    start: int
    end: int
    vetoed: bool
    # A replayed occurrence keeps its recorded id even where it moved.
    decision_id: str = ""


@dataclass
class _ReplayControl:
    """How one replay departs from its recorded render (see replay_render)."""

    suppressed: frozenset[str]
    added: Mapping[int, tuple[LexiconCandidate, ...]]
    recorded: tuple[DecisionProvenance, ...]
    catalog: EffectiveReplacementCatalog
    # Filled while rendering; private to one replay_render call.
    invalidated: list[str] = field(default_factory=list)
    probes: tuple[RawRangeProbe, ...] = ()
    mapped_probes: list[MappedRangeProbe] = field(default_factory=list)

    def added_for(self, segment_index: int) -> tuple[LexiconCandidate, ...]:
        return self.added.get(segment_index, ())

    def hard_occurrences(self, segment_index: int) -> tuple[DecisionProvenance, ...]:
        return tuple(
            sorted(
                (
                    value
                    for value in self.recorded
                    if value.stage == "hard_replacement"
                    and value.segment_index == segment_index
                ),
                key=lambda value: value.stage_span,
            )
        )

    def suppressed_lexicon_spans(self, segment_index: int) -> tuple[tuple[int, int], ...]:
        return tuple(
            value.stage_span
            for value in self.recorded
            if value.stage == "lexicon"
            and value.segment_index == segment_index
            and value.decision_id in self.suppressed
        )

    def changes_lexicon_stage(self, segment_index: int) -> bool:
        return bool(
            self.added_for(segment_index) or self.suppressed_lexicon_spans(segment_index)
        )


class TextRenderer:
    """Pure M18 renderer. It performs no platform or state-store operation."""

    def __init__(
        self,
        max_render_chars: int = 16_384,
        *,
        spoken_punctuation_catalog: SpokenPunctuationCatalog | None = None,
        number_catalog: NumberCatalog | None = None,
        replacement_catalog: ReplacementCatalog | None = None,
    ) -> None:
        self.max_render_chars = _validate_render_bound(max_render_chars)
        self.spoken_punctuation_catalog = (
            spoken_punctuation_catalog or load_default_spoken_punctuation_catalog()
        )
        self.number_catalog = number_catalog or load_default_number_catalog()
        self.replacement_catalog = (
            replacement_catalog or load_default_replacement_catalog()
        )
        # One-entry memo of the last composed effective catalog, held as a
        # single key/value pair so a concurrent render can never read one
        # render's key beside another's catalog.
        self._effective_memo: tuple[str, EffectiveReplacementCatalog] | None = None

    def _effective_replacements(
        self,
        lexicon: LexiconSnapshot | None,
    ) -> EffectiveReplacementCatalog:
        """Lay this render's user store over the shipped catalog, once.

        Composing rebuilds the whole form index and a consumer renders more than
        once per utterance, so the result is memoized. The key is exact: a
        lexicon generation identifies the store contents.
        """

        if lexicon is None or (
            not lexicon.replacements and lexicon.builtin_changes.is_empty
        ):
            return self.replacement_catalog.effective
        key = (
            f"{self.replacement_catalog.identity.semantic_digest}"
            f"\0{lexicon.generation.value}"
        )
        memo = self._effective_memo
        if memo is not None and memo[0] == key:
            return memo[1]
        composed = lexicon.effective_replacements(self.replacement_catalog)
        self._effective_memo = (key, composed)
        return composed

    def render(self, request: TextRenderRequest) -> TextRenderResult:
        return self._render_with(
            request,
            _RenderCatalogs(
                spoken_punctuation=self.spoken_punctuation_catalog,
                numbers=self.number_catalog,
                replacement_locale=self.replacement_catalog.locale,
                replacements=lambda: self._effective_replacements(request.lexicon),
                max_render_chars=self.max_render_chars,
            ),
        )

    def render_basis(
        self,
        request: TextRenderRequest,
        result: TextInsertionProposal,
    ) -> RenderBasis:
        """Retain everything `render(request)` read, for replay (M128 detail 5)."""

        if not isinstance(result, TextInsertionProposal):
            raise TypeError("a render basis retains an inserted text proposal")
        return RenderBasis(
            request=request,
            # The same composed catalog the render used: the memo key is the
            # shipped digest plus the lexicon generation, so it is exact.
            replacement_catalog=self._effective_replacements(request.lexicon),
            spoken_punctuation_catalog=self.spoken_punctuation_catalog,
            number_catalog=self.number_catalog,
            max_render_chars=self.max_render_chars,
            proposal=result,
        )

    @staticmethod
    def _render_with(
        request: TextRenderRequest,
        catalogs: _RenderCatalogs,
        replay: _ReplayControl | None = None,
    ) -> TextRenderResult:
        """Render one request against explicit catalogs, optionally replaying."""

        if not isinstance(request, TextRenderRequest):
            raise TypeError("text rendering requires a TextRenderRequest")
        if not isinstance(request.identity, ProgramExecutionIdentity):
            raise TypeError("text render request identity must be ProgramExecutionIdentity")
        typed_error = _request_type_error(request)
        if typed_error is not None:
            code, details = typed_error
            return _failure(request, code, details)

        plan = request.plan
        transition = request.directive_transition
        policy = request.insertion_policy
        guidelines = request.guidelines
        context = request.insertion_context
        identity = request.identity

        if any(
            candidate is not identity
            for candidate in (
                plan.identity,
                transition.identity,
                policy.identity,
                guidelines.identity,
                context.identity,
            )
        ):
            return _failure(
                request,
                "identity_mismatch",
                "render_identity_object_mismatch",
            )
        if (
            not isinstance(request.configuration_generation, str)
            or not request.configuration_generation
            or any(
                generation != request.configuration_generation
                for generation in (
                    plan.configuration_generation,
                    transition.configuration_generation,
                    policy.configuration_generation,
                    guidelines.configuration_generation,
                )
            )
        ):
            return _failure(
                request,
                "configuration_mismatch",
                "render_configuration_basis_mismatch",
            )

        transition_error = _transition_basis_error(plan, transition)
        if transition_error is not None:
            return _failure(
                request,
                "transition_basis_mismatch",
                transition_error,
            )
        guideline_error = _guideline_basis_error(
            plan,
            transition,
            guidelines,
        )
        if guideline_error is not None:
            return _failure(
                request,
                "guideline_basis_mismatch",
                guideline_error,
            )
        target_error = _target_basis_error(
            policy,
            guidelines,
            context,
        )
        if target_error is not None:
            return _failure(
                request,
                "target_basis_mismatch",
                target_error,
            )
        context_error = _context_error(context)
        if context_error is not None:
            return _failure(
                request,
                "context_unavailable",
                context_error,
            )
        if guidelines.values.locale.casefold() != "en-us":
            return _failure(
                request,
                "unsupported_locale",
                "renderer_locale_not_supported",
            )
        if (
            catalogs.spoken_punctuation.locale.casefold()
            != guidelines.values.locale.casefold()
        ):
            return _failure(
                request,
                "unsupported_locale",
                "punctuation_catalog_locale_mismatch",
            )
        if catalogs.numbers.locale.casefold() != guidelines.values.locale.casefold():
            return _failure(
                request,
                "unsupported_locale",
                "number_catalog_locale_mismatch",
            )
        # Defensive: AppConfig already agrees the catalog with directives.locale,
        # but a focused renderer can be constructed with either one alone.
        if (
            catalogs.replacement_locale.casefold()
            != guidelines.values.locale.casefold()
        ):
            return _failure(
                request,
                "unsupported_locale",
                "replacement_catalog_locale_mismatch",
            )
        if (
            request.lexicon is not None
            and request.lexicon.locale.casefold() != guidelines.values.locale.casefold()
        ):
            return _failure(
                request,
                "unsupported_locale",
                "lexicon_locale_mismatch",
            )
        plan_error = _plan_error(
            plan,
            transition,
            catalogs.spoken_punctuation,
        )
        if plan_error is not None:
            return _failure(request, "invalid_plan", plan_error)

        try:
            # A proposal made for another plan is an invariant failure, so it
            # lands on the ordinary internal_transform_error boundary below.
            _check_lexicon_basis(plan, request.lexicon_proposal)
            segmented = _render_segmented_intrinsic(
                plan,
                transition,
                policy,
                guidelines,
                context,
                catalogs.spoken_punctuation,
                catalogs.numbers,
                catalogs.replacements(),
                lexicon_proposal=request.lexicon_proposal,
                replay=replay,
            )
            if isinstance(segmented, _SegmentedNumberFailure):
                return _failure(
                    request,
                    "malformed_number_phrase",
                    "malformed_number_phrase",
                    number_code=segmented.phrase.code,
                    number_decisions=(segmented.decision,),
                )
            intrinsic = segmented.text
            transforms = list(segmented.transforms)
            slots_to_consume = set(segmented.slots_to_consume)
            number_decisions = segmented.number_decisions
        except _ReplayMismatch as exc:
            # A counterfactual that cannot be rendered as asked fails with its
            # own reason; a replay never guesses a placement.
            return _failure(request, "internal_transform_error", exc.code)
        except (TypeError, ValueError, UnicodeError):
            return _failure(
                request,
                "internal_transform_error",
                "intrinsic_transform_failed",
            )
        implicit_changes = list(segmented.implicit_changes)
        if len(intrinsic) > catalogs.max_render_chars:
            return _failure(
                request,
                "overflow",
                "post_transform_intrinsic_exceeds_render_bound",
            )

        spacing_source = _guideline_source(
            guidelines,
            "spacing.smart_word_boundary",
        )
        decisions = [
            _boundary_decision(
                "left",
                intrinsic,
                policy,
                guidelines,
                context,
                spacing_source,
                segmented.leading_quote_role,
            ),
            _boundary_decision(
                "right",
                intrinsic,
                policy,
                guidelines,
                context,
                spacing_source,
                segmented.trailing_quote_role,
            ),
        ]
        final_spacing_origin = transition.final_state.origin_for(
            "next_boundary_spacing"
        )
        used_spacing_origins: set[DirectiveAxisProvenance] = set()
        for index, (decision, spacing_origin) in enumerate(
            zip(
                decisions,
                (
                    segmented.left_spacing_origin,
                    segmented.right_spacing_origin,
                ),
                strict=True,
            )
        ):
            if (
                spacing_origin is None
                or spacing_origin in used_spacing_origins
                or decision.status != "insert"
                or not decision.characters
            ):
                continue
            decisions[index] = replace(
                decision,
                status="suppressed_by_no_space",
            )
            used_spacing_origins.add(spacing_origin)
            if spacing_origin == final_spacing_origin:
                slots_to_consume.add("next_boundary_spacing")
            implicit_changes.append(
                ImplicitTextChange(
                    kind="boundary_suppression",
                    rule_id=(
                        decision.rule_id
                        or "spacing.smart_word_boundary"
                    ),
                    character_count=len(decision.characters),
                    side=decision.side,
                    source_id=spacing_origin.origin_id,
                )
            )

        for decision in decisions:
            if decision.status == "insert":
                implicit_changes.append(
                    ImplicitTextChange(
                        kind="boundary_insert",
                        rule_id=(decision.rule_id or "spacing.smart_word_boundary"),
                        character_count=len(decision.characters),
                        side=decision.side,
                        source_id=decision.guideline_property_source,
                    )
                )
        space_adjustment = _boundary_space_adjustment(
            intrinsic,
            policy,
            guidelines,
            context,
            tuple(decisions),
            leading_external_join=segmented.leading_external_join,
            trailing_external_join=segmented.trailing_external_join,
            leading_join_origin=segmented.leading_join_origin,
            trailing_join_origin=segmented.trailing_join_origin,
            leading_quote_role=segmented.leading_quote_role,
            trailing_quote_role=segmented.trailing_quote_role,
            left_no_space_pending=segmented.left_spacing_origin is not None,
            right_no_space_pending=segmented.right_spacing_origin is not None,
        )
        rendered = (
            (decisions[0].characters if decisions[0].status == "insert" else "")
            + intrinsic
            + (decisions[1].characters if decisions[1].status == "insert" else "")
        )
        if not rendered:
            return _failure(
                request,
                "invalid_plan",
                "rendered_payload_is_empty",
            )
        if len(rendered) > catalogs.max_render_chars:
            return _failure(
                request,
                "overflow",
                "rendered_output_exceeds_render_bound",
            )
        try:
            successor = successor_after_text(
                transition,
                one_shot_slots_to_consume=frozenset(slots_to_consume),
            )
        except (TypeError, ValueError):
            return _failure(
                request,
                "internal_transform_error",
                "successor_state_preparation_failed",
            )
        return TextInsertionProposal(
            proposal_id=_proposal_id(
                "text_insertion",
                identity,
                transition.transition_id,
                request.configuration_generation,
                target_id=context.final_target_evidence_id,
                policy_id=policy.resolution_id,
                guideline_id=guidelines.resolution_id,
            ),
            identity=identity,
            plan=plan,
            rendered_text=rendered,
            intrinsic_span=(
                (
                    len(decisions[0].characters)
                    if decisions[0].status == "insert"
                    else 0
                ),
                (
                    (
                        len(decisions[0].characters)
                        if decisions[0].status == "insert"
                        else 0
                    )
                    + len(intrinsic)
                ),
            ),
            final_target_evidence_id=context.final_target_evidence_id,
            insertion_policy_resolution_id=policy.resolution_id,
            directive_transition_id=transition.transition_id,
            directive_state_fingerprint=(
                transition.timeline_state_fingerprint
            ),
            guideline_resolution_id=guidelines.resolution_id,
            configuration_generation=request.configuration_generation,
            successor_state_after_success=successor,
            one_shot_slots_to_consume_on_success=frozenset(slots_to_consume),
            boundary_decisions=tuple(decisions),
            implicit_changes=tuple(implicit_changes),
            applied_transforms=tuple(transforms),
            number_decisions=number_decisions,
            replacement_decisions=segmented.replacement_decisions,
            lexicon_decisions=segmented.lexicon_decisions,
            decision_provenance=segmented.decision_provenance,
            # The outer no-space suppression consumes its origin here, after
            # segment assembly, so the union is complete only at this point.
            consumed_origins=frozenset(
                segmented.consumed_origins | used_spacing_origins
            ),
            output_length=len(rendered),
            # A right boundary space moves the quote away from the next caret.
            trailing_quote_role=(
                segmented.trailing_quote_role
                if rendered[-1] in _AMBIGUOUS_QUOTES
                else None
            ),
            space_adjustment=space_adjustment,
            capitalization_outcomes=_capitalization_outcomes(
                intrinsic=intrinsic,
                transforms=tuple(transforms),
                transition=transition,
                outer_sentence_state=segmented.outer_sentence_state,
                supplemental_outcomes=(
                    segmented.intra_capitalization_outcomes
                ),
                policy=policy,
                guidelines=guidelines,
                context=context,
            ),
        )


def replay_render(
    basis: RenderBasis,
    suppressed: frozenset[str] = frozenset(),
    added: Sequence[AddedLexiconDecision] = (),
    *,
    probes: tuple[RawRangeProbe, ...] = (),
) -> RenderReplay:
    """Render a retained basis again, optionally without some occurrences.

    M129 builds undo and candidate text this way (M128 detail 6). Numbers,
    spoken punctuation, literal escapes, and directive state are computed
    exactly as in the recorded render and are never suppressed. The lexicon
    stage applies the recorded survivors minus `suppressed` plus `added`,
    under the ordinary step-3 vetoes. The hard stage matches and selects
    nothing: it re-applies the recorded occurrences minus `suppressed`, each
    at its shifted stage span, asserting its recorded input text. Casing and
    boundaries run normally. Pure: it reads only the basis and commits no
    directive state, record, store, or event. With nothing suppressed or
    added it reproduces the recorded proposal exactly.
    """

    if not isinstance(basis, RenderBasis):
        raise TypeError("replay requires a RenderBasis")
    # Bound caller-supplied mapping work independently of renderer text size.
    if not isinstance(probes, tuple) or len(probes) > REPLAY_MAX_PROBES:
        raise ValueError("replay probes must be a bounded tuple")
    for probe in probes:
        if not isinstance(probe, RawRangeProbe):
            raise TypeError("replay probes must be RawRangeProbe values")
        if probe.segment_index >= len(basis.request.plan.segments):
            raise ValueError("probe segment is outside the plan")
        start, end = basis.request.plan.segments[probe.segment_index].character_span
        if probe.source_span[1] > end - start:
            raise ValueError("probe range is outside its segment")
    suppressed = frozenset(suppressed)
    recorded = basis.proposal.decision_provenance
    by_id = {value.decision_id: value for value in recorded}
    if not suppressed <= by_id.keys():
        return RenderReplay(
            _failure(basis.request, "internal_transform_error", "replay_unknown_decision")
        )
    # A literal veto is diagnostic evidence, never an undo unit.
    if any(by_id[value].is_vetoed for value in suppressed):
        return RenderReplay(
            _failure(
                basis.request,
                "internal_transform_error",
                "replay_vetoed_decision_not_suppressible",
            )
        )
    grouped: dict[int, list[LexiconCandidate]] = {}
    for value in added:
        if not isinstance(value, AddedLexiconDecision):
            raise TypeError("replay additions must be AddedLexiconDecision values")
        if value.segment_index >= len(basis.request.plan.segments):
            return RenderReplay(
                _failure(
                    basis.request,
                    "internal_transform_error",
                    "replay_added_decision_segment_invalid",
                )
            )
        grouped.setdefault(value.segment_index, []).append(value.candidate)
    control = _ReplayControl(
        suppressed=suppressed,
        added={key: tuple(values) for key, values in grouped.items()},
        recorded=recorded,
        catalog=basis.replacement_catalog,
        probes=probes,
    )
    result = TextRenderer._render_with(
        basis.request,
        _RenderCatalogs(
            spoken_punctuation=basis.spoken_punctuation_catalog,
            numbers=basis.number_catalog,
            replacement_locale=basis.replacement_catalog.locale,
            replacements=lambda: basis.replacement_catalog,
            max_render_chars=basis.max_render_chars,
        ),
        control,
    )
    return RenderReplay(result, tuple(control.invalidated), tuple(control.mapped_probes))


def prepare_state_only(
    transition: DirectiveTransitionProposal,
) -> StateOnlyPreparationResult:
    """Prepare a distinct non-text state proposal without committing it."""

    if not isinstance(transition, DirectiveTransitionProposal):
        raise TypeError("state-only preparation requires DirectiveTransitionProposal")
    identity = transition.identity
    if not isinstance(identity, ProgramExecutionIdentity):
        raise TypeError("state-only transition identity must be ProgramExecutionIdentity")
    if (
        not isinstance(transition.configuration_generation, str)
        or not transition.configuration_generation
    ):
        return StateOnlyPreparationFailure(
            identity=identity,
            code="configuration_mismatch",
            directive_transition_id=transition.transition_id,
            configuration_generation="invalid-generation",
            details_code="state_only_configuration_invalid",
        )
    if transition.form not in {
        "directive_only",
        "persistent_payload_failure",
    }:
        return _state_only_failure(
            transition,
            "invalid_form",
            "payload_form_cannot_prepare_state_only",
        )
    successor = transition.state_only_successor
    if successor is None:
        return _state_only_failure(
            transition,
            "missing_state_only_successor",
            "state_only_successor_missing",
        )
    try:
        fingerprint = directive_state_fingerprint(successor)
    except (TypeError, ValueError):
        return _state_only_failure(
            transition,
            "invalid_form",
            "state_only_successor_invalid",
        )
    if fingerprint != transition.final_state_fingerprint:
        return _state_only_failure(
            transition,
            "invalid_form",
            "state_only_fingerprint_mismatch",
        )
    for applied in transition.applied:
        origin = successor.origin_for(applied.state_slot)
        if (
            origin is not None
            and origin.origin_id == applied.directive_id
            and (
                not isinstance(origin, AppliedDirectiveStateOrigin)
                or origin.utterance_id != identity.utterance_id
                or origin.program_id != identity.program_id
            )
        ):
            return _state_only_failure(
                transition,
                "identity_mismatch",
                "state_only_origin_identity_mismatch",
            )

    proposal_id = _proposal_id(
        transition.form,
        identity,
        transition.transition_id,
        transition.configuration_generation,
    )
    if transition.form == "directive_only":
        return DirectiveOnlyStateProposal(
            proposal_id=proposal_id,
            kind="directive_only",
            identity=identity,
            directive_transition_id=transition.transition_id,
            directive_state_fingerprint=(transition.final_state_fingerprint),
            configuration_generation=(transition.configuration_generation),
            successor_state=successor,
        )
    return PersistentFailureStateProposal(
        proposal_id=proposal_id,
        kind="persistent_payload_failure",
        identity=identity,
        directive_transition_id=transition.transition_id,
        directive_state_fingerprint=(transition.final_state_fingerprint),
        configuration_generation=transition.configuration_generation,
        successor_state=successor,
        outer_failure_reason="quality_payload_required",
    )


def _request_type_error(
    request: TextRenderRequest,
) -> tuple[TextRenderFailureCode, str] | None:
    if request.lexicon is not None:
        # Function-local by necessity: voice_muffin.lexicon.model imports
        # voice_muffin.transcription.replacements, so importing it at module
        # scope here would make the cycle resolvable in only one import order.
        from voice_muffin.lexicon.model import LexiconSnapshot

        if not isinstance(request.lexicon, LexiconSnapshot):
            return "invalid_plan", "render_lexicon_type_invalid"
    if request.lexicon_proposal is not None:
        from voice_muffin.lexicon.proposal import LexiconProposal

        if not isinstance(request.lexicon_proposal, LexiconProposal):
            return "invalid_plan", "render_lexicon_proposal_type_invalid"
    if not isinstance(request.plan, TextPlan):
        return "invalid_plan", "render_plan_type_invalid"
    if not isinstance(
        request.directive_transition,
        DirectiveTransitionProposal,
    ):
        return (
            "transition_basis_mismatch",
            "render_transition_type_invalid",
        )
    if not isinstance(
        request.insertion_policy,
        EffectiveInsertionPolicy,
    ):
        return (
            "target_basis_mismatch",
            "render_policy_type_invalid",
        )
    if not isinstance(
        request.guidelines,
        EffectiveTranscriptionGuidelines,
    ):
        return (
            "guideline_basis_mismatch",
            "render_guideline_type_invalid",
        )
    if not isinstance(
        request.insertion_context,
        EffectiveInsertionContext,
    ):
        return (
            "context_unavailable",
            "render_context_type_invalid",
        )
    return None


def _check_lexicon_basis(
    plan: TextPlan,
    proposal: LexiconProposal | None,
) -> None:
    """Raise unless the proposal was made for exactly this plan's text."""

    if proposal is None:
        return
    from voice_muffin.lexicon.proposal import lexicon_intrinsic_digest

    if proposal.intrinsic_digest != lexicon_intrinsic_digest(plan.intrinsic_text):
        raise ValueError("lexicon proposal was made for another plan")
    if proposal.is_ok and len(proposal.segments) != len(plan.segments):
        raise ValueError("lexicon proposal segments differ from the plan")


def _transition_basis_error(
    plan: TextPlan,
    transition: DirectiveTransitionProposal,
) -> str | None:
    try:
        fingerprints = tuple(
            directive_state_fingerprint(segment.effective)
            for segment in transition.effective_for_segments
        )
    except (TypeError, ValueError):
        return "render_transition_segment_state_invalid"
    if fingerprints != tuple(
        segment.effective_state_fingerprint
        for segment in transition.effective_for_segments
    ):
        return "render_transition_segment_fingerprint_mismatch"
    if (
        plan.directive_state_fingerprint
        != transition.timeline_state_fingerprint
    ):
        return "render_transition_fingerprint_mismatch"
    if plan.directive_transition_id != transition.transition_id:
        return "render_transition_id_mismatch"
    if transition.state_only_successor is not None:
        return "render_payload_transition_has_state_only_successor"
    if plan.declared_payload_owner == "plain" and transition.form != "plain_payload":
        return "render_plain_transition_form_mismatch"
    if plan.declared_payload_owner == "directive_prefix" and transition.form != "directive_payload":
        return "render_directive_transition_form_mismatch"
    return None


def _guideline_basis_error(
    plan: TextPlan,
    transition: DirectiveTransitionProposal,
    guidelines: EffectiveTranscriptionGuidelines,
) -> str | None:
    if plan.guideline_resolution_id != guidelines.resolution_id:
        return "render_guideline_resolution_mismatch"
    if guidelines.directive_transition_id != transition.transition_id:
        return "render_guideline_transition_mismatch"
    if (
        guidelines.directive_state_fingerprint
        != transition.timeline_state_fingerprint
    ):
        return "render_guideline_fingerprint_mismatch"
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
        return "render_guideline_directive_overlay_mismatch"
    return None


def _target_basis_error(
    policy: EffectiveInsertionPolicy,
    guidelines: EffectiveTranscriptionGuidelines,
    context: EffectiveInsertionContext,
) -> str | None:
    target = context.final_target
    if (
        target.identity is not context.identity
        or target.evidence_id != context.final_target_evidence_id
        or target.source != context.source
    ):
        return "render_context_target_mismatch"
    if (
        policy.final_target_evidence_id != context.final_target_evidence_id
        or guidelines.final_target_evidence_id != context.final_target_evidence_id
    ):
        return "render_resolution_target_mismatch"
    return None


def _context_error(context: EffectiveInsertionContext) -> str | None:
    if context.left_edge == "document_edge" and context.left_text:
        return "left_document_edge_contains_text"
    if context.right_edge == "document_edge" and context.right_text:
        return "right_document_edge_contains_text"
    return None


def _plan_error(
    plan: TextPlan,
    transition: DirectiveTransitionProposal,
    punctuation_catalog: SpokenPunctuationCatalog,
) -> str | None:
    try:
        validated_parts = tuple(
            TextPart(
                text=part.text,
                role=part.role,
                transform=part.transform,
                join_left=part.join_left,
                join_right=part.join_right,
                boundary_control=part.boundary_control,
                provenance=(
                    None
                    if part.provenance is None
                    else TextPartProvenance(
                        kind=part.provenance.kind,
                        source_id=part.provenance.source_id,
                        directive_id=part.provenance.directive_id,
                        state_slot=part.provenance.state_slot,
                        side=part.provenance.side,
                    )
                ),
            )
            for part in plan.parts
        )
        validated = TextPlan(
            identity=plan.identity,
            parts=validated_parts,
            payload_source=plan.payload_source,
            declared_payload_owner=plan.declared_payload_owner,
            payload_text_policy=plan.payload_text_policy,
            directive_transition_id=plan.directive_transition_id,
            directive_state_fingerprint=(plan.directive_state_fingerprint),
            guideline_resolution_id=plan.guideline_resolution_id,
            configuration_generation=plan.configuration_generation,
            segments=tuple(
                TextPlanSegment(
                    entry_index=segment.entry_index,
                    token_span=segment.token_span,
                    character_span=segment.character_span,
                )
                for segment in plan.segments
            ),
            positional_case_candidate=plan.positional_case_candidate,
        )
    except (TypeError, ValueError):
        return "render_plan_validation_failed"
    if not is_canonical_recognition_text(validated.intrinsic_text):
        return "render_plan_intrinsic_text_not_canonical"
    state = transition.effective_for_text
    controls = tuple(part for part in validated.parts if part.role == "boundary_control")
    expected_control_count = sum(
        segment.effective.suppress_next_boundary
        for segment in transition.effective_for_segments
    )
    if len(controls) != expected_control_count or any(
        control.boundary_control != "suppress_next_inferred_boundary"
        for control in controls
    ):
        return "render_plan_boundary_control_mismatch"

    expected_payload_source = f"payload:{validated.payload_source}"
    previous_role: str | None = None
    for part in validated.intrinsic_parts:
        provenance = part.provenance
        if (
            provenance is None
            or provenance.kind != "payload"
            or provenance.source_id != expected_payload_source
            or provenance.directive_id is not None
            or provenance.state_slot is not None
            or provenance.side is not None
        ):
            return "render_plan_payload_provenance_mismatch"
        structured_punctuation = part.role == "punctuation" and (
            part.join_left != "preserve" or part.join_right != "preserve"
        )
        if structured_punctuation:
            matches = find_spoken_punctuation(
                part.text,
                punctuation_catalog,
            )
            if (
                len(matches) != 1
                or matches[0].character_start != 0
                or matches[0].character_end != len(part.text)
                or matches[0].entry.join_left != part.join_left
                or matches[0].entry.join_right != part.join_right
            ):
                return "render_plan_spoken_punctuation_mismatch"
            previous_role = None
            continue
        if part.join_left != "preserve" or part.join_right != "preserve":
            return "render_plan_intrinsic_join_mismatch"
        if any(character_text_part_role(character) != part.role for character in part.text):
            return "render_plan_part_role_mismatch"
        if previous_role == part.role:
            return "render_plan_partition_not_coalesced"
        previous_role = part.role

    if controls and len(transition.effective_for_segments) == 1:
        control = controls[0]
        spacing_origin = state.origin_for("next_boundary_spacing")
        provenance = control.provenance
        expected_directive_id = (
            spacing_origin.directive_id
            if isinstance(spacing_origin, AppliedDirectiveStateOrigin)
            else None
        )
        if (
            validated.parts[-1] is not control
            or control.join_left != "policy"
            or control.join_right != "policy"
            or spacing_origin is None
            or provenance is None
            or provenance.kind != "directive_state"
            or provenance.source_id != spacing_origin.origin_id
            or provenance.directive_id != expected_directive_id
            or provenance.state_slot != "next_boundary_spacing"
            or provenance.side is not None
        ):
            return "render_plan_boundary_control_provenance_mismatch"

    if len(transition.effective_for_segments) == 1:
        expected_transform = (
            state.caps if state.caps in {"upper", "lower"} else "none"
        )
        for part in validated.intrinsic_parts:
            expected = (
                expected_transform
                if contains_cased_character(part.text)
                else "none"
            )
            if part.transform != expected:
                return "render_plan_transform_intent_mismatch"
    return None


def _render_segmented_intrinsic(
    plan: TextPlan,
    transition: DirectiveTransitionProposal,
    policy: EffectiveInsertionPolicy,
    guidelines: EffectiveTranscriptionGuidelines,
    context: EffectiveInsertionContext,
    punctuation_catalog: SpokenPunctuationCatalog,
    number_catalog: NumberCatalog,
    replacement_catalog: EffectiveReplacementCatalog,
    *,
    lexicon_proposal: LexiconProposal | None = None,
    replay: _ReplayControl | None = None,
) -> _SegmentedIntrinsicResult | _SegmentedNumberFailure:
    segments = transition.effective_for_segments
    if len(plan.segments) != len(segments) or not segments:
        raise ValueError("render plan and directive timeline segments differ")
    # A skipped phonetic pass contributes nothing: no lexicon stage runs.
    proposed_segments = (
        lexicon_proposal.segments
        if lexicon_proposal is not None and lexicon_proposal.is_ok
        else ()
    )

    first_state = segments[0].effective
    (
        source_intrinsic,
        positional_case_transform,
        positional_case_change,
    ) = _apply_positional_case_candidate(
        plan.intrinsic_text,
        plan.positional_case_candidate,
        _StateTransitionView(first_state),
        policy,
        guidelines,
        context,
    )
    intrinsic_parts: list[str] = []
    transforms: list[AppliedTextTransform] = (
        []
        if positional_case_transform is None
        else [positional_case_transform]
    )
    number_decisions: list[NumberRenderDecision] = []
    number_rendered_spans: list[tuple[int, int] | None] = []
    replacement_records: list[_ReplacementRecord] = []
    lexicon_records: list[_LexiconRecord] = []
    # Each pair locates one hard-replacement transform and the record whose
    # final span becomes its character_index once every casing stage has run.
    replacement_transform_slots: list[tuple[int, int]] = []
    implicit_changes: list[ImplicitTextChange] = (
        []
        if positional_case_change is None
        else [positional_case_change]
    )
    sentence_boundaries: list[int] = []
    rendered_ranges: list[tuple[int, int, DirectiveState]] = []
    next_case_tasks: list[tuple[int, int, DirectiveState]] = []
    consumed_origins: set[DirectiveAxisProvenance] = set()
    leading_quote_role: _KnownQuoteRole | None = None
    trailing_quote_role: _KnownQuoteRole | None = None
    leading_external_join: TextJoin | None = None
    trailing_external_join: TextJoin | None = None
    leading_join_origin: str | None = None
    trailing_join_origin: str | None = None
    outer_sentence_state: DirectiveState | None = None
    outer_spacing_origin = first_state.origin_for("next_boundary_spacing")
    right_spacing_origin: DirectiveAxisProvenance | None = None
    previous_join_right = False
    intrinsic_length = 0

    for segment_index, (plan_segment, segment) in enumerate(
        zip(plan.segments, segments, strict=True)
    ):
        if (
            plan_segment.entry_index != segment.entry_index
            or plan_segment.token_span != segment.token_span
        ):
            raise ValueError(
                "render plan segment basis differs from directive timeline"
            )
        start, end = plan_segment.character_span
        raw_segment = source_intrinsic[start:end]
        state = _state_without_consumed_origins(
            segment.effective,
            consumed_origins,
        )
        state_view = _StateTransitionView(state)
        literal_escape_token_index = (
            segment.escaped_token_indices[0] - segment.token_span.start
            if segment.escaped_token_indices
            else None
        )
        segment_candidates = (
            proposed_segments[segment_index].candidates if proposed_segments else ()
        )
        lexical = _apply_lexical_operations(
            raw_segment,
            state_view,
            guidelines,
            punctuation_catalog,
            number_catalog,
            literal_escape_token_index=literal_escape_token_index,
            lexicon_candidates=segment_candidates,
            segment_index=segment_index,
            suppressed=frozenset() if replay is None else replay.suppressed,
            added=() if replay is None else replay.added_for(segment_index),
        )
        if isinstance(lexical, _LexicalNumberFailure):
            return _SegmentedNumberFailure(
                lexical.phrase,
                _shift_number_decision(
                    lexical.decision,
                    character_offset=start,
                    token_offset=plan_segment.token_span.start,
                ),
            )
        literal_origin_id = _directive_origin_id(
            state_view,
            "next_literal",
            "next_literal",
        )
        if replay is None:
            # The final deterministic pass: it sees number and punctuation
            # output and must run before any casing stage can protect its
            # literal targets.
            stage = _apply_hard_replacements(
                lexical.text,
                catalog=replacement_catalog,
                barrier_spans=lexical.punctuation_output_spans,
                escaped_span=lexical.escaped_span,
                literal_origin_id=literal_origin_id,
            )
        else:
            recorded_map = lexical.span_map
            if replay.changes_lexicon_stage(segment_index):
                # The recorded post-built-in coordinates, which the recorded
                # hard occurrences were matched in, come from the same stage
                # without the counterfactual.
                recorded = _apply_lexical_operations(
                    raw_segment,
                    state_view,
                    guidelines,
                    punctuation_catalog,
                    number_catalog,
                    literal_escape_token_index=literal_escape_token_index,
                    lexicon_candidates=segment_candidates,
                    segment_index=segment_index,
                )
                if isinstance(recorded, _LexicalNumberFailure):
                    raise _ReplayMismatch("replay_recorded_segment_unavailable")
                recorded_map = recorded.span_map
            stage = _replay_hard_replacements(
                lexical,
                recorded_map,
                replay,
                segment_index=segment_index,
                literal_origin_id=literal_origin_id,
            )
        segment_boundaries: list[int] = []
        for boundary in lexical.sentence_boundaries:
            # Spoken punctuation is a match barrier, so its character can only
            # move, never be rewritten; anything else is an invariant failure.
            if boundary and not stage.span_map.is_exact(boundary - 1, boundary):
                raise ValueError(
                    "hard replacement overlapped spoken-punctuation output"
                )
            segment_boundaries.append(stage.span_map.map_point(boundary, "left"))
        # Hard replacements are the last pass, so when one owns a segment edge
        # its annotation is the surviving one. The two passes can never own the
        # same edge: spoken-punctuation output is an absolute match barrier, so
        # no replacement starts or ends where a punctuation output does. Quote
        # roles stay with the built-in pass; a written target carries none.
        if segment_index == 0:
            leading_quote_role = lexical.leading_quote_role
            leading_external_join = (
                stage.leading_external_join
                if stage.leading_external_join is not None
                else lexical.leading_external_join
            )
            leading_join_origin = (
                stage.leading_join_origin
                if stage.leading_external_join is not None
                else lexical.leading_join_origin
            )
        trailing_quote_role = lexical.trailing_quote_role
        trailing_external_join = (
            stage.trailing_external_join
            if stage.trailing_external_join is not None
            else lexical.trailing_external_join
        )
        trailing_join_origin = (
            stage.trailing_join_origin
            if stage.trailing_external_join is not None
            else lexical.trailing_join_origin
        )
        for slot in lexical.slots_to_consume:
            origin = state.origin_for(slot)
            if origin is None:
                raise ValueError(
                    "consumed lexical one-shot has no directive origin"
                )
            consumed_origins.add(origin)
            state = _clear_one_shot_slot(state, slot)

        stage_records = tuple(
            _with_hard_provenance(record, segment_index, lexical.span_map)
            for record in stage.records
        )
        protected_spans = [
            (record.start, record.end)
            for record in stage_records
            if record.is_protected
        ]
        tracked: list[tuple[int, int]] = [
            (record.start, record.end) for record in stage_records
        ]
        combined_map = lexical.span_map.then(stage.span_map)
        number_slots: list[int | None] = []
        for decision in lexical.number_decisions:
            if decision.outcome == "rejected":
                number_slots.append(None)
                continue
            number_slots.append(len(tracked))
            tracked.append(
                combined_map.map_range(
                    decision.character_start,
                    decision.character_end,
                )
            )
        lexicon_slots = _place_lexicon_outcomes(
            lexical,
            stage,
            stage_records,
            segment_index=segment_index,
            source_offset=start,
            tracked=tracked,
            protected=protected_spans,
        )
        probe_slots: list[tuple[RawRangeProbe, int, bool]] = []
        if replay is not None:
            for probe in replay.probes:
                if probe.segment_index == segment_index:
                    a, b = probe.source_span
                    probe_slots.append((probe, len(tracked), combined_map.is_exact(a, b)))
                    tracked.append(combined_map.map_range(a, b))
        protected = tuple(protected_spans)
        segment_text, persistent_transform, mapped = _apply_persistent_caps(
            stage.text,
            _StateTransitionView(state),
            protected_ranges=protected,
            tracked_ranges=tuple(tracked),
        )
        local_transforms = list(lexical.transforms)
        local_transforms.extend(stage.transforms)
        applied_records = tuple(
            index
            for index, record in enumerate(stage_records)
            if record.outcome != "vetoed_by_literal"
        )
        local_transforms.extend(
            _hard_replacement_transform(stage_records[index])
            for index in applied_records
        )
        if persistent_transform is not None:
            local_transforms.append(persistent_transform)

        separator = ""
        if segment_index:
            # A directive split must not defeat spoken-punctuation edge joins;
            # the rendered segments still form one lexical payload.
            separator = (
                ""
                if previous_join_right
                or lexical.leading_join_left
                or stage.leading_join_left
                else " "
            )
            spacing_origin = state.origin_for("next_boundary_spacing")
            if (
                separator
                and state.suppress_next_boundary
                and spacing_origin is not None
                and spacing_origin != outer_spacing_origin
            ):
                separator = ""
                consumed_origins.add(spacing_origin)
                implicit_changes.append(
                    ImplicitTextChange(
                        kind="segment_join_suppression",
                        rule_id="directive.inline.no_space",
                        character_count=1,
                        source_id=spacing_origin.origin_id,
                    )
                )
                state = _clear_one_shot_slot(
                    state,
                    "next_boundary_spacing",
                )
        previous_join_right = (
            lexical.trailing_join_right or stage.trailing_join_right
        )
        right_spacing_origin = state.origin_for(
            "next_boundary_spacing"
        )

        intrinsic_parts.extend((separator, segment_text))
        intrinsic_length += len(separator)
        segment_start = intrinsic_length
        segment_end = segment_start + len(segment_text)
        replacement_base = len(replacement_records)
        transform_base = (
            len(transforms) + len(lexical.transforms) + len(stage.transforms)
        )
        for transform in local_transforms:
            transforms.append(
                _shift_transform(transform, segment_start)
            )
        for offset, record_index in enumerate(applied_records):
            replacement_transform_slots.append(
                (transform_base + offset, replacement_base + record_index)
            )
        for record_index, record in enumerate(stage_records):
            record_start, record_end = mapped[record_index]
            replacement_records.append(
                replace(
                    record,
                    start=record_start + segment_start,
                    end=record_end + segment_start,
                )
            )
        if replay is not None:
            for probe, probe_slot, exact in probe_slots:
                a, b = mapped[probe_slot]
                replay.mapped_probes.append(MappedRangeProbe(
                    probe, (a + segment_start, b + segment_start), exact
                ))
        for lexicon_record, lexicon_slot in lexicon_slots:
            if lexicon_slot is not None:
                mapped_start, mapped_end = mapped[lexicon_slot]
                lexicon_record = replace(
                    lexicon_record,
                    start=mapped_start + segment_start,
                    end=mapped_end + segment_start,
                )
            lexicon_records.append(lexicon_record)
        number_decisions.extend(
            _shift_number_decision(
                decision,
                character_offset=start,
                token_offset=plan_segment.token_span.start,
            )
            for decision in lexical.number_decisions
        )
        for number_slot in number_slots:
            if number_slot is None:
                number_rendered_spans.append(None)
                continue
            mapped_start, mapped_end = mapped[number_slot]
            number_rendered_spans.append(
                (mapped_start + segment_start, mapped_end + segment_start)
            )
        for boundary in segment_boundaries:
            persistent_prefix, _, _ = _apply_persistent_caps(
                stage.text[:boundary],
                _StateTransitionView(state),
                protected_ranges=_clip_spans(protected, boundary),
            )
            sentence_boundaries.append(
                segment_start + len(persistent_prefix)
            )
        rendered_ranges.append((segment_start, segment_end, state))
        if (
            outer_sentence_state is None
            and contains_cased_character(segment_text)
        ):
            outer_sentence_state = state

        if state.next_token_case is not None and any(
            contains_cased_character(token)
            for token in segment_text.split()
        ):
            cap_origin = state.origin_for("next_token_capitalization")
            if cap_origin is None:
                raise ValueError(
                    "applicable capitalization one-shot has no directive origin"
                )
            consumed_origins.add(cap_origin)
            next_case_tasks.append((segment_start, segment_end, state))
        intrinsic_length = segment_end

    intrinsic = "".join(intrinsic_parts)
    (
        intrinsic,
        intra_transforms,
        intra_changes,
        intra_capitalization_outcomes,
    ) = _apply_piecewise_intra_payload_sentence_capitalization(
        intrinsic,
        tuple(sentence_boundaries),
        tuple(rendered_ranges),
        policy,
        guidelines,
        _protected_spans(replacement_records, lexicon_records),
    )
    for transform in intra_transforms:
        _move_replay_probes(replay, transform)
        (
            replacement_records,
            number_rendered_spans,
            lexicon_records,
        ) = _move_tracked_evidence(
            replacement_records,
            number_rendered_spans,
            lexicon_records,
            transform,
        )
    intrinsic, sentence_transform, sentence_change = (
        _apply_sentence_capitalization(
            intrinsic,
            _StateTransitionView(
                outer_sentence_state or first_state
            ),
            policy,
            guidelines,
            context,
            protected_ranges=_protected_spans(replacement_records, lexicon_records),
        )
    )
    sentence_range_transforms = list(intra_transforms)
    if sentence_transform is not None:
        sentence_range_transforms.append(sentence_transform)
        _move_replay_probes(replay, sentence_transform)
        (
            replacement_records,
            number_rendered_spans,
            lexicon_records,
        ) = _move_tracked_evidence(
            replacement_records,
            number_rendered_spans,
            lexicon_records,
            sentence_transform,
        )
    next_case_transforms: list[AppliedTextTransform] = []
    if sentence_change is not None:
        implicit_changes.append(sentence_change)
    implicit_changes.extend(intra_changes)

    shift = 0
    for start, end, state in next_case_tasks:
        for transform in sentence_range_transforms:
            start, end = _adjust_range_for_transform(
                start,
                end,
                transform,
            )
        selected_start = start + shift
        selected_end = end + shift
        before = intrinsic[selected_start:selected_end]
        after, next_case_transform = _apply_next_token_case(
            before,
            _StateTransitionView(state),
            protected_ranges=_local_spans(
                _protected_spans(replacement_records, lexicon_records),
                selected_start,
                selected_end,
            ),
        )
        intrinsic = (
            intrinsic[:selected_start]
            + after
            + intrinsic[selected_end:]
        )
        if next_case_transform is not None:
            shifted_case_transform = _shift_transform(
                next_case_transform,
                selected_start,
            )
            next_case_transforms.append(shifted_case_transform)
            _move_replay_probes(replay, shifted_case_transform)
            (
                replacement_records,
                number_rendered_spans,
                lexicon_records,
            ) = _move_tracked_evidence(
                replacement_records,
                number_rendered_spans,
                lexicon_records,
                shifted_case_transform,
            )
        shift += len(after) - len(before)

    # Keep the established evidence ordering for zero-inline payloads even
    # though sentence transforms are applied before the overriding one-shot.
    transforms.extend(next_case_transforms)
    if sentence_transform is not None:
        transforms.append(sentence_transform)
    transforms.extend(intra_transforms)

    for transform_index, record_index in replacement_transform_slots:
        transforms[transform_index] = replace(
            transforms[transform_index],
            character_index=replacement_records[record_index].start,
        )
    replacement_decisions = _replacement_decisions(
        replacement_records,
        intrinsic,
        replacement_catalog.customized,
    )
    number_decisions = [
        decision
        if span is None
        else replace(
            decision,
            rendered_character_start=span[0],
            rendered_character_end=span[1],
        )
        for decision, span in zip(
            number_decisions,
            number_rendered_spans,
            strict=True,
        )
    ]

    lexicon_decisions = _lexicon_decisions(lexicon_records, intrinsic)
    decision_provenance = _decision_provenance(
        replacement_records,
        lexicon_decisions,
        lexicon_records,
        intrinsic,
    )

    final_slots = frozenset(
        slot
        for slot in _pending_slots(transition.final_state)
        if (
            (origin := transition.final_state.origin_for(slot)) is not None
            and origin in consumed_origins
        )
    )
    return _SegmentedIntrinsicResult(
        text=intrinsic,
        transforms=tuple(transforms),
        outer_sentence_state=outer_sentence_state or first_state,
        intra_capitalization_outcomes=tuple(
            intra_capitalization_outcomes
        ),
        slots_to_consume=final_slots,
        implicit_changes=tuple(implicit_changes),
        left_spacing_origin=outer_spacing_origin,
        right_spacing_origin=right_spacing_origin,
        leading_quote_role=leading_quote_role,
        trailing_quote_role=trailing_quote_role,
        number_decisions=tuple(number_decisions),
        leading_external_join=leading_external_join,
        trailing_external_join=trailing_external_join,
        leading_join_origin=leading_join_origin,
        trailing_join_origin=trailing_join_origin,
        replacement_decisions=replacement_decisions,
        lexicon_decisions=lexicon_decisions,
        decision_provenance=decision_provenance,
        consumed_origins=frozenset(consumed_origins),
    )


def _with_hard_provenance(
    record: _ReplacementRecord,
    segment_index: int,
    built_in_map: SpanMap,
) -> _ReplacementRecord:
    """Name one hard occurrence and locate its raw source."""

    # Only the step-4 map lies between the raw segment and a hard match, so its
    # source range is exact evidence (M128 detail 6).
    source_start, source_end = built_in_map.source_range(
        record.stage_start, record.stage_end
    )
    return replace(
        record,
        segment_index=segment_index,
        source_start=source_start,
        source_end=source_end,
        # A replayed occurrence arrives with its recorded id, which it keeps
        # even where the counterfactual moved it.
        decision_id=record.decision_id
        or _decision_id(
            "hard_replacement",
            segment_index,
            (record.stage_start, record.stage_end),
            record.layer,
            record.entry.id,
        ),
    )


def _place_lexicon_outcomes(
    lexical: _LexicalResult,
    stage: _ReplacementStage,
    stage_records: tuple[_ReplacementRecord, ...],
    *,
    segment_index: int,
    source_offset: int,
    tracked: list[tuple[int, int]],
    protected: list[tuple[int, int]],
) -> list[tuple[_LexiconRecord, int | None]]:
    """Track, protect, and link one segment's lexicon decisions (M128 detail 4).

    Decision and near-miss spans are M114 tracked ranges: they go through the
    built-in-plus-lexicon map, the hard-replacement map, and later every casing
    stage. Appends to `tracked` and `protected` and returns each record with
    its tracked slot, or None when the decision is not placed.
    """

    combined_map = lexical.span_map.then(stage.span_map)
    placed: list[tuple[_LexiconRecord, int | None]] = []
    for outcome in lexical.lexicon_outcomes:
        candidate = outcome.candidate
        record = _LexiconRecord(
            outcome,
            segment_index,
            source_offset,
            outcome.disposition,
        )
        if outcome.disposition == "applied":
            output = lexical.span_map.map_range(candidate.start, candidate.end)
            # Every later decision whose matched input overlaps this output
            # consumed it; the links define the chains M129 undoes together.
            consumers = tuple(
                hard
                for hard in stage_records
                if hard.outcome != "vetoed_by_literal"
                and hard.stage_start < output[1]
                and output[0] < hard.stage_end
            )
            consumption: DecisionConsumption = "none"
            if len(consumers) > 1:
                consumption = "branching"
            elif consumers:
                consumption = (
                    "full"
                    if consumers[0].stage_start <= output[0]
                    and output[1] <= consumers[0].stage_end
                    else "partial"
                )
            # A literal output keeps its exact casing only while it survives
            # the hard pass; a consuming replacement owns its own casing.
            is_protected = candidate.capitalization == "literal" and stage.span_map.is_exact(
                *output
            )
            if is_protected:
                protected.append(stage.span_map.map_range(*output))
            placed.append(
                (
                    replace(
                        record,
                        protected=is_protected,
                        consumed_by=tuple(hard.decision_id for hard in consumers),
                        consumption=consumption,
                    ),
                    len(tracked),
                )
            )
            tracked.append(combined_map.map_range(candidate.start, candidate.end))
            continue
        # A vetoed candidate was applied by the matcher, so it is never offered.
        if candidate.is_offered:
            # Rebasing rule: a near-miss stays offerable only while no
            # length-changing lexical replacement overlaps it on either map, so
            # its final span is an exact mapping rather than an enclosing one.
            if lexical.span_map.is_exact(
                candidate.start, candidate.end
            ) and stage.span_map.is_exact(
                *lexical.span_map.map_range(candidate.start, candidate.end)
            ):
                placed.append((record, len(tracked)))
                tracked.append(combined_map.map_range(candidate.start, candidate.end))
                continue
            record = replace(record, disposition="near_miss_not_rebasable")
        placed.append((record, None))
    return placed


def _lexicon_decisions(
    records: list[_LexiconRecord],
    intrinsic: str,
) -> tuple[LexiconRenderDecision, ...]:
    decisions: list[LexiconRenderDecision] = []
    for record in records:
        outcome = record.outcome
        candidate = outcome.candidate
        disposition = record.disposition
        final: tuple[int, int] | None = None
        visible: str | None = None
        if record.start is not None and record.end is not None:
            # A tracked range that escaped the rendered text is an invariant
            # failure; publishing a guessed span would be worse than failing.
            if not 0 <= record.start < record.end <= len(intrinsic):
                raise ValueError("lexicon evidence span left the rendered text")
            final = (record.start, record.end)
            visible = intrinsic[record.start : record.end]
            # Only casing may separate what was heard from what is visible; a
            # near-miss that differs otherwise is no safe edit target.
            if disposition != "applied" and visible.casefold() != candidate.heard.casefold():
                disposition = "near_miss_not_rebasable"
                final = visible = None
        decisions.append(
            LexiconRenderDecision(
                candidate=candidate,
                segment_index=record.segment_index,
                disposition=disposition,
                character_start=candidate.start + record.source_offset,
                character_end=candidate.end + record.source_offset,
                stage_input_text=outcome.stage_input_text,
                vetoed_by=outcome.vetoed_by,
                decision_id=outcome.decision_id,
                final_start=None if final is None else final[0],
                final_end=None if final is None else final[1],
                expected_visible=visible,
            )
        )
    return tuple(
        sorted(
            decisions,
            key=lambda value: (
                value.character_start,
                value.character_end,
                value.entry_source,
                value.entry_id,
                value.learned_id or "",
            ),
        )
    )


def _decision_provenance(
    replacement_records: list[_ReplacementRecord],
    lexicon_decisions: tuple[LexiconRenderDecision, ...],
    lexicon_records: list[_LexiconRecord],
    intrinsic: str,
) -> tuple[DecisionProvenance, ...]:
    """One record per applied lexicon decision and per hard occurrence."""

    links = {
        record.outcome.decision_id: record
        for record in lexicon_records
        if record.outcome.decision_id is not None
    }
    provenance: list[DecisionProvenance] = []
    for decision in lexicon_decisions:
        if decision.decision_id is None or decision.final_span is None:
            continue
        record = links[decision.decision_id]
        candidate = decision.candidate
        provenance.append(
            DecisionProvenance(
                decision_id=decision.decision_id,
                stage="lexicon",
                entry_source=candidate.entry_source,
                entry_id=candidate.entry_id,
                segment_index=decision.segment_index,
                outcome=(
                    "unchanged"
                    if decision.stage_input_text == candidate.written
                    else "substituted"
                ),
                stage_span=(candidate.start, candidate.end),
                source_span=(candidate.start, candidate.end),
                stage_input_text=decision.stage_input_text,
                stage_output_text=candidate.written,
                final_span=decision.final_span,
                final_text=intrinsic[decision.final_span[0] : decision.final_span[1]],
                consumed_by=record.consumed_by,
                consumption=record.consumption,
            )
        )
    for hard in replacement_records:
        provenance.append(
            DecisionProvenance(
                decision_id=hard.decision_id,
                stage="hard_replacement",
                entry_source=hard.layer,
                entry_id=hard.entry.id,
                segment_index=hard.segment_index,
                outcome=hard.outcome,
                stage_span=(hard.stage_start, hard.stage_end),
                source_span=(hard.source_start, hard.source_end),
                stage_input_text=hard.matched_text,
                stage_output_text=(
                    hard.matched_text
                    if hard.outcome == "vetoed_by_literal"
                    else hard.entry.written
                ),
                final_span=(hard.start, hard.end),
                final_text=intrinsic[hard.start : hard.end],
                form=hard.form,
            )
        )
    return tuple(
        sorted(
            provenance,
            key=lambda value: (
                value.segment_index,
                0 if value.stage == "lexicon" else 1,
                value.stage_span,
            ),
        )
    )


def _hard_replacement_transform(
    record: _ReplacementRecord,
) -> AppliedTextTransform:
    """Stage evidence for one applied match; its position is filled in later."""

    return AppliedTextTransform(
        transform="hard_replacement",
        origin_id=record.origin_id,
        input_length=len(record.matched_text),
        output_length=len(record.entry.written),
        changed=record.matched_text != record.entry.written,
        character_index=0,
        target_kind="hard_replacement",
        input_text=record.matched_text,
        output_text=record.entry.written,
    )


def _protected_spans(
    records: list[_ReplacementRecord],
    lexicon_records: list[_LexiconRecord],
) -> tuple[tuple[int, int], ...]:
    return tuple(
        (record.start, record.end) for record in records if record.is_protected
    ) + tuple(
        (record.start, record.end)
        for record in lexicon_records
        if record.protected and record.start is not None and record.end is not None
    )


def _move_replay_probes(replay: _ReplayControl | None, transform: AppliedTextTransform) -> None:
    # Probes follow casing, but lexical overlap eligibility was settled before casing.
    if replay is not None:
        replay.mapped_probes[:] = [
            replace(value, final_span=_adjust_range_for_transform(*value.final_span, transform))
            for value in replay.mapped_probes
        ]


def _move_tracked_evidence(
    records: list[_ReplacementRecord],
    number_spans: list[tuple[int, int] | None],
    lexicon_records: list[_LexiconRecord],
    transform: AppliedTextTransform,
) -> tuple[
    list[_ReplacementRecord],
    list[tuple[int, int] | None],
    list[_LexiconRecord],
]:
    """Carry every tracked range through one positioned text transform."""

    moved_records: list[_ReplacementRecord] = []
    for record in records:
        start, end = _adjust_range_for_transform(
            record.start,
            record.end,
            transform,
        )
        moved_records.append(replace(record, start=start, end=end))
    moved_numbers: list[tuple[int, int] | None] = [
        None
        if span is None
        else _adjust_range_for_transform(span[0], span[1], transform)
        for span in number_spans
    ]
    moved_lexicon: list[_LexiconRecord] = []
    for lexicon_record in lexicon_records:
        if lexicon_record.start is None or lexicon_record.end is None:
            moved_lexicon.append(lexicon_record)
            continue
        start, end = _adjust_range_for_transform(
            lexicon_record.start,
            lexicon_record.end,
            transform,
        )
        moved_lexicon.append(replace(lexicon_record, start=start, end=end))
    return moved_records, moved_numbers, moved_lexicon


def _replacement_decisions(
    records: list[_ReplacementRecord],
    intrinsic: str,
    customized: frozenset[str],
) -> tuple[ReplacementRenderDecision, ...]:
    for record in records:
        # A tracked range that escaped the rendered text is an invariant
        # failure; publishing a guessed span would be worse than failing.
        if not 0 <= record.start < record.end <= len(intrinsic):
            raise ValueError("replacement evidence span left the rendered text")
    return tuple(
        sorted(
            (
                ReplacementRenderDecision(
                    entry_id=record.entry.id,
                    form=record.form,
                    matched_text=record.matched_text,
                    written_text=record.entry.written,
                    capitalization=record.entry.capitalization,
                    join_left=record.entry.join_left,
                    join_right=record.entry.join_right,
                    outcome=record.outcome,
                    rendered_text=intrinsic[record.start : record.end],
                    character_start=record.start,
                    character_end=record.end,
                    layer=record.layer,
                    customized=record.layer == "shipped" and record.entry.id in customized,
                )
                for record in records
            ),
            key=lambda value: (value.character_start, value.layer, value.entry_id),
        )
    )


def _apply_hard_replacements(
    text: str,
    *,
    catalog: ReplacementCatalog | EffectiveReplacementCatalog,
    barrier_spans: tuple[tuple[int, int], ...],
    escaped_span: tuple[int, int] | None,
    literal_origin_id: str,
) -> _ReplacementStage:
    """Substitute every catalog match this segment still owns, exactly once."""

    return _hard_stage(
        text,
        tuple(
            _HardOccurrence(
                match.entry,
                match.form,
                match.layer,
                match.character_start,
                match.character_end,
                # The literal directive owns this exact source token, so the
                # whole form it takes part in is preserved; no shorter form is
                # retried.
                vetoed=_spans_overlap(
                    escaped_span,
                    (match.character_start, match.character_end),
                ),
            )
            for match in _replacement_matches_in_runs(text, catalog, barrier_spans)
        ),
        literal_origin_id=literal_origin_id,
    )


def _replay_hard_replacements(
    lexical: _LexicalResult,
    recorded_map: SpanMap,
    replay: _ReplayControl,
    *,
    segment_index: int,
    literal_origin_id: str,
) -> _ReplacementStage:
    """Re-apply one segment's recorded hard occurrences; never match anything.

    A suppressed occurrence therefore never falls back to a shorter or
    overlapping form, and neither restored words nor an added decision's output
    are ever matched. Each kept occurrence moves by the net length change the
    counterfactual caused before it, and must find its recorded input there.
    """

    # Where each suppressed or added lexicon decision's output lay in the
    # recorded post-built-in text (join trims are zero-width at its ends).
    footprints = tuple(
        recorded_map.map_range(*span)
        for span in (
            *replay.suppressed_lexicon_spans(segment_index),
            *(
                (candidate.start, candidate.end)
                for candidate in replay.added_for(segment_index)
            ),
        )
    )
    occurrences: list[_HardOccurrence] = []
    for record in replay.hard_occurrences(segment_index):
        if record.decision_id in replay.suppressed:
            continue
        start, end = record.stage_span
        if record.is_vetoed and any(
            _spans_overlap((start, end), footprint) for footprint in footprints
        ):
            # A diagnostic veto may span lexicon output the counterfactual
            # removed, so its match no longer exists. It is dropped and named,
            # and no veto is invented for the restored words.
            replay.invalidated.append(record.decision_id)
            continue
        # Everything before the occurrence's raw source is where the recorded
        # and replayed stages can differ; the text from there on is the same.
        source = recorded_map.source_range(start, end)[0]
        shifted = start + (
            lexical.span_map.map_point(source, "left")
            - recorded_map.map_point(source, "left")
        )
        if not 0 <= shifted <= len(lexical.text) or (
            lexical.text[shifted : shifted + end - start] != record.stage_input_text
        ):
            raise _ReplayMismatch("replay_stage_input_mismatch")
        occurrences.append(
            _HardOccurrence(
                _catalog_entry(replay.catalog, record.entry_source, record.entry_id),
                record.form or "",
                "user" if record.entry_source == "user" else "shipped",
                shifted,
                shifted + end - start,
                vetoed=record.is_vetoed,
                decision_id=record.decision_id,
            )
        )
    return _hard_stage(lexical.text, tuple(occurrences), literal_origin_id=literal_origin_id)


def _catalog_entry(
    catalog: EffectiveReplacementCatalog,
    layer: str,
    entry_id: str,
) -> ReplacementEntry:
    entries = catalog.user if layer == "user" else catalog.shipped
    found = next((value for value in entries if value.id == entry_id), None)
    if found is None:
        raise _ReplayMismatch("replay_unknown_replacement_entry")
    return found


def _hard_stage(
    text: str,
    occurrences: tuple[_HardOccurrence, ...],
    *,
    literal_origin_id: str,
) -> _ReplacementStage:
    """Apply selected hard occurrences in one pass, with their evidence."""

    records: list[_ReplacementRecord] = []
    transforms: list[AppliedTextTransform] = []
    applied: list[_LexicalReplacement] = []
    for occurrence in occurrences:
        span = (occurrence.start, occurrence.end)
        matched_text = text[span[0] : span[1]]
        if occurrence.vetoed:
            records.append(
                _ReplacementRecord(
                    occurrence.entry,
                    occurrence.form,
                    matched_text,
                    "vetoed_by_literal",
                    span[0],
                    span[1],
                    occurrence.layer,
                    stage_start=span[0],
                    stage_end=span[1],
                    decision_id=occurrence.decision_id,
                )
            )
            transforms.append(
                AppliedTextTransform(
                    transform="literal_veto",
                    origin_id=literal_origin_id,
                    input_length=span[1] - span[0],
                    output_length=span[1] - span[0],
                    changed=False,
                    character_index=span[0],
                    target_kind="hard_replacement",
                )
            )
            continue
        entry = occurrence.entry
        records.append(
            _ReplacementRecord(
                entry,
                occurrence.form,
                matched_text,
                (
                    "unchanged"
                    if matched_text == entry.written
                    else "substituted"
                ),
                span[0],
                span[1],
                occurrence.layer,
                stage_start=span[0],
                stage_end=span[1],
                decision_id=occurrence.decision_id,
            )
        )
        applied.append(
            _LexicalReplacement(
                start=span[0],
                end=span[1],
                output=entry.written,
                join_left=entry.join_left == "join",
                join_right=entry.join_right == "join",
                target_kind="hard_replacement",
                # Only a real join is annotated; see _ReplacementStage.
                external_join_left=(
                    "join" if entry.join_left == "join" else None
                ),
                external_join_right=(
                    "join" if entry.join_right == "join" else None
                ),
                origin_id=_replacement_origin_id(occurrence.layer, entry.id),
            )
        )
    if not applied:
        return _ReplacementStage(
            text,
            SpanMap.identity(len(text)),
            tuple(transforms),
            tuple(records),
        )
    # The same pass the built-in lexical stage uses, so join trimming, the span
    # map, and edge ownership behave identically for both kinds of target. It
    # publishes no punctuation output span and no sentence boundary here: a
    # written target carries neither quote-role nor sentence-terminal meaning.
    rewrite = _apply_lexical_replacements(text, applied)
    leading = rewrite.leading_replacement
    trailing = rewrite.trailing_replacement
    return _ReplacementStage(
        rewrite.text,
        rewrite.span_map,
        tuple(transforms),
        tuple(
            _record_at(record, rewrite.span_map.map_range(record.start, record.end))
            for record in records
        ),
        leading_join_left=leading is not None and leading.join_left,
        trailing_join_right=trailing is not None and trailing.join_right,
        leading_external_join=None if leading is None else leading.external_join_left,
        trailing_external_join=(
            None if trailing is None else trailing.external_join_right
        ),
        leading_join_origin=(
            None
            if leading is None or leading.external_join_left is None
            else leading.origin_id
        ),
        trailing_join_origin=(
            None
            if trailing is None or trailing.external_join_right is None
            else trailing.origin_id
        ),
    )


def _record_at(
    record: _ReplacementRecord,
    span: tuple[int, int],
) -> _ReplacementRecord:
    return replace(record, start=span[0], end=span[1])


def _replacement_matches_in_runs(
    text: str,
    catalog: ReplacementCatalog | EffectiveReplacementCatalog,
    barrier_spans: tuple[tuple[int, int], ...],
) -> tuple[ReplacementMatch, ...]:
    """Match each stretch between spoken-punctuation outputs on its own.

    The built-in pass joins punctuation onto the preceding token, so matching
    the whole string would never see ``three d`` in ``three d.``. Splitting at
    every punctuation output also makes it an absolute barrier in both
    directions, which is why no configured form can span one.
    """

    matches: list[ReplacementMatch] = []
    cursor = 0
    for start, end in (*sorted(barrier_spans), (len(text), len(text))):
        run = text[cursor:start]
        if run.strip():
            matches.extend(
                replace(
                    match,
                    character_start=match.character_start + cursor,
                    character_end=match.character_end + cursor,
                )
                for match in find_replacement_matches(run, catalog)
            )
        cursor = max(cursor, end)
    return tuple(matches)


def _merge_spans(
    spans: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, int], ...]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            continue
        merged.append((start, end))
    return tuple(merged)


def _clip_spans(
    spans: tuple[tuple[int, int], ...],
    limit: int,
) -> tuple[tuple[int, int], ...]:
    return tuple(
        (start, min(end, limit)) for start, end in spans if start < limit
    )


def _local_spans(
    spans: tuple[tuple[int, int], ...],
    start: int,
    end: int,
) -> tuple[tuple[int, int], ...]:
    """Re-express spans inside ``[start, end)`` relative to that slice."""

    return tuple(
        (max(value_start, start) - start, min(value_end, end) - start)
        for value_start, value_end in spans
        if value_start < end and start < value_end
    )


def _position_is_protected(
    index: int,
    spans: tuple[tuple[int, int], ...],
) -> bool:
    return any(start <= index < end for start, end in spans)


def _state_without_consumed_origins(
    state: DirectiveState,
    consumed_origins: set[DirectiveAxisProvenance],
) -> DirectiveState:
    selected = state
    for slot in _pending_slots(state):
        origin = selected.origin_for(slot)
        if origin is not None and origin in consumed_origins:
            selected = _clear_one_shot_slot(selected, slot)
    return selected


def _pending_slots(state: DirectiveState) -> frozenset[DirectiveStateSlot]:
    slots: set[DirectiveStateSlot] = set()
    if state.next_token_case is not None:
        slots.add("next_token_capitalization")
    if state.suppress_next_boundary:
        slots.add("next_boundary_spacing")
    if state.next_number_style is not None:
        slots.add("next_number")
    if state.literal_next:
        slots.add("next_literal")
    return frozenset(slots)


def _clear_one_shot_slot(
    state: DirectiveState,
    slot: DirectiveStateSlot,
) -> DirectiveState:
    if slot == "next_token_capitalization":
        return replace(
            state,
            next_token_case=None,
            provenance=tuple(
                origin
                for origin in state.provenance
                if origin.state_slot != slot
            ),
        )
    if slot == "next_boundary_spacing":
        return replace(
            state,
            suppress_next_boundary=False,
            provenance=tuple(
                origin
                for origin in state.provenance
                if origin.state_slot != slot
            ),
        )
    if slot == "next_number":
        return replace(
            state,
            next_number_style=None,
            provenance=tuple(
                origin
                for origin in state.provenance
                if origin.state_slot != slot
            ),
        )
    if slot == "next_literal":
        return replace(
            state,
            literal_next=False,
            provenance=tuple(
                origin
                for origin in state.provenance
                if origin.state_slot != slot
            ),
        )
    raise ValueError("persistent directive slots cannot be consumed")


def _shift_transform(
    transform: AppliedTextTransform,
    character_offset: int,
) -> AppliedTextTransform:
    if transform.character_index is None:
        return transform
    return replace(
        transform,
        character_index=transform.character_index + character_offset,
    )


def _adjust_range_for_transform(
    start: int,
    end: int,
    transform: AppliedTextTransform,
) -> tuple[int, int]:
    character_index = transform.character_index
    if character_index is None:
        return start, end
    delta = transform.output_length - transform.input_length
    if not delta:
        return start, end
    replaced_end = character_index + transform.input_length
    if replaced_end <= start:
        return start + delta, end + delta
    if character_index < end:
        return start, end + delta
    return start, end


def _apply_piecewise_intra_payload_sentence_capitalization(
    intrinsic: str,
    sentence_boundaries: tuple[int, ...],
    segment_ranges: tuple[tuple[int, int, DirectiveState], ...],
    policy: EffectiveInsertionPolicy,
    guidelines: EffectiveTranscriptionGuidelines,
    protected_ranges: tuple[tuple[int, int], ...] = (),
) -> tuple[
    str,
    list[AppliedTextTransform],
    list[ImplicitTextChange],
    list[CapitalizationOutcome],
]:
    if not sentence_boundaries or policy.name != "smart":
        return intrinsic, [], [], []
    adjusted_protected = protected_ranges
    source_id = _guideline_source(
        guidelines,
        "capitalization.after_terminal_punctuation",
    )
    transforms: list[AppliedTextTransform] = []
    changes: list[ImplicitTextChange] = []
    outcomes: list[CapitalizationOutcome] = []
    adjusted_ranges = segment_ranges
    offset = 0
    for original_boundary in sentence_boundaries:
        boundary = original_boundary + offset
        if boundary >= len(intrinsic) or not intrinsic[boundary].isspace():
            continue
        character_index = next(
            (
                index
                for index in range(boundary, len(intrinsic))
                if intrinsic[index].lower() != intrinsic[index].upper()
            ),
            None,
        )
        if character_index is None:
            if any(
                not character.isspace()
                for character in intrinsic[boundary:]
            ):
                outcomes.append(
                    CapitalizationOutcome(
                        "sentence_initial",
                        "skipped",
                        "no_cased_character",
                        origin_id=source_id,
                    )
                )
            continue
        state = next(
            (
                value
                for start, end, value in adjusted_ranges
                if start <= character_index < end
            ),
            None,
        )
        if state is None:
            continue
        if not guidelines.values.capitalization.after_terminal_punctuation:
            outcomes.append(
                CapitalizationOutcome(
                    "sentence_initial",
                    "skipped",
                    "spoken_terminal_punctuation_disabled",
                    origin_id=source_id,
                )
            )
            continue
        if state.caps != "normal":
            origin = state.origin_for("persistent_capitalization")
            outcomes.append(
                CapitalizationOutcome(
                    "sentence_initial",
                    "skipped",
                    "persistent_override",
                    origin_id=(
                        "persistent_capitalization"
                        if origin is None
                        else origin.origin_id
                    ),
                )
            )
            continue
        original = intrinsic[character_index]
        # A literal written target is exact: the operation is satisfied here
        # rather than skipping past it, and reports changed-false evidence.
        replacement = (
            original
            if _position_is_protected(character_index, adjusted_protected)
            else original.upper()
        )
        intrinsic = (
            intrinsic[:character_index]
            + replacement
            + intrinsic[character_index + 1 :]
        )
        applied = AppliedTextTransform(
            transform="capitalize_initial",
            origin_id=source_id,
            input_length=len(original),
            output_length=len(replacement),
            changed=replacement != original,
            character_index=character_index,
        )
        transforms.append(applied)
        adjusted_protected = tuple(
            _adjust_range_for_transform(start, end, applied)
            for start, end in adjusted_protected
        )
        adjusted_ranges = tuple(
            (
                *_adjust_range_for_transform(
                    start,
                    end,
                    applied,
                ),
                value,
            )
            for start, end, value in adjusted_ranges
        )
        offset += len(replacement) - len(original)
        if replacement != original:
            changes.append(
                ImplicitTextChange(
                    kind="sentence_capitalization",
                    rule_id="capitalization.after_terminal_punctuation",
                    character_count=max(len(original), len(replacement)),
                    source_id=source_id,
                )
            )
    return intrinsic, transforms, changes, outcomes


def _apply_lexical_operations(
    intrinsic: str,
    transition: _DirectiveStateSource,
    guidelines: EffectiveTranscriptionGuidelines,
    punctuation_catalog: SpokenPunctuationCatalog,
    number_catalog: NumberCatalog,
    *,
    literal_escape_token_index: int | None = None,
    lexicon_candidates: tuple[LexiconCandidate, ...] = (),
    segment_index: int = 0,
    suppressed: frozenset[str] = frozenset(),
    added: tuple[LexiconCandidate, ...] = (),
) -> _LexicalResult | _LexicalNumberFailure:
    state = transition.effective_for_text
    number_settings = guidelines.values.numbers
    punctuation_matches = (
        find_spoken_punctuation(intrinsic, punctuation_catalog)
        if guidelines.values.punctuation.spoken_punctuation_enabled
        else ()
    )
    number_phrases = scan_number_phrases(
        intrinsic,
        catalog=number_catalog,
        maximum_scale=number_settings.cardinal.maximum_scale,
        maximum_fraction_digits=(
            number_settings.decimal.maximum_fraction_digits
        ),
        year_minimum=number_settings.year.minimum,
        year_maximum=number_settings.year.maximum,
    )
    # Explicit ``numeral`` supplies the numeric intent needed for reviewed
    # homophone repair; keep the separate automatic scan exact for ordinary prose.
    numeral_number_phrases = (
        scan_number_phrases(
            intrinsic,
            catalog=number_catalog,
            maximum_scale=number_settings.cardinal.maximum_scale,
            maximum_fraction_digits=(
                number_settings.decimal.maximum_fraction_digits
            ),
            year_minimum=number_settings.year.minimum,
            year_maximum=number_settings.year.maximum,
            allow_homophones=True,
        )
        if state.next_number_style == "digits"
        else number_phrases
    )
    literal_target: (
        tuple[
            Literal["punctuation", "number"],
            SpokenPunctuationMatch
            | CanonicalNumberPhrase
            | MalformedNumberPhrase,
        ]
        | None
    ) = None
    if state.literal_next:
        candidates: list[
            tuple[
                Literal["punctuation", "number"],
                SpokenPunctuationMatch
                | CanonicalNumberPhrase
                | MalformedNumberPhrase,
            ]
        ] = [("punctuation", match) for match in punctuation_matches]
        candidates.extend(("number", match) for match in number_phrases)
        if literal_escape_token_index is not None:
            # Inline/leading literal escapes one exact payload token. Restrict
            # its lexical veto so later punctuation is still interpreted.
            candidates = [
                value
                for value in candidates
                if (
                    value[1].token_start
                    <= literal_escape_token_index
                    < value[1].token_end
                )
            ]
        if candidates:
            literal_target = min(
                candidates,
                key=lambda value: (
                    value[1].character_start,
                    value[1].character_end,
                    value[0],
                ),
            )

    replacements: list[_LexicalReplacement] = []
    transforms: list[AppliedTextTransform] = []
    number_decisions: list[NumberRenderDecision] = []
    slots: set[DirectiveStateSlot] = set()
    protected_number_span: tuple[int, int] | None = None
    claimed_punctuation: tuple[int, int, str] | None = None
    if literal_escape_token_index is not None and state.literal_next:
        # Even an ordinary escaped word consumes literal; it needs no lexical
        # transform because the scanner already retained the exact token.
        slots.add("next_literal")
    if literal_target is not None:
        target_kind, target = literal_target
        slots.add("next_literal")
        origin_id = _directive_origin_id(
            transition,
            "next_literal",
            "next_literal",
        )
        transforms.append(
            AppliedTextTransform(
                transform="literal_veto",
                origin_id=origin_id,
                input_length=target.character_end - target.character_start,
                output_length=target.character_end - target.character_start,
                changed=False,
                character_index=target.character_start,
                target_kind=target_kind,
            )
        )
        if target_kind == "number":
            protected_number_span = (
                target.character_start,
                target.character_end,
            )
        else:
            assert isinstance(target, SpokenPunctuationMatch)
            claimed_punctuation = (
                target.character_start,
                target.character_end,
                target.entry.id,
            )

    forced_number_span: tuple[int, int] | None = None
    if state.next_number_style == "digits":
        number = next(
            (
                value
                for value in numeral_number_phrases
                if not _spans_overlap(
                    protected_number_span,
                    (value.character_start, value.character_end),
                )
                and not (
                    state.literal_next
                    and literal_escape_token_index is not None
                    and value.token_start
                    <= literal_escape_token_index
                    < value.token_end
                )
            ),
            None,
        )
        if isinstance(number, MalformedNumberPhrase):
            original = intrinsic[number.character_start : number.character_end]
            return _LexicalNumberFailure(
                number,
                NumberRenderDecision(
                    source="numeral",
                    kind="malformed",
                    outcome="rejected",
                    reason=number.code,
                    text=original,
                    rendered=None,
                    token_start=number.token_start,
                    token_end=number.token_end,
                    character_start=number.character_start,
                    character_end=number.character_end,
                    repairs=number.repairs,
                ),
            )
        if isinstance(number, CanonicalNumberPhrase):
            output = _render_number(number, number_settings)
            original = intrinsic[number.character_start : number.character_end]
            replacements.append(
                _LexicalReplacement(
                    start=number.character_start,
                    end=number.character_end,
                    output=output,
                    join_left=False,
                    join_right=False,
                    target_kind="number",
                )
            )
            slots.add("next_number")
            forced_number_span = (number.character_start, number.character_end)
            number_decisions.append(
                NumberRenderDecision(
                    source="numeral",
                    kind=number.number_kind,
                    outcome="converted",
                    reason=None,
                    text=original,
                    rendered=output,
                    token_start=number.token_start,
                    token_end=number.token_end,
                    character_start=number.character_start,
                    character_end=number.character_end,
                    repairs=number.repairs,
                )
            )
            transforms.append(
                AppliedTextTransform(
                    transform="number_digits",
                    origin_id=_directive_origin_id(
                        transition,
                        "next_number",
                        "next_number",
                    ),
                    input_length=(number.character_end - number.character_start),
                    output_length=len(output),
                    changed=(original != output),
                    character_index=number.character_start,
                    target_kind="number",
                )
            )

    if number_settings.automatic:
        for number in number_phrases:
            span = (number.character_start, number.character_end)
            # A repaired numeral can cover more text than the overlapping exact
            # candidate; both still represent one target and must not double-render.
            if _spans_overlap(span, protected_number_span) or _spans_overlap(
                span,
                forced_number_span,
            ):
                continue
            original = intrinsic[number.character_start : number.character_end]
            if isinstance(number, MalformedNumberPhrase):
                number_decisions.append(
                    NumberRenderDecision(
                        source="automatic",
                        kind="malformed",
                        outcome="skipped",
                        reason=number.code,
                        text=original,
                        rendered=original,
                        token_start=number.token_start,
                        token_end=number.token_end,
                        character_start=number.character_start,
                        character_end=number.character_end,
                    )
                )
                continue
            convert, reason = _automatic_number_disposition(number, number_settings)
            if not convert:
                number_decisions.append(
                    NumberRenderDecision(
                        source="automatic",
                        kind=number.number_kind,
                        outcome="preserved",
                        reason=reason,
                        text=original,
                        rendered=original,
                        token_start=number.token_start,
                        token_end=number.token_end,
                        character_start=number.character_start,
                        character_end=number.character_end,
                    )
                )
                continue
            output = _render_number(number, number_settings)
            replacements.append(
                _LexicalReplacement(
                    start=number.character_start,
                    end=number.character_end,
                    output=output,
                    join_left=False,
                    join_right=False,
                    target_kind="number",
                )
            )
            property_path = {
                "cardinal": "numbers.cardinal.style",
                "decimal": "numbers.decimal.style",
                "year": "numbers.year.style",
            }[number.number_kind]
            transforms.append(
                AppliedTextTransform(
                    transform="number_digits",
                    origin_id=f"automatic_number:{_guideline_source(guidelines, property_path)}",
                    input_length=number.character_end - number.character_start,
                    output_length=len(output),
                    changed=original != output,
                    character_index=number.character_start,
                    target_kind="number",
                )
            )
            number_decisions.append(
                NumberRenderDecision(
                    source="automatic",
                    kind=number.number_kind,
                    outcome="converted",
                    reason=None,
                    text=original,
                    rendered=output,
                    token_start=number.token_start,
                    token_end=number.token_end,
                    character_start=number.character_start,
                    character_end=number.character_end,
                )
            )

    for match in punctuation_matches:
        match_key = (
            match.character_start,
            match.character_end,
            match.entry.id,
        )
        if match_key == claimed_punctuation:
            continue
        replacements.append(
            _LexicalReplacement(
                start=match.character_start,
                end=match.character_end,
                output=match.entry.output,
                join_left=match.entry.join_left == "join",
                join_right=match.entry.join_right == "join",
                target_kind="punctuation",
                external_join_left=match.entry.join_left,
                external_join_right=match.entry.join_right,
                origin_id=f"spoken_punctuation:{match.entry.id}",
            )
        )
        transforms.append(
            AppliedTextTransform(
                transform="spoken_punctuation",
                origin_id=f"spoken_punctuation:{match.entry.id}",
                input_length=match.character_end - match.character_start,
                output_length=len(match.entry.output),
                changed=(
                    intrinsic[match.character_start : match.character_end] != match.entry.output
                ),
                character_index=match.character_start,
                target_kind="punctuation",
                join_left=match.entry.join_left,
                join_right=match.entry.join_right,
                input_text=intrinsic[match.character_start : match.character_end],
                output_text=match.entry.output,
            )
        )

    escaped_source_span: tuple[int, int] | None = None
    if state.literal_next and literal_escape_token_index is not None:
        # Resolve the owned token to characters so the veto below and the
        # hard pass both use the exact span the literal directive owns.
        tokens = tuple(re.finditer(r"\S+", intrinsic))
        if 0 <= literal_escape_token_index < len(tokens):
            owned = tokens[literal_escape_token_index]
            escaped_source_span = (owned.start(), owned.end())
    lexicon_outcomes, lexicon_replacements, lexicon_transforms = _lexicon_stage(
        intrinsic,
        lexicon_candidates,
        segment_index=segment_index,
        built_ins=tuple(replacements),
        escaped_span=escaped_source_span,
        literal_origin_id=_directive_origin_id(
            transition,
            "next_literal",
            "next_literal",
        ),
        suppressed=suppressed,
        added=added,
    )
    # Pipeline step 4: surviving lexicon replacements are applied with the
    # built-ins in one pass, so one span map covers both, join trims included.
    replacements.extend(lexicon_replacements)
    transforms.extend(lexicon_transforms)

    rewrite = _apply_lexical_replacements(intrinsic, replacements)
    text = rewrite.text
    leading_replacement = rewrite.leading_replacement
    trailing_replacement = rewrite.trailing_replacement
    escaped_span: tuple[int, int] | None = None
    if escaped_source_span is not None:
        # Map the owned token, so a length-changing number or punctuation
        # rewrite before it cannot detach the ownership.
        escaped_span = rewrite.span_map.map_range(*escaped_source_span)
    return _LexicalResult(
        text=text,
        transforms=tuple(transforms),
        slots_to_consume=frozenset(slots),
        sentence_boundaries=rewrite.sentence_boundaries,
        leading_join_left=(
            leading_replacement is not None
            and leading_replacement.join_left
        ),
        trailing_join_right=(
            trailing_replacement is not None
            and trailing_replacement.join_right
        ),
        leading_quote_role=_replacement_quote_role(
            leading_replacement,
            edge="leading",
        ),
        trailing_quote_role=_replacement_quote_role(
            trailing_replacement,
            edge="trailing",
        ),
        number_decisions=tuple(
            sorted(
                number_decisions,
                key=lambda value: (
                    value.character_start,
                    value.character_end,
                    value.source,
                ),
            )
        ),
        leading_external_join=(
            None
            if leading_replacement is None
            else leading_replacement.external_join_left
        ),
        trailing_external_join=(
            None
            if trailing_replacement is None
            else trailing_replacement.external_join_right
        ),
        # Only an edge that exports a join names its origin: spoken punctuation
        # always does, and a lexicon output only for a real join, exactly like
        # a hard replacement (see _ReplacementStage).
        leading_join_origin=(
            None
            if leading_replacement is None
            or leading_replacement.external_join_left is None
            else leading_replacement.origin_id
        ),
        trailing_join_origin=(
            None
            if trailing_replacement is None
            or trailing_replacement.external_join_right is None
            else trailing_replacement.origin_id
        ),
        span_map=rewrite.span_map,
        punctuation_output_spans=rewrite.punctuation_output_spans,
        escaped_span=escaped_span,
        lexicon_outcomes=lexicon_outcomes,
    )


def _lexicon_stage(
    text: str,
    candidates: tuple[LexiconCandidate, ...],
    *,
    segment_index: int,
    built_ins: tuple[_LexicalReplacement, ...],
    escaped_span: tuple[int, int] | None,
    literal_origin_id: str,
    suppressed: frozenset[str] = frozenset(),
    added: tuple[LexiconCandidate, ...] = (),
) -> tuple[
    tuple[_LexiconOutcome, ...],
    list[_LexicalReplacement],
    list[AppliedTextTransform],
]:
    """Pipeline step 3: decide which proposed candidates survive this segment.

    Exact beats phonetic (settled decision 4): a candidate overlapping a
    selected number or spoken-punctuation replacement, or the escaped literal
    token, is vetoed and the veto is recorded. Every candidate yields one
    outcome, so near-misses and diagnostics travel on as evidence. A replay
    omits `suppressed` decisions and applies `added` ones, which must survive
    the same vetoes and overlap nothing, or the replay fails.
    """

    outcomes: list[_LexiconOutcome] = []
    replacements: list[_LexicalReplacement] = []
    transforms: list[AppliedTextTransform] = []
    survivors: list[tuple[tuple[int, int], bool]] = []
    ordered = sorted(
        (
            *((candidate, False) for candidate in candidates),
            *((candidate, True) for candidate in added),
        ),
        key=lambda item: (
            item[0].start,
            item[0].end,
            item[0].entry_source,
            item[0].entry_id,
            item[0].learned_id or "",
            item[1],
        ),
    )
    for candidate, is_added in ordered:
        stage_input = text[candidate.start : candidate.end]
        # The matcher saw the plan text; this stage sees it after positional
        # case normalization, which changes case and never length.
        if (
            not 0 <= candidate.start < candidate.end <= len(text)
            or stage_input.casefold() != candidate.heard.casefold()
        ):
            if is_added:
                raise _ReplayMismatch("replay_added_decision_invalid")
            raise ValueError("lexicon candidate differs from its segment text")
        if not is_added and candidate.disposition != "applied":
            outcomes.append(
                _LexiconOutcome(candidate, candidate.disposition, stage_input)
            )
            continue
        span = (candidate.start, candidate.end)
        decision_id = _decision_id(
            "lexicon",
            segment_index,
            span,
            candidate.entry_source,
            candidate.entry_id,
        )
        if not is_added and decision_id in suppressed:
            # The counterfactual: this decision never happened.
            continue
        vetoed_by: LexiconVetoSource | None = None
        for built_in in built_ins:
            if _spans_overlap(span, (built_in.start, built_in.end)):
                vetoed_by = "number" if built_in.target_kind == "number" else "punctuation"
                break
        if vetoed_by is None and _spans_overlap(span, escaped_span):
            vetoed_by = "literal"
        if vetoed_by is not None and is_added:
            raise _ReplayMismatch("replay_added_decision_vetoed")
        if vetoed_by == "literal":
            transforms.append(
                AppliedTextTransform(
                    transform="literal_veto",
                    origin_id=literal_origin_id,
                    input_length=len(stage_input),
                    output_length=len(stage_input),
                    changed=False,
                    character_index=candidate.start,
                    target_kind="lexicon",
                )
            )
        if vetoed_by is not None:
            outcomes.append(
                _LexiconOutcome(candidate, "vetoed", stage_input, vetoed_by=vetoed_by)
            )
            continue
        # The matcher never selects overlapping candidates, so an overlap can
        # only involve an addition, which then has no single rendering.
        if any(
            (is_added or other_added) and _spans_overlap(span, other)
            for other, other_added in survivors
        ):
            raise _ReplayMismatch("replay_added_decision_overlaps")
        survivors.append((span, is_added))
        outcomes.append(
            _LexiconOutcome(candidate, "applied", stage_input, decision_id=decision_id)
        )
        # A spelling-identical candidate with policy joins changes nothing, so
        # it is skipped and only its literal capitalization protects the span.
        # Anything else is an ordinary replacement, which also keeps join
        # trimming and edge-join annotations for a correct entry with `join`.
        if (
            stage_input == candidate.written
            and candidate.join_left == "policy"
            and candidate.join_right == "policy"
        ):
            continue
        origin_id = _lexicon_origin_id(candidate)
        replacements.append(
            _LexicalReplacement(
                start=candidate.start,
                end=candidate.end,
                output=candidate.written,
                join_left=candidate.join_left == "join",
                join_right=candidate.join_right == "join",
                target_kind="lexicon",
                # Only a real join is annotated; see _ReplacementStage.
                external_join_left="join" if candidate.join_left == "join" else None,
                external_join_right="join" if candidate.join_right == "join" else None,
                origin_id=origin_id,
            )
        )
        transforms.append(
            AppliedTextTransform(
                transform="lexicon",
                origin_id=origin_id,
                input_length=len(stage_input),
                output_length=len(candidate.written),
                changed=stage_input != candidate.written,
                character_index=candidate.start,
                target_kind="lexicon",
                input_text=stage_input,
                output_text=candidate.written,
            )
        )
    return tuple(outcomes), replacements, transforms


def _automatic_number_disposition(
    phrase: CanonicalNumberPhrase,
    settings: NumberGuidelines,
) -> tuple[bool, str | None]:
    value = phrase.parse
    if value.source_is_digits:
        return False, "already_digits"
    if value.kind == "cardinal":
        if value.negative:
            # An explicit spoken sign is unambiguous, even for mixed-style
            # single digits that would otherwise remain spoken.
            return True, None
        if settings.cardinal.style == "spoken":
            return False, "style_spoken"
        if (
            settings.cardinal.style == "mixed"
            and value.integer_value < settings.cardinal.mixed_minimum
        ):
            return False, "mixed_below_minimum"
        return True, None
    if value.kind == "decimal":
        return (
            (True, None)
            if settings.decimal.style == "digits"
            else (False, "style_spoken")
        )
    return (
        (True, None)
        if settings.year.style == "digits"
        else (False, "style_spoken")
    )


def _render_number(
    phrase: CanonicalNumberPhrase,
    settings: NumberGuidelines,
) -> str:
    grouping = settings.grouping
    return format_number_parse(
        phrase.parse,
        decimal_separator=settings.decimal.separator,
        grouping_enabled=grouping.enabled,
        grouping_separator=grouping.separator,
        grouping_sizes=grouping.sizes,
        grouping_minimum_integer_digits=grouping.minimum_integer_digits,
        group_years=settings.year.grouping,
    )


def _shift_number_decision(
    decision: NumberRenderDecision,
    *,
    character_offset: int,
    token_offset: int,
) -> NumberRenderDecision:
    return replace(
        decision,
        token_start=decision.token_start + token_offset,
        token_end=decision.token_end + token_offset,
        character_start=decision.character_start + character_offset,
        character_end=decision.character_end + character_offset,
        repairs=tuple(
            replace(repair, token_index=repair.token_index + token_offset)
            for repair in decision.repairs
        ),
    )


def _spans_overlap(
    left: tuple[int, int] | None,
    right: tuple[int, int] | None,
) -> bool:
    """Return whether two nonempty half-open character spans intersect."""

    return (
        left is not None
        and right is not None
        and left[0] < right[1]
        and right[0] < left[1]
    )


def _apply_lexical_replacements(
    text: str,
    replacements: list[_LexicalReplacement],
) -> _LexicalRewrite:
    if not replacements:
        return _LexicalRewrite(
            text,
            (),
            None,
            None,
            SpanMap.identity(len(text)),
            (),
        )
    ordered = sorted(replacements, key=lambda value: (value.start, value.end))
    previous_end = 0
    previous_join_right = False
    rendered: list[str] = []
    rendered_length = 0
    sentence_boundaries: list[int] = []
    edits: list[SpanEdit] = []
    punctuation_spans: list[tuple[int, int]] = []
    leading_replacement: _LexicalReplacement | None = None
    for replacement in ordered:
        if replacement.start < previous_end or replacement.end <= replacement.start:
            raise ValueError("lexical replacements overlap or have an invalid span")
        gap = text[previous_end : replacement.start]
        # This pass changes length in exactly two ways: each output, and the
        # whitespace a join strips beside it. Both are recorded as edits so the
        # span map matches the text the function actually produced.
        left_trim = 0
        if previous_join_right:
            trimmed = gap.lstrip()
            left_trim = len(gap) - len(trimmed)
            gap = trimmed
        right_trim = 0
        if replacement.join_left:
            trimmed = gap.rstrip()
            right_trim = len(gap) - len(trimmed)
            gap = trimmed
        if rendered_length == 0 and not gap:
            leading_replacement = replacement
        if left_trim:
            edits.append(
                SpanEdit(
                    previous_end,
                    previous_end + left_trim,
                    rendered_length,
                    rendered_length,
                )
            )
        rendered.append(gap)
        rendered_length += len(gap)
        if right_trim:
            edits.append(
                SpanEdit(
                    replacement.start - right_trim,
                    replacement.start,
                    rendered_length,
                    rendered_length,
                )
            )
        output_start = rendered_length
        rendered.append(replacement.output)
        rendered_length += len(replacement.output)
        edits.append(
            SpanEdit(
                replacement.start,
                replacement.end,
                output_start,
                rendered_length,
            )
        )
        if replacement.target_kind == "punctuation":
            punctuation_spans.append((output_start, rendered_length))
            if replacement.output[-1] in _TERMINAL_PUNCTUATION:
                sentence_boundaries.append(rendered_length)
        previous_end = replacement.end
        previous_join_right = replacement.join_right
    tail = text[previous_end:]
    if previous_join_right:
        trimmed = tail.lstrip()
        if len(tail) != len(trimmed):
            edits.append(
                SpanEdit(
                    previous_end,
                    previous_end + len(tail) - len(trimmed),
                    rendered_length,
                    rendered_length,
                )
            )
        tail = trimmed
    rendered.append(tail)
    rendered_length += len(tail)
    trailing_replacement = ordered[-1] if not tail else None
    return _LexicalRewrite(
        "".join(rendered),
        tuple(sentence_boundaries),
        leading_replacement,
        trailing_replacement,
        SpanMap(len(text), rendered_length, tuple(edits)),
        tuple(punctuation_spans),
    )


def _replacement_quote_role(
    replacement: _LexicalReplacement | None,
    *,
    edge: Literal["leading", "trailing"],
) -> _KnownQuoteRole | None:
    if replacement is None or replacement.target_kind != "punctuation":
        return None
    character = (
        replacement.output[0]
        if edge == "leading"
        else replacement.output[-1]
    )
    if character not in _AMBIGUOUS_QUOTES:
        return None
    if replacement.join_right and not replacement.join_left:
        return "opening"
    if replacement.join_left and not replacement.join_right:
        return "closing"
    return None


def _apply_persistent_caps(
    intrinsic: str,
    transition: _DirectiveStateSource,
    *,
    protected_ranges: tuple[tuple[int, int], ...] = (),
    tracked_ranges: tuple[tuple[int, int], ...] = (),
) -> tuple[str, AppliedTextTransform | None, tuple[tuple[int, int], ...]]:
    state = transition.effective_for_text
    mode = state.caps
    if mode not in {"upper", "lower"} and mode != "initial":
        return intrinsic, None, tracked_ranges
    selected: tuple[int, int] | None = None
    if state.next_token_case is not None:
        selected = next(
            (
                (match.start(), match.end())
                for match in re.finditer(r"\S+", intrinsic)
                if contains_cased_character(match.group(0))
            ),
            None,
        )
    # A positional one-shot owns its complete target token and a literal written
    # target owns its whole span; persistent casing runs on everything else.
    skipped = _merge_spans(
        protected_ranges if selected is None else (*protected_ranges, selected)
    )
    transformed, mapped = _apply_caps_pieces(
        intrinsic,
        mode,
        skipped,
        tracked_ranges,
    )
    transform_kind: Literal[
        "upper",
        "lower",
        "capitalize_token",
    ] = (
        "capitalize_token"
        if mode == "initial"
        else ("upper" if mode == "upper" else "lower")
    )
    return (
        transformed,
        AppliedTextTransform(
            transform=transform_kind,
            origin_id=_directive_origin_id(
                transition,
                "persistent_capitalization",
                "persistent_capitalization",
            ),
            input_length=len(intrinsic),
            output_length=len(transformed),
            changed=transformed != intrinsic,
            input_text=intrinsic,
            output_text=transformed,
        ),
        mapped,
    )


def _apply_caps_pieces(
    intrinsic: str,
    mode: str,
    skipped: tuple[tuple[int, int], ...],
    tracked_ranges: tuple[tuple[int, int], ...],
) -> tuple[str, tuple[tuple[int, int], ...]]:
    """Case the text between skipped spans and keep tracked ranges exact.

    Every piece's output length is known, so a tracked range's new position is
    a sum of piece lengths even when casing expands a character (sharp s to
    SS). With nothing skipped there is one piece and the result is the same
    whole-string transformation as before.
    """

    # Token-initial positions are measured on the whole text: a skipped span can
    # start mid-token ("example." + "com"), and per-piece scanning would
    # wrongly capitalize after the cut.
    capitals = (
        _token_initial_capital_positions(intrinsic)
        if mode == "initial"
        else ()
    )
    pieces: list[tuple[int, int, bool]] = []
    cursor = 0
    for start, end in skipped:
        if start > cursor:
            pieces.append((cursor, start, True))
        pieces.append((max(start, cursor), end, False))
        cursor = max(cursor, end)
    pieces.append((cursor, len(intrinsic), True))
    rendered: list[str] = []
    offsets: list[int] = []
    length = 0
    for start, end, cased in pieces:
        offsets.append(length)
        value = (
            _apply_caps_piece(intrinsic, start, end, mode, capitals)
            if cased
            else intrinsic[start:end]
        )
        rendered.append(value)
        length += len(value)

    def position(index: int) -> int:
        for piece_index, (start, end, cased) in enumerate(pieces):
            if index > end:
                continue
            return offsets[piece_index] + (
                _caps_prefix_length(intrinsic, start, index, mode, capitals)
                if cased
                else index - start
            )
        raise ValueError("persistent casing lost a tracked range")

    return "".join(rendered), tuple(
        (position(start), position(end)) for start, end in tracked_ranges
    )


def _token_initial_capital_positions(intrinsic: str) -> tuple[int, ...]:
    """Positions ``initial`` mode capitalizes: each token's first cased char."""

    positions: list[int] = []
    for match in re.finditer(r"\S+", intrinsic):
        token = match.group(0)
        index = next(
            (
                offset
                for offset, character in enumerate(token)
                if character.lower() != character.upper()
            ),
            None,
        )
        if index is not None:
            positions.append(match.start() + index)
    return tuple(positions)


def _apply_caps_piece(
    intrinsic: str,
    start: int,
    end: int,
    mode: str,
    capitals: tuple[int, ...],
) -> str:
    if mode != "initial":
        return _apply_caps_mode(intrinsic[start:end], mode)
    rendered: list[str] = []
    cursor = start
    for index in capitals:
        if not start <= index < end:
            continue
        rendered.append(intrinsic[cursor:index])
        rendered.append(intrinsic[index].upper())
        cursor = index + 1
    rendered.append(intrinsic[cursor:end])
    return "".join(rendered)


def _caps_prefix_length(
    intrinsic: str,
    start: int,
    stop: int,
    mode: str,
    capitals: tuple[int, ...],
) -> int:
    if mode == "initial":
        return (stop - start) + sum(
            len(intrinsic[index].upper()) - 1
            for index in capitals
            if start <= index < stop
        )
    return len(_apply_caps_mode(intrinsic[start:stop], mode))


def _apply_caps_mode(intrinsic: str, mode: str) -> str:
    if mode == "initial":
        return re.sub(
            r"\S+",
            lambda match: _capitalize_token_remainder_preserving(
                match.group(0)
            ),
            intrinsic,
        )
    if mode == "upper":
        return intrinsic.upper()
    if mode == "lower":
        return intrinsic.lower()
    return intrinsic


def _apply_next_token_case(
    intrinsic: str,
    transition: _DirectiveStateSource,
    *,
    protected_ranges: tuple[tuple[int, int], ...] = (),
) -> tuple[str, AppliedTextTransform | None]:
    case = transition.effective_for_text.next_token_case
    if case is None:
        return intrinsic, None
    selected: tuple[int, int, str] | None = None
    for match in re.finditer(r"\S+", intrinsic):
        token = match.group(0)
        if contains_cased_character(token):
            selected = match.start(), match.end(), token
            break
    if selected is None:
        return intrinsic, None
    start, end, token = selected
    if protected_ranges and _first_cased_is_protected(
        token,
        start,
        protected_ranges,
    ):
        # Selection never skips a protected cased target to reach later text;
        # the one-shot is satisfied here so it cannot leak to a later utterance.
        return intrinsic, AppliedTextTransform(
            transform="capitalize_token",
            origin_id=_directive_origin_id(
                transition,
                "next_token_capitalization",
                "next_token_capitalization",
            ),
            input_length=len(token),
            output_length=len(token),
            changed=False,
            character_index=start,
        )
    if case == "capitalized" or not _local_spans(
        protected_ranges,
        start,
        end,
    ):
        if case == "upper":
            output = token.upper()
        elif case == "lower":
            output = token.lower()
        else:
            # Keep identical to the per-word rule ``cap that`` applies to each word.
            output = _capitalize_token_remainder_preserving(token)
    else:
        # A token can hold both protected and unprotected characters; only the
        # unprotected ones take the operation.
        output = "".join(
            character
            if _position_is_protected(start + offset, protected_ranges)
            else (character.upper() if case == "upper" else character.lower())
            for offset, character in enumerate(token)
        )
    transformed = intrinsic[:start] + output + intrinsic[end:]
    return transformed, AppliedTextTransform(
        transform="capitalize_token",
        origin_id=_directive_origin_id(
            transition,
            "next_token_capitalization",
            "next_token_capitalization",
        ),
        input_length=len(token),
        output_length=len(output),
        changed=output != token,
        character_index=start,
    )


def _first_cased_is_protected(
    token: str,
    offset: int,
    protected_ranges: tuple[tuple[int, int], ...],
) -> bool:
    index = next(
        (
            position
            for position, character in enumerate(token)
            if character.lower() != character.upper()
        ),
        None,
    )
    return index is not None and _position_is_protected(
        offset + index,
        protected_ranges,
    )


def _capitalize_token_remainder_preserving(token: str) -> str:
    first_cased = next(
        (
            index
            for index, character in enumerate(token)
            if character.lower() != character.upper()
        ),
        None,
    )
    if first_cased is None:
        return token
    return (
        token[:first_cased]
        + token[first_cased].upper()
        + token[first_cased + 1 :]
    )


def _directive_origin_id(
    transition: _DirectiveStateSource,
    slot: DirectiveStateSlot,
    fallback: str,
) -> str:
    origin = transition.effective_for_text.origin_for(slot)
    return fallback if origin is None else origin.origin_id


def _render_intrinsic(
    plan: TextPlan,
    transition: DirectiveTransitionProposal,
) -> tuple[str, list[AppliedTextTransform]]:
    rendered: list[str] = []
    transforms: list[AppliedTextTransform] = []
    origin = transition.effective_for_text.origin_for("persistent_capitalization")
    origin_id = "persistent_capitalization"
    if origin is not None:
        origin_id = origin.origin_id
    for index, part in enumerate(plan.parts):
        if part.role == "boundary_control":
            continue
        value = part.text
        if part.transform == "upper":
            transformed = value.upper()
            transforms.append(
                AppliedTextTransform(
                    transform="upper",
                    origin_id=origin_id,
                    input_length=len(value),
                    output_length=len(transformed),
                    changed=transformed != value,
                    part_index=index,
                )
            )
            value = transformed
        elif part.transform == "lower":
            transformed = value.lower()
            transforms.append(
                AppliedTextTransform(
                    transform="lower",
                    origin_id=origin_id,
                    input_length=len(value),
                    output_length=len(transformed),
                    changed=transformed != value,
                    part_index=index,
                )
            )
            value = transformed
        elif part.transform != "none":
            raise ValueError("unsupported compiler transform intent")
        rendered.append(value)
    return "".join(rendered), transforms


def _apply_intra_payload_sentence_capitalization(
    intrinsic: str,
    sentence_boundaries: tuple[int, ...],
    transition: _DirectiveStateSource,
    policy: EffectiveInsertionPolicy,
    guidelines: EffectiveTranscriptionGuidelines,
) -> tuple[
    str,
    list[AppliedTextTransform],
    list[ImplicitTextChange],
]:
    """Capitalize after terminal punctuation the lexical pass emitted.

    Only spoken-punctuation output qualifies, so recognized literal text such
    as `3.5` or `Hello.World` keeps its casing.
    """

    if (
        not sentence_boundaries
        or policy.name != "smart"
        or transition.effective_for_text.caps != "normal"
        or not guidelines.values.capitalization.after_terminal_punctuation
    ):
        return intrinsic, [], []
    source_id = _guideline_source(
        guidelines,
        "capitalization.after_terminal_punctuation",
    )
    transforms: list[AppliedTextTransform] = []
    changes: list[ImplicitTextChange] = []
    shift = 0
    for boundary in sentence_boundaries:
        position = boundary + shift
        if position >= len(intrinsic) or not intrinsic[position].isspace():
            continue
        character_index = next(
            (
                index
                for index in range(position, len(intrinsic))
                if intrinsic[index].lower() != intrinsic[index].upper()
            ),
            None,
        )
        if character_index is None:
            continue
        original = intrinsic[character_index]
        replacement = original.upper()
        intrinsic = intrinsic[:character_index] + replacement + intrinsic[character_index + 1 :]
        shift += len(replacement) - len(original)
        transforms.append(
            AppliedTextTransform(
                transform="capitalize_initial",
                origin_id=source_id,
                input_length=len(original),
                output_length=len(replacement),
                changed=replacement != original,
                character_index=character_index,
            )
        )
        if replacement != original:
            changes.append(
                ImplicitTextChange(
                    kind="sentence_capitalization",
                    rule_id="capitalization.after_terminal_punctuation",
                    character_count=max(len(original), len(replacement)),
                    source_id=source_id,
                )
            )
    return intrinsic, transforms, changes


def _apply_sentence_capitalization(
    intrinsic: str,
    transition: _DirectiveStateSource,
    policy: EffectiveInsertionPolicy,
    guidelines: EffectiveTranscriptionGuidelines,
    context: EffectiveInsertionContext,
    *,
    protected_ranges: tuple[tuple[int, int], ...] = (),
) -> tuple[
    str,
    AppliedTextTransform | None,
    ImplicitTextChange | None,
]:
    capitalization_basis = _sentence_capitalization_basis(
        transition,
        policy,
        guidelines,
        context,
    )
    if capitalization_basis is None:
        return intrinsic, None, None
    rule_id, property_path = capitalization_basis

    character_index = next(
        (
            index
            for index, character in enumerate(intrinsic)
            if character.lower() != character.upper()
        ),
        None,
    )
    if character_index is None:
        return intrinsic, None, None
    original = intrinsic[character_index]
    # Payload-initial casing stops at a literal written target as well.
    replacement = (
        original
        if _position_is_protected(character_index, protected_ranges)
        else original.upper()
    )
    transformed = intrinsic[:character_index] + replacement + intrinsic[character_index + 1 :]
    source_id = _guideline_source(guidelines, property_path)
    applied = AppliedTextTransform(
        transform="capitalize_initial",
        origin_id=source_id,
        input_length=len(original),
        output_length=len(replacement),
        changed=replacement != original,
        character_index=character_index,
    )
    change = (
        ImplicitTextChange(
            kind="sentence_capitalization",
            rule_id=rule_id,
            character_count=max(len(original), len(replacement)),
            source_id=source_id,
        )
        if replacement != original
        else None
    )
    return transformed, applied, change


def _apply_positional_case_candidate(
    intrinsic: str,
    candidate: RecognitionPositionalCaseCandidate | None,
    transition: _DirectiveStateSource,
    policy: EffectiveInsertionPolicy,
    guidelines: EffectiveTranscriptionGuidelines,
    context: EffectiveInsertionContext,
) -> tuple[
    str,
    AppliedTextTransform | None,
    ImplicitTextChange | None,
]:
    """Normalize Whisper's leading case to Vosk style unless sentence casing applies."""

    # Unknown/gapped context still uses Vosk-style lowercase for Whisper's
    # optional leading capital; this is normalization, not proof of continuation.
    if (
        candidate is None
        or policy.name != "smart"
        or transition.effective_for_text.caps != "normal"
        or _sentence_capitalization_basis(
            transition,
            policy,
            guidelines,
            context,
        )
        is not None
    ):
        return intrinsic, None, None
    first, separator, remainder = intrinsic.partition(" ")
    if candidate.token_index != 0 or first != candidate.before:
        raise ValueError(
            "positional case candidate differs from rendered payload"
        )
    transformed = candidate.continuation + (
        separator + remainder if separator else ""
    )
    character_index = next(
        index
        for index, (before, after) in enumerate(
            zip(candidate.before, candidate.continuation, strict=True)
        )
        if before != after
    )
    applied = AppliedTextTransform(
        transform="lowercase_positional_initial",
        origin_id="smart-insertion",
        input_length=len(candidate.before),
        output_length=len(candidate.continuation),
        changed=True,
        character_index=character_index,
        input_text=candidate.before,
        output_text=candidate.continuation,
    )
    change = ImplicitTextChange(
        kind="positional_case_reconciliation",
        rule_id="capitalization.smart_continuation",
        character_count=len(candidate.before),
        source_id="smart-insertion",
    )
    return transformed, applied, change


def _sentence_capitalization_basis(
    transition: _DirectiveStateSource,
    policy: EffectiveInsertionPolicy,
    guidelines: EffectiveTranscriptionGuidelines,
    context: EffectiveInsertionContext,
) -> tuple[str, str] | None:
    """Classify the target-side sentence start for both case directions."""

    if policy.name != "smart" or transition.effective_for_text.caps != "normal":
        return None
    if (
        context.left_edge == "document_edge"
        and guidelines.values.capitalization.sentence_initial_caps
    ):
        return (
            "capitalization.sentence_initial_caps",
            "capitalization.sentence_initial_caps",
        )
    if (
        context.left_edge == "contiguous"
        and guidelines.values.capitalization.after_terminal_punctuation
        and _nearest_sentence_character_left(context.left_text)
        in _TERMINAL_PUNCTUATION
    ):
        return (
            "capitalization.after_terminal_punctuation",
            "capitalization.after_terminal_punctuation",
        )
    return None


def _capitalization_outcomes(
    *,
    intrinsic: str,
    transforms: tuple[AppliedTextTransform, ...],
    transition: DirectiveTransitionProposal,
    outer_sentence_state: DirectiveState,
    supplemental_outcomes: tuple[CapitalizationOutcome, ...],
    policy: EffectiveInsertionPolicy,
    guidelines: EffectiveTranscriptionGuidelines,
    context: EffectiveInsertionContext,
) -> tuple[CapitalizationOutcome, ...]:
    """Convert renderer casing evidence into stable user-facing decisions."""

    persistent_operations, next_operations = (
        _capitalization_directive_operations(transition)
    )
    automatic = tuple(
        transform
        for transform in transforms
        if transform.transform == "capitalize_initial"
    )
    outer_basis = _sentence_capitalization_basis(
        _StateTransitionView(outer_sentence_state),
        policy,
        guidelines,
        context,
    )
    # The outer sentence transform is appended before transforms for sentence
    # boundaries inside the payload, so the first one owns the target boundary.
    outer_transform = automatic[0] if automatic and outer_basis is not None else None
    grouped: dict[
        tuple[
            CapitalizationOperation,
            CapitalizationDisposition,
            CapitalizationReason,
            str | None,
        ],
        int,
    ] = {}
    has_cased_character = contains_cased_character(intrinsic)
    for outcome in supplemental_outcomes:
        key = (
            outcome.operation,
            outcome.disposition,
            outcome.reason,
            outcome.origin_id,
        )
        grouped[key] = grouped.get(key, 0) + outcome.count
    for transform in transforms:
        classified = _classify_capitalization_transform(
            transform,
            outer_transform=outer_transform,
            outer_basis=outer_basis,
            persistent_operations=persistent_operations,
            next_operations=next_operations,
            guidelines=guidelines,
            context=context,
        )
        if classified is None:
            continue
        operation, reason = classified
        disposition: CapitalizationDisposition = (
            "changed" if transform.changed else "already_satisfied"
        )
        transform_has_cased_character = (
            has_cased_character
            if transform.input_text is None
            else contains_cased_character(transform.input_text)
        )
        if (
            not transform_has_cased_character
            and operation
            in {
                "persistent_upper",
                "persistent_lower",
                "persistent_initial",
                "next_token_upper",
                "next_token_lower",
                "next_token_capitalized",
            }
        ):
            disposition = "skipped"
            reason = "no_cased_character"
        key = (operation, disposition, reason, transform.origin_id)
        grouped[key] = grouped.get(key, 0) + 1

    for operations in (persistent_operations, next_operations):
        for origin_id, operation in operations.items():
            if any(
                existing_operation == operation
                and existing_origin == origin_id
                for (
                    existing_operation,
                    _,
                    _,
                    existing_origin,
                ) in grouped
            ):
                continue
            grouped[
                (
                    operation,
                    "skipped",
                    "no_cased_character",
                    origin_id,
                )
            ] = 1

    directive_missing_letter = any(
        disposition == "skipped" and reason == "no_cased_character"
        and operation.startswith(("persistent_", "next_token_"))
        for operation, disposition, reason, _ in grouped
    )
    has_positional_outcome = any(
        operation == "positional_initial_lower"
        for operation, _, _, _ in grouped
    )
    if policy.name == "exact":
        key = ("sentence_initial", "skipped", "exact_policy", None)
        grouped[key] = grouped.get(key, 0) + 1
    # Positional normalization already states the outer sentence decision; for
    # an all-nonletter directive payload, prefer its specific failure to a duplicate.
    elif outer_transform is None and not (
        has_positional_outcome
        or (directive_missing_letter and not has_cased_character)
    ):
        outer_outcome = _outer_capitalization_without_transform(
            intrinsic=intrinsic,
            outer_sentence_state=outer_sentence_state,
            policy=policy,
            guidelines=guidelines,
            context=context,
        )
        key = (
            outer_outcome.operation,
            outer_outcome.disposition,
            outer_outcome.reason,
            outer_outcome.origin_id,
        )
        grouped[key] = grouped.get(key, 0) + outer_outcome.count
    return _capitalization_outcomes_from_grouped(grouped)


def _capitalization_outcomes_from_grouped(
    grouped: dict[
        tuple[
            CapitalizationOperation,
            CapitalizationDisposition,
            CapitalizationReason,
            str | None,
        ],
        int,
    ],
) -> tuple[CapitalizationOutcome, ...]:
    return tuple(
        CapitalizationOutcome(
            operation=operation,
            disposition=disposition,
            reason=reason,
            count=count,
            origin_id=origin_id,
        )
        for (
            operation,
            disposition,
            reason,
            origin_id,
        ), count in sorted(
            grouped.items(),
            key=_capitalization_outcome_sort_key,
        )
    )


def _capitalization_directive_operations(
    transition: DirectiveTransitionProposal,
) -> tuple[
    dict[str, CapitalizationOperation],
    dict[str, CapitalizationOperation],
]:
    """Index shared transform kinds by the directive state that produced them."""

    persistent: dict[str, CapitalizationOperation] = {}
    next_token: dict[str, CapitalizationOperation] = {}
    states = tuple(
        segment.effective for segment in transition.effective_for_segments
    ) or (transition.effective_for_text,)
    for state in states:
        persistent_operation: CapitalizationOperation | None = None
        if state.caps == "upper":
            persistent_operation = "persistent_upper"
        elif state.caps == "lower":
            persistent_operation = "persistent_lower"
        elif state.caps == "initial":
            persistent_operation = "persistent_initial"
        if persistent_operation is not None:
            origin = state.origin_for("persistent_capitalization")
            persistent[
                "persistent_capitalization" if origin is None else origin.origin_id
            ] = persistent_operation
        next_operation: CapitalizationOperation | None = None
        if state.next_token_case == "upper":
            next_operation = "next_token_upper"
        elif state.next_token_case == "lower":
            next_operation = "next_token_lower"
        elif state.next_token_case == "capitalized":
            next_operation = "next_token_capitalized"
        if next_operation is not None:
            origin = state.origin_for("next_token_capitalization")
            next_token[
                "next_token_capitalization" if origin is None else origin.origin_id
            ] = next_operation
    return persistent, next_token


def _capitalization_outcome_sort_key(
    item: tuple[
        tuple[
            CapitalizationOperation,
            CapitalizationDisposition,
            CapitalizationReason,
            str | None,
        ],
        int,
    ],
) -> tuple[int, int]:
    operation, disposition, _, _ = item[0]
    if operation == "sentence_initial" and disposition != "skipped":
        return 0, 0
    if operation == "positional_initial_lower":
        return 1, 0
    if operation.startswith("persistent_"):
        return 2, 0
    if operation.startswith("next_token_"):
        return 3, 0
    return 4, 0


def _context_would_trigger_sentence_capitalization(
    policy: EffectiveInsertionPolicy,
    guidelines: EffectiveTranscriptionGuidelines,
    context: EffectiveInsertionContext,
) -> bool:
    if policy.name != "smart":
        return False
    if context.left_edge == "document_edge":
        return guidelines.values.capitalization.sentence_initial_caps
    return (
        context.left_edge == "contiguous"
        and guidelines.values.capitalization.after_terminal_punctuation
        and _nearest_sentence_character_left(context.left_text)
        in _TERMINAL_PUNCTUATION
    )


def _classify_capitalization_transform(
    transform: AppliedTextTransform,
    *,
    outer_transform: AppliedTextTransform | None,
    outer_basis: tuple[str, str] | None,
    persistent_operations: dict[str, CapitalizationOperation],
    next_operations: dict[str, CapitalizationOperation],
    guidelines: EffectiveTranscriptionGuidelines,
    context: EffectiveInsertionContext,
) -> tuple[CapitalizationOperation, CapitalizationReason] | None:
    if transform.transform == "capitalize_initial":
        if transform is outer_transform and outer_basis is not None:
            reason: CapitalizationReason = (
                "document_start"
                if outer_basis[0] == "capitalization.sentence_initial_caps"
                else "preceding_terminal_punctuation"
            )
        else:
            reason = "spoken_terminal_punctuation"
        return "sentence_initial", reason
    if transform.transform == "lowercase_positional_initial":
        return (
            "positional_initial_lower",
            _positional_capitalization_reason(context, guidelines),
        )
    if transform.transform == "upper":
        return "persistent_upper", "directive"
    if transform.transform == "lower":
        return "persistent_lower", "directive"
    if transform.transform == "capitalize_token":
        operation = next_operations.get(transform.origin_id)
        if operation is None:
            operation = persistent_operations.get(
                transform.origin_id,
                "next_token_capitalized",
            )
        return operation, "directive"
    return None


def _positional_capitalization_reason(
    context: EffectiveInsertionContext,
    guidelines: EffectiveTranscriptionGuidelines,
) -> CapitalizationReason:
    if context.left_edge == "contiguous":
        if (
            _nearest_sentence_character_left(context.left_text)
            in _TERMINAL_PUNCTUATION
            and not guidelines.values.capitalization.after_terminal_punctuation
        ):
            return "guideline_disabled"
        return "continuation"
    if context.left_edge == "gapped":
        return "context_gapped"
    if context.left_edge == "document_edge":
        return "guideline_disabled"
    return "context_unavailable"


def _outer_capitalization_without_transform(
    *,
    intrinsic: str,
    outer_sentence_state: DirectiveState,
    policy: EffectiveInsertionPolicy,
    guidelines: EffectiveTranscriptionGuidelines,
    context: EffectiveInsertionContext,
) -> CapitalizationOutcome:
    """Explain why the target-side sentence transform did not run."""

    if (
        outer_sentence_state.caps != "normal"
        and contains_cased_character(intrinsic)
        and _context_would_trigger_sentence_capitalization(
            policy,
            guidelines,
            context,
        )
    ):
        origin = outer_sentence_state.origin_for(
            "persistent_capitalization"
        )
        return CapitalizationOutcome(
            "sentence_initial",
            "skipped",
            "persistent_override",
            origin_id=(
                "persistent_capitalization"
                if origin is None
                else origin.origin_id
            ),
        )
    if _sentence_capitalization_basis(
        _StateTransitionView(outer_sentence_state),
        policy,
        guidelines,
        context,
    ) is not None:
        reason: CapitalizationReason = (
            "no_cased_character"
            if not contains_cased_character(intrinsic)
            else "not_applicable"
        )
    elif context.left_edge == "document_edge":
        reason = "guideline_disabled"
    elif context.left_edge == "contiguous":
        nearest = _nearest_sentence_character_left(context.left_text)
        reason = (
            "guideline_disabled"
            if nearest in _TERMINAL_PUNCTUATION
            else "continuation"
        )
    elif context.left_edge == "gapped":
        reason = "context_gapped"
    else:
        reason = "context_unavailable"
    return CapitalizationOutcome(
        "sentence_initial",
        "skipped",
        reason,
    )


def _boundary_decision(
    side: BoundarySide,
    intrinsic: str,
    policy: EffectiveInsertionPolicy,
    guidelines: EffectiveTranscriptionGuidelines,
    context: EffectiveInsertionContext,
    spacing_source: str,
    payload_quote_role: _KnownQuoteRole | None,
) -> BoundaryDecision:
    edge = context.left_edge if side == "left" else context.right_edge
    adjacent_text = context.left_text if side == "left" else context.right_text
    context_source = (
        context.left_context_source
        if side == "left"
        else context.right_context_source
    )
    provenance = f"{context.source}:{context_source}:{edge}"
    if policy.name == "exact":
        return BoundaryDecision(
            side=side,
            status="no_change",
            characters="",
            rule_id="policy.exact",
            guideline_property_source=None,
            context_provenance=provenance,
        )
    if edge in {"gapped", "unknown"} or (edge == "contiguous" and not adjacent_text):
        return BoundaryDecision(
            side=side,
            status="unknown_adjacent_context",
            characters="",
            rule_id="context.adjacent_unavailable",
            guideline_property_source=None,
            context_provenance=provenance,
        )
    if edge == "document_edge":
        return BoundaryDecision(
            side=side,
            status="no_change",
            characters="",
            rule_id="context.document_edge",
            guideline_property_source=None,
            context_provenance=provenance,
        )

    if side == "left":
        # An object barrier removes usable history but does not prove a
        # document boundary for an adjacent quote.
        candidate = _left_boundary_candidate(
            adjacent_text,
            intrinsic,
            context.left_text_reaches_document_start,
            payload_quote_role,
            context.left_quote_role,
        )
    else:
        candidate = _right_boundary_candidate(
            intrinsic,
            adjacent_text,
            context.right_text_reaches_document_end,
            payload_quote_role,
        )
    if candidate == "join":
        return BoundaryDecision(
            side=side,
            status="no_change",
            characters="",
            rule_id="spacing.no_boundary_required",
            guideline_property_source=None,
            context_provenance=provenance,
        )
    rule_id = (
        "spacing.ambiguous_quote_boundary"
        if candidate == "ambiguous_boundary"
        else "spacing.smart_word_boundary"
    )
    boundary = guidelines.values.spacing.smart_word_boundary
    if not boundary:
        return BoundaryDecision(
            side=side,
            status="no_change",
            characters="",
            rule_id=rule_id,
            guideline_property_source=spacing_source,
            context_provenance=provenance,
        )
    return BoundaryDecision(
        side=side,
        status="insert",
        characters=boundary,
        rule_id=rule_id,
        guideline_property_source=spacing_source,
        context_provenance=provenance,
    )


def _boundary_space_adjustment(
    intrinsic: str,
    policy: EffectiveInsertionPolicy,
    guidelines: EffectiveTranscriptionGuidelines,
    context: EffectiveInsertionContext,
    decisions: tuple[BoundaryDecision, ...],
    *,
    leading_external_join: TextJoin | None,
    trailing_external_join: TextJoin | None,
    leading_join_origin: str | None,
    trailing_join_origin: str | None,
    leading_quote_role: _KnownQuoteRole | None,
    trailing_quote_role: _KnownQuoteRole | None,
    left_no_space_pending: bool,
    right_no_space_pending: bool,
) -> BoundarySpaceAdjustment:
    """Plan guarded ASCII-space removal without changing rendered text."""

    context_is_captured = (
        context.left_context_source == "captured"
        and context.right_context_source == "captured"
    )
    left = _boundary_space_side_adjustment(
        "left",
        intrinsic,
        policy,
        guidelines,
        context,
        decisions[0],
        external_join=leading_external_join,
        join_origin=leading_join_origin,
        quote_role=leading_quote_role,
        no_space_pending=left_no_space_pending,
        context_is_captured=context_is_captured,
    )
    right = _boundary_space_side_adjustment(
        "right",
        intrinsic,
        policy,
        guidelines,
        context,
        decisions[1],
        external_join=trailing_external_join,
        join_origin=trailing_join_origin,
        quote_role=trailing_quote_role,
        no_space_pending=right_no_space_pending,
        context_is_captured=context_is_captured,
    )
    return BoundarySpaceAdjustment(
        left=left,
        right=right,
        replacing_selection=context.replacing_selection,
        selection_text=context.selection_text,
        selection_text_hash=context.selection_text_hash,
    )


def _boundary_space_side_adjustment(
    side: BoundarySide,
    intrinsic: str,
    policy: EffectiveInsertionPolicy,
    guidelines: EffectiveTranscriptionGuidelines,
    context: EffectiveInsertionContext,
    boundary_decision: BoundaryDecision,
    *,
    external_join: TextJoin | None,
    join_origin: str | None,
    quote_role: _KnownQuoteRole | None,
    no_space_pending: bool,
    context_is_captured: bool,
) -> BoundarySpaceSideAdjustment:
    """Resolve one side and retain an exact one-character run terminator guard."""

    adjacent = context.left_text if side == "left" else context.right_text
    edge = context.left_edge if side == "left" else context.right_edge
    if not adjacent:
        return BoundarySpaceSideAdjustment(
            side,
            reason=(
                "document_edge" if edge == "document_edge" else "no_adjacent_spaces"
            ),
        )

    run = (
        len(adjacent) - len(adjacent.rstrip(" "))
        if side == "left"
        else len(adjacent) - len(adjacent.lstrip(" "))
    )
    observed_run = min(run, 3)
    nearest = adjacent[-1] if side == "left" else adjacent[0]
    if run == 0:
        if nearest.isspace():
            return BoundarySpaceSideAdjustment(
                side,
                status="protected",
                reason="adjacent_whitespace_protected",
            )
        return BoundarySpaceSideAdjustment(
            side,
            reason="no_adjacent_spaces",
        )

    if policy.name == "exact":
        return BoundarySpaceSideAdjustment(
            side,
            status="protected",
            reason="policy_exact",
            adjacent_space_count=observed_run,
        )
    if not context_is_captured:
        return BoundarySpaceSideAdjustment(
            side,
            status="protected",
            reason="context_not_captured",
            adjacent_space_count=observed_run,
        )
    if not context.selection_reliable:
        return BoundarySpaceSideAdjustment(
            side,
            status="protected",
            reason="selection_unreliable",
            adjacent_space_count=observed_run,
        )
    if edge in {"gapped", "unknown", "document_edge"}:
        return BoundarySpaceSideAdjustment(
            side,
            status="protected",
            reason=(
                "document_edge"
                if edge == "document_edge"
                else "unknown_adjacent_context"
            ),
            adjacent_space_count=observed_run,
        )
    if run > 2:
        # Over-limit runs are protected atomically; partial trimming would hide
        # how much spacing the user deliberately left in the document.
        return BoundarySpaceSideAdjustment(
            side,
            status="protected",
            reason="run_exceeds_limit",
            adjacent_space_count=3,
        )
    remainder = adjacent[:-run] if side == "left" else adjacent[run:]
    if not remainder:
        reaches_document_edge = (
            context.left_text_reaches_document_start
            if side == "left"
            else context.right_text_reaches_document_end
        )
        return BoundarySpaceSideAdjustment(
            side,
            status="protected",
            reason=("document_edge" if reaches_document_edge else "run_extent_unproven"),
            adjacent_space_count=observed_run,
        )
    terminator = remainder[-1] if side == "left" else remainder[0]
    if terminator.isspace():
        # Tabs, line breaks, and non-ASCII whitespace are observation guards,
        # never removable members of an ASCII-space run.
        return BoundarySpaceSideAdjustment(
            side,
            status="protected",
            reason="adjacent_whitespace_protected",
            adjacent_space_count=observed_run,
        )
    if side == "left" and terminator in _LIST_ITEM_MARKERS:
        # UIA may expose a list marker's layout gap as text that cannot be
        # keyboard-selected. Preserve the separator even for punctuation joins.
        return BoundarySpaceSideAdjustment(
            side,
            status="protected",
            reason="list_marker_spacing_protected",
            adjacent_space_count=observed_run,
        )
    if external_join == "preserve":
        return BoundarySpaceSideAdjustment(
            side,
            status="protected",
            reason="punctuation_preserve",
            adjacent_space_count=observed_run,
            provenance=(
                None
                if join_origin is None
                else f"{join_origin}:join_{side}"
            ),
        )
    if no_space_pending and external_join != "join":
        # The directive suppresses inferred output only; it never authorizes
        # deletion of spaces that are already in the target application.
        return BoundarySpaceSideAdjustment(
            side,
            status="protected",
            reason="no_space_directive",
            adjacent_space_count=observed_run,
        )

    required: Literal[0, 1]
    reason: BoundarySpaceReason
    if external_join == "join":
        required = 0
        reason = "punctuation_join"
        provenance = (
            f"{join_origin}:join_{side}"
            if join_origin is not None
            else f"punctuation:join_{side}"
        )
    else:
        stripped = remainder
        candidate = (
            _left_boundary_candidate(
                stripped,
                intrinsic,
                context.left_text_reaches_document_start,
                quote_role,
                context.left_quote_role,
            )
            if side == "left"
            else _right_boundary_candidate(
                intrinsic,
                stripped,
                context.right_text_reaches_document_end,
                quote_role,
            )
        )
        if candidate == "join":
            required = 0
        elif guidelines.values.spacing.smart_word_boundary == " ":
            required = 1
        else:
            return BoundarySpaceSideAdjustment(
                side,
                status="protected",
                reason="unsupported_boundary_spacing",
                adjacent_space_count=observed_run,
                provenance=boundary_decision.rule_id,
            )
        reason = "excess_smart_boundary"
        provenance = (
            f"{join_origin}:join_{side}"
            if join_origin is not None
            else boundary_decision.rule_id or "spacing.smart_word_boundary"
        )

    remove = run - required
    if remove <= 0:
        return BoundarySpaceSideAdjustment(
            side,
            reason="spacing_already_canonical",
            adjacent_space_count=observed_run,
            required_space_count=required,
            provenance=provenance,
        )
    guard = (
        f"{terminator}{' ' * run}"
        if side == "left"
        else f"{' ' * run}{terminator}"
    )
    return BoundarySpaceSideAdjustment(
        side,
        status="planned",
        reason=reason,
        adjacent_space_count=observed_run,
        required_space_count=required,
        remove_count=remove,
        guard=guard,
        provenance=provenance,
    )


def _left_boundary_candidate(
    left_text: str,
    intrinsic: str,
    slice_starts_at_document_boundary: bool,
    leading_quote_role: _KnownQuoteRole | None,
    left_quote_role: _KnownQuoteRole | None,
) -> _BoundaryOutcome:
    left = left_text[-1]
    payload = intrinsic[0]
    if left.isspace() or payload.isspace():
        return "join"

    payload_role: _QuoteRole | None = None
    if payload in _AMBIGUOUS_QUOTES:
        if leading_quote_role is not None:
            payload_role = leading_quote_role
        elif (
            payload in _AMBIGUOUS_APOSTROPHES
            and _is_word_like(left)
            and len(intrinsic) > 1
            and _is_word_like(intrinsic[1])
        ):
            # A leading apostrophe between word characters is a suffix.
            return "join"
        else:
            payload_role = _classify_quote_from_following(
                intrinsic[1] if len(intrinsic) > 1 else None,
                False,
            )
        if payload_role == "closing":
            return "join"
    elif payload in _CLOSING_PUNCTUATION:
        return "join"

    left_role: _QuoteRole | None = None
    if left in _AMBIGUOUS_QUOTES:
        # Retained spoken intent outranks textual guesses while its lease holds;
        # otherwise a trailing apostrophe after a word favors possessives.
        left_role = left_quote_role or _classify_quote_from_preceding(
            left_text[-2] if len(left_text) > 1 else None,
            slice_starts_at_document_boundary,
        )
        if left_role == "opening":
            return "join"
    elif left in _OPENING_PUNCTUATION:
        return "join"

    if (
        payload_role == "ambiguous"
        and _is_word_like(left)
        or left_role == "ambiguous"
        and _is_word_like(payload)
    ):
        # Prefer a repairable extra space to fusing a word with an unknown
        # quote role.
        return "ambiguous_boundary"
    if payload_role == "ambiguous" or left_role == "ambiguous":
        return "join"

    left_trailing = (
        _is_word_like(left)
        or left in _TRAILING_BOUNDARY_PUNCTUATION
        or left_role == "closing"
    )
    payload_word_start = (
        _is_word_like(payload)
        or payload in _OPENING_QUOTE_MARKS
        or payload in _OPENING_BRACKETS
        or payload_role == "opening"
    )
    return "boundary" if left_trailing and payload_word_start else "join"


def _right_boundary_candidate(
    intrinsic: str,
    right_text: str,
    slice_ends_at_document_boundary: bool,
    trailing_quote_role: _KnownQuoteRole | None,
) -> _BoundaryOutcome:
    payload = intrinsic[-1]
    right = right_text[0]
    if payload.isspace() or right.isspace():
        return "join"

    right_role: _QuoteRole | None = None
    if right in _AMBIGUOUS_QUOTES:
        if (
            right in _AMBIGUOUS_APOSTROPHES
            and _is_word_like(payload)
            and len(right_text) > 1
            and _is_word_like(right_text[1])
        ):
            # A captured leading apostrophe between word characters is a
            # suffix such as 's, not an opening quote.
            return "join"
        right_role = _classify_quote_from_following(
            right_text[1] if len(right_text) > 1 else None,
            slice_ends_at_document_boundary,
        )
        if right_role == "closing":
            return "join"
    elif right in _CLOSING_PUNCTUATION:
        return "join"

    payload_role: _QuoteRole | None = None
    if payload in _AMBIGUOUS_QUOTES:
        if trailing_quote_role is not None:
            payload_role = trailing_quote_role
        else:
            payload_role = _classify_quote_from_preceding(
                intrinsic[-2] if len(intrinsic) > 1 else None,
                False,
            )
        if payload_role == "opening":
            return "join"
    elif payload in _OPENING_PUNCTUATION:
        return "join"

    if (
        right_role == "ambiguous"
        and _is_word_like(payload)
        or payload_role == "ambiguous"
        and _is_word_like(right)
    ):
        # Prefer a repairable extra space to fusing a word with an unknown
        # quote role.
        return "ambiguous_boundary"
    if right_role == "ambiguous" or payload_role == "ambiguous":
        return "join"

    payload_trailing = (
        _is_word_like(payload)
        or payload in _TRAILING_BOUNDARY_PUNCTUATION
        or payload_role == "closing"
    )
    right_word_start = (
        _is_word_like(right)
        or right in _OPENING_QUOTE_MARKS
        or right in _OPENING_BRACKETS
        or right_role == "opening"
    )
    return "boundary" if payload_trailing and right_word_start else "join"


def _classify_quote_from_preceding(
    preceding: str | None,
    slice_starts_at_document_boundary: bool,
) -> _QuoteRole:
    if preceding is None:
        return (
            "opening"
            if slice_starts_at_document_boundary
            else "ambiguous"
        )
    if preceding.isspace() or preceding in _OPENING_PUNCTUATION:
        return "opening"
    if _is_word_like(preceding) or preceding in _CLOSING_PUNCTUATION:
        return "closing"
    return "ambiguous"


def _classify_quote_from_following(
    following: str | None,
    slice_ends_at_document_boundary: bool,
) -> _QuoteRole:
    if following is None:
        return (
            "closing"
            if slice_ends_at_document_boundary
            else "ambiguous"
        )
    if following.isspace() or following in _CLOSING_PUNCTUATION:
        return "closing"
    if _is_word_like(following) or following in _OPENING_PUNCTUATION:
        return "opening"
    return "ambiguous"


def _is_word_like(character: str) -> bool:
    return unicodedata.category(character)[0] in {"L", "M", "N"}


def _nearest_sentence_character_left(text: str) -> str | None:
    # Infer sentence boundaries without rewriting captured text or space guards.
    stripped = text.rstrip()
    # Providers can leave FEFF between whitespace runs. Ignore only those marks
    # for casing; a mark touching content or the caret remains significant.
    while stripped.endswith("\uFEFF") and len(stripped) < len(text):
        before_marks = stripped.rstrip("\uFEFF")
        if not before_marks or not before_marks[-1].isspace():
            break
        stripped = before_marks.rstrip()
    return stripped[-1] if stripped else None


def _guideline_source(
    guidelines: EffectiveTranscriptionGuidelines,
    property_path: str,
) -> str:
    source = next(
        (
            value.overlay_id
            for value in guidelines.property_sources
            if value.property_path == property_path
        ),
        None,
    )
    if source is None:
        raise ValueError("effective guideline property source is missing")
    return source


def _failure(
    request: TextRenderRequest,
    code: TextRenderFailureCode,
    details_code: str,
    *,
    number_code: MalformedNumberCode | None = None,
    number_decisions: tuple[NumberRenderDecision, ...] = (),
) -> TextRenderFailure:
    generation = request.configuration_generation
    if not isinstance(generation, str) or not generation or len(generation) > 256:
        generation = "invalid-generation"
    context = request.insertion_context
    policy = request.insertion_policy
    transition = request.directive_transition
    guidelines = request.guidelines
    return TextRenderFailure(
        identity=request.identity,
        code=code,
        configuration_generation=generation,
        final_target_evidence_id=(
            context.final_target_evidence_id
            if isinstance(context, EffectiveInsertionContext)
            else None
        ),
        insertion_policy_resolution_id=(
            policy.resolution_id if isinstance(policy, EffectiveInsertionPolicy) else None
        ),
        directive_transition_id=(
            transition.transition_id
            if isinstance(transition, DirectiveTransitionProposal)
            else None
        ),
        directive_state_fingerprint=(
            transition.timeline_state_fingerprint
            if isinstance(transition, DirectiveTransitionProposal)
            else None
        ),
        guideline_resolution_id=(
            guidelines.resolution_id
            if isinstance(
                guidelines,
                EffectiveTranscriptionGuidelines,
            )
            else None
        ),
        details_code=details_code,
        number_code=number_code,
        number_decisions=number_decisions,
    )


def _state_only_failure(
    transition: DirectiveTransitionProposal,
    code: StateOnlyPreparationFailureCode,
    details_code: str,
) -> StateOnlyPreparationFailure:
    return StateOnlyPreparationFailure(
        identity=transition.identity,
        code=code,
        directive_transition_id=transition.transition_id,
        configuration_generation=transition.configuration_generation,
        details_code=details_code,
    )


def _proposal_id(
    kind: str,
    identity: ProgramExecutionIdentity,
    transition_id: str,
    configuration_generation: str,
    *,
    target_id: str | None = None,
    policy_id: str | None = None,
    guideline_id: str | None = None,
) -> str:
    canonical = {
        "kind": kind,
        "utterance_id": identity.utterance_id,
        "program_id": identity.program_id,
        "candidate_id": identity.candidate_id,
        "program_source": identity.program_source,
        "endpoint_context_id": identity.endpoint_context_id,
        "endpoint_generation": identity.endpoint_generation,
        "transition_id": transition_id,
        "configuration_generation": configuration_generation,
        "target_id": target_id,
        "policy_id": policy_id,
        "guideline_id": guideline_id,
    }
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    digest = sha256(b"voice-muffin.text-proposal.v1\0" + encoded).hexdigest()
    return f"text-proposal:{digest}"


def _validate_render_bound(value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("max_render_chars must be an integer")
    if value <= 0:
        raise ValueError("max_render_chars must be positive")
    if value > TEXT_RENDER_HARD_LIMIT:
        raise ValueError("max_render_chars exceeds the reviewed hard maximum")
    return value


__all__ = ["TextRenderer", "prepare_state_only", "replay_render"]
