# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Protocol, TypeAlias, cast

from voice_muffin.commands.model import IdentifierStyle, LastDictationTransform
from voice_muffin.commands.render import render_identifier
from voice_muffin.context.model import (
    AdjacentEdgeStatus,
    CapabilityReport,
    ElementRef,
    FocusContext,
    LastDictationSummary,
    SelectionContext,
    SurroundingTextContext,
    WindowCatalog,
    WindowRef,
)
from voice_muffin.lexicon.scoring import LexiconScoringContext
from voice_muffin.runtime.guarded_text import ExecutionMode, utf16_units
from voice_muffin.transcription.model import (
    DecisionProvenance,
    LexiconRenderDecision,
    RenderBasis,
)

LastDictationReasonCode: TypeAlias = Literal[
    "selection_state_unknown",
    "scope_unstable",
    "no_record",
    "scope_changed",
    "target_not_editable",
    "target_is_password",
    "verification_unavailable",
    "span_not_tappable",
    "text_not_adjacent",
    "selection_failed",
    "selection_mismatch",
    "no_correction_candidates",
    "chooser_unavailable",
    "correction_target_changed",
    "transform_no_op",
    "effect_failed",
    "state_publication_failed",
]
ReasonClassification: TypeAlias = Literal["pre_effect", "post_effect"]
VerifiedTargetSource: TypeAlias = Literal["selection", "record"]
TargetSource: TypeAlias = Literal["selection", "record", "unresolved"]
PhaseAGuardStage: TypeAlias = Literal[
    "classify",
    "resolve",
    "scope",
    "capability",
    "readability",
    "tappability",
    "adjacency",
    "select",
    "readback",
    "verified",
]
PhaseBGuardStage: TypeAlias = Literal["transform", "effect", "publish"]

LAST_DICTATION_REASON_REGISTRY_OPEN = False
LAST_DICTATION_REASON_CLASSIFICATIONS: Mapping[
    LastDictationReasonCode,
    ReasonClassification,
] = MappingProxyType(
    cast(
        dict[LastDictationReasonCode, ReasonClassification],
        {
            "selection_state_unknown": "pre_effect",
            "scope_unstable": "pre_effect",
            "no_record": "pre_effect",
            "scope_changed": "pre_effect",
            "target_not_editable": "pre_effect",
            "target_is_password": "pre_effect",
            "verification_unavailable": "pre_effect",
            "span_not_tappable": "pre_effect",
            "text_not_adjacent": "pre_effect",
            "selection_failed": "pre_effect",
            "selection_mismatch": "pre_effect",
            "no_correction_candidates": "pre_effect",
            "chooser_unavailable": "pre_effect",
            # Pre-effect means no text edit; selection/recovery operations may have run.
            "correction_target_changed": "pre_effect",
            "transform_no_op": "pre_effect",
            "effect_failed": "post_effect",
            "state_publication_failed": "post_effect",
        },
    )
)
_PHASE_A_REASON_CODES = frozenset(
    {
        "selection_state_unknown",
        "scope_unstable",
        "no_record",
        "scope_changed",
        "target_not_editable",
        "target_is_password",
        "verification_unavailable",
        "span_not_tappable",
        "text_not_adjacent",
        "selection_failed",
        "selection_mismatch",
        "no_correction_candidates",
        "chooser_unavailable",
        "correction_target_changed",
    }
)


def _capitalize_first_cased(text: str) -> str:
    for index, character in enumerate(text):
        upper = character.upper()
        if upper != character.lower():
            return f"{text[:index]}{upper}{text[index + 1:]}"
    return text


def _capitalize_each_word(text: str) -> str:
    """Apply the per-word ``cap`` rule to every whitespace-separated word."""

    # Dragon's "Cap that" capitalizes every word; unlike ``title`` it keeps
    # punctuation, spacing and each word's remainder untouched.
    return re.sub(
        r"\S+",
        lambda match: _capitalize_first_cased(match.group()),
        text,
    )


def _identifier_words(text: str) -> tuple[str, ...]:
    """Split arbitrary selected text into words for the existing renderer."""

    words: list[str] = []
    for chunk in re.findall(r"[^\W_]+", text, flags=re.UNICODE):
        start = 0
        for index in range(1, len(chunk)):
            previous = chunk[index - 1]
            current = chunk[index]
            following = chunk[index + 1] if index + 1 < len(chunk) else ""
            if current.isupper() and (
                previous.islower()
                or previous.isdigit()
                or (previous.isupper() and following.islower())
            ):
                words.append(chunk[start:index])
                start = index
        words.append(chunk[start:])
    return tuple(word for word in words if word)


def _identifier_transform(style: IdentifierStyle) -> Callable[[str], str]:
    return lambda text: render_identifier(_identifier_words(text), style)


_LAST_DICTATION_TRANSFORMS: Mapping[
    LastDictationTransform,
    Callable[[str], str],
] = MappingProxyType(
    {
        "cap": _capitalize_each_word,
        "upper": str.upper,
        "lower": str.lower,
        "quote": lambda text: f'"{text}"',
        "snake": _identifier_transform(
            IdentifierStyle(case="lower", join="_")
        ),
        "kebab": _identifier_transform(
            IdentifierStyle(case="lower", join="-")
        ),
        "camel": _identifier_transform(IdentifierStyle(case="camel")),
        "pascal": _identifier_transform(IdentifierStyle(case="pascal")),
        "title": _identifier_transform(IdentifierStyle(case="title")),
    }
)


class PhaseAContext(Protocol):
    @property
    def windows(self) -> WindowCatalog: ...

    @property
    def focus(self) -> FocusContext | None: ...

    @property
    def selection(self) -> SelectionContext | None: ...

    @property
    def surrounding_text(self) -> SurroundingTextContext | None: ...

    @property
    def capabilities(self) -> CapabilityReport: ...


@dataclass(frozen=True)
class LastDictationRecord:
    visible_text: str
    intrinsic_start: int
    intrinsic_end: int
    visible_utf16_units: int
    window_ref: WindowRef
    element_ref: ElementRef | None
    execution_mode: ExecutionMode
    source_utterance_id: str
    source_program_id: str
    created_at: float

    def __post_init__(self) -> None:
        if not isinstance(self.visible_text, str) or not self.visible_text:
            raise ValueError("last-dictation visible text must not be empty")
        for name in ("intrinsic_start", "intrinsic_end", "visible_utf16_units"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"last-dictation {name} must be an integer")
        if not (
            0
            <= self.intrinsic_start
            < self.intrinsic_end
            <= len(self.visible_text)
        ):
            raise ValueError(
                "last-dictation intrinsic span must be nonempty and inside visible text"
            )
        if self.visible_utf16_units != utf16_units(self.visible_text):
            raise ValueError(
                "last-dictation UTF-16 unit count differs from visible text"
            )
        if not isinstance(self.window_ref, WindowRef):
            raise TypeError("last-dictation window_ref must be a WindowRef")
        if self.element_ref is not None and not isinstance(
            self.element_ref,
            ElementRef,
        ):
            raise TypeError(
                "last-dictation element_ref must be an ElementRef or None"
            )
        if self.execution_mode not in {"live", "simulated", "recording"}:
            raise ValueError(
                f"unsupported last-dictation execution mode: {self.execution_mode!r}"
            )
        for name in ("source_utterance_id", "source_program_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"last-dictation {name} must not be empty")
        if (
            not isinstance(self.created_at, int | float)
            or isinstance(self.created_at, bool)
            or not math.isfinite(float(self.created_at))
            or self.created_at < 0
        ):
            raise ValueError(
                "last-dictation creation time must be finite and non-negative"
            )

    @property
    def intrinsic_text(self) -> str:
        return self.visible_text[self.intrinsic_start : self.intrinsic_end]

    def summary(self) -> LastDictationSummary:
        return LastDictationSummary(
            present=True,
            intrinsic_length=self.intrinsic_end - self.intrinsic_start,
            visible_length=len(self.visible_text),
            execution_mode=self.execution_mode,
            source_utterance_id=self.source_utterance_id,
        )


@dataclass(frozen=True)
class LastDictationLexiconEvidence:
    """Lexicon evidence retained beside the last dictation (M128 detail 5).

    Session-private, keyed by the record's source utterance, and kept in
    lockstep with the record: replaced with it, cleared with it, and dropped
    when a `that` transform rewrites the text, because its spans no longer
    hold; `correct that` then falls back to text-only candidates. It retains
    no recognizer alternatives (declined in the series plan).
    """

    source_utterance_id: str
    # What the recognizer produced for the payload, directive words included.
    raw_tokens: tuple[str, ...]
    # The plan's intrinsic text: the recognition text the proposal matched.
    raw_intrinsic_text: str
    # The inserted variant's rendered intrinsic text.
    final_intrinsic_text: str
    # The very object the proposal was scored with, so a later correction
    # learns from exactly the context the matcher saw.
    scoring_context: LexiconScoringContext
    # Offerable near-misses whose spans map exactly onto the final text.
    near_misses: tuple[LexiconRenderDecision, ...]
    # One record per lexicon or hard-replacement occurrence.
    provenance: tuple[DecisionProvenance, ...]
    # Everything the inserted variant's render read; undo replays it.
    render_basis: RenderBasis

    def __post_init__(self) -> None:
        if not isinstance(self.source_utterance_id, str) or not self.source_utterance_id:
            raise ValueError("lexicon evidence needs its source utterance")
        if not isinstance(self.raw_tokens, tuple) or not all(
            isinstance(token, str) and token for token in self.raw_tokens
        ):
            raise TypeError("lexicon evidence raw tokens must be nonempty strings")
        for name in ("raw_intrinsic_text", "final_intrinsic_text"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"lexicon evidence {name} must be a string")
        if not isinstance(self.scoring_context, LexiconScoringContext):
            raise TypeError("lexicon evidence scoring context is invalid")
        if not isinstance(self.render_basis, RenderBasis):
            raise TypeError("lexicon evidence needs the inserted render basis")
        if not all(isinstance(value, LexiconRenderDecision) for value in self.near_misses):
            raise TypeError("lexicon evidence near-misses must be lexicon decisions")
        if not all(isinstance(value, DecisionProvenance) for value in self.provenance):
            raise TypeError("lexicon evidence provenance must be typed records")

    @classmethod
    def from_render_basis(
        cls,
        basis: RenderBasis,
        *,
        source_utterance_id: str,
        raw_tokens: tuple[str, ...],
    ) -> LastDictationLexiconEvidence:
        """Build the evidence from the variant that was actually inserted."""

        proposal = basis.proposal
        start, end = proposal.intrinsic_span
        lexicon = basis.lexicon_proposal
        return cls(
            source_utterance_id=source_utterance_id,
            raw_tokens=raw_tokens,
            raw_intrinsic_text=basis.request.plan.intrinsic_text,
            final_intrinsic_text=proposal.rendered_text[start:end],
            scoring_context=(
                LexiconScoringContext() if lexicon is None else lexicon.scoring_context
            ),
            near_misses=tuple(
                value for value in proposal.lexicon_decisions if value.is_offered
            ),
            provenance=proposal.decision_provenance,
            render_basis=basis,
        )


@dataclass(frozen=True)
class VerifiedTarget:
    source: VerifiedTargetSource
    text: str
    intrinsic_start: int
    intrinsic_end: int

    def __post_init__(self) -> None:
        if self.source not in {"selection", "record"}:
            raise ValueError(
                f"unsupported verified-target source: {self.source!r}"
            )
        if not isinstance(self.text, str) or not self.text:
            raise ValueError("verified target text must not be empty")
        for name in ("intrinsic_start", "intrinsic_end"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"verified target {name} must be an integer")
        if not (
            0
            <= self.intrinsic_start
            < self.intrinsic_end
            <= len(self.text)
        ):
            raise ValueError(
                "verified-target intrinsic span must be nonempty and inside text"
            )
        if self.source == "selection" and (
            self.intrinsic_start != 0
            or self.intrinsic_end != len(self.text)
        ):
            raise ValueError(
                "a selection target must treat the whole selection as intrinsic"
            )


@dataclass(frozen=True)
class PhaseARefusal:
    reason_code: LastDictationReasonCode
    stage: PhaseAGuardStage
    target_source: TargetSource

    def __post_init__(self) -> None:
        if self.reason_code not in _PHASE_A_REASON_CODES:
            raise ValueError(
                f"unregistered Phase A reason code: {self.reason_code!r}"
            )
        if self.stage not in {
            "classify",
            "resolve",
            "scope",
            "capability",
            "readability",
            "tappability",
            "adjacency",
            "select",
            "readback",
            "verified",
        }:
            raise ValueError(
                f"unsupported Phase A guard stage: {self.stage!r}"
            )
        if self.stage == "verified":
            raise ValueError("a Phase A refusal cannot be verified")
        if self.target_source not in {
            "selection",
            "record",
            "unresolved",
        }:
            raise ValueError(
                f"unsupported Phase A target source: {self.target_source!r}"
            )
        if self.target_source == "unresolved":
            if self.reason_code != "selection_state_unknown":
                raise ValueError(
                    "only selection_state_unknown may have an unresolved target"
                )
        elif self.reason_code == "selection_state_unknown":
            raise ValueError(
                "selection_state_unknown must have an unresolved target"
            )
        selection_only = {"scope_unstable"}
        record_only = {
            "no_record",
            "scope_changed",
            "span_not_tappable",
            "text_not_adjacent",
            "selection_failed",
            "selection_mismatch",
        }
        if (
            self.reason_code in selection_only
            and self.target_source != "selection"
        ):
            raise ValueError(
                f"{self.reason_code} belongs to the selection branch"
            )
        if (
            self.reason_code in record_only
            and self.target_source != "record"
        ):
            raise ValueError(
                f"{self.reason_code} belongs to the record branch"
            )

    @property
    def classification(self) -> ReasonClassification:
        return LAST_DICTATION_REASON_CLASSIFICATIONS[self.reason_code]


@dataclass(frozen=True)
class TransformedTarget:
    source: VerifiedTargetSource
    text: str
    intrinsic_start: int
    intrinsic_end: int

    def __post_init__(self) -> None:
        if self.source not in {"selection", "record"}:
            raise ValueError(
                f"unsupported transformed-target source: {self.source!r}"
            )
        if not isinstance(self.text, str) or not self.text:
            raise ValueError("transformed target text must not be empty")
        if not (
            0
            <= self.intrinsic_start
            < self.intrinsic_end
            <= len(self.text)
        ):
            raise ValueError(
                "transformed-target intrinsic span must be nonempty and inside text"
            )

    @property
    def intrinsic_text(self) -> str:
        return self.text[self.intrinsic_start : self.intrinsic_end]


@dataclass(frozen=True)
class PhaseBRefusal:
    reason_code: Literal["transform_no_op"]
    stage: Literal["transform"]
    target_source: VerifiedTargetSource

    @property
    def classification(self) -> ReasonClassification:
        return LAST_DICTATION_REASON_CLASSIFICATIONS[self.reason_code]


@dataclass(frozen=True)
class RecordSelectionRequest:
    record: LastDictationRecord


PhaseAInitialResult: TypeAlias = (
    VerifiedTarget | PhaseARefusal | RecordSelectionRequest
)
PhaseAReadbackResult: TypeAlias = VerifiedTarget | PhaseARefusal


def evaluate_phase_b_transform(
    target: VerifiedTarget,
    transform: LastDictationTransform | Literal["correction"],
    *,
    replacement: str | None = None,
) -> TransformedTarget | PhaseBRefusal:
    """Prepare a transform over only the verified target's intrinsic span."""

    intrinsic = target.text[target.intrinsic_start : target.intrinsic_end]
    if transform == "quote" and (
        target.intrinsic_start > 0
        and target.intrinsic_end < len(target.text)
        and target.text[target.intrinsic_start - 1] == '"'
        and target.text[target.intrinsic_end] == '"'
    ):
        return PhaseBRefusal("transform_no_op", "transform", target.source)

    if transform == "correction":
        if replacement is None:
            raise ValueError("a correction transform needs a bound replacement")
        transformed = replacement
    else:
        if replacement is not None:
            raise ValueError("only a correction transform accepts a replacement")
        transformed = _LAST_DICTATION_TRANSFORMS[transform](intrinsic)
    if not transformed or transformed == intrinsic:
        return PhaseBRefusal("transform_no_op", "transform", target.source)

    prefix = target.text[: target.intrinsic_start]
    suffix = target.text[target.intrinsic_end :]
    if transform == "quote":
        text = f"{prefix}{transformed}{suffix}"
        intrinsic_start = target.intrinsic_start + 1
        intrinsic_end = intrinsic_start + len(intrinsic)
    else:
        text = f"{prefix}{transformed}{suffix}"
        intrinsic_start = target.intrinsic_start
        intrinsic_end = intrinsic_start + len(transformed)
    return TransformedTarget(
        source=target.source,
        text=text,
        intrinsic_start=intrinsic_start,
        intrinsic_end=intrinsic_end,
    )


def evaluate_phase_a_initial(
    context: PhaseAContext,
    record: LastDictationRecord | None,
    *,
    foreground_consistent: bool,
    record_window_matches: bool | None = None,
    require_editable: bool = True,
    max_selection_units: int | None = None,
) -> PhaseAInitialResult:
    """Pure pre-key Phase A evaluation for both target-acquisition branches."""

    selection = context.selection
    if selection is None or selection.is_collapsed is None:
        return _refusal(
            "selection_state_unknown",
            "classify",
            "unresolved",
        )
    if selection.is_collapsed is False:
        return _evaluate_selection_branch(
            context,
            selection,
            foreground_consistent=foreground_consistent,
            require_editable=require_editable,
        )
    return _evaluate_record_branch(
        context,
        record,
        foreground_consistent=foreground_consistent,
        record_window_matches=record_window_matches,
        require_editable=require_editable,
        max_selection_units=max_selection_units,
    )


def evaluate_phase_a_readback(
    record: LastDictationRecord,
    selection: SelectionContext | None,
) -> PhaseAReadbackResult:
    """Verify the exact selection produced by the record branch."""

    if (
        selection is None
        or selection.is_collapsed is not False
        or selection.text is None
        or selection.text_truncated
    ):
        return _refusal("selection_failed", "readback", "record")
    if selection.text != record.visible_text:
        return _refusal("selection_mismatch", "readback", "record")
    return VerifiedTarget(
        source="record",
        text=selection.text,
        intrinsic_start=record.intrinsic_start,
        intrinsic_end=record.intrinsic_end,
    )


# Characters of before-caret text kept on a refusal so the log shows what the
# capture actually held next to the expected text.
BEFORE_TAIL_DIAGNOSTIC_CHARS = 16


def before_tail_diagnostics(
    surrounding: SurroundingTextContext | None,
) -> tuple[AdjacentEdgeStatus | None, str | None]:
    """Return the captured left edge status and caret-side tail for diagnostics."""

    if surrounding is None:
        return None, None
    return (
        surrounding.before_edge,
        surrounding.before[-BEFORE_TAIL_DIAGNOSTIC_CHARS:],
    )


def is_tappable_record_text(text: str) -> bool:
    if not isinstance(text, str) or not text:
        return False
    return not any(
        _is_line_separator(character)
        or ord(character) > 0xFFFF
        or unicodedata.category(character).startswith("M")
        for character in text
    )


def _evaluate_selection_branch(
    context: PhaseAContext,
    selection: SelectionContext,
    *,
    foreground_consistent: bool,
    require_editable: bool,
) -> VerifiedTarget | PhaseARefusal:
    if not foreground_consistent:
        return _refusal("scope_unstable", "scope", "selection")
    capability_refusal = _capability_refusal(
        context.focus,
        require_editable=require_editable,
        target_source="selection",
    )
    if capability_refusal is not None:
        return capability_refusal
    if (
        not context.capabilities.can_get_selection_text
        or selection.text is None
        or selection.text_truncated
        or not selection.text
    ):
        return _refusal(
            "verification_unavailable",
            "readability",
            "selection",
        )
    return VerifiedTarget(
        source="selection",
        text=selection.text,
        intrinsic_start=0,
        intrinsic_end=len(selection.text),
    )


def _evaluate_record_branch(
    context: PhaseAContext,
    record: LastDictationRecord | None,
    *,
    foreground_consistent: bool,
    record_window_matches: bool | None,
    require_editable: bool,
    max_selection_units: int | None,
) -> RecordSelectionRequest | PhaseARefusal:
    if record is None:
        return _refusal("no_record", "resolve", "record")
    focus = context.focus
    if (
        not foreground_consistent
        or record_window_matches is not True
        or context.windows.active_window is None
        or focus is None
        or focus.element_ref != record.element_ref
    ):
        return _refusal("scope_changed", "scope", "record")
    capability_refusal = _capability_refusal(
        focus,
        require_editable=require_editable,
        target_source="record",
    )
    if capability_refusal is not None:
        return capability_refusal
    if not context.capabilities.can_get_selection_text:
        return _refusal(
            "verification_unavailable",
            "readability",
            "record",
        )
    if (
        not is_tappable_record_text(record.visible_text)
        or (
            max_selection_units is not None
            and record.visible_utf16_units > max_selection_units
        )
    ):
        return _refusal("span_not_tappable", "tappability", "record")

    surrounding = context.surrounding_text
    if (
        context.capabilities.can_get_surrounding_text
        and surrounding is None
    ):
        return _refusal(
            "verification_unavailable",
            "readability",
            "record",
        )
    if not context.capabilities.can_get_surrounding_text:
        surrounding = None
    if surrounding is not None and (
        surrounding.before_edge != "contiguous"
        or not surrounding.before.endswith(record.visible_text)
    ):
        return _refusal("text_not_adjacent", "adjacency", "record")
    return RecordSelectionRequest(record)


def _capability_refusal(
    focus: FocusContext | None,
    *,
    require_editable: bool,
    target_source: VerifiedTargetSource,
) -> PhaseARefusal | None:
    # Observe-only: password state never refuses a last-dictation target; the
    # "target_is_password" reason code stays registered but is unreachable
    # (see AGENTS.md core design decision).
    if require_editable and (
        focus is None or focus.is_editable is not True
    ):
        return _refusal(
            "target_not_editable",
            "capability",
            target_source,
        )
    return None


def _refusal(
    reason_code: LastDictationReasonCode,
    stage: PhaseAGuardStage,
    target_source: TargetSource,
) -> PhaseARefusal:
    return PhaseARefusal(reason_code, stage, target_source)


def _is_line_separator(character: str) -> bool:
    return character in {
        "\n",
        "\r",
        "\v",
        "\f",
        "\x1c",
        "\x1d",
        "\x1e",
        "\x85",
        "\u2028",
        "\u2029",
    }


__all__ = [
    "BEFORE_TAIL_DIAGNOSTIC_CHARS",
    "LAST_DICTATION_REASON_CLASSIFICATIONS",
    "LAST_DICTATION_REASON_REGISTRY_OPEN",
    "LastDictationLexiconEvidence",
    "LastDictationReasonCode",
    "LastDictationRecord",
    "PhaseAGuardStage",
    "PhaseAInitialResult",
    "PhaseAReadbackResult",
    "PhaseARefusal",
    "PhaseBGuardStage",
    "PhaseBRefusal",
    "ReasonClassification",
    "RecordSelectionRequest",
    "TargetSource",
    "TransformedTarget",
    "VerifiedTarget",
    "VerifiedTargetSource",
    "before_tail_diagnostics",
    "evaluate_phase_a_initial",
    "evaluate_phase_a_readback",
    "evaluate_phase_b_transform",
    "is_tappable_record_text",
]
