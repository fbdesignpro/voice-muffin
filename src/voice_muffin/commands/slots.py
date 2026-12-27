# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from time import perf_counter
from types import MappingProxyType
from typing import Literal, Protocol, TypeAlias

from voice_muffin.commands.application_preferences import (
    ApplicationPreferenceSnapshot,
    ApplicationResolution,
    resolve_application,
)
from voice_muffin.commands.model import (
    DictationContinuityLease,
    ResolvedTextTarget,
    ResolvedWindowTarget,
    SlotType,
    TextAnchorEdge,
    TextSourceSegment,
    TextTargetDirection,
    TextTargetEvidence,
    TextTargetOverlapStatus,
    TextTargetSignature,
    TextTargetSource,
    WindowSpokenFormProvenance,
    WindowTieBreakClass,
)
from voice_muffin.commands.text_navigation import estimated_caret_positions
from voice_muffin.commands.text_target_diagnostics import (
    TextSearchScope,
    TextSearchSegmentEvidence,
    TextTargetDiagnostics,
    capture_text_target_diagnostics,
)
from voice_muffin.context.model import ContextSnapshot, WindowInfo
from voice_muffin.phonetics.matching import (
    PhoneticCandidate,
    PhoneticEvidence,
    lexical_words,
    score_candidates,
)
from voice_muffin.phonetics.pronunciation import PronunciationService
from voice_muffin.platform.base import PlatformContextSnapshot
from voice_muffin.recognition.spoken_forms import (
    DEFAULT_CONTEXT_SPOKEN_FORM_PROVIDER,
    SPOKEN_FORM_PROVENANCE_ORDER,
    ContextSpokenFormProvider,
    tokenize_context_text,
)
from voice_muffin.recognition.window_vocabulary import window_recognition_terms

# The text-evidence predicates read only selection/document/surrounding/quality,
# which endpoint snapshots and raw platform captures share.
SnapshotTextEvidence: TypeAlias = ContextSnapshot | PlatformContextSnapshot

REJECTION_DETAILS_MAX_CHARS = 512
REJECTION_DETAILS_TRUNCATION_SUFFIX = " [truncated]"

_DIAGNOSTIC_FIELD_MAX_CHARS = 80
_DIAGNOSTIC_TOKEN_LIMIT = 12
DEFAULT_TARGET_CONTEXT_CHARS = 32


@dataclass(frozen=True)
class IndexedNormalizedText:
    """Casefolded, whitespace-collapsed text with raw Python-index maps."""

    raw: str
    normalized: str
    raw_starts: tuple[int, ...]
    raw_ends: tuple[int, ...]
    raw_boundaries: tuple[int | None, ...]

    def raw_span(self, normalized_start: int, normalized_end: int) -> tuple[int, int]:
        if (
            normalized_start < 0
            or normalized_end <= normalized_start
            or normalized_end > len(self.normalized)
        ):
            raise ValueError("normalized span must be nonempty and in bounds")
        return self.raw_starts[normalized_start], self.raw_ends[normalized_end - 1]

    def normalized_boundary(self, raw_offset: int) -> int | None:
        """Map a raw boundary, rejecting one hidden inside a collapsed run."""

        if raw_offset < 0 or raw_offset > len(self.raw):
            raise ValueError("raw boundary must be in bounds")
        if any(
            start < raw_offset < end
            for start, end in zip(self.raw_starts, self.raw_ends, strict=True)
        ):
            return None
        return sum(end <= raw_offset for end in self.raw_ends)

    def raw_boundary(self, normalized_offset: int) -> int | None:
        """Map a normalized boundary when it corresponds to one raw boundary."""

        if normalized_offset < 0 or normalized_offset > len(self.normalized):
            raise ValueError("normalized boundary must be in bounds")
        return self.raw_boundaries[normalized_offset]


@dataclass(frozen=True)
class NormalizedOccurrence:
    normalized_start: int
    normalized_end: int
    raw_start: int
    raw_end: int


def normalize_text_with_indices(raw: str) -> IndexedNormalizedText:
    """Normalize endpoint text without losing raw spans or boundaries."""

    normalized: list[str] = []
    raw_starts: list[int] = []
    raw_ends: list[int] = []
    raw_index = 0
    while raw_index < len(raw):
        character = raw[raw_index]
        if character.isspace():
            run_end = raw_index + 1
            while run_end < len(raw) and raw[run_end].isspace():
                run_end += 1
            normalized.append(" ")
            raw_starts.append(raw_index)
            raw_ends.append(run_end)
            raw_index = run_end
            continue

        folded = character.casefold()
        for folded_character in folded:
            normalized.append(folded_character)
            raw_starts.append(raw_index)
            raw_ends.append(raw_index + 1)
        raw_index += 1

    starts = tuple(raw_starts)
    ends = tuple(raw_ends)
    if not normalized:
        boundaries: tuple[int | None, ...] = (0,)
    else:
        boundaries = (
            starts[0],
            *(
                left if left == right else None
                for left, right in zip(ends[:-1], starts[1:], strict=True)
            ),
            ends[-1],
        )
    return IndexedNormalizedText(
        raw=raw,
        normalized="".join(normalized),
        raw_starts=starts,
        raw_ends=ends,
        raw_boundaries=boundaries,
    )


def enumerate_normalized_occurrences(
    source: IndexedNormalizedText,
    normalized_target: str,
) -> tuple[NormalizedOccurrence, ...]:
    """Enumerate overlapping, raw-boundary-aligned matches in source order."""

    if not normalized_target:
        return ()
    occurrences: list[NormalizedOccurrence] = []
    search_start = 0
    while True:
        normalized_start = source.normalized.find(normalized_target, search_start)
        if normalized_start < 0:
            break
        normalized_end = normalized_start + len(normalized_target)
        raw_start = source.raw_boundary(normalized_start)
        raw_end = source.raw_boundary(normalized_end)
        if raw_start is None or raw_end is None:
            search_start = normalized_start + 1
            continue
        occurrences.append(
            NormalizedOccurrence(
                normalized_start,
                normalized_end,
                raw_start,
                raw_end,
            )
        )
        search_start = normalized_start + 1
    return tuple(occurrences)


@dataclass(frozen=True)
class SlotResolutionFailure:
    reason: str
    details: str = ""
    slot_name: str | None = None
    attempted_value: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "details", bound_rejection_details(self.details))
        if self.slot_name is not None and not self.slot_name:
            raise ValueError("failed context slot name must not be empty")
        if self.attempted_value is not None:
            if not isinstance(self.attempted_value, str):
                raise TypeError("failed context slot value must be text")
            object.__setattr__(
                self,
                "attempted_value",
                bound_rejection_details(self.attempted_value),
            )


ContextSlotResolution: TypeAlias = (
    ResolvedWindowTarget | ResolvedTextTarget | SlotResolutionFailure
)


class ContextSlotResolver(Protocol):
    def resolve(
        self,
        tokens: tuple[str, ...],
        snapshot: ContextSnapshot,
    ) -> ContextSlotResolution: ...


@dataclass(frozen=True)
class _ScoredWindow:
    info: WindowInfo
    score: int
    spoken_form_provenance: tuple[WindowSpokenFormProvenance, ...]


class WindowSlotResolver:
    def __init__(
        self,
        provider: ContextSpokenFormProvider = DEFAULT_CONTEXT_SPOKEN_FORM_PROVIDER,
        *, preferences: ApplicationPreferenceSnapshot | None = None,
        observer: Callable[[ApplicationResolution, ContextSnapshot], None] | None = None,
    ) -> None:
        self._provider = provider
        self._preferences = preferences or ApplicationPreferenceSnapshot()
        self._observer = observer

    def resolve(
        self,
        tokens: tuple[str, ...],
        snapshot: ContextSnapshot,
    ) -> ResolvedWindowTarget | SlotResolutionFailure:
        if (
            not snapshot.capabilities.can_list_windows
        ):
            return SlotResolutionFailure(
                "context_unavailable",
                "window catalog is unavailable",
            )

        target_tokens = tokenize_context_target(tokens)
        if not target_tokens:
            return SlotResolutionFailure(
                "window_not_found",
                _target_diagnostics(target_tokens),
            )

        preference = self._preferences.find(" ".join(target_tokens))
        preference_details = ""
        if preference is not None:
            result = resolve_application(preference, snapshot.windows.windows)
            if self._observer is not None:
                self._observer(result, snapshot)
            if result.window is not None:
                window = result.window
                return ResolvedWindowTarget(window.ref, window.title, window.app_name, 0,
                                            target_tokens, preference_details=result.details)
            preference_details = result.details

        # A preference is only a first choice. Failed/ambiguous lookup must use
        # ordinary scoring across the full catalog, including its cycling order.
        ordinary = self._resolve_ordinary(target_tokens, snapshot)
        if preference_details and isinstance(ordinary, ResolvedWindowTarget):
            return replace(ordinary, preference_details=preference_details)
        return ordinary

    def _resolve_ordinary(
        self, target_tokens: tuple[str, ...], snapshot: ContextSnapshot,
    ) -> ResolvedWindowTarget | SlotResolutionFailure:
        if not snapshot.windows.windows:
            return SlotResolutionFailure("context_unavailable", "window catalog is unavailable")

        eligible: list[_ScoredWindow] = []
        for info in snapshot.windows.windows:
            if not info.is_visible or not (info.title.strip() or info.app_name.strip()):
                continue
            match = _score_window(target_tokens, info, self._provider)
            if match is not None:
                score, provenance = match
                eligible.append(_ScoredWindow(info, score, provenance))

        if not eligible:
            return SlotResolutionFailure(
                "window_not_found",
                _target_diagnostics(target_tokens),
            )

        best_score = max(candidate.score for candidate in eligible)
        best = tuple(candidate for candidate in eligible if candidate.score == best_score)
        if len(best) == 1:
            return _resolved_target(best[0], target_tokens, "unique_score")

        selected = min(best, key=_window_tie_break_key)
        return _resolved_target(
            selected,
            target_tokens,
            _remaining_tie_break_class(best),
        )


@dataclass(frozen=True)
class _TextSearchSource:
    text: str
    source: TextTargetSource
    segment: TextSourceSegment
    anchor_start: int
    anchor_end: int
    anchor_collapsed: bool
    gap_before: bool = False
    gap_after: bool = False
    stable_order: int = 0


@dataclass(frozen=True)
class _TextCandidate:
    search_source: _TextSearchSource
    occurrence: NormalizedOccurrence
    occurrence_index: int
    total_occurrences: int
    direction: TextTargetDirection
    boundary_distance: int


@dataclass(frozen=True)
class TextTargetAdjudication:
    """Typed captured-versus-continuity decision with exact overlap evidence."""

    evidence: TextTargetEvidence
    captured_target: ResolvedTextTarget | None
    overlap_status: TextTargetOverlapStatus
    details: str


class TextSlotResolver:
    """Pure exact resolver for one final document-owned phrase."""

    def __init__(self, target_context_chars: int = DEFAULT_TARGET_CONTEXT_CHARS) -> None:
        if not isinstance(target_context_chars, int) or isinstance(
            target_context_chars, bool
        ):
            raise TypeError("target_context_chars must be an integer")
        if target_context_chars <= 0:
            raise ValueError("target_context_chars must be positive")
        self._target_context_chars = target_context_chars

    def resolve(
        self,
        tokens: tuple[str, ...],
        snapshot: ContextSnapshot,
    ) -> ResolvedTextTarget | SlotResolutionFailure:
        return self.resolve_with_diagnostics(tokens, snapshot)[0]

    def resolve_with_diagnostics(
        self,
        tokens: tuple[str, ...],
        snapshot: ContextSnapshot,
    ) -> tuple[ResolvedTextTarget | SlotResolutionFailure, TextTargetDiagnostics]:
        """Resolve once, preserving the actual source choice and failure stage."""

        phrase = " ".join(tokens).strip()
        diagnostics = capture_text_target_diagnostics(snapshot, phrase)

        def failure(
            reason: str,
            details: str,
            detail_code: str,
        ) -> tuple[SlotResolutionFailure, TextTargetDiagnostics]:
            result = SlotResolutionFailure(reason, details)
            return result, replace(diagnostics, detail_code=detail_code, details=result.details)

        if snapshot.windows.active_info() is None:
            return failure(
                "context_unavailable",
                "reliable active window is unavailable",
                "active_window_unavailable",
            )

        normalized_phrase = normalize_text_with_indices(phrase).normalized
        diagnostics = replace(diagnostics, normalized_query=normalized_phrase)
        if not normalized_phrase:
            return failure(
                "text_not_found",
                "document_text phrase is empty after normalization",
                "empty_normalized_phrase",
            )

        surrounding_sources, anchor_template = _surrounding_sources(snapshot)
        if not surrounding_sources and anchor_template is None:
            return failure(
                "context_unavailable",
                "usable text context and anchor are unavailable",
                # Text without a caret-relative source is not a completed search.
                "anchor_unavailable"
                if diagnostics.document_text_length is not None
                else "text_context_unavailable",
            )

        document_source = _localized_document_source(snapshot, anchor_template)
        search_sources = (
            (document_source,)
            if document_source is not None
            else surrounding_sources
        )
        if not search_sources:
            return failure(
                "context_unavailable",
                "usable text context and anchor are unavailable",
                "anchor_unavailable"
                if diagnostics.document_text_length is not None
                else "text_context_unavailable",
            )

        diagnostics = replace(
            diagnostics,
            search_scope="document" if document_source is not None else "surrounding",
            segments=tuple(
                TextSearchSegmentEvidence(
                    source=source.source,
                    segment=source.segment,
                    length=len(source.text),
                    anchor_start=source.anchor_start,
                    anchor_end=source.anchor_end,
                    anchor_collapsed=source.anchor_collapsed,
                    gap_before=source.gap_before,
                    gap_after=source.gap_after,
                )
                for source in search_sources
            ),
        )
        # Annotate the existing source choice; these flags never decide what is searched.
        side_usage: Literal["anchor_only", "searched"] = (
            "anchor_only" if document_source is not None else "searched"
        )
        diagnostics = replace(
            diagnostics,
            before=replace(
                diagnostics.before,
                usage=side_usage if not _field_unavailable(snapshot, "surrounding_text.before")
                else "not_searched",
            ),
            after=replace(
                diagnostics.after,
                usage=side_usage if not _field_unavailable(snapshot, "surrounding_text.after")
                else "not_searched",
            ),
            selected=replace(
                diagnostics.selected,
                usage=side_usage
                if anchor_template is not None and not anchor_template.anchor_collapsed
                else "not_searched",
            ),
        )
        candidates: list[_TextCandidate] = []
        for search_source in search_sources:
            occurrences = _exact_raw_occurrences(
                search_source.text,
                normalized_phrase,
            )
            for occurrence_index, occurrence in enumerate(occurrences):
                direction, distance = _target_distance(
                    occurrence.raw_start,
                    occurrence.raw_end,
                    search_source.anchor_start,
                    search_source.anchor_end,
                )
                candidates.append(
                    _TextCandidate(
                        search_source,
                        occurrence,
                        occurrence_index,
                        len(occurrences),
                        direction,
                        distance,
                    )
                )

        if not candidates:
            diagnostics = replace(diagnostics, search_status="not_found")
            return failure(
                "text_not_found",
                "text was not found in captured context",
                "phrase_not_found",
            )

        selected = min(candidates, key=_text_candidate_key)
        target = _resolved_text_target(
            selected,
            snapshot,
            self._target_context_chars,
        )
        return target, replace(
            diagnostics,
            search_status="matched",
            detail_code="matched",
            target_source=target.source,
            target_start=target.start_offset,
            target_end=target.end_offset,
        )

    def resolve_phonetic(
        self,
        tokens: tuple[str, ...],
        snapshot: ContextSnapshot,
        service: PronunciationService,
        diagnostics: TextTargetDiagnostics,
    ) -> tuple[ResolvedTextTarget | None, TextTargetDiagnostics]:
        """Search bounded capture after all eligible exact routes have failed."""
        started = perf_counter()

        def finished(
            evidence: PhoneticEvidence, target: ResolvedTextTarget | None = None,
        ) -> tuple[ResolvedTextTarget | None, TextTargetDiagnostics]:
            updated = replace(diagnostics, phonetic=replace(
                evidence, elapsed_ms=(perf_counter() - started) * 1000,
                minimum_similarity=service.config.minimum_similarity,
                proximity_band=service.config.proximity_band,
            ))
            if target is not None:
                updated = replace(
                    updated, search_status="matched", detail_code="matched_phonetic",
                    match_strategy="phonetic", target_source=target.source,
                    target_start=target.start_offset, target_end=target.end_offset,
                )
            return target, updated

        if not service.config.enabled:
            return finished(PhoneticEvidence("disabled"))
        query = lexical_words(" ".join(tokens))
        if len(query) > service.config.max_tokens:
            return finished(PhoneticEvidence("over_limit"))
        sources, anchor = _surrounding_sources(snapshot)
        if not query or not sources or snapshot.windows.active_info() is None:
            return finished(PhoneticEvidence("no_context"))
        surrounding = snapshot.surrounding_text
        assert surrounding is not None
        inputs = tuple((source.text, lexical_words(
            source.text,
            trim_left=(source.segment != "after" and surrounding.before_truncated),
            trim_right=(source.segment != "before" and surrounding.after_truncated),
        )) for source in sources)
        diagnostics = replace(
            diagnostics, search_scope="surrounding",
            before=replace(diagnostics.before, usage=(
                "searched" if diagnostics.before.status == "available" else "not_searched"
            )),
            after=replace(diagnostics.after, usage=(
                "searched" if diagnostics.after.status == "available" else "not_searched"
            )),
            selected=replace(diagnostics.selected, usage=(
                "searched" if anchor is not None and not anchor.anchor_collapsed else "not_searched"
            )),
            segments=tuple(TextSearchSegmentEvidence(
                source.source, source.segment, len(source.text), source.anchor_start,
                source.anchor_end, source.anchor_collapsed, source.gap_before, source.gap_after,
            ) for source in sources),
        )
        try:
            matches, evidence = score_candidates(query, inputs, service)
        except (RuntimeError, ImportError) as exc:
            return finished(PhoneticEvidence(
                "unavailable", backend=service.provider.identity, error=str(exc),
            ))
        def with_proximity(match: PhoneticCandidate) -> PhoneticCandidate:
            # Proximity is a character offset in captured text, independent of
            # Levenshtein distance over the phoneme tokens.
            direction, distance = _target_distance(
                match.start, match.end, sources[match.source_index].anchor_start,
                sources[match.source_index].anchor_end,
            )
            return replace(match, caret_distance_chars=distance, direction=direction)

        evidence = replace(evidence, candidates=tuple(with_proximity(row) for row in evidence.candidates))
        if not matches:
            return finished(evidence)
        matches = tuple(with_proximity(match) for match in matches)
        candidates = tuple(_TextCandidate(
            sources[match.source_index], NormalizedOccurrence(0, 0, match.start, match.end),
            0, 1, _target_distance(
                match.start, match.end, sources[match.source_index].anchor_start,
                sources[match.source_index].anchor_end,
            )[0], match.caret_distance_chars,
        ) for match in matches)
        best = max(match.score for match in matches)
        eligible = [index for index, match in enumerate(matches)
                    if match.score + 1e-12 >= best - service.config.proximity_band]
        chosen = min(eligible, key=lambda index: _text_candidate_key(candidates[index]))
        matches = tuple(replace(with_proximity(match), disposition=(
            "selected" if index == chosen else
            "lost_proximity_tiebreak" if index in eligible else "outside_best_score_band"
        )) for index, match in enumerate(matches))
        decisions = {(row.source_index, row.start, row.end): row for row in matches}
        evidence = replace(evidence, candidates=tuple(
            decisions.get((row.source_index, row.start, row.end), row) for row in evidence.candidates
        ))
        candidate = candidates[chosen]
        source = candidate.search_source
        raw_text = source.text[candidate.occurrence.raw_start:candidate.occurrence.raw_end]
        occurrences = _exact_raw_occurrences(source.text, normalize_text_with_indices(raw_text).normalized)
        candidate = replace(candidate, total_occurrences=len(occurrences), occurrence_index=next(
            index for index, occurrence in enumerate(occurrences)
            if occurrence.raw_start == candidate.occurrence.raw_start
        ))
        # Restrict discovery to nearby capture, but map its chosen span into the
        # document so direct UIA execution can still use exact document offsets.
        document = _localized_document_source(snapshot, anchor)
        if document is not None and anchor is not None and source is anchor:
            local = normalize_text_with_indices(source.text)
            indexed = normalize_text_with_indices(document.text)
            signature = enumerate_normalized_occurrences(indexed, local.normalized)[0]
            start = local.normalized_boundary(candidate.occurrence.raw_start)
            end = local.normalized_boundary(candidate.occurrence.raw_end)
            if start is not None and end is not None:
                raw_start = indexed.raw_boundary(signature.normalized_start + start)
                raw_end = indexed.raw_boundary(signature.normalized_start + end)
                if raw_start is not None and raw_end is not None:
                    candidate = replace(candidate, search_source=document, occurrence=NormalizedOccurrence(
                        signature.normalized_start + start, signature.normalized_start + end,
                        raw_start, raw_end,
                    ))
        target = replace(_resolved_text_target(candidate, snapshot, self._target_context_chars),
                         match_strategy="phonetic")
        alternatives = sorted((i for i in range(len(matches)) if i != chosen),
                              key=lambda i: (-matches[i].score, _text_candidate_key(candidates[i])))
        evidence = replace(evidence, status="matched", best_score=best,
                           shortlist=tuple(matches[i] for i in [chosen, *alternatives[:4]]))
        return finished(evidence, target)


def adjudicate_text_target_evidence(
    tokens: tuple[str, ...],
    snapshot: ContextSnapshot,
    captured: ResolvedTextTarget | SlotResolutionFailure,
    *,
    continuity_tail: str | None,
) -> TextTargetAdjudication:
    """Classify captured text before a caller considers retained continuity."""

    if isinstance(captured, ResolvedTextTarget):
        return TextTargetAdjudication(
            "captured_match",
            captured,
            "not_checked",
            "captured target takes precedence",
        )

    phrase = " ".join(tokens).strip()
    normalized_phrase = normalize_text_with_indices(phrase).normalized
    overlap_status = _captured_continuity_overlap(snapshot, continuity_tail)
    if overlap_status == "contradiction":
        return TextTargetAdjudication(
            "contradiction",
            None,
            overlap_status,
            "caret-adjacent captured text contradicts retained continuity",
        )

    # Both complete-evidence predicates are shared with text_search_scope and the
    # context-status classifier so the status display cannot disagree with this.
    document = snapshot.document
    if (
        normalized_phrase
        and document_text_complete(snapshot)
        and document is not None
        and document.full_text is not None
        and not _exact_raw_occurrences(document.full_text, normalized_phrase)
    ):
        return TextTargetAdjudication(
            "definitive_miss",
            None,
            overlap_status,
            "complete reliable document excludes the requested phrase",
        )

    surrounding = snapshot.surrounding_text
    if (
        normalized_phrase
        and surrounding_left_context_complete(snapshot)
        and surrounding is not None
        and not _exact_raw_occurrences(surrounding.before, normalized_phrase)
    ):
        return TextTargetAdjudication(
            "definitive_miss",
            None,
            overlap_status,
            "complete reliable left context excludes the requested phrase",
        )

    if (
        selection_is_reliably_collapsed(snapshot)
        and surrounding is not None
        and not _field_unavailable(snapshot, "surrounding_text.before")
    ):
        return TextTargetAdjudication(
            "incomplete_left_miss",
            None,
            overlap_status,
            "captured left context is incomplete and does not contradict continuity",
        )
    return TextTargetAdjudication(
        "context_unavailable",
        None,
        overlap_status,
        captured.details or "usable captured text is unavailable",
    )


def resolve_continuity_text_target(
    tokens: tuple[str, ...],
    snapshot: ContextSnapshot,
    lease: DictationContinuityLease,
    adjudication: TextTargetAdjudication,
    *,
    target_context_chars: int = DEFAULT_TARGET_CONTEXT_CHARS,
) -> ResolvedTextTarget | SlotResolutionFailure:
    """Resolve the nearest occurrence in one bounded caret-adjacent tail."""

    if adjudication.evidence not in {
        "incomplete_left_miss",
        "context_unavailable",
    }:
        return SlotResolutionFailure(
            "continuity_evidence_ineligible",
            f"continuity fallback cannot use {adjudication.evidence} evidence",
        )
    if snapshot.windows.active_info() is None or not selection_is_reliably_collapsed(
        snapshot
    ):
        return SlotResolutionFailure(
            "continuity_context_unavailable",
            "continuity selection requires a reliable active window and collapsed selection",
        )

    phrase = " ".join(tokens).strip()
    normalized_phrase = normalize_text_with_indices(phrase).normalized
    if not normalized_phrase:
        return SlotResolutionFailure(
            "continuity_text_not_found",
            "continuity phrase is empty after normalization",
        )
    source = _TextSearchSource(
        text=lease.retained_tail,
        source="dictation_continuity",
        segment="before",
        anchor_start=len(lease.retained_tail),
        anchor_end=len(lease.retained_tail),
        anchor_collapsed=True,
    )
    occurrences = _exact_raw_occurrences(source.text, normalized_phrase)
    if not occurrences:
        return SlotResolutionFailure(
            "continuity_text_not_found",
            "requested phrase was not found in the retained dictation tail",
        )

    candidates = tuple(
        _TextCandidate(
            source,
            occurrence,
            occurrence_index,
            len(occurrences),
            *_target_distance(
                occurrence.raw_start,
                occurrence.raw_end,
                source.anchor_start,
                source.anchor_end,
            ),
        )
        for occurrence_index, occurrence in enumerate(occurrences)
    )
    selected = min(candidates, key=_text_candidate_key)
    return _resolved_text_target(
        selected,
        snapshot,
        target_context_chars,
        signature_left_complete=False,
        signature_right_complete=False,
        evidence=adjudication.evidence,
        overlap_status=adjudication.overlap_status,
        continuity_lease=lease,
    )


def selection_is_reliably_collapsed(snapshot: SnapshotTextEvidence) -> bool:
    """Require a direct, single-range, reliable collapsed-selection signal."""

    selection = snapshot.selection
    return (
        selection is not None
        and selection.is_collapsed is True
        and not _field_unreliable(snapshot, "selection.is_collapsed")
        and not _field_unreliable(snapshot, "selection")
        and not _selection_is_multi_range(snapshot)
    )


def document_text_complete(snapshot: SnapshotTextEvidence) -> bool:
    """Whether a complete, untruncated, reliable document can be searched."""

    document = snapshot.document
    return (
        document is not None
        and document.full_text is not None
        and document.full_text_available is True
        and document.full_text_truncated is False
        and not _field_unreliable(snapshot, "document.full_text")
    )


def surrounding_left_context_complete(snapshot: SnapshotTextEvidence) -> bool:
    """Whether reliable text runs from the collapsed caret to a proven left edge."""

    surrounding = snapshot.surrounding_text
    return (
        selection_is_reliably_collapsed(snapshot)
        and surrounding is not None
        and not _field_unreliable(snapshot, "surrounding_text.before")
        and surrounding.before_truncated is False
        and surrounding.before_edge in {"contiguous", "document_edge"}
    )


def text_search_scope(snapshot: SnapshotTextEvidence) -> TextSearchScope:
    """Name the widest complete text scope a phrase lookup could rely on."""

    if document_text_complete(snapshot):
        return "document"
    if surrounding_left_context_complete(snapshot):
        return "surrounding"
    return "none"


def _captured_continuity_overlap(
    snapshot: ContextSnapshot,
    continuity_tail: str | None,
) -> TextTargetOverlapStatus:
    if not continuity_tail:
        return "not_checked"
    surrounding = snapshot.surrounding_text
    if (
        not selection_is_reliably_collapsed(snapshot)
        or surrounding is None
        or _field_unreliable(snapshot, "surrounding_text.before")
        or surrounding.before_edge not in {"contiguous", "document_edge"}
    ):
        return "no_overlap"
    captured = surrounding.before.encode("utf-16-le", errors="surrogatepass")
    retained = continuity_tail.encode("utf-16-le", errors="surrogatepass")
    extent = min(len(captured), len(retained))
    if extent == 0:
        return "no_overlap"
    # Windows navigation is measured in UTF-16 units, so overlap must use the
    # same exact caret-adjacent extent rather than Python code-point lengths.
    return "match" if captured[-extent:] == retained[-extent:] else "contradiction"


def _surrounding_sources(
    snapshot: ContextSnapshot,
) -> tuple[tuple[_TextSearchSource, ...], _TextSearchSource | None]:
    surrounding = snapshot.surrounding_text
    if surrounding is None or _field_unavailable(snapshot, "surrounding_text"):
        return (), None

    before_known = not _field_unavailable(snapshot, "surrounding_text.before")
    after_known = not _field_unavailable(snapshot, "surrounding_text.after")
    before = surrounding.before if before_known else ""
    after = surrounding.after if after_known else ""
    collapsed = _selection_collapsed(snapshot)

    if collapsed is True and not _selection_is_multi_range(snapshot):
        if not before_known and not after_known:
            return (), None
        text = before + after
        anchor = len(before)
        source = _TextSearchSource(
            text,
            "surrounding",
            "contiguous",
            anchor,
            anchor,
            True,
        )
        return (source,), source

    if collapsed is False and _selection_is_complete(snapshot):
        selected = surrounding.selected
        text = before + selected + after
        source = _TextSearchSource(
            text,
            "surrounding",
            "contiguous",
            len(before),
            len(before) + len(selected),
            False,
        )
        return (source,), source

    sources: list[_TextSearchSource] = []
    if before_known:
        sources.append(
            _TextSearchSource(
                before,
                "surrounding",
                "before",
                len(before),
                len(before),
                False,
                gap_after=True,
                stable_order=0,
            )
        )
    if after_known:
        sources.append(
            _TextSearchSource(
                after,
                "surrounding",
                "after",
                0,
                0,
                False,
                gap_before=True,
                stable_order=1,
            )
        )
    return tuple(sources), None


def _localized_document_source(
    snapshot: ContextSnapshot,
    anchor_template: _TextSearchSource | None,
) -> _TextSearchSource | None:
    document = snapshot.document
    if (
        anchor_template is None
        or document is None
        or document.full_text is None
        or document.full_text_available is not True
        or document.full_text_truncated is not False
    ):
        return None

    signature = normalize_text_with_indices(anchor_template.text)
    if not signature.normalized:
        return None
    document_indexed = normalize_text_with_indices(document.full_text)
    occurrences = enumerate_normalized_occurrences(
        document_indexed,
        signature.normalized,
    )
    if len(occurrences) != 1:
        return None

    normalized_anchor_start = signature.normalized_boundary(
        anchor_template.anchor_start
    )
    normalized_anchor_end = signature.normalized_boundary(anchor_template.anchor_end)
    if normalized_anchor_start is None or normalized_anchor_end is None:
        return None
    occurrence = occurrences[0]
    anchor_start = document_indexed.raw_boundary(
        occurrence.normalized_start + normalized_anchor_start
    )
    anchor_end = document_indexed.raw_boundary(
        occurrence.normalized_start + normalized_anchor_end
    )
    if anchor_start is None or anchor_end is None:
        return None

    return _TextSearchSource(
        document.full_text,
        "document",
        "document",
        anchor_start,
        anchor_end,
        anchor_template.anchor_collapsed,
    )


def _exact_raw_occurrences(
    raw_source: str,
    normalized_phrase: str,
) -> tuple[NormalizedOccurrence, ...]:
    indexed = normalize_text_with_indices(raw_source)
    return enumerate_normalized_occurrences(indexed, normalized_phrase)


def _selection_collapsed(snapshot: ContextSnapshot) -> bool | None:
    selection = snapshot.selection
    if selection is not None:
        if (
            not _field_unreliable(snapshot, "selection.is_collapsed")
            and selection.is_collapsed is not None
        ):
            return selection.is_collapsed
        return None
    surrounding = snapshot.surrounding_text
    if (
        surrounding is not None
        and not _field_unreliable(snapshot, "selection")
        and not _field_unreliable(snapshot, "surrounding_text.selected")
        and not _field_unreliable(snapshot, "surrounding_text.selection_range")
    ):
        return not bool(surrounding.selected)
    return None


def _selection_is_complete(snapshot: ContextSnapshot) -> bool:
    selection = snapshot.selection
    surrounding = snapshot.surrounding_text
    if surrounding is None or _selection_collapsed(snapshot) is not False:
        return False
    if selection is not None and selection.text_truncated:
        return False
    if _selection_is_multi_range(snapshot):
        return False
    unreliable = (
        "selection.text",
        "surrounding_text.selected",
        "surrounding_text.selection_range",
    )
    if any(_field_unreliable(snapshot, field) for field in unreliable):
        return False
    if selection is not None and selection.text is not None:
        return selection.text == surrounding.selected
    return bool(surrounding.selected)


def _selection_is_multi_range(snapshot: SnapshotTextEvidence) -> bool:
    return _field_marked(snapshot.quality.approximate_fields, "selection.ranges") or (
        _field_marked(
            snapshot.quality.approximate_fields,
            "surrounding_text.selection_range",
        )
    )


def _field_unavailable(snapshot: SnapshotTextEvidence, field: str) -> bool:
    quality = snapshot.quality
    return any(
        _field_marked(marked, field)
        for marked in (
            quality.unavailable_fields,
            quality.permission_denied_fields,
        )
    )


def field_unreliable(snapshot: SnapshotTextEvidence, field: str) -> bool:
    """Whether quality marks a field, or a parent group, unavailable or approximate."""

    return _field_unavailable(snapshot, field) or _field_marked(
        snapshot.quality.approximate_fields,
        field,
    )


_field_unreliable = field_unreliable


def _field_marked(marked_fields: tuple[str, ...], field: str) -> bool:
    return any(
        marked == field
        or field.startswith(f"{marked}.")
        for marked in marked_fields
    )


def _target_distance(
    target_start: int,
    target_end: int,
    anchor_start: int,
    anchor_end: int,
) -> tuple[TextTargetDirection, int]:
    if target_end <= anchor_start:
        return "backward", anchor_start - target_end
    if target_start >= anchor_end:
        return "forward", target_start - anchor_end
    return "overlap", 0


def _text_candidate_key(candidate: _TextCandidate) -> tuple[int, int, int, int]:
    direction_order = {"forward": 0, "overlap": 1, "backward": 2}
    return (
        candidate.boundary_distance,
        direction_order[candidate.direction],
        candidate.occurrence.raw_start,
        candidate.search_source.stable_order,
    )


def _anchor_edge(candidate: _TextCandidate) -> TextAnchorEdge:
    source = candidate.search_source
    if source.anchor_collapsed:
        return "collapsed"
    if candidate.direction == "backward":
        return "selection_start"
    return "selection_end"


def _resolved_text_target(
    candidate: _TextCandidate,
    snapshot: ContextSnapshot,
    context_chars: int,
    *,
    signature_left_complete: bool = True,
    signature_right_complete: bool = True,
    evidence: TextTargetEvidence = "captured_match",
    overlap_status: TextTargetOverlapStatus = "not_checked",
    continuity_lease: DictationContinuityLease | None = None,
) -> ResolvedTextTarget:
    source = candidate.search_source
    occurrence = candidate.occurrence
    start = occurrence.raw_start
    end = occurrence.raw_end
    context_before = source.text[max(0, start - context_chars) : start]
    context_after = source.text[end : min(len(source.text), end + context_chars)]
    raw_signature = context_before + source.text[start:end] + context_after
    signature_indexed = normalize_text_with_indices(raw_signature)
    raw_target_start = len(context_before)
    raw_target_end = raw_target_start + (end - start)
    normalized_target_start = signature_indexed.normalized_boundary(raw_target_start)
    normalized_target_end = signature_indexed.normalized_boundary(raw_target_end)
    if normalized_target_start is None or normalized_target_end is None:
        raise AssertionError("target boundaries must survive indexed normalization")
    estimated_positions = estimated_caret_positions(
        source.text,
        (start, end, source.anchor_start, source.anchor_end),
    )
    if estimated_positions is None:
        estimated_target_start = None
        estimated_target_end = None
        estimated_anchor_start = None
        estimated_anchor_end = None
    else:
        (
            estimated_target_start,
            estimated_target_end,
            estimated_anchor_start,
            estimated_anchor_end,
        ) = estimated_positions

    return ResolvedTextTarget(
        text=source.text[start:end],
        source=source.source,
        start_offset=start,
        end_offset=end,
        context_before=context_before,
        context_after=context_after,
        occurrence_index=candidate.occurrence_index,
        total_occurrences=candidate.total_occurrences,
        focus_ref=(None if snapshot.focus is None else snapshot.focus.element_ref),
        anchor_start_offset=source.anchor_start,
        anchor_end_offset=source.anchor_end,
        anchor_collapsed=source.anchor_collapsed,
        anchor_edge=_anchor_edge(candidate),
        direction=candidate.direction,
        boundary_distance=candidate.boundary_distance,
        source_segment=source.segment,
        source_text_length=len(source.text),
        gap_before=source.gap_before,
        gap_after=source.gap_after,
        signature=TextTargetSignature(
            raw_signature,
            signature_indexed.normalized,
            normalized_target_start,
            normalized_target_end,
            left_complete=signature_left_complete,
            right_complete=signature_right_complete,
        ),
        estimated_target_start=estimated_target_start,
        estimated_target_end=estimated_target_end,
        estimated_anchor_start=estimated_anchor_start,
        estimated_anchor_end=estimated_anchor_end,
        evidence=evidence,
        overlap_status=overlap_status,
        continuity_lease=continuity_lease,
    )


CONTEXT_SLOT_RESOLVERS: Mapping[SlotType, ContextSlotResolver] = MappingProxyType(
    {
        "open_window": WindowSlotResolver(),
        "document_text": TextSlotResolver(),
    }
)


def resolve_context_slot(
    slot_type: SlotType,
    tokens: tuple[str, ...],
    snapshot: ContextSnapshot,
    resolvers: Mapping[SlotType, ContextSlotResolver] = CONTEXT_SLOT_RESOLVERS,
) -> ContextSlotResolution:
    resolver = resolvers.get(slot_type)
    if resolver is None:
        return SlotResolutionFailure(
            "context_unavailable",
            f"context resolution is unavailable for slot type {slot_type}",
        )
    return resolver.resolve(tokens, snapshot)


def tokenize_context_target(value: str | Sequence[str]) -> tuple[str, ...]:
    return tokenize_context_text(value)


def bound_rejection_details(details: str) -> str:
    if len(details) <= REJECTION_DETAILS_MAX_CHARS:
        return details
    prefix_length = REJECTION_DETAILS_MAX_CHARS - len(
        REJECTION_DETAILS_TRUNCATION_SUFFIX
    )
    return details[:prefix_length] + REJECTION_DETAILS_TRUNCATION_SUFFIX


def _score_window(
    target_tokens: tuple[str, ...],
    info: WindowInfo,
    provider: ContextSpokenFormProvider,
) -> tuple[int, tuple[WindowSpokenFormProvenance, ...]] | None:
    terms = window_recognition_terms(info, provider=provider)
    score = 0
    provenances: list[WindowSpokenFormProvenance] = []
    for target_token in target_tokens:
        if any(candidate.startswith(target_token) for candidate in terms.app_tokens):
            score += 3
            provenances.append(_match_provenance(target_token, info.app_name, provider))
        elif any(candidate.startswith(target_token) for candidate in terms.title_tokens):
            score += 1
            provenances.append(_match_provenance(target_token, info.title, provider))
        else:
            return None
    provenance = tuple(provenances)
    return score, () if all(value == "literal" for value in provenance) else provenance


def _resolved_target(
    candidate: _ScoredWindow,
    target_tokens: tuple[str, ...],
    tie_break_class: WindowTieBreakClass,
) -> ResolvedWindowTarget:
    return ResolvedWindowTarget(
        ref=candidate.info.ref,
        title=candidate.info.title,
        app_name=candidate.info.app_name,
        score=candidate.score,
        spoken_tokens=target_tokens,
        spoken_form_provenance=candidate.spoken_form_provenance,
        tie_break_class=tie_break_class,
    )


def _match_provenance(
    target_token: str,
    value: str,
    provider: ContextSpokenFormProvider,
) -> WindowSpokenFormProvenance:
    matches: list[WindowSpokenFormProvenance] = []
    for token in tokenize_context_target(value):
        if token.startswith(target_token):
            matches.append("literal")
        for form in provider.forms_for_token(token):
            if any(candidate.startswith(target_token) for candidate in form.tokens):
                matches.append(form.provenance)
    if not matches:
        raise AssertionError("expanded term matched without spoken-form provenance")
    return min(matches, key=SPOKEN_FORM_PROVENANCE_ORDER.index)


def _target_diagnostics(target_tokens: tuple[str, ...]) -> str:
    return f"target tokens: {_diagnostic_tokens(target_tokens)!r}"


def _window_tie_break_key(candidate: _ScoredWindow) -> tuple[object, ...]:
    info = candidate.info
    return (
        info.z_order is None,
        # Win32 enumerates top-level windows from frontmost to backmost.  For
        # equally spoken targets, prefer the least-recently-used proxy to toggle.
        -(info.z_order if info.z_order is not None else 0),
        info.ref.backend,
        info.ref.opaque_id,
        info.app_name.casefold(),
        info.title.casefold(),
    )


def _remaining_tie_break_class(
    candidates: tuple[_ScoredWindow, ...],
) -> WindowTieBreakClass:
    z_order_classes = {
        (
            candidate.info.z_order is None,
            0 if candidate.info.z_order is None else candidate.info.z_order,
        )
        for candidate in candidates
    }
    return "z_order" if len(z_order_classes) > 1 else "stable_ref"


def _diagnostic_tokens(tokens: tuple[str, ...]) -> tuple[str, ...]:
    displayed = tuple(
        _bounded_field(token) for token in tokens[:_DIAGNOSTIC_TOKEN_LIMIT]
    )
    if len(tokens) <= _DIAGNOSTIC_TOKEN_LIMIT:
        return displayed
    return (*displayed, f"+{len(tokens) - _DIAGNOSTIC_TOKEN_LIMIT} more")


def _bounded_field(value: str) -> str:
    if len(value) <= _DIAGNOSTIC_FIELD_MAX_CHARS:
        return value
    return value[: _DIAGNOSTIC_FIELD_MAX_CHARS - 3] + "..."


__all__ = [
    "CONTEXT_SLOT_RESOLVERS",
    "DEFAULT_TARGET_CONTEXT_CHARS",
    "REJECTION_DETAILS_MAX_CHARS",
    "REJECTION_DETAILS_TRUNCATION_SUFFIX",
    "ContextSlotResolution",
    "ContextSlotResolver",
    "IndexedNormalizedText",
    "NormalizedOccurrence",
    "SlotResolutionFailure",
    "SnapshotTextEvidence",
    "TextSlotResolver",
    "TextTargetAdjudication",
    "WindowSlotResolver",
    "adjudicate_text_target_evidence",
    "bound_rejection_details",
    "document_text_complete",
    "enumerate_normalized_occurrences",
    "field_unreliable",
    "normalize_text_with_indices",
    "resolve_context_slot",
    "resolve_continuity_text_target",
    "selection_is_reliably_collapsed",
    "surrounding_left_context_complete",
    "text_search_scope",
    "tokenize_context_target",
]
