# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Immutable evidence for a text lookup, independent of its execution plan."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal, TypeAlias

from voice_muffin.context.model import (
    AdjacentEdgeStatus,
    ContextConsistency,
    ContextQuality,
    ContextSnapshot,
)
from voice_muffin.phonetics.matching import PhoneticEvidence

TextCaptureStatus: TypeAlias = Literal["available", "unavailable", "permission_denied"]
TextSearchStatus: TypeAlias = Literal[
    "not_attempted", "matched", "not_found", "error", "unreported"
]
TextSearchScope: TypeAlias = Literal["none", "surrounding", "document", "unreported"]


@dataclass(frozen=True)
class CapturedTextEvidence:
    field_name: str
    text: str | None = None
    status: TextCaptureStatus = "unavailable"
    length: int = 0
    truncated: bool = False
    approximate: bool = False
    edge: AdjacentEdgeStatus = "unknown"
    usage: Literal["not_searched", "searched", "anchor_only", "unreported"] = "not_searched"


@dataclass(frozen=True)
class TextSearchSegmentEvidence:
    source: str
    segment: str
    length: int
    anchor_start: int
    anchor_end: int
    anchor_collapsed: bool
    gap_before: bool = False
    gap_after: bool = False


@dataclass(frozen=True)
class TextTargetDiagnostics:
    snapshot_id: str | None
    query: str | None
    query_length: int
    before: CapturedTextEvidence
    selected: CapturedTextEvidence
    after: CapturedTextEvidence
    selection: CapturedTextEvidence
    active_window_available: bool
    selection_collapsed: bool | None
    document_text_length: int | None
    document_available: bool
    document_truncated: bool
    is_password: bool | None
    editable: bool | None
    quality: ContextQuality
    consistency: ContextConsistency
    command_id: str = ""
    slot_name: str = ""
    edge: str = ""
    normalized_query: str | None = None
    search_status: TextSearchStatus = "not_attempted"
    search_scope: TextSearchScope = "none"
    detail_code: str = "not_attempted"
    details: str = ""
    segments: tuple[TextSearchSegmentEvidence, ...] = ()
    target_source: str | None = None
    target_start: int | None = None
    target_end: int | None = None
    text_omitted: bool = False
    match_strategy: str = "exact_normalized"
    phonetic: PhoneticEvidence | None = None

    def without_text(self) -> TextTargetDiagnostics:
        # An explicit diagnostic opt-out is not missing application context.
        return replace(
            self,
            query=None,
            normalized_query=None,
            before=replace(self.before, text=None),
            selected=replace(self.selected, text=None),
            after=replace(self.after, text=None),
            selection=replace(self.selection, text=None),
            quality=replace(self.quality, errors=(), hints=()),
            consistency=replace(self.consistency, details=()),
            details="",
            phonetic=(None if self.phonetic is None else replace(
                self.phonetic, query_phones=(), error="", shortlist=(), candidates=(),
            )),
            text_omitted=True,
        )


def capture_text_target_diagnostics(
    snapshot: ContextSnapshot | None,
    query: str | None,
) -> TextTargetDiagnostics:
    """Retain the supplied snapshot's bounded strings without reading the app."""

    surrounding = None if snapshot is None else snapshot.surrounding_text
    selection = None if snapshot is None else snapshot.selection
    document = None if snapshot is None else snapshot.document
    focus = None if snapshot is None else snapshot.focus
    quality = ContextQuality() if snapshot is None else snapshot.quality
    selection_evidence = _captured_text(
        quality,
        "selection.text",
        None if selection is None else selection.text,
        truncated=selection is not None and selection.text_truncated,
    )
    # The matcher uses surrounding.selected; retain selection.text separately
    # so conflicting provider values are not silently merged in diagnostics.
    selected_evidence = (
        selection_evidence
        if surrounding is None
        else _captured_text(
            quality,
            "surrounding_text.selected",
            surrounding.selected,
            truncated=selection is not None and selection.text_truncated,
        )
    )
    return TextTargetDiagnostics(
        snapshot_id=None if snapshot is None else snapshot.snapshot_id,
        query=query,
        query_length=0 if query is None else len(query),
        before=_captured_text(
            quality,
            "surrounding_text.before",
            None if surrounding is None else surrounding.before,
            truncated=surrounding is not None and surrounding.before_truncated,
            edge="unknown" if surrounding is None else surrounding.before_edge,
        ),
        selected=selected_evidence,
        after=_captured_text(
            quality,
            "surrounding_text.after",
            None if surrounding is None else surrounding.after,
            truncated=surrounding is not None and surrounding.after_truncated,
            edge="unknown" if surrounding is None else surrounding.after_edge,
        ),
        selection=selection_evidence,
        active_window_available=(
            snapshot is not None and snapshot.windows.active_info() is not None
        ),
        selection_collapsed=None if selection is None else selection.is_collapsed,
        document_text_length=(
            None
            if document is None or document.full_text is None
            else len(document.full_text)
        ),
        document_available=document is not None and document.full_text_available,
        document_truncated=document is not None and document.full_text_truncated,
        is_password=None if focus is None else focus.is_password,
        editable=None if focus is None else focus.is_editable,
        quality=quality,
        consistency=ContextConsistency() if snapshot is None else snapshot.consistency,
    )


def _captured_text(
    quality: ContextQuality,
    field_name: str,
    text: str | None,
    *,
    truncated: bool = False,
    edge: AdjacentEdgeStatus = "unknown",
) -> CapturedTextEvidence:
    """Keep availability separate from empty or retained-but-unusable text."""

    status: TextCaptureStatus = "available"
    if _field_marked(quality.permission_denied_fields, field_name):
        status = "permission_denied"
    elif text is None or _field_marked(quality.unavailable_fields, field_name):
        status = "unavailable"
    return CapturedTextEvidence(
        field_name=field_name,
        text=text,
        status=status,
        length=0 if text is None else len(text),
        truncated=truncated,
        approximate=_field_marked(quality.approximate_fields, field_name),
        edge=edge,
    )


def _field_marked(marked_fields: tuple[str, ...], field_name: str) -> bool:
    return any(
        field_name == marked or field_name.startswith(f"{marked}.")
        for marked in marked_fields
    )
