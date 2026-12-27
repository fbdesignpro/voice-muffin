# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared diagnostic fields for cursor lookup events and copied explanations."""

from __future__ import annotations

import json
from dataclasses import asdict

from voice_muffin.runtime.context_diagnostics import capture_error_summary
from voice_muffin.runtime.events import TextTargetResolutionObserved

TEXT_TARGET_TEXT_FIELDS = frozenset(
    {
        "query", "normalized_query", "before_text", "selected_text", "after_text",
        "selection_text", "details",
        "phonetic_query_phones", "phonetic_shortlist", "phonetic_error",
        "phonetic_text", "phonetic_phones", "phonetic_candidates",
    }
)


def text_target_diagnostic_fields(event: TextTargetResolutionObserved) -> dict[str, object]:
    """Flatten one immutable lookup without dropping empty strings or provenance."""

    evidence = event.diagnostics
    values: dict[str, object] = {
        "command_id": evidence.command_id,
        "snapshot_id": evidence.snapshot_id,
        "slot_name": evidence.slot_name,
        "edge": evidence.edge,
        "query": evidence.query,
        "query_present": evidence.query is not None,
        "query_length": evidence.query_length,
        "normalized_query": evidence.normalized_query,
        "normalized_query_present": evidence.normalized_query is not None,
        "search_status": evidence.search_status,
        "search_scope": evidence.search_scope,
        "detail_code": evidence.detail_code,
        "match_strategy": evidence.match_strategy,
        "details": evidence.details,
        "capture_source": event.capture_source,
        "capture_identity_status": event.capture_identity_status,
        "program_id": event.program_id,
        "candidate_id": event.candidate_id,
        "requested_groups": ",".join(sorted(group.value for group in event.requested_groups)) or "none",
        "obtained_groups": ",".join(sorted(group.value for group in event.obtained_groups)) or "none",
        "active_window_available": evidence.active_window_available,
        "selection_collapsed": evidence.selection_collapsed,
        "document_text_length": evidence.document_text_length,
        "document_available": evidence.document_available,
        "document_truncated": evidence.document_truncated,
        "is_password": evidence.is_password,
        "editable": evidence.editable,
        "text_omitted": evidence.text_omitted,
        "search_segments": ",".join(segment.segment for segment in evidence.segments) or "none",
        "search_text_length": sum(segment.length for segment in evidence.segments),
        "search_has_gaps": any(
            segment.gap_before or segment.gap_after for segment in evidence.segments
        ),
        "segment_details": json.dumps(
            [asdict(segment) for segment in evidence.segments], ensure_ascii=False
        ),
        "target_source": evidence.target_source,
        "target_start": evidence.target_start,
        "target_end": evidence.target_end,
        "unavailable_fields": ",".join(evidence.quality.unavailable_fields) or "none",
        "permission_denied_fields": ",".join(evidence.quality.permission_denied_fields) or "none",
        "approximate_fields": ",".join(evidence.quality.approximate_fields) or "none",
        "errors": repr(evidence.quality.errors) if evidence.quality.errors else "none",
        # Panels show only this summary; "errors" keeps the exact provider text for Copy.
        "errors_summary": capture_error_summary(evidence.quality.errors),
        "consistency": evidence.consistency.status,
        "consistency_details": repr(evidence.consistency.details),
    }
    for side, captured in (
        ("before", evidence.before),
        ("selected", evidence.selected),
        ("after", evidence.after),
        ("selection", evidence.selection),
    ):
        values.update(
            {
                f"{side}_text": captured.text,
                f"{side}_text_present": captured.text is not None,
                f"{side}_status": captured.status,
                f"{side}_length": captured.length,
                f"{side}_field": captured.field_name,
                f"{side}_truncated": captured.truncated,
                f"{side}_approximate": captured.approximate,
                f"{side}_edge": captured.edge,
                f"{side}_usage": (
                    "unreported"
                    if evidence.search_status in {"unreported", "error"}
                    else captured.usage
                ),
            }
        )
    values.update(
        (f"caret_{name}", value) for name, value in asdict(evidence.quality.caret).items()
    )
    phonetic = evidence.phonetic
    if phonetic is not None:
        chosen = phonetic.shortlist[0] if phonetic.shortlist else None
        values.update({
            "phonetic_status": phonetic.status,
            "phonetic_query_phones": "|".join(phonetic.query_phones),
            "phonetic_backend": phonetic.backend,
            "phonetic_error": phonetic.error,
            "phonetic_candidates_scored": phonetic.candidates_scored,
            "phonetic_best_score": phonetic.best_score,
            "phonetic_elapsed_ms": phonetic.elapsed_ms,
            "phonetic_text": None if chosen is None else chosen.text,
            "phonetic_phones": None if chosen is None else "|".join(chosen.phones),
            "phonetic_similarity": None if chosen is None else chosen.score,
            "phonetic_caret_distance_chars": None if chosen is None else chosen.caret_distance_chars,
            "phonetic_phone_edit_distance": None if chosen is None else chosen.phone_edit_distance,
            "phonetic_minimum_similarity": phonetic.minimum_similarity,
            "phonetic_proximity_band": phonetic.proximity_band,
            "phonetic_candidates": json.dumps(
                [asdict(candidate) for candidate in phonetic.candidates], ensure_ascii=False,
            ),
            "phonetic_shortlist": json.dumps(
                [asdict(candidate) for candidate in phonetic.shortlist], ensure_ascii=False,
            ),
        })
        # Copy distinguishes missing values from literal text through presence
        # flags. Without these, recorded IPA and alternatives appear unavailable.
        for name in sorted(TEXT_TARGET_TEXT_FIELDS):
            if name.startswith("phonetic_") and name in values:
                values[f"{name}_present"] = values[name] is not None and not evidence.text_omitted
    return values
