# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import textwrap
from collections.abc import Iterable

from voice_muffin.runtime.context_diagnostics import ContextSide, context_note
from voice_muffin.runtime.explanation import (
    ExplanationEntry,
    ExplanationLayer,
    ExplanationLevel,
    UtteranceExplanation,
)
from voice_muffin.runtime.explanation_wording import (
    DICTATION_REASON_WORDING,
    RECORD_WORDING,
)
from voice_muffin.runtime.text_target_diagnostics import TEXT_TARGET_TEXT_FIELDS
from voice_muffin.runtime.timing_ledger import ledger_summary

_CONCISE_WIDTH = 108
_LAYER_WIDTH = 12
_PHONETIC_COPY_MINIMUM_SIMILARITY = 0.5
_PHONETIC_TABLE_FIELDS = frozenset({
    "phonetic_candidates", "phonetic_candidates_present",
    "phonetic_shortlist", "phonetic_shortlist_present",
})
# Rendered as the Lexicon comparison table instead of one escaped JSON line.
_LEXICON_TABLE_FIELDS = frozenset({"lexicon_comparisons"})

def _field_map(entry: ExplanationEntry) -> dict[str, str]:
    return dict(entry.fields)


def _target_wording(source: str | None) -> str:
    return {
        "selection": "your selection",
        "record": "last dictation",
        "unresolved": "unknown - we could not tell which target to use",
        "dictation": "this dictation",
        "dictation_insertion": "this dictation insertion",
    }.get(source or "", source or "unavailable")


def _display_text(value: str) -> str:
    if value.startswith("<redacted"):
        return value
    return json.dumps(value, ensure_ascii=False)


def _text_target_copy_value(name: str, value: str, fields: dict[str, str]) -> str:
    """Do not turn an absent query or omitted context into a quoted sentinel word."""

    if name not in TEXT_TARGET_TEXT_FIELDS:
        return value
    if name != "details" and fields.get(f"{name}_present") != "true":
        if fields.get("text_omitted") == "true":
            return "<omitted by configuration>"
        return "<not supplied>" if name in {"query", "normalized_query"} else "<unavailable>"
    # Presence is typed here; a literal "<redacted...>" is still captured text.
    return json.dumps(value, ensure_ascii=False)


def _selected_text(fields: dict[str, str]) -> str:
    value = fields.get("text", "redacted_or_unavailable")
    if value != "redacted_or_unavailable":
        return _display_text(value)
    length = fields.get("text_length", "0")
    if length not in {"0", "unavailable"}:
        return f"<redacted, length {length}>"
    return "unavailable"


def _phonetic_comparison_lines(fields: dict[str, str]) -> list[str]:
    """Render retained comparisons as rows, without double-escaping JSON in Copy."""
    if "phonetic_status" not in fields:
        return []
    if fields.get("text_omitted") == "true":
        return ["Phonetic comparison: <omitted by configuration>"]
    # Older retained records may have only a shortlist; do not invent rejected rows.
    rows = json.loads(fields.get("phonetic_candidates", "[]"))
    if not rows:
        rows = json.loads(fields.get("phonetic_shortlist", "[]"))
    # Retain every comparison in evidence, but keep low-similarity noise out of Copy details.
    rows = [row for row in rows if row["score"] >= _PHONETIC_COPY_MINIMUM_SIMILARITY]
    lines = [
        "Phonetic comparison",
        (f"  Query: {_display_text(fields.get('query', 'unavailable'))}; "
         f"phones: {fields.get('phonetic_query_phones', '')}"),
        (f"  Rows: candidate comparisons with similarity >= "
         f"{_PHONETIC_COPY_MINIMUM_SIMILARITY:g}; offsets are within each captured source."),
        "  Similarity = 1 - phone edits / max(query phone count, candidate phone count); 1 is identical.",
        "  Discard enclosing spans when a contained match has an equal or better score.",
        (f"  Rule: similarity >= {fields.get('phonetic_minimum_similarity', 'unavailable')}; "
        f"keep matches within {fields.get('phonetic_proximity_band', 'unavailable')} of the best score; "
         "then nearest caret/selection boundary. Ties: forward, overlap, backward; start offset; source order."),
    ]
    reasons = {
        "selected": "SELECTED",
        "below_threshold": "below minimum similarity",
        "no_pronunciation": "pronunciation unavailable",
        "encloses_equal_or_better_match": "encloses an equal/better match",
        "outside_best_score_band": "outside best-score band",
        "lost_proximity_tiebreak": "lost proximity/direction/offset tie-break",
        "qualifying": "qualifies",
    }
    table = [["Word / span", "Phonemes", "Similarity", "Phone edits", "Caret gap (chars)",
              "Direction", "Source:start:end", "Decision"]]
    for row in rows:
        table.append([
            _display_text(row["text"]), " ".join(row["phones"]) or "<unavailable>",
            f"{row['score']:.6g}",
            str(row.get("phone_edit_distance") if row.get("phone_edit_distance") is not None else "unavailable"),
            str(row.get("caret_distance_chars", row.get("distance", "unavailable"))),
            row.get("direction", "") or "unavailable",
            f"{row['source_index']}:{row['start']}:{row['end']}",
            reasons.get(row.get("disposition", ""), row.get("disposition", "unreported")),
        ])
    widths = [max(len(row[index]) for row in table) for index in range(len(table[0]))]
    for index, row in enumerate(table):
        lines.append("  " + " | ".join(cell.ljust(width) for cell, width in zip(row, widths)))
        if index == 0:
            lines.append("  " + "-+-".join("-" * width for width in widths))
    if not rows:
        lines.append(
            f"  No candidate comparisons have similarity >= "
            f"{_PHONETIC_COPY_MINIMUM_SIMILARITY:g}."
        )
    decision = fields.get("phonetic_status", "unavailable")
    if decision == "matched":
        decision += ": " + _display_text(fields.get("phonetic_text", "unavailable"))
    lines.append("  Final decision: " + decision)
    return lines


def _lexicon_comparison_lines(fields: dict[str, str]) -> list[str]:
    """Render the phonetic pass as rows, like the phonetic comparison table."""

    raw = fields.get("lexicon_comparisons")
    if raw is None:
        return []
    rows = json.loads(raw)
    lines = [
        "Lexicon comparison",
        (f"  Status: {fields.get('lexicon_status', 'unavailable')}; "
         f"context: {fields.get('lexicon_context_source', 'unavailable')}; "
         f"generation: {fields.get('lexicon_generation', 'unavailable')}"),
        "  p = 1 - phone edits / max(heard phone count, entry phone count); 1 is identical.",
        "  z = similarity weight x sim + prior + context + boost - penalty; score = 1 / (1 + e^-z).",
    ]
    table = [["Heard", "Heard phones", "Entry", "Written", "Matched pronunciation",
              "Entry phones", "p", "sim", "prior", "context", "boost", "penalty", "z",
              "score", "Disposition"]]
    for row in rows:
        disposition = row["disposition"]
        if row.get("vetoed_by"):
            disposition += f" by {row['vetoed_by']}"
        penalty = row["common_word_penalty"]
        table.append([
            _display_text(row["heard"]),
            row["heard_phones"] or "(exact spelling)",
            row["entry"],
            _display_text(row["written"]),
            f"{row['matched_source']}: {_display_text(row['matched_spelling'] or '(phones)')}",
            row["entry_phones"] or "(none)",
            f"{row['p']:.3f}",
            f"{row['similarity']:+.3f}",
            f"{row['prior']:+.3f}",
            f"{row['context']:+.3f}",
            f"{row['boost']:+.3f}",
            f"-{penalty:.3f}" if penalty else "0.000",
            f"{row['z']:+.3f}",
            f"{row['score']:.3f}",
            disposition,
        ])
    widths = [max(len(row[index]) for row in table) for index in range(len(table[0]))]
    for index, row in enumerate(table):
        lines.append("  " + " | ".join(cell.ljust(width) for cell, width in zip(row, widths)))
        if index == 0:
            lines.append("  " + "-+-".join("-" * width for width in widths))
    return lines


def _trace_suffix(entry: ExplanationEntry) -> str:
    fields = _field_map(entry)
    return (
        f"; detected(raw)={_display_text(fields.get('raw', 'unavailable'))}"
        f"; canonical={_display_text(fields.get('canonical', 'unavailable'))}"
        f"; casing-published={_display_text(fields.get('published', 'unavailable'))}"
        f"; casing edits={fields.get('casing_edits', 'unavailable')}"
    )


def _trace_code_for(entry: ExplanationEntry) -> str | None:
    if entry.code.startswith("recognition.immediate."):
        return entry.code.replace(
            "recognition.immediate.",
            "recognition.trace.",
            1,
        )
    if entry.code.startswith("recognition.quality."):
        return entry.code.replace(
            "recognition.quality.",
            "recognition.quality_trace.",
            1,
        )
    if entry.code.startswith("recognition.quality_suppressed."):
        return entry.code.replace(
            "recognition.quality_suppressed.",
            "recognition.quality_suppressed_trace.",
            1,
        )
    return None


def _concise_message(
    entry: ExplanationEntry,
    *,
    trace: ExplanationEntry | None = None,
) -> str:
    fields = _field_map(entry)
    code = entry.code
    if code == "context.captured":
        return (
            f"{fields['source']} capture, consistency={fields['consistency']}, "
            f"is_password={fields['is_password']}"
        )
    if code == "context.text_target_resolution":
        # Copy preserves the captured strings; card-only clipping must not reach this layer.
        return "text_target_resolution; " + "; ".join(
            f"{name}={_text_target_copy_value(name, value, fields)}"
            for name, value in entry.fields
            if name not in _PHONETIC_TABLE_FIELDS
        )
    if code == "context.effective_insertion":
        # Copy must retain the exact captured context for diagnosing boundary
        # behavior, including unusual document markers such as list bullets.
        sides: tuple[ContextSide, ...] = ("left", "right")
        notes = tuple(
            f"{side}_note={_display_text(note)}"
            for side in sides
            if (note := context_note(fields, side)) is not None
        )
        evidence = (
            f"{name}="
            f"{_display_text(value) if name in {'left_text', 'right_text'} else value}"
            for name, value in entry.fields
        )
        return "effective insertion context; " + "; ".join((*evidence, *notes))
    if code.startswith("recognition.immediate."):
        source = fields["source"].replace("_", " ")
        status = fields["status"]
        if trace is not None:
            return f"{source} recognition {status}{_trace_suffix(trace)}"
        return (
            f"{source} recognition {status}; "
            f"casing-published={_selected_text(fields)}; "
            f"intrinsic casing repairs={fields['casing_repairs']}; "
            "recognition trace=unavailable"
        )
    if code.startswith("recognition.quality."):
        name = "Q0" if fields["purpose"] == "whole_utterance" else "Qpayload"
        message = (
            f"{name} status={fields['status']}, use={fields['use']}, "
            f"selected source={fields['selected_source']}"
        )
        if trace is not None:
            return message + _trace_suffix(trace)
        return (
            message
            + f"; selected text={_selected_text(fields)}"
            + "; provider trace=unavailable"
        )
    if code.startswith("recognition.quality_suppressed."):
        name = "Q0" if fields["purpose"] == "whole_utterance" else "Qpayload"
        message = (
            f"{name} late provider result status={fields['status']}, "
            f"use={fields['use']}, "
            f"deadline lateness={fields['deadline_lateness_ms']} ms"
        )
        if trace is not None:
            return message + _trace_suffix(trace)
        return message + "; provider trace=unavailable"
    if code == "recognition.arbitrated":
        selected = fields["selected_source"].replace("_", " ")
        return (
            f"{fields['status']}: {selected}; {fields['reason']}"
            + ("; equivalent candidate deduplicated" if fields["deduplicated"] == "true" else "")
        )
    if code == "arbitration.formatting_dispute":
        return (
            f"formatting dispute: {fields['decision']}; reason={fields['reason']}; "
            f"directives={fields['directive_ids']}; "
            f"payload={_display_text(fields['payload_text'])}; "
            f"payload_tokens=[{fields['payload_token_start']},{fields['payload_token_end']})"
        )
    if code == "arbitration.candidate":
        source = fields["source"].replace("_", " ")
        count = fields["directive_repair_count"]
        if count == "0":
            return f"{source} interpretation repairs=none"
        return (
            f"{source} interpretation repairs ({count})="
            f"{fields['repairs']}"
        )
    if code == "routing.command_matched":
        return (
            f"closed command {fields['command_id']} "
            f"({fields['route'].replace('_', ' ')}); "
            f"interpretation repairs={fields['repairs']}"
        )
    if code == "routing.program_resolved":
        command_ids = fields["command_ids"]
        return (
            f"{fields['status']} {fields['program_form']} program "
            f"{fields['program_id']}; commands={command_ids}"
        )
    if code == "routing.program_admission":
        return (
            f"program {fields['program_id']} {fields['status']}: "
            f"{fields['reason']}"
        )
    if code == "routing.command_rejected":
        reason = fields["reason"]
        details = fields.get("details")
        detail_suffix = (
            ""
            if not details or details == reason
            else f"; details={details}"
        )
        if "ambiguous" in reason:
            return (
                f"refused ambiguous command recognition: {reason}"
                f"{detail_suffix}"
            )
        return f"command refused: {reason}{detail_suffix}"
    if code == "effects.program_step":
        return (
            f"step {fields['step_index']} {fields['command_id']} "
            f"{fields['status']}; effects "
            f"{fields['platform_ops_executed']}/{fields['platform_ops_total']}"
        )
    if code == "effects.plan_executed":
        return (
            f"{fields['command_id']} {fields['status']}; "
            f"{fields['ops_summary']}"
        )
    if code == "formatting.mixed_text":
        message = (
            f"render={fields['render_status']}, policy={fields['insertion_policy']}, "
            f"transforms={fields['transform_ids']}"
        )
        if fields.get("capitalization_outcome_count") in {None, "0"}:
            return message
        capitalization = "; ".join(
            f"{name}={value}"
            for name, value in entry.fields
            if name.startswith("capitalization_")
        )
        return message if not capitalization else f"{message}; {capitalization}"
    if code == "effects.mixed_text":
        sentence = (
            f"text delivery={fields['delivery_status']}; confirmed "
            f"{fields['utf16_units_confirmed']}/{fields['utf16_units_total']} UTF-16 units"
        )
        if fields["delivery_status"] != "complete":
            termination = fields.get("delivery_termination")
            if termination not in {None, "none", "unavailable"}:
                sentence += f"; termination={termination}"
            details = fields.get("delivery_details")
            if details is not None and details not in {"", "unavailable"}:
                sentence += f"; details={_display_text(details)}"
        return sentence
    if code == "state.mixed_text":
        # Correlation ids and epochs stay available in detailed/JSON output;
        # the concise view explains only what happened to Voice Muffin's state.
        disposition = fields["disposition"]
        role = fields["receipt_role"]
        if disposition == "committed_with_diagnostic_error":
            return (
                "Voice Muffin updated its internal state, but a diagnostic "
                "error was reported"
            )
        if disposition == "rejected_before_swap":
            return "Voice Muffin could not update its internal state"
        if disposition == "committed":
            if role == "failure_bookkeeping":
                return "Voice Muffin recorded the outcome in its internal state"
            if role == "isolated_simulation":
                return "Voice Muffin updated only the isolated test state"
            return "Voice Muffin updated its internal state successfully"
        return "no internal state update was recorded"
    if code == "state.quarantine_changed":
        return f"mixed-text quarantine {fields['action']}: {fields['reason']}"
    if code == "dictation.target":
        return f"target: {_target_wording(fields.get('target_source'))}"
    if code == "dictation.command_resolved":
        return (
            f"{fields['verb']} completed for "
            f"{_target_wording(fields.get('target_source'))}; "
            f"guard stage={fields['stage']}"
        )
    if code in {"dictation.guard_refused", "dictation.guard_failed"}:
        reason = fields["reason_code"]
        target = _target_wording(fields.get("target_source"))
        explanation = DICTATION_REASON_WORDING.get(reason, "reason unavailable")
        if fields["reason_classification"] == "post_effect":
            # This wording is a safety contract: a sent edit may already be visible.
            return (
                f"target: {target}; failed after the edit was sent: {reason} - "
                f"{explanation}; the document may have been modified and the "
                'last-dictation record was cleared as a fail-safe'
            )
        captured = ""
        if fields.get("stage") == "adjacency" and "before_tail" in fields:
            # Show the exact captured tail so a capture failure (empty tail,
            # unknown edge) is distinguishable from text that really moved.
            captured = (
                f"; captured text before the caret ends with "
                f"{fields['before_tail']}, edge={fields.get('before_edge')}"
            )
        return (
            f"target: {target}; refused before any effect: {reason} - "
            f"{explanation}{captured}; this utterance made no document change"
        )
    if code.startswith("dictation.record."):
        disposition = fields["disposition"]
        return (
            f"target: {_target_wording(fields.get('target_source'))}; "
            f"{RECORD_WORDING.get(disposition, disposition)}; "
            f"record present={fields['record_present_after']}"
        )
    if code.startswith("dictation.continuity."):
        return (
            f"target: {_target_wording(fields.get('target_source'))}; "
            f"continuity {fields['update']} ({fields['mode']}): {fields['reason']}"
            f"; resolution_reason={fields.get('resolution_reason', 'unavailable')}"
        )
    if code == "audio.mic_state_changed":
        return f"microphone {fields['old_state']} -> {fields['new_state']}"
    if code == "routing.show_recognition":
        return (
            f"Show recognition {fields['disposition']}; "
            f"reason={fields['reason']}; number={fields['number']}; "
            f"mode epoch={fields['mode_epoch']}; "
            f"target epoch={fields['target_epoch']}; "
            f"constrained={_display_text(fields['constrained_text'])}; "
            f"general veto={fields['general_veto']}"
        )
    if code == "state.show_targets_changed":
        # Projection normalizes fields to strings; parse timings only to choose
        # the shorter precision used by the concise view.
        return (
            f"Show targets {fields['action']}; reason={fields['reason']}; "
            f"target epoch={fields['target_epoch']}; "
            f"count={fields['target_count']}; "
            f"occluded omitted={fields['omitted_occluded']}; "
            f"capture={float(fields['capture_ms']):.1f} ms; "
            f"paint={float(fields['paint_ms']):.1f} ms"
        )
    if code == "state.show_mode_changed":
        return (
            f"Show {fields['previous']} -> {fields['mode']}; "
            f"reason={fields['reason']}; mode epoch={fields['mode_epoch']}; "
            f"target epoch={fields['target_epoch']}; "
            f"routing generation={fields['routing_generation']}"
        )
    if code == "state.show_transition_refused":
        return (
            f"Show {fields['requested']} refused; reason={fields['reason']}"
        )
    if code == "outcome.program":
        return (
            f"program {fields['status']} at {fields['terminal_stage']}; "
            f"reason={fields['primary_failure_reason']}"
        )
    if code == "outcome.mixed_text":
        return (
            f"mixed text {fields['status']} at {fields['terminal_stage']}; "
            f"reason={fields['primary_failure_reason']}"
        )
    if code == "outcome.utterance":
        status = fields["status"]
        stage = fields["terminal_stage"]
        primary = fields["primary_failure_reason"]
        if primary == "unavailable":
            return f"{status}; terminal stage={stage}; effects={fields['executed_ops']}"
        return f"{status}; terminal stage={stage}; reason={primary}"
    if code == "timing.ledger":
        return ledger_summary(fields)
    return (
        f"{entry.code}: {entry.outcome}"
        + (f" ({entry.reason})" if entry.reason else "")
    )


def _header(explanation: UtteranceExplanation) -> str:
    identity = explanation.utterance_id[:8]
    if explanation.terminal_text is not None:
        transcript = f"  {json.dumps(explanation.terminal_text, ensure_ascii=False)}"
    elif explanation.terminal_text_length:
        transcript = (
            f"  <transcript redacted, length "
            f"{explanation.terminal_text_length}>"
        )
    else:
        transcript = ""
    return f"utterance {identity}{transcript}"


def _wrap_layer_line(
    layer: str,
    message: str,
    *,
    late: bool,
    preserve_text: bool = False,
) -> list[str]:
    prefix = f"  {layer:<{_LAYER_WIDTH}}"
    if late:
        message = f"late: {message}"
    if preserve_text:
        # Captured text, recognition strings, and repair tokens must remain exact;
        # the terminal may wrap this one logical line without rewriting its content.
        return [f"{prefix}{message}"]
    return textwrap.wrap(
        f"{prefix}{message}",
        width=_CONCISE_WIDTH,
        subsequent_indent=" " * len(prefix),
        break_long_words=False,
        break_on_hyphens=False,
    ) or [prefix]


def render_concise(
    explanation: UtteranceExplanation,
    *,
    layers: frozenset[ExplanationLayer] | None = None,
) -> str:
    """Render decisions plus the recognition evidence needed to explain them."""

    lines = [_header(explanation)]
    trace_lookup = {
        (entry.code, entry.group): entry
        for entry in explanation.entries
        if (
            ".trace." in entry.code
            or "_trace." in entry.code
        )
    }
    entries = (
        entry
        for entry in _timing_last(explanation.entries)
        if (
            entry.level == "decision"
            or entry.code == "arbitration.candidate"
            or entry.code.startswith("recognition.quality_suppressed.")
            or entry.code == "timing.ledger"
        )
        and (layers is None or entry.layer in layers)
    )
    for entry in entries:
        trace_code = _trace_code_for(entry)
        trace = (
            None
            if trace_code is None
            else trace_lookup.get((trace_code, entry.group))
        )
        lines.extend(
            _wrap_layer_line(
                entry.layer,
                _concise_message(entry, trace=trace),
                late=entry.late,
                preserve_text=(
                    entry.layer == "recognition"
                    or entry.code == "arbitration.candidate"
                    or entry.code == "routing.command_matched"
                    or entry.code == "context.effective_insertion"
                    or entry.code == "context.text_target_resolution"
                ),
            )
        )
        if entry.code == "context.text_target_resolution":
            lines.extend(_phonetic_comparison_lines(_field_map(entry)))
    visible_gaps = tuple(
        layer
        for layer in explanation.gap_layers
        if layers is None or layer in layers
    )
    if visible_gaps:
        lines.extend(
            _wrap_layer_line(
                "gaps",
                "stages not observed: " + ", ".join(visible_gaps),
                late=False,
            )
        )
    if explanation.collection_gaps:
        lines.extend(
            _wrap_layer_line(
                "gaps",
                "collection incomplete: " + ", ".join(explanation.collection_gaps),
                late=False,
            )
        )
    if not explanation.finalized:
        lines.extend(
            _wrap_layer_line(
                "outcome",
                "unfinalized - terminal event has not arrived",
                late=False,
            )
        )
    return "\n".join(lines)


def _timing_last(
    entries: Iterable[ExplanationEntry],
) -> tuple[ExplanationEntry, ...]:
    """Show the timing section after the outcome it measures.

    The ledger arrives just before `UtteranceOutcome` so the record finalizes
    with it present; only the rendered order moves it after the outcome.
    """

    ordered = tuple(entries)
    return (
        *(entry for entry in ordered if entry.layer != "timing"),
        *(entry for entry in ordered if entry.layer == "timing"),
    )


def _filtered_entries(
    explanation: UtteranceExplanation,
    *,
    layers: frozenset[ExplanationLayer] | None,
    levels: frozenset[ExplanationLevel] | None,
) -> Iterable[ExplanationEntry]:
    for entry in _timing_last(explanation.entries):
        if layers is not None and entry.layer not in layers:
            continue
        if levels is not None and entry.level not in levels:
            continue
        yield entry


def _render_trace(entry: ExplanationEntry) -> list[str]:
    fields = _field_map(entry)
    source = entry.group or entry.code.rsplit(".", 1)[-1]
    heading_layer: str = entry.layer
    if ".quality_" in entry.code:
        heading_layer = "quality"
        purpose = source.split(":", 1)[0]
        source = "Q0" if purpose == "q0" else "Qpayload"
    heading = (
        f"{heading_layer}  {source}"
        + ("  [late, unused]" if entry.late else "")
    )
    lines = [heading]
    for label, key in (
        ("raw", "raw"),
        ("canonical", "canonical"),
        ("casing-published", "published"),
        ("casing edits", "casing_edits"),
    ):
        value = fields.get(key, "unavailable")
        display = (
            value
            if value.startswith("<redacted")
            or key == "casing_edits"
            else json.dumps(value, ensure_ascii=False)
        )
        lines.append(f"  {label:<17}{display}")
    if "use" in fields:
        lines.append(f"  {'use':<17}{fields['use']}")
    return lines


def render_detailed(
    explanation: UtteranceExplanation,
    *,
    layers: frozenset[ExplanationLayer] | None = None,
    levels: frozenset[ExplanationLevel] | None = None,
) -> str:
    """Render the same record with detail and diagnostic evidence expanded."""

    selected_levels = levels or frozenset(
        {"decision", "detail", "diagnostic"}
    )
    lines = [_header(explanation)]
    for entry in _filtered_entries(
        explanation,
        layers=layers,
        levels=selected_levels,
    ):
        if ".trace." in entry.code or "_trace." in entry.code:
            lines.extend(_render_trace(entry))
            continue
        late = " late=true" if entry.late else ""
        reason = f" reason={entry.reason}" if entry.reason else ""
        lines.append(
            f"[{entry.sequence:03d}] {entry.layer}/{entry.level} "
            f"{entry.code} outcome={entry.outcome}{reason}{late}"
        )
        if entry.code == "context.text_target_resolution":
            fields = _field_map(entry)
            lines.extend(f"  {name}={_text_target_copy_value(name, value, fields)}"
                         for name, value in entry.fields if name not in _PHONETIC_TABLE_FIELDS)
            lines.extend(_phonetic_comparison_lines(fields))
        elif entry.code == "formatting.mixed_text":
            lines.extend(f"  {name}={value}"
                         for name, value in entry.fields if name not in _LEXICON_TABLE_FIELDS)
            lines.extend(_lexicon_comparison_lines(_field_map(entry)))
        else:
            lines.extend(f"  {name}={value}" for name, value in entry.fields)
    visible_gaps = tuple(
        layer
        for layer in explanation.gap_layers
        if layers is None or layer in layers
    )
    lines.append(
        "gaps: " + (", ".join(visible_gaps) if visible_gaps else "none")
    )
    if explanation.collection_gaps:
        lines.append(
            "collection gaps: " + ", ".join(explanation.collection_gaps)
        )
    lines.append(
        "finalized: "
        + (
            f"yes, status={explanation.terminal_status}, "
            f"stage={explanation.terminal_stage}"
            if explanation.finalized
            else "no"
        )
    )
    return "\n".join(lines)


def to_json(
    explanation: UtteranceExplanation,
    *,
    layers: frozenset[ExplanationLayer] | None = None,
    levels: frozenset[ExplanationLevel] | None = None,
    indent: int | None = 2,
) -> str:
    """Serialize the privacy-safe layered record for a future GUI."""

    entries = tuple(
        _filtered_entries(
            explanation,
            layers=layers,
            levels=levels,
        )
    )
    payload = {
        "schema_version": 1,
        "utterance_id": explanation.utterance_id,
        "revision": explanation.revision,
        "diagnostic_only_revision": (
            explanation.diagnostic_only_revision
        ),
        "terminal": {
            "finalized": explanation.finalized,
            "status": explanation.terminal_status,
            "stage": explanation.terminal_stage,
            "primary_failure_reason": explanation.primary_failure_reason,
            "secondary_failure_reason": explanation.secondary_failure_reason,
            "text": explanation.terminal_text,
            "text_length": explanation.terminal_text_length,
            "snapshot_id": explanation.terminal_snapshot_id,
            "total_ops": explanation.terminal_total_ops,
        },
        "gap_layers": list(explanation.gap_layers),
        "collection_gaps": list(explanation.collection_gaps),
        "truncated": explanation.truncated,
        "projection_errors": explanation.projection_errors,
        "event_count": explanation.event_count,
        "entries": [
            {
                "layer": entry.layer,
                "level": entry.level,
                "code": entry.code,
                "outcome": entry.outcome,
                "reason": entry.reason,
                "fields": [
                    {"name": name, "value": value}
                    for name, value in entry.fields
                ],
                "group": entry.group,
                "source_event": entry.source_event,
                "sequence": entry.sequence,
                "late": entry.late,
            }
            for entry in entries
        ],
    }
    return json.dumps(
        payload,
        ensure_ascii=False,
        indent=indent,
        sort_keys=False,
    )


__all__ = ["render_concise", "render_detailed", "to_json"]
