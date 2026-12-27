# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Pure GUI-ready presentation of immutable utterance explanations."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, replace
from typing import Literal, TypeAlias

from voice_muffin.runtime.context_diagnostics import (
    ContextSide,
    context_note,
    context_retry_annotation,
    context_source_label,
)
from voice_muffin.runtime.explanation import (
    ENTRY_OUTCOMES,
    EntryOutcome,
    ExplanationEntry,
    UtteranceExplanation,
)
from voice_muffin.runtime.explanation_wording import (
    ARBITRATION_REASON_WORDING,
    DICTATION_REASON_WORDING,
    EFFECT_EVIDENCE_WORDING,
    EXECUTION_STATUS_WORDING,
    GRID_ERROR_WORDING,
    HINT_WORDING,
    RECOGNITION_STATUS_WORDING,
    RECORD_WORDING,
    ROUTING_REASON_WORDING,
    SHOW_ERROR_WORDING,
    SPELL_DETAIL_WORDING,
    TEXT_TARGET_DETAIL_WORDING,
)
from voice_muffin.runtime.timing_ledger import ledger_summary

GuiTone: TypeAlias = Literal[
    "success",
    "warning",
    "error",
    "info",
    "muted",
]
GuiLineRole: TypeAlias = Literal["headline", "detail"]

GUI_TONES: tuple[GuiTone, ...] = (
    "success",
    "warning",
    "error",
    "info",
    "muted",
)
GUI_LINE_ROLES: tuple[GuiLineRole, ...] = ("headline", "detail")

_MISSING_VALUES = frozenset(
    {"", "none", "unavailable", "redacted_or_unavailable"}
)
_PAYLOAD_BOUNDARY_FAILURES = frozenset(
    {"timing_unavailable", "invalid_boundary"}
)
_KNOWN_ENTRY_CODES = frozenset(
    {
        "arbitration.candidate",
        "audio.mic_state_changed",
        "context.capture_timing",
        "context.captured",
        "context.effective_insertion",
        "context.execution_observation",
        "context.execution_observation_hint",
        "context.hint",
        "context.status",
        "context.text_target_resolution",
        "dictation.command_resolved",
        "dictation.continuity_counters",
        "dictation.continuity_text",
        "dictation.guard_failed",
        "dictation.guard_refused",
        "dictation.target",
        "effects.mixed_text",
        "effects.plan_executed",
        "effects.program_step",
        "formatting.lexicon_proposal_discarded",
        "formatting.mixed_text",
        "grid.action",
        "grid.mode",
        "grid.recognition",
        "grid.render",
        "grid.shift",
        "outcome.mixed_text",
        "outcome.program",
        "outcome.utterance",
        "recognition.arbitrated",
        "recognition.quality.q0",
        "recognition.quality.qpayload",
        "recognition.quality_suppressed.q0",
        "recognition.quality_suppressed_trace.q0",
        "recognition.quality_trace.q0",
        "recognition.quality_trace.qpayload",
        "routing.command_matched",
        "routing.command_rejected",
        "routing.show_recognition",
        "state.show_mode_changed",
        "state.show_transition_refused",
        "routing.program_admission",
        "routing.program_resolved",
        "routing.quality_command_fallback",
        "arbitration.formatting_dispute",
        "state.mixed_text",
        "state.quarantine_changed",
        "timing.ledger",
    }
)
_KNOWN_ENTRY_CODE_PREFIXES = (
    "dictation.continuity.",
    "dictation.record.",
    "recognition.immediate.",
    # Immediate lanes plus recognition.timing.q0 / .qpayload from the quality
    # worker; all are Copy-only diagnostics with no card line of their own.
    "recognition.timing.",
    "recognition.trace.",
)
_OUTCOME_PRECEDENCE: dict[EntryOutcome, int] = {
    "failed": 5,
    "refused": 4,
    "ok": 3,
    "info": 2,
    "skipped": 1,
}
_TONE_PRECEDENCE: dict[GuiTone, int] = {
    "error": 5,
    "warning": 4,
    "success": 3,
    "info": 2,
    "muted": 1,
}
_OUTCOME_TONE: dict[EntryOutcome, GuiTone] = {
    "ok": "success",
    "refused": "warning",
    "failed": "error",
    "skipped": "muted",
    "info": "info",
}
_SYMBOLS: dict[GuiTone, str] = {
    "success": "✓",
    "warning": "!",
    "error": "✗",
    "info": "i",
    "muted": "–",
}


@dataclass(frozen=True)
class GuiEvidenceRef:
    sequence: int
    code: str
    reason: str | None
    subcode: str | None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.sequence, int)
            or isinstance(self.sequence, bool)
            or self.sequence < 0
        ):
            raise ValueError("GUI evidence sequence must be non-negative")
        if not isinstance(self.code, str) or not self.code:
            raise ValueError("GUI evidence code must not be empty")
        if self.reason is not None and not isinstance(self.reason, str):
            raise TypeError("GUI evidence reason must be text or None")
        if self.subcode is not None and not isinstance(self.subcode, str):
            raise TypeError("GUI evidence subcode must be text or None")


@dataclass(frozen=True)
class GuiDisplayValue:
    key: str
    text: str
    quoted: bool = False
    compare_to: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.key, str)
            or not self.key
            or not isinstance(self.text, str)
        ):
            raise ValueError("GUI display values require a key and text")
        if type(self.quoted) is not bool:
            raise TypeError("GUI display value quoted must be a boolean")
        if self.compare_to is not None and not self.compare_to:
            raise ValueError("GUI comparison key must not be empty")


@dataclass(frozen=True)
class GuiLine:
    line_id: str
    role: GuiLineRole
    outcome: EntryOutcome
    tone: GuiTone
    label: str
    sentence: str
    values: tuple[GuiDisplayValue, ...]
    evidence: tuple[GuiEvidenceRef, ...]
    late: bool = False

    def __post_init__(self) -> None:
        if any(
            not isinstance(value, str) or not value
            for value in (self.line_id, self.label, self.sentence)
        ):
            raise ValueError("GUI line id, label, and sentence are required")
        if self.role not in GUI_LINE_ROLES:
            raise ValueError(f"unsupported GUI line role: {self.role!r}")
        if self.outcome not in ENTRY_OUTCOMES:
            raise ValueError(f"unsupported GUI line outcome: {self.outcome!r}")
        if self.tone not in GUI_TONES:
            raise ValueError(f"unsupported GUI tone: {self.tone!r}")
        if len({value.key for value in self.values}) != len(self.values):
            raise ValueError("GUI line display-value keys must be unique")
        if type(self.late) is not bool:
            raise TypeError("GUI line late must be a boolean")


@dataclass(frozen=True)
class GuiSection:
    section_id: str
    title: str
    outcome: EntryOutcome
    tone: GuiTone
    lines: tuple[GuiLine, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.section_id, str)
            or not self.section_id
            or not isinstance(self.title, str)
            or not self.title
            or not self.lines
        ):
            raise ValueError("GUI sections require an id, title, and lines")
        if self.outcome not in ENTRY_OUTCOMES:
            raise ValueError(
                f"unsupported GUI section outcome: {self.outcome!r}"
            )
        if self.tone not in GUI_TONES:
            raise ValueError(f"unsupported GUI section tone: {self.tone!r}")
        if len({line.line_id for line in self.lines}) != len(self.lines):
            raise ValueError("GUI line ids must be unique within a section")


@dataclass(frozen=True)
class GuiExplanation:
    utterance_id: str
    revision: int
    finalized: bool
    terminal_status: str | None
    terminal_tone: GuiTone
    diagnostic_only_revision: bool
    integrity_messages: tuple[str, ...]
    sections: tuple[GuiSection, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.utterance_id, str) or not self.utterance_id:
            raise ValueError("GUI explanation utterance id must not be empty")
        if (
            not isinstance(self.revision, int)
            or isinstance(self.revision, bool)
            or self.revision < 0
        ):
            raise ValueError("GUI explanation revision must be non-negative")
        if type(self.finalized) is not bool:
            raise TypeError("GUI explanation finalized must be a boolean")
        if self.terminal_tone not in GUI_TONES:
            raise ValueError(
                f"unsupported GUI terminal tone: {self.terminal_tone!r}"
            )
        if type(self.diagnostic_only_revision) is not bool:
            raise TypeError(
                "GUI diagnostic-only revision flag must be boolean"
            )
        if len({section.section_id for section in self.sections}) != len(
            self.sections
        ):
            raise ValueError("GUI section ids must be unique")
        line_ids = [
            line.line_id
            for section in self.sections
            for line in section.lines
        ]
        if len(set(line_ids)) != len(line_ids):
            raise ValueError("GUI line ids must be globally unique")


def quote_gui_text(value: str) -> str:
    """Render exact diagnostic text with visible whitespace and controls."""

    if not isinstance(value, str):
        raise TypeError("quoted GUI text must be a string")
    rendered: list[str] = []
    index = 0
    while index < len(value):
        character = value[index]
        if character == "\r":
            if index + 1 < len(value) and value[index + 1] == "\n":
                rendered.append("[NEWLINE]")
                index += 2
                continue
            rendered.append("[CR]")
            index += 1
            continue
        if character == "\n":
            rendered.append("[NEWLINE]")
            index += 1
            continue
        if character == "\t":
            rendered.append("[TAB]")
            index += 1
            continue
        if character == "\uFEFF":
            rendered.append("[U+FEFF]")
            index += 1
            continue
        if character == " ":
            end = index + 1
            while end < len(value) and value[end] == " ":
                end += 1
            count = end - index
            if count >= 2:
                rendered.append(f"[SPACE x{count}]")
            elif index == 0 or end == len(value):
                rendered.append("[SPACE]")
            else:
                rendered.append(" ")
            index = end
            continue
        if character == "\\":
            rendered.append("\\\\")
        elif character == '"':
            rendered.append('\\"')
        elif unicodedata.category(character) == "Cc":
            rendered.append(f"[U+{ord(character):04X}]")
        else:
            rendered.append(character)
        index += 1
    return '"' + "".join(rendered) + '"'


def build_gui_explanation(
    explanation: UtteranceExplanation,
) -> GuiExplanation:
    """Build an immutable presentation without consulting runtime state."""

    if not isinstance(explanation, UtteranceExplanation):
        raise TypeError(
            "GUI presentation requires an UtteranceExplanation snapshot"
        )
    integrity: list[str] = []
    sections: list[GuiSection] = []
    builders = (
        _recognition_lines,
        _arbitration_payload_lines,
        _context_lines,
        _replacement_lines,
        _execution_lines,
    )
    for section_id, title, builder in (
        ("recognition", "Fast recognition and quality", builders[0]),
        ("arbitration", "Arbitration and payload", builders[1]),
        ("context", "Effective context and application hints", builders[2]),
        ("replacements", "Automatic replacements", builders[3]),
        ("execution", "Execution and retained dictation state", builders[4]),
    ):
        lines = builder(explanation.entries, integrity)
        if lines:
            sections.append(_section(section_id, title, lines))

    raw_outcome_lines: list[GuiLine] = []
    for entry in explanation.entries:
        if _known_entry_code(entry.code):
            continue
        raw_outcome_lines.append(
            _line(
                entry,
                line_id=f"integrity.raw.{entry.sequence}",
                role="detail",
                tone="warning",
                label="Raw evidence",
                sentence=_raw_evidence_sentence(entry),
                values=_all_field_values(entry),
            )
        )
        integrity.append(
            f"Unknown explanation code retained: {entry.code}"
        )

    outcome_lines = _outcome_lines(explanation, integrity)
    outcome_lines.extend(raw_outcome_lines)
    if outcome_lines:
        sections.append(
            _section(
                "outcome",
                "Authoritative outcome and explanation integrity",
                outcome_lines,
            )
        )
    timing_lines = _timing_lines(explanation.entries)
    if timing_lines:
        sections.append(_section("timing", "Timing ledger", timing_lines))

    return GuiExplanation(
        utterance_id=explanation.utterance_id,
        revision=explanation.revision,
        finalized=explanation.finalized,
        terminal_status=explanation.terminal_status,
        terminal_tone=_terminal_tone(explanation.terminal_status),
        diagnostic_only_revision=explanation.diagnostic_only_revision,
        integrity_messages=tuple(dict.fromkeys(integrity)),
        sections=tuple(sections),
    )


def render_gui(model: GuiExplanation) -> str:
    """Render the structured GUI model as deterministic plain text."""

    if not isinstance(model, GuiExplanation):
        raise TypeError("GUI renderer requires a GuiExplanation")
    terminal = model.terminal_status or "pending"
    lines = [
        (
            f"utterance {model.utterance_id} "
            f"(revision {model.revision}, {terminal})"
        )
    ]
    for section in model.sections:
        lines.append(section.title)
        for line in section.lines:
            prefix = "  " if line.role == "headline" else "    "
            late = "late: " if line.late else ""
            lines.append(
                f"{prefix}{late}{_SYMBOLS[line.tone]} "
                f"{line.label}: {line.sentence}"
            )
            if line.evidence:
                lines.append(
                    f"{prefix}  evidence: "
                    + "; ".join(
                        _render_evidence(reference)
                        for reference in line.evidence
                    )
                )
            if line.values:
                lines.append(
                    f"{prefix}  values: "
                    + "; ".join(_render_value(value) for value in line.values)
                )
    return "\n".join(lines)


def render_gui_delta(
    previous: GuiExplanation,
    current: GuiExplanation,
) -> str:
    """Render only new or changed semantic lines in a later revision."""

    if previous.utterance_id != current.utterance_id:
        raise ValueError("GUI delta explanations belong to different utterances")
    if current.revision < previous.revision:
        raise ValueError("GUI delta revisions must be monotonic")
    previous_lines = {
        line.line_id: line
        for section in previous.sections
        for line in section.lines
    }
    changed = [
        line
        for section in current.sections
        for line in section.lines
        if previous_lines.get(line.line_id) != line
    ]
    lines: list[str] = []
    for line in changed:
        lines.append(
            f"late: {_SYMBOLS[line.tone]} {line.label}: {line.sentence}"
        )
        if line.evidence:
            lines.append(
                "  evidence: "
                + "; ".join(
                    _render_evidence(reference)
                    for reference in line.evidence
                )
            )
        if line.values:
            lines.append(
                "  values: "
                + "; ".join(_render_value(value) for value in line.values)
            )
    return "\n".join(lines)


def _recognition_lines(
    entries: tuple[ExplanationEntry, ...],
    integrity: list[str],
) -> list[GuiLine]:
    lines: list[GuiLine] = []
    immediate = {
        _fields(entry).get("source", entry.group or ""): entry
        for entry in entries
        if entry.code.startswith("recognition.immediate.")
    }
    configured: list[str] = []
    admitted: list[str] = []
    enabled: set[str] = set()
    for entry in immediate.values():
        fields = _fields(entry)
        configured.extend(_list_field(fields.get("configured_sources")))
        admitted.extend(_list_field(fields.get("admitted_sources")))
        enabled.update(_list_field(fields.get("enabled_sources")))
    show_active = any(
        _fields(entry).get("routing_mode") in {"show_transient", "show_sticky"}
        for entry in immediate.values()
    )
    grid_active = any(
        _fields(entry).get("routing_mode") in {"grid_transient", "grid_sticky"}
        for entry in immediate.values()
    )
    source_order = configured or (
        ["general", "command_bias"] if "command_bias" in immediate else list(immediate)
    )
    if show_active or grid_active:
        # Modal routes replace the command lane; globally enabled lanes need no result.
        source_order = admitted or list(immediate)
    sources = tuple(
        source
        for source in dict.fromkeys(source_order)
        # Modal lanes are configured globally but only run in their active mode.
        if (source != "show_number" or show_active)
        and (source != "grid_label" or grid_active)
    )
    trace_by_group = {
        entry.group: entry
        for entry in entries
        if entry.code.startswith("recognition.trace.")
    }
    for source in sources:
        source_entry = immediate.get(source)
        label = _live_label(source)
        if source_entry is None:
            if source not in enabled and source not in admitted:
                # The command lane is an optional recognizer, not the command
                # system itself; make its degraded fallback state explicit.
                disabled_sentence = (
                    "unavailable after an earlier deadline miss; commands remain "
                    "enabled through the general recognizer"
                    if source == "command_bias"
                    else "configured but disabled"
                )
                lines.append(
                    GuiLine(
                        line_id=f"recognition.{source}",
                        role="headline",
                        outcome="skipped",
                        tone=("warning" if source == "command_bias" else "muted"),
                        label=label,
                        sentence=disabled_sentence,
                        values=(),
                        evidence=(),
                    )
                )
            else:
                message = (
                    f"Configured recognition lane {source!r} has no terminal "
                    "evidence"
                )
                integrity.append(message)
                lines.append(
                    GuiLine(
                        line_id=f"recognition.{source}",
                        role="headline",
                        outcome="failed",
                        tone="error",
                        label=label,
                        sentence="configured, but no terminal result was recorded",
                        values=(),
                        evidence=(),
                    )
                )
            continue
        fields = _fields(source_entry)
        status = fields.get("status", source_entry.reason or "unknown")
        trace = trace_by_group.get(source_entry.group)
        if status != "success":
            sentence = RECOGNITION_STATUS_WORDING.get(
                status,
                f"recognition status {status}",
            )
            if (
                source == "command_bias"
                and status
                in {
                    "deadline_exceeded",
                    "disabled",
                    "stopped",
                    "recognizer_error",
                    "source_overloaded",
                    "overflow",
                }
            ):
                sentence += (
                    "; commands remain enabled through the general recognizer"
                )
            lines.append(
                _line(
                    source_entry,
                    line_id=f"recognition.{source}",
                    label=label,
                    sentence=sentence,
                    values=(
                        GuiDisplayValue(
                            f"recognition.{source}.status",
                            status,
                        ),
                    ),
                )
            )
            continue
        lines.append(
            _recognition_success_line(source_entry, trace, source, integrity)
        )

    lines = [
        _modal_recognition_line(line, entries)
        if line.line_id in {"recognition.grid_label", "recognition.show_number"} else line
        for line in lines
    ]

    for entry in entries:
        if entry.code != "recognition.quality.q0":
            continue
        line = _quality_line(entry, entries, integrity)
        if line is not None:
            lines.append(line)
    for entry in entries:
        if entry.code != "recognition.quality_suppressed.q0":
            continue
        fields = _fields(entry)
        lateness = fields.get("deadline_lateness_ms", "unknown")
        trace = _matching_trace(entry, entries)
        comparison = _trace_published(trace)
        values: list[GuiDisplayValue] = [
            GuiDisplayValue("quality.q0.lateness_ms", lateness),
        ]
        suffix = ""
        if comparison is not None:
            values.append(
                GuiDisplayValue(
                    "quality.q0.late_text",
                    comparison,
                    quoted=True,
                    compare_to="recognition.general.published",
                )
            )
            suffix = f"; unused result was {_quoted(comparison)}"
        lines.append(
            _line(
                entry,
                line_id=f"quality.q0.late.{_id_fragment(entry.group)}",
                role="detail",
                tone="muted",
                label="High Accuracy",
                sentence=(
                    f"Result arrived {lateness} ms too late and was not used"
                    f"{suffix}"
                ),
                values=tuple(values),
            )
        )
    formatting = _last(entries, "formatting.mixed_text")
    if formatting is not None:
        punctuation = _punctuation_line(formatting, integrity)
        if punctuation is not None:
            # Spoken punctuation is interpreted after the selected recognition
            # text is final, but before smart outer-boundary insertion.
            lines.append(punctuation)
    return lines


def _punctuation_line(
    formatting: ExplanationEntry,
    integrity: list[str],
) -> GuiLine | None:
    fields = _fields(formatting)
    count = _int_field(
        fields.get("punctuation_replacement_count"),
        integrity,
        "punctuation replacement count",
    )
    if count == 0:
        return None

    replacements: list[str] = []
    values: list[GuiDisplayValue] = []
    for index in range(count):
        spoken = fields.get(f"punctuation_{index}_spoken")
        rendered = fields.get(f"punctuation_{index}_rendered")
        origin_id = fields.get(f"punctuation_{index}_origin_id")
        if spoken is None or rendered is None or origin_id is None:
            integrity.append(
                f"punctuation replacement {index} is missing exact evidence"
            )
            continue
        replacements.append(f"{_quoted(spoken)} to {_quoted(rendered)}")
        values.extend(
            (
                GuiDisplayValue(
                    f"punctuation.{index}.spoken",
                    spoken,
                    quoted=True,
                ),
                GuiDisplayValue(
                    f"punctuation.{index}.rendered",
                    rendered,
                    quoted=True,
                ),
                GuiDisplayValue(
                    f"punctuation.{index}.origin_id",
                    origin_id,
                ),
            )
        )
    if not replacements:
        return None
    if len(replacements) == 1:
        replacement_sentence = replacements[0]
    elif len(replacements) == 2:
        replacement_sentence = " and ".join(replacements)
    else:
        replacement_sentence = (
            ", ".join(replacements[:-1]) + ", and " + replacements[-1]
        )
    return _line(
        formatting,
        line_id="recognition.punctuation",
        role="detail",
        label="Punctuation",
        sentence=f"converted {replacement_sentence}",
        values=tuple(values),
    )


# How a learned correction's kind reads on a replacement line.
_LEARNED_KIND_WORDING = {
    "homophone": "homophone",
    "variant": "spelling variant",
    "sound_alike": "sound-alike",
    "vocabulary": "vocabulary word",
}
_LEXICON_REPLACEMENT_VALUES = (
    "heard", "visible", "written", "source", "entry", "matched_spelling",
    "matched_source", "match", "similarity", "score", "learned_id",
    "learned_kind", "final_span",
)
_LITERAL_REPLACEMENT_VALUES = (
    "matched", "rendered", "form", "written", "layer", "entry", "customized",
    "span",
)
_RankedLine: TypeAlias = tuple[tuple[int, int, int], GuiLine]


def _replacement_lines(
    entries: tuple[ExplanationEntry, ...],
    integrity: list[str],
) -> list[GuiLine]:
    """One line per automatic replacement that changed the inserted text, in text order.

    Literal-vetoed, unchanged, and merely offered matches stay in Copy's
    formatting fields only; spoken punctuation and numbers have their own lines.
    """

    formatting = _last(entries, "formatting.mixed_text")
    if formatting is None:
        return []
    fields = _fields(formatting)
    ranked: list[_RankedLine] = []
    for index in range(
        _int_field(fields.get("lexicon_decision_count"), integrity, "lexicon decision count")
    ):
        lexicon = _lexicon_replacement_line(formatting, fields, index, integrity)
        if lexicon is not None:
            ranked.append(lexicon)
    for index in range(
        _int_field(
            fields.get("replacement_decision_count"), integrity, "replacement decision count"
        )
    ):
        literal = _literal_replacement_line(formatting, fields, index, integrity)
        if literal is not None:
            ranked.append(literal)
    return [line for _position, line in sorted(ranked, key=lambda value: value[0])]


def _lexicon_replacement_line(
    formatting: ExplanationEntry,
    fields: dict[str, str],
    index: int,
    integrity: list[str],
) -> _RankedLine | None:
    prefix = f"lexicon_{index}_"
    if fields.get(prefix + "disposition") != "applied":
        return None
    heard = fields.get(prefix + "heard")
    visible = fields.get(prefix + "visible")
    start = _span_start(fields.get(prefix + "final_span"))
    source = fields.get(prefix + "source")
    if heard is None or visible in {None, "none"} or start is None or source is None:
        integrity.append(f"applied lexicon decision {index} is missing exact evidence")
        return None
    assert visible is not None
    if heard == visible:
        # Matched, but it wrote back exactly what was heard: nothing changed.
        return None
    exact = fields.get(prefix + "match") == "exact"
    # Worded as the vocabulary manager names an entry's extra spellings.
    match_note = (
        "sounds-like spelling"
        if exact and fields.get(prefix + "matched_source") == "sounds_like"
        else "exact spelling"
        if exact
        else f"sound match {_two_places(fields.get(prefix + 'similarity'))}"
    )
    if source == "learned":
        kind = fields.get(prefix + "learned_kind", "none")
        label = "Learned"
        note = f"{_LEARNED_KIND_WORDING.get(kind, kind.replace('_', ' '))}, learned from correct that"
    elif source == "vocabulary" and fields.get(prefix + "matched_source") == "learned":
        # The heard form was taught by `correct that`; the authored entry alone
        # would not have matched it.
        label = "Learned"
        note = "vocabulary word, learned from correct that"
        if not exact:
            note += f", {match_note}"
    elif source == "vocabulary":
        label = "Vocabulary"
        note = match_note
        if not _missing(fields.get(prefix + "learned_id")):
            # Learned history for this heard form contributed to the score.
            note += ", learned evidence"
    else:
        label = source.replace("_", " ").capitalize()
        note = match_note
    return (start, 0, index), _line(
        formatting,
        line_id=f"replacement.lexicon.{index}",
        label=label,
        sentence=f"{_quoted(heard)} → {_quoted(visible)} ({note})",
        tone="info",
        values=tuple(
            GuiDisplayValue(
                f"replacement.lexicon.{index}.{name}",
                fields[prefix + name],
                quoted=name in {"heard", "visible", "written", "matched_spelling"},
            )
            for name in _LEXICON_REPLACEMENT_VALUES
            if prefix + name in fields
        ),
    )


def _literal_replacement_line(
    formatting: ExplanationEntry,
    fields: dict[str, str],
    index: int,
    integrity: list[str],
) -> _RankedLine | None:
    prefix = f"replacement_{index}_"
    if fields.get(prefix + "outcome") != "substituted":
        return None
    matched = fields.get(prefix + "matched")
    rendered = fields.get(prefix + "rendered")
    start = _span_start(fields.get(prefix + "span"))
    layer = fields.get(prefix + "layer")
    if matched is None or rendered is None or start is None or layer not in {"shipped", "user"}:
        integrity.append(f"substituted literal replacement {index} is missing exact evidence")
        return None
    if matched == rendered:
        return None
    # Worded as the literal replacement manager words each layer.
    note = (
        "custom"
        if layer == "user"
        else "built-in, customized"
        if fields.get(prefix + "customized") == "true"
        else "built-in"
    )
    return (start, 1, index), _line(
        formatting,
        line_id=f"replacement.literal.{index}",
        label="Literal",
        sentence=f"{_quoted(matched)} → {_quoted(rendered)} ({note})",
        tone="info",
        values=tuple(
            GuiDisplayValue(
                f"replacement.literal.{index}.{name}",
                fields[prefix + name],
                quoted=name in {"matched", "rendered", "form", "written"},
            )
            for name in _LITERAL_REPLACEMENT_VALUES
            if prefix + name in fields
        ),
    )


def _span_start(value: str | None) -> int | None:
    start, separator, _end = (value or "").partition(":")
    return int(start) if separator and start.isdigit() else None


def _two_places(value: str | None) -> str:
    try:
        return f"{float(value or ''):.2f}"
    except ValueError:
        return "unavailable"


def _recognition_success_line(
    entry: ExplanationEntry,
    trace: ExplanationEntry | None,
    source: str,
    integrity: list[str],
) -> GuiLine:
    fields = _fields(entry)
    values: list[GuiDisplayValue] = []
    if trace is None:
        published = fields.get("text", "redacted_or_unavailable")
        sentence = _quoted_or_unavailable(published)
        integrity.append(
            f"{entry.code} has no RecognitionTextTrace projection"
        )
        values.append(
            GuiDisplayValue(
                f"recognition.{source}.published",
                published,
                quoted=not _missing(published),
            )
        )
    else:
        trace_fields = _fields(trace)
        raw = trace_fields.get("raw", "unavailable")
        canonical = trace_fields.get("canonical", "unavailable")
        published = trace_fields.get("published", "unavailable")
        count = _int_field(
            trace_fields.get("casing_repair_count"),
            integrity,
            f"{trace.code}.casing_repair_count",
        )
        sentence = _quoted_or_unavailable(raw)
        if canonical != raw and not _missing(canonical):
            sentence += f" (canonical: {_quoted_or_unavailable(canonical)})"
        if (
            (published != canonical or count > 0)
            and not _missing(published)
        ):
            sentence += f" (cased: {_quoted_or_unavailable(published)})"
        values.extend(
            (
                GuiDisplayValue(
                    f"recognition.{source}.raw",
                    raw,
                    quoted=not _redacted(raw),
                ),
                GuiDisplayValue(
                    f"recognition.{source}.canonical",
                    canonical,
                    quoted=not _redacted(canonical),
                ),
                GuiDisplayValue(
                    f"recognition.{source}.published",
                    published,
                    quoted=not _redacted(published),
                ),
                GuiDisplayValue(
                    f"recognition.{source}.casing_repair_count",
                    str(count),
                ),
            )
        )
    return _line(
        entry,
        line_id=f"recognition.{source}",
        label=_live_label(source),
        sentence=sentence,
        values=tuple(values),
        extra_evidence=(() if trace is None else (trace,)),
    )


def _modal_recognition_line(
    line: GuiLine,
    entries: tuple[ExplanationEntry, ...],
) -> GuiLine:
    """Attach the recorded grid or Show label and final outcome to its ASR row."""

    show_number = line.line_id == "recognition.show_number"
    result_codes = (
        {"routing.show_recognition"} if show_number else {"grid.action", "grid.recognition", "grid.shift"}
    )
    result = next(
        (entry for entry in reversed(entries)
         if entry.code in result_codes),
        None,
    )
    if result is None:
        return line
    fields = _fields(result)
    if show_number and fields.get("disposition") in {"turn_off", "fall_through"}:
        # Show controls and legacy comparative results do not attempt a cell action.
        return line
    prefix = line.line_id
    text = next(
        (value.text for value in line.values if value.key in {
            f"{prefix}.raw", f"{prefix}.published",
        }),
        fields.get("constrained_text" if show_number else "constrained", "unavailable"),
    )
    sentence = _quoted_or_unavailable(text)
    reason = result.reason or (
        "show_resolution_failed" if show_number else "grid_resolution_failed"
    )
    values = [*line.values, GuiDisplayValue(f"{prefix}.reason", reason)]
    label_key = "number" if show_number else "label"
    label = fields.get(label_key)
    if label is not None and not _missing(label):
        # Use the runtime's resolved label; reparsing could disagree with its rules.
        sentence += f" → {label}"
        values.append(GuiDisplayValue(f"{prefix}.resolved_{label_key}", label))
    shift = result.code == "grid.shift"
    current_pointer = (
        fields.get("disposition") == "pointer_executed"
        if show_number
        else result.code == "grid.action" and (label is None or _missing(label))
    )
    failed = reason != ("show_click_success" if show_number else
                        "grid_shift_success" if shift else "grid_action_success")
    if failed:
        code, separator, detail = reason.partition(":")
        wording_registry = SHOW_ERROR_WORDING if show_number else GRID_ERROR_WORDING
        wording = wording_registry.get(code, code.replace("_", " ").capitalize())
        error = f"Error: {wording}"
        if separator:
            error += f": {detail.strip()}"
        sentence += f" → {error}"
        values.append(GuiDisplayValue(f"{prefix}.error", error))
    elif shift:
        sequence_length = fields.get("sequence_length")
        success = (
            f"Shifted {sequence_length} steps; last {fields.get('direction', '?')} "
            f"{fields.get('step_px', '?')} px"
            if sequence_length not in {None, "1", 1}
            else f"Shifted {fields.get('direction', '?')} {fields.get('step_px', '?')} px"
        )
        sentence += f" → {success}"
        values.append(GuiDisplayValue(f"{prefix}.success", success))
        for name in ("direction", "step_px", "offset_x_px", "offset_y_px"):
            values.append(GuiDisplayValue(f"{prefix}.{name}", fields.get(name, "unavailable")))
    elif current_pointer:
        sentence += " → Clicked at current pointer"
        values.append(GuiDisplayValue(f"{prefix}.success", "Clicked at current pointer"))
    else:
        # Only a completed cell action confirms more than a syntactically valid label.
        sentence += " → Valid cell"
        values.append(GuiDisplayValue(f"{prefix}.success", "Valid cell"))
    return replace(
        line,
        sentence=sentence,
        outcome="failed" if failed else line.outcome,
        tone="error" if failed else line.tone,
        values=tuple(values),
        evidence=(*line.evidence, _evidence(result)),
        late=line.late or result.late,
    )


def _quality_line(
    entry: ExplanationEntry,
    entries: tuple[ExplanationEntry, ...],
    integrity: list[str],
) -> GuiLine | None:
    fields = _fields(entry)
    purpose = fields.get("purpose", "unknown")
    status = fields.get("status", "unknown")
    use = fields.get("use", "unknown")
    reason = entry.reason or status
    if purpose != "whole_utterance":
        integrity.append(
            f"Q0 entry has incompatible purpose {purpose!r}"
        )
    if use in {"disabled", "not_permitted"} or status in {
        "disabled",
        "not_permitted",
    }:
        return None
    if use == "discarded_q0" and _closed_control_evidence(entries):
        return None
    trace = _matching_trace(entry, entries)
    text = _trace_published(trace) or fields.get(
        "text",
        "redacted_or_unavailable",
    )
    dispute = _last(entries, "arbitration.formatting_dispute")
    fallback = dispute or _last(entries, "routing.quality_command_fallback")
    fallback_fields = {} if fallback is None else _fields(fallback)
    values = (
        GuiDisplayValue("quality.q0.status", status),
        GuiDisplayValue("quality.q0.use", use),
        GuiDisplayValue("quality.q0.fallback_decision", fallback_fields.get("decision", "unavailable")),
        GuiDisplayValue("quality.q0.fallback_reason", fallback_fields.get("reason", "unavailable")),
        GuiDisplayValue(
            "quality.q0.text",
            text,
            quoted=not _missing(text),
            compare_to=(
                "recognition.general.published"
                if use in {"fast_plain_payload", "whole_utterance_candidate"}
                else None
            ),
        ),
    )
    tone: GuiTone = _OUTCOME_TONE[entry.outcome]
    role: GuiLineRole = "headline"
    if use == "whole_utterance_candidate":
        decision = fallback_fields.get("decision")
        fallback_reason = fallback_fields.get("reason", "unavailable")
        if dispute is not None:
            used = decision == "quality"
            sentence = (
                f"{_quoted_or_unavailable(text)} — Resolved the formatting dispute"
                if used else f"{_quoted_or_unavailable(text)} — Not used ({fallback_reason})"
            )
            tone = "success" if used else "warning"
        elif decision == "command":
            sentence = f"{_quoted_or_unavailable(text)} — Recognized as a command after fast recognition missed"
            tone = "success"
        elif decision == "dictation":
            sentence = f"{_quoted_or_unavailable(text)} — Used as dictation (command fallback: {fallback_reason})"
            tone = "info"
        elif decision == "aborted":
            sentence = f"{_quoted_or_unavailable(text)} — Not used ({fallback_reason})"
            tone = "warning"
        else:
            sentence = f"{_quoted_or_unavailable(text)} — Available for command or dictation routing"
            tone = "info"
    elif use == "fast_plain_payload":
        fast_text = _published_recognition_source_text(entries, "general")
        if fast_text is None:
            sentence = f"{_quoted_or_unavailable(text)} — Used as the final text"
        elif fast_text == text:
            sentence = (
                f"{_quoted_or_unavailable(text)} — Agreed with fast "
                "recognition and was used"
            )
        else:
            sentence = (
                f"{_quoted_or_unavailable(text)} — Overrode the fast "
                f"recognition result {_quoted(fast_text)}"
            )
        tone = "success"
    elif use == "general_fallback":
        if reason == "quality_deadline":
            sentence = "Too slow; the fast recognition result was used instead"
        else:
            sentence = (
                "Unavailable; the fast recognition result was used instead"
            )
        tone = "warning"
    elif use == "revision_eligible":
        sentence = (
            f"{_quoted_or_unavailable(text)} — Arrived after the action and "
            "was not used"
        )
        role = "detail"
        tone = "info"
    elif use == "discarded_because_payload" and status == "cancelled":
        # Explicit payloads replace whole-utterance Q0 with a prefix-free restart.
        program = _last(entries, "routing.program_resolved")
        owner = None if program is None else _fields(program).get("payload_owner")
        if owner == "open_tail_command":
            sentence = "Focused on the words after the command"
        elif owner == "directive_prefix":
            sentence = "Focused on the dictated words after the command prefix"
        else:
            sentence = "Focused on this command's dictated words"
        role = "detail"
        tone = "muted"
    elif status in {"cancelled", "stopped"}:
        sentence = RECOGNITION_STATUS_WORDING.get(status, status)
        role = "detail"
        tone = "muted"
    elif use == "discarded_q0":
        sentence = "Not needed for this command"
        role = "detail"
        tone = "muted"
    elif use == "discarded_because_payload":
        sentence = "A command-specific text result was used instead"
        role = "detail"
        tone = "muted"
    else:
        sentence = f"status={status}, use={use}, reason={reason}"
        integrity.append(
            f"Unrecognized Q0 disposition: {status}/{use}/{reason}"
        )
        tone = "warning"
    return _line(
        entry,
        line_id=f"quality.q0.{_id_fragment(entry.group)}",
        role=role,
        tone=tone,
        label="High Accuracy",
        sentence=sentence,
        values=values,
        extra_evidence=(() if trace is None else (trace,)),
    )


def _arbitration_payload_lines(
    entries: tuple[ExplanationEntry, ...],
    integrity: list[str],
) -> list[GuiLine]:
    lines: list[GuiLine] = []
    arbitration = _last(entries, "recognition.arbitrated")
    program = _last(entries, "routing.program_resolved")
    matched = _last(entries, "routing.command_matched")
    rejected = _last(entries, "routing.command_rejected")
    dispute = _last(entries, "arbitration.formatting_dispute")
    if dispute is not None:
        fields = _fields(dispute)
        decision = fields.get("decision")
        reason = fields.get("reason", "unavailable")
        sentence = (
            "High accuracy resolved the leading directives and dictation boundary"
            if decision == "quality"
            else f"Used general recognition for the formatting dispute ({reason})"
            if decision == "general_fallback"
            else f"Formatting dispute resolution stopped ({reason})"
        )
        lines.append(_line(
            dispute, line_id="arbitration.formatting_dispute", label="Formatting",
            tone="success" if decision == "quality" else "warning",
            sentence=sentence,
            values=tuple(GuiDisplayValue(f"formatting_dispute.{name}", value)
                         for name, value in fields.items()),
        ))
    if arbitration is not None:
        lines.append(
            _arbitration_line(
                arbitration,
                program,
                matched,
                entries,
                integrity,
            )
        )
        timing = _fields(arbitration).get(
            "endpoint_to_selected_plan_ms"
        )
        if timing is not None and not _missing(timing):
            lines.append(
                _line(
                    arbitration,
                    line_id="arbitration.timing",
                    role="detail",
                    tone="info",
                    label="Timing",
                    sentence=(
                        f"endpoint to selected plan: {timing} ms"
                    ),
                    values=(
                        GuiDisplayValue(
                            "timing.endpoint_to_selected_plan_ms",
                            timing,
                        ),
                    ),
                )
            )
    if matched is not None:
        fields = _fields(matched)
        command_id = fields.get("command_id", "unknown")
        lines.append(
            _line(
                matched,
                line_id="routing.command",
                role="detail",
                tone="info",
                label="Route",
                sentence=f"selected command {command_id}",
                values=(
                    GuiDisplayValue("routing.command_id", command_id),
                    GuiDisplayValue(
                        "routing.repairs",
                        fields.get("repairs", "none"),
                    ),
                    GuiDisplayValue(
                        "routing.selected_text",
                        fields.get("selected_text", "unavailable"),
                        quoted=not _missing(fields.get("selected_text")),
                    ),
                ),
            )
        )
    if program is not None:
        fields = _fields(program)
        detail_code = fields.get("reserved_refusal_detail_code")
        if not _missing(detail_code):
            matching_rejection = (
                rejected
                if rejected is not None
                and rejected.reason == program.reason
                else None
            )
            wording = SPELL_DETAIL_WORDING.get(
                detail_code or "",
                f"Spell was rejected ({detail_code})",
            )
            if fields.get("reserved_refusal_command_id") == "text.acronym":
                # Keep the shared spelling details but name the uppercase command.
                wording = wording.replace("Spell", "Acronym", 1)
            lines.append(
                _line(
                    program,
                    line_id="routing.spell_refusal",
                    tone="warning",
                    label="Command rejected",
                    sentence=wording,
                    values=(
                        GuiDisplayValue(
                            "routing.spell.detail_code",
                            detail_code or "unknown",
                        ),
                        GuiDisplayValue(
                            "routing.spell.token_count",
                            fields.get(
                                "reserved_refusal_token_count",
                                "0",
                            ),
                        ),
                        GuiDisplayValue(
                            "routing.spell.item_count",
                            fields.get(
                                "reserved_refusal_item_count",
                                "0",
                            ),
                        ),
                        GuiDisplayValue(
                            "routing.spell.output_count",
                            fields.get(
                                "reserved_refusal_output_count",
                                "0",
                            ),
                        ),
                    ),
                    subcode=detail_code,
                    extra_evidence=(
                        ()
                        if matching_rejection is None
                        else (matching_rejection,)
                    ),
                )
            )
        lines.extend(_payload_lines(program, entries, integrity))
    if rejected is not None and not (
        program is not None
        and not _missing(
            _fields(program).get("reserved_refusal_detail_code")
        )
        and rejected.reason == program.reason
    ):
        target = _last(entries, "context.text_target_resolution")
        if target is not None and _fields(target).get("command_id") != _fields(rejected).get(
            "command_id"
        ):
            target = None
        lines.append(_rejection_line(rejected, target))
        details = _rejection_detail_line(rejected, target)
        if details is not None:
            lines.append(details)
    return lines


def _closed_control_evidence(
    entries: tuple[ExplanationEntry, ...],
) -> bool:
    arbitration = _last(entries, "recognition.arbitrated")
    if arbitration is not None:
        fields = _fields(arbitration)
        if fields.get("selected_shape") in {"closed", "open_window"}:
            return True
    program = _last(entries, "routing.program_resolved")
    return program is not None and not _missing(
        _fields(program).get("reserved_refusal_command_id")
    )


def _arbitration_line(
    entry: ExplanationEntry,
    program: ExplanationEntry | None,
    matched: ExplanationEntry | None,
    entries: tuple[ExplanationEntry, ...],
    integrity: list[str],
) -> GuiLine:
    fields = _fields(entry)
    status = fields.get("status", "unknown")
    source = fields.get("selected_source", "unavailable")
    shape = fields.get("selected_shape", "unavailable")
    deduplicated = fields.get("deduplicated") == "true"
    reason = entry.reason or fields.get("reason", "unknown")
    program_form = (
        "unavailable"
        if program is None
        else _fields(program).get("program_form", "unavailable")
    )
    if status == "selected":
        if shape == "free_text":
            if program_form == "open_tail_command_payload":
                command_ids = (
                    ""
                    if program is None
                    else _fields(program).get("command_ids", "")
                )
                sentence = f"Command with text: {command_ids or 'unknown'}"
            else:
                sentence = "Free text"
        elif shape in {"closed", "open_window"}:
            matched_fields = {} if matched is None else _fields(matched)
            window_title = matched_fields.get("window_title")
            tie_break = matched_fields.get("window_tie_break_class")
            if program_form == "closed_commands" and program is not None:
                # The selected program owns the route, not a preliminary text capture.
                command_ids = _fields(program).get("command_ids", "unknown")
                sentence = "Command chain: " + command_ids.replace(",", " → ")
                if deduplicated:
                    sentence += " (both recognizers agreed)"
            elif not _missing(window_title):
                sentence = (
                    f"Exact command (window {_quoted(window_title or '')}, "
                    f"{(tie_break or 'unknown').replace('_', ' ')})"
                )
            elif deduplicated:
                sentence = "Exact command (both recognizers agreed)"
            elif source == "command_bias":
                sentence = "Exact command (command recognizer)"
            elif source == "general":
                sentence = "Exact command (general recognizer provided fallback)"
            else:
                sentence = "Exact command"
        else:
            sentence = f"Selected candidate ({reason})"
            integrity.append(
                "Selected arbitration event lacks a typed command shape"
            )
        if source == "quality":
            sentence += " (high-accuracy fallback)"
    elif status == "no_action":
        heard = _published_immediate_text(entries)
        immediate_statuses = {
            _fields(value).get("status", value.reason or "unknown")
            for value in entries
            if value.code.startswith("recognition.immediate.")
        }
        if heard is not None:
            sentence = f"No action — heard: {_quoted(heard)}"
        elif immediate_statuses and immediate_statuses <= {"no_speech", "no_text"}:
            sentence = "Nothing recognized"
        else:
            sentence = (
                "No action: "
                + ARBITRATION_REASON_WORDING.get(reason, reason)
            )
    elif status == "recognition_ambiguous":
        sentence = (
            "No action: "
            + ARBITRATION_REASON_WORDING.get(
                reason,
                "recognizers disagree in an incompatible way",
            )
        )
    elif status == "recognition_context_stale":
        sentence = "No action: the window list changed during the utterance"
    elif status == "program_rejected":
        sentence = (
            "Command rejected: "
            + ROUTING_REASON_WORDING.get(
                reason,
                ARBITRATION_REASON_WORDING.get(reason, reason),
            )
        )
    else:
        sentence = f"{status}: {reason}"
        integrity.append(f"Unknown arbitration status retained: {status}")
    return _line(
        entry,
        line_id="arbitration.headline",
        label="Decision",
        sentence=sentence,
        values=(
            GuiDisplayValue("arbitration.status", status),
            GuiDisplayValue("arbitration.reason", reason),
            GuiDisplayValue("arbitration.selected_source", source),
            GuiDisplayValue("arbitration.selected_shape", shape),
            GuiDisplayValue("arbitration.program_form", program_form),
            GuiDisplayValue(
                "arbitration.deduplicated",
                "true" if deduplicated else "false",
            ),
        ),
    )


def _payload_lines(
    program: ExplanationEntry,
    entries: tuple[ExplanationEntry, ...],
    integrity: list[str],
) -> list[GuiLine]:
    fields = _fields(program)
    owner = fields.get("payload_owner", "unavailable")
    if _missing(owner):
        return []
    lines: list[GuiLine] = []
    quality = _last(entries, "recognition.quality.qpayload")
    dispute = _last(entries, "arbitration.formatting_dispute")
    fallback = dispute or _last(entries, "routing.quality_command_fallback")
    fallback_fields = {} if fallback is None else _fields(fallback)
    if (
        fields.get("source") == "quality"
        and fallback is not None
        and fallback_fields.get("decision") in {"command", "quality"}
        and not _missing(fallback_fields.get("payload_text"))
    ):
        # The runtime records the exact Q0 slice; the GUI never guesses a command boundary.
        text = fallback_fields["payload_text"]
        lines.append(_line(
            fallback,
            line_id="payload.selected",
            tone="success",
            label="Dictation Text" if dispute is not None else "Command Text",
            sentence=f"{_quoted_or_unavailable(text)} (from the high-accuracy phrase)",
            values=(
                GuiDisplayValue("payload.owner", owner),
                GuiDisplayValue("payload.use", "whole_utterance_candidate"),
                GuiDisplayValue("payload.text", text, quoted=True),
                GuiDisplayValue("payload.token_start", fallback_fields.get("payload_token_start", "unavailable")),
                GuiDisplayValue("payload.token_end", fallback_fields.get("payload_token_end", "unavailable")),
            ),
        ))
    if quality is not None:
        quality_fields = _fields(quality)
        use = quality_fields.get("use", "unknown")
        status = quality_fields.get("status", "unknown")
        reason = quality.reason or status
        trace = _matching_trace(quality, entries)
        text = _trace_published(trace) or quality_fields.get(
            "text",
            "redacted_or_unavailable",
        )
        if use == "timely_quality_payload":
            sentence = f"{_quoted_or_unavailable(text)} (high accuracy)"
            tone: GuiTone = "success"
        elif use == "general_fallback":
            unavailable = (
                "timed out"
                if reason == "quality_deadline"
                else "was unavailable"
            )
            sentence = (
                f"{_quoted_or_unavailable(text)} (fast recognition; "
                f"high accuracy {unavailable})"
            )
            tone = "warning"
        elif use == "quality_required_unavailable":
            sentence = (
                "Unavailable — high-accuracy recognition was required, "
                "so the command was not run"
            )
            tone = "warning"
        else:
            sentence = f"status={status}, use={use}, reason={reason}"
            tone = "warning"
            integrity.append(
                f"Unrecognized Qpayload disposition: {status}/{use}/{reason}"
            )
        lines.append(
            _line(
                quality,
                line_id="payload.selected",
                tone=tone,
                label="Command Text",
                sentence=sentence,
                values=(
                    GuiDisplayValue("payload.owner", owner),
                    GuiDisplayValue("payload.use", use),
                    GuiDisplayValue(
                        "payload.text",
                        text,
                        quoted=not _missing(text),
                    ),
                    GuiDisplayValue(
                        "payload.provider_id",
                        quality_fields.get("provider_id", "unavailable"),
                    ),
                    GuiDisplayValue(
                        "payload.model_id",
                        quality_fields.get("model_id", "unavailable"),
                    ),
                ),
                extra_evidence=(() if trace is None else (trace,)),
            )
        )
    boundary_status = fields.get("payload_boundary_status")
    if boundary_status in _PAYLOAD_BOUNDARY_FAILURES:
        lines.append(
            _line(
                program,
                line_id="payload.boundary",
                role="detail",
                tone="warning",
                label="Payload boundary",
                sentence=(
                    "timing was unavailable; exact text fallback was used"
                    if boundary_status == "timing_unavailable"
                    else (
                        "timing evidence was invalid; exact text fallback "
                        "was used"
                    )
                ),
                values=(
                    GuiDisplayValue(
                        "payload.boundary_status",
                        boundary_status,
                    ),
                ),
            )
        )
    elif boundary_status not in {
        None,
        "unavailable",
        "not_computed",
        "whole_utterance",
        "validated",
    }:
        integrity.append(
            f"Unknown payload boundary status retained: {boundary_status}"
        )
    return lines


def _rejection_line(entry: ExplanationEntry, target: ExplanationEntry | None = None) -> GuiLine:
    fields = _fields(entry)
    reason = entry.reason or fields.get("reason", "unknown")
    details = fields.get("details")
    attempted = fields.get("rejected_slot_value")
    attempted_length = fields.get("rejected_slot_value_length", "0")
    attempted_present = not _missing(attempted)
    sentence = ROUTING_REASON_WORDING.get(reason, reason)
    if target is not None:
        target_fields = _fields(target)
        # The typed final query may itself be a word such as "unavailable".
        attempted_present = target_fields.get("query_present") == "true"
        attempted = target_fields.get("query") if attempted_present else None
        search_status = target_fields.get("search_status")
        if search_status == "error":
            sentence = "the text lookup failed"
        elif reason == "text_not_found":
            sentence = (
                "the requested text was not found in the searched " + _text_target_scope(target_fields)
                if search_status == "not_found"
                else "the requested text could not be searched"
                if search_status == "not_attempted"
                else sentence
            )
    values: list[GuiDisplayValue] = [
        GuiDisplayValue("rejection.reason", reason),
    ]
    command_id = fields.get("command_id")
    slot_name = fields.get("rejected_slot_name")
    if not _missing(command_id):
        values.append(
            GuiDisplayValue("rejection.command_id", command_id or "unknown")
        )
    if not _missing(slot_name):
        values.append(
            GuiDisplayValue("rejection.slot_name", slot_name or "unknown")
        )
    if attempted_present:
        displayed = (
            quote_gui_text(attempted or "") if target is not None else _quoted(attempted or "")
        )
        sentence += f": {displayed}"
        values.append(
            GuiDisplayValue(
                "rejection.attempted_value",
                attempted or "",
                quoted=True,
            )
        )
    elif attempted_length not in {"0", "unavailable"}:
        sentence += f": <redacted, length {attempted_length}>"
    if not _missing(details):
        values.append(
            GuiDisplayValue("rejection.details", details or "unknown")
        )
    return _line(
        entry,
        line_id="routing.rejected",
        tone="warning",
        label="Command rejected",
        sentence=sentence,
        values=tuple(values),
        extra_evidence=() if target is None else (target,),
    )


def _rejection_detail_line(
    entry: ExplanationEntry,
    target: ExplanationEntry | None,
) -> GuiLine | None:
    """Keep the specific cause visible without changing the rejection category."""

    if target is None:
        return None
    fields = _fields(entry)
    details = fields.get("details")
    sentence = None if _missing(details) or details == entry.reason else details
    if target is not None and _fields(target).get("search_status") != "matched":
        sentence = _text_target_cause(_fields(target))
    if not sentence:
        return None
    return _line(
        entry,
        line_id="routing.rejection_detail",
        label="Reason",
        role="detail",
        tone="warning",
        sentence=sentence,
        values=(GuiDisplayValue("rejection.details", details or "unavailable"),),
        extra_evidence=() if target is None else (target,),
    )


def _text_target_scope(fields: dict[str, str]) -> str:
    return {
        "document": "captured document",
        "surrounding": "surrounding context",
    }.get(fields.get("search_scope", ""), "context (scope unreported)")


def _text_target_cause(fields: dict[str, str]) -> str:
    """Prefer the typed failure stage and retain concrete resolver error details."""

    code = fields.get("detail_code", "unknown")
    wording = TEXT_TARGET_DETAIL_WORDING.get(code)
    details = fields.get("details")
    if not _missing(details) and code in {
        "resolver_exception", "resolver_result_invalid", "custom_resolver_unreported",
        "quality_payload_required", "capability_unavailable",
    }:
        return f"{wording}: {details}" if wording else details or code
    return wording or (details if not _missing(details) else code) or code


def _text_target_context_lines(entries: tuple[ExplanationEntry, ...]) -> list[GuiLine]:
    """Show the selected lookup snapshot, never an insertion or later observation."""

    entry = _last(entries, "context.text_target_resolution")
    if entry is None:
        return []
    fields = _fields(entry)
    origin = fields.get("capture_source", "unknown")
    summary = (
        "Application context capture was disabled"
        if origin == "disabled"
        else f"Snapshot used for text matching ({origin} capture); before cursor movement"
    )
    if fields.get("search_scope") == "document":
        summary += "; the text below is an adjacent preview of the searched document"
    lines = [
        _line(
            entry,
            line_id="context.text_target.summary",
            label="Matching context",
            role="detail",
            tone="info",
            sentence=summary,
            values=tuple(
                GuiDisplayValue(f"context.text_target.{name}", fields.get(name, "unavailable"))
                for name in (
                    "snapshot_id", "capture_source", "capture_identity_status", "command_id",
                    "slot_name", "edge", "program_id", "candidate_id", "is_password", "editable",
                )
            ),
        )
    ]
    for side, label in (("before", "Before"), ("selected", "Selection"), ("after", "After")):
        line_id = f"context.text_target.{'selection' if side == 'selected' else side}"
        status = fields.get(f"{side}_status", "unavailable")
        present = fields.get(f"{side}_text_present") == "true"
        omitted = fields.get("text_omitted") == "true"
        captured = present and status == "available" and not omitted
        source = "captured" if captured else "unavailable"
        source_label = (
            "Diagnostic text omitted:"
            if omitted
            else context_source_label("captured", origin)
            if captured
            else f"Captured but {status.replace('_', ' ')}:"
            if present
            else "Unavailable"
        )
        text = fields.get(f"{side}_text", "")
        sentence = source_label
        if omitted:
            sentence += f" capture={status}, length={fields.get(f'{side}_length', '0')}"
        elif present:
            # Typed presence distinguishes literal marker-looking text from omission.
            sentence += f" {quote_gui_text(text)}"
        annotations: list[str] = []
        if side == "selected":
            annotations.append({
                "true": "collapsed", "false": "selection present",
            }.get(fields.get("selection_collapsed", ""), "selection state unknown"))
        usage = fields.get(f"{side}_usage", "unreported")
        if usage != "searched":
            annotations.append({
                "not_searched": "not searched",
                "anchor_only": "used to locate the caret in the document",
            }.get(usage, "search usage unreported"))
        if fields.get(f"{side}_truncated") == "true":
            annotations.append("capture truncated")
        if fields.get(f"{side}_approximate") == "true":
            annotations.append("approximate capture")
        if fields.get(f"{side}_edge") == "gapped":
            annotations.append("gap at caret boundary")
        if annotations:
            sentence += " (" + "; ".join(annotations) + ")"
        lines.append(
            _line(
                entry,
                line_id=line_id,
                label=label,
                tone="success" if captured else "muted",
                sentence=sentence,
                values=(
                    GuiDisplayValue(f"{line_id}.text", text, quoted=present),
                    GuiDisplayValue(f"{line_id}.text_present", str(present).lower()),
                    GuiDisplayValue(f"{line_id}.source", source),
                    GuiDisplayValue(f"{line_id}.source_label", source_label),
                    *(
                        GuiDisplayValue(f"{line_id}.{name}", fields.get(f"{side}_{name}", "unknown"))
                        for name in ("status", "field", "usage", "truncated", "approximate", "edge")
                    ),
                ),
            )
        )
    query = (
        quote_gui_text(fields.get("query", ""))
        if fields.get("query_present") == "true"
        else "the requested phrase"
    )
    status = fields.get("search_status", "unreported")
    scope = _text_target_scope(fields)
    if status == "matched":
        search = f"{query} matched in the {scope}"
    elif status == "not_found":
        search = f"{query} was not found in the searched {scope}"
    elif status == "not_attempted":
        search = "Search not attempted: " + _text_target_cause(fields)
    elif status == "error":
        search = "Lookup failed: " + _text_target_cause(fields)
    else:
        search = "Custom resolver lookup evidence was not reported; see the command result"
    lines.append(
        _line(
            entry,
            line_id="context.text_target.search",
            label="Search",
            sentence=search,
            values=tuple(
                GuiDisplayValue(f"context.text_target.{name}", fields.get(name, "unavailable"))
                for name in (
                    "query", "query_present", "normalized_query", "search_status", "search_scope",
                    "detail_code", "details", "search_segments", "search_text_length",
                    "segment_details", "target_source", "target_start", "target_end",
                )
            ),
        )
    )
    notes: list[str] = []
    if fields.get("detail_code") == "matched_after_quality_leading_to_repair":
        notes.append(
            "The unmatched leading ‘to’ from high-accuracy recognition was ignored "
            "because the otherwise identical fast target matched exactly"
        )
    if fields.get("capture_identity_status") != "matched":
        notes.append("Capture provenance could not be linked to this lookup's snapshot")
    if fields.get("search_has_gaps") == "true":
        notes.append("Before and after were searched separately, not across the selection gap")
    if (
        fields.get("selected_text_present") == "true"
        and fields.get("selection_text_present") == "true"
        and fields.get("selected_text") != fields.get("selection_text")
    ):
        notes.append("Selection text sources disagreed; both exact values are retained in Copy")
    for name, label in (
        ("permission_denied_fields", "Capture permission denied"),
        ("unavailable_fields", "Unavailable capture fields"),
        ("approximate_fields", "Approximate capture fields"),
        # One capture failure can carry kilobytes of range and preview fields,
        # so the panel shows only the summarized codes; Copy keeps the details.
        ("errors_summary", "Capture diagnostics"),
    ):
        value = fields.get(name)
        if not _missing(value):
            notes.append(f"{label}: {value}")
    if notes:
        lines.append(
            _line(
                entry,
                line_id="context.text_target.note",
                label="Context note",
                role="detail",
                tone="info",
                sentence="; ".join(notes),
            )
        )
    return lines


CONTEXT_STATUS_FIELDS = (
    "source", "snapshot_id", "environment_generation", "target", "target_reason",
    "text", "text_reason", "continuity", "continuity_reason", "captured_left_context",
    "app_name", "window_title", "focus_role", "is_password", "obtained_groups",
    "capture_duration_ms", "hints", "dictation", "select",
)


def context_status_summary(fields: dict[str, str]) -> str:
    """The compact axis summary that cards accent with the context color."""

    return " ".join(
        f"{axis}={fields.get(axis, 'unknown')}/{fields.get(f'{axis}_reason', 'unknown')}"
        for axis in ("target", "text", "continuity")
    )


def _context_status_lines(entries: tuple[ExplanationEntry, ...]) -> list[GuiLine]:
    """Show the latest advisory status: post-effect observation supersedes endpoint."""

    entry = _last(entries, "context.status")
    if entry is None:
        return []
    fields = _fields(entry)
    summary = context_status_summary(fields)
    return [
        _line(
            entry,
            line_id="context.status",
            label="Context status",
            role="detail",
            tone="info",
            # Prose only; the axis codes remain as display values and on the
            # verbose line.
            sentence=(
                f"Insertion mode: {fields.get('dictation', 'unknown')}; "
                f"Selection: {fields.get('select', 'unknown')}"
            ),
            values=(
                GuiDisplayValue("context.status.summary", summary),
                *(
                    GuiDisplayValue(f"context.status.{name}", fields.get(name, "unavailable"))
                    for name in CONTEXT_STATUS_FIELDS
                ),
            ),
        )
    ]


def _context_lines(
    entries: tuple[ExplanationEntry, ...],
    integrity: list[str],
) -> list[GuiLine]:
    """Keep matching and insertion context tied to their separate evidence records."""

    lines = _context_status_lines(entries)
    lines.extend(_text_target_context_lines(entries))
    context = _last(entries, "context.effective_insertion")
    context_fields: dict[str, str] = {}
    if context is not None:
        fields = _fields(context)
        context_fields = fields
        sides: tuple[ContextSide, ...] = ("left", "right")
        for side in sides:
            source = fields.get(f"{side}_context_source", "unavailable")
            text = fields.get(f"{side}_text", "unavailable")
            retry = context_retry_annotation(
                fields,
                context_source=source,
            )
            source_label = context_source_label(
                source,
                fields.get("capture_source", "unknown"),
                retry_annotation=retry,
            )
            sentence = _context_sentence(
                fields,
                side,
                source_label=source_label,
            )
            lines.append(
                _line(
                    context,
                    line_id=f"context.{side}",
                    label=f"Context-{side.title()}",
                    sentence=sentence,
                    values=(
                        GuiDisplayValue(
                            f"context.{side}.source",
                            source,
                        ),
                        GuiDisplayValue(
                            f"context.{side}.source_label",
                            source_label,
                        ),
                        GuiDisplayValue(
                            f"context.{side}.capture_source",
                            fields.get("capture_source", "unknown"),
                        ),
                        GuiDisplayValue(
                            f"context.{side}.text",
                            text,
                            quoted=not _redacted(text),
                        ),
                        GuiDisplayValue(
                            f"context.{side}.edge",
                            fields.get(f"{side}_edge", "unknown"),
                        ),
                    ),
                )
            )
            note = context_note(fields, side)
            if note is not None:
                lines.append(
                    _line(
                        context,
                        line_id="context.note" if side == "left" else "context.right_note",
                        role="detail",
                        tone="info",
                        label=f"Context-{side.title()}-Note",
                        sentence=note,
                        values=tuple(
                            GuiDisplayValue(f"context.{name}", fields.get(name, "unavailable"))
                            for name in (
                                "capture_source", "capture_snapshot_id",
                                f"{side}_capture_status", f"{side}_capture_reason",
                                f"{side}_capture_codes", "resolution_reason",
                                "continuity_unavailable_reason", "continuity_chain_id",
                                "continuity_source_utterance_id",
                            )
                        ),
                    )
                )
        password = fields.get("is_password", "unknown")
        lines.append(
            _line(
                context,
                line_id="context.password",
                role="detail",
                tone="info",
                label="Target",
                sentence=(
                    f"password classification={password} (observe-only); "
                    f"editable={fields.get('editable', 'unknown')}"
                ),
                values=(
                    GuiDisplayValue("context.is_password", password),
                    GuiDisplayValue(
                        "context.editable",
                        fields.get("editable", "unknown"),
                    ),
                ),
            )
        )
    else:
        captured = _last(entries, "context.captured")
        if captured is not None:
            password = _fields(captured).get("is_password", "unknown")
            if password == "true":
                lines.append(
                    _line(
                        captured,
                        line_id="context.password",
                        role="detail",
                        tone="info",
                        label="Target",
                        sentence=(
                            "password classification=true (observe-only)"
                        ),
                        values=(
                            GuiDisplayValue("context.is_password", password),
                        ),
                    )
                )

    rejected = _last(entries, "routing.command_rejected")
    if rejected is not None and rejected.reason == "continuity_complete_miss":
        fields = _fields(rejected)
        attempted = fields.get("rejected_slot_value")
        target = (
            "the requested text"
            if _missing(attempted)
            else _quoted(attempted or "")
        )
        values = [
            GuiDisplayValue(
                "context.selection.evidence",
                "definitive_miss",
            ),
            GuiDisplayValue(
                "context.selection.continuity_fallback",
                "not_used",
            ),
        ]
        details = fields.get("details")
        if not _missing(details):
            values.append(
                GuiDisplayValue(
                    "context.selection.details",
                    details or "unknown",
                )
            )
        # A complete capture intentionally overrides retained dictation; make
        # that non-obvious continuity decision visible beside context evidence.
        lines.append(
            _line(
                rejected,
                line_id="context.selection_note",
                role="detail",
                tone="info",
                label="Context-Note",
                sentence=(
                    f"Complete reliable context did not contain {target}; "
                    "retained dictation was not used as a fallback"
                ),
                values=tuple(values),
            )
        )

    observation_hints = tuple(
        entry
        for entry in entries
        if entry.code == "context.execution_observation_hint"
        and context_fields.get("source") == "execution_observation"
        and entry.group == context_fields.get("program_id")
    )
    endpoint_hints = tuple(
        entry for entry in entries if entry.code == "context.hint"
    )
    hints = observation_hints or endpoint_hints
    for index, entry in enumerate(hints):
        fields = _fields(entry)
        hint_id = fields.get("hint_id", entry.reason or "unknown")
        severity = fields.get("severity", "info")
        tone: GuiTone = (
            "warning"
            if severity == "warning"
            else "error"
            if severity == "error"
            else "info"
        )
        wording = HINT_WORDING.get(
            hint_id,
            f"Application hint: {hint_id}",
        )
        application = fields.get("application_label", "none")
        if application != "none" and not wording.startswith(application):
            # Hints shared by several applications say which one this is.
            wording = f"{application}: {wording}"
        lines.append(
            _line(
                entry,
                line_id=f"context.hint.{_id_fragment(hint_id)}.{index}",
                role="detail",
                tone=tone,
                label="Application",
                sentence=wording,
                values=(
                    GuiDisplayValue("context.hint.id", hint_id),
                    GuiDisplayValue("context.hint.severity", severity),
                ),
            )
        )
        note = fields.get("application_note", "")
        if note:
            # Its own id prefix: readers of context.hint.* lines expect hint ids only.
            lines.append(
                _line(
                    entry,
                    line_id=f"context.hint_note.{_id_fragment(hint_id)}.{index}",
                    role="detail",
                    tone="info",
                    label="Note",
                    sentence=note,
                    values=(
                        GuiDisplayValue(
                            "context.hint.application",
                            fields.get("application_id", "none"),
                        ),
                    ),
                )
            )
    return lines


def _context_sentence(
    fields: dict[str, str],
    side: str,
    *,
    source_label: str | None = None,
) -> str:
    source = fields.get(f"{side}_context_source", "unavailable")
    source_wording = source_label or context_source_label(
        source,
        fields.get("capture_source", "unknown"),
    )
    if source == "unavailable":
        return source_wording
    text = fields.get(f"{side}_text", "")
    display = _quoted(text)
    outer = ""
    if fields.get(f"{side}_object_barrier_applied") == "true":
        outer = "[BARRIER]"
    elif fields.get(
        "left_text_reaches_document_start"
        if side == "left"
        else "right_text_reaches_document_end"
    ) == "true":
        outer = "[DOC-START]" if side == "left" else "[DOC-END]"
    elif fields.get(f"{side}_text_truncated") == "true":
        outer = "[…]"
    gap = fields.get(f"{side}_edge") == "gapped"
    if side == "left":
        return f"{source_wording} {outer}{display}{'[GAP]' if gap else ''}"
    return f"{source_wording} {'[GAP]' if gap else ''}{display}{outer}"


def _formatting_sentence(fields: dict[str, str]) -> str:
    # Summarize spacing and casing independently in the same compact headline.
    render_status = fields.get("render_status", "unknown")
    policy = fields.get("insertion_policy", "unavailable")
    if render_status == "failed":
        return f"rendering failed under the {policy} insertion policy"

    policy_wording = (
        f"{policy.title()} insertion"
        if not _missing(policy)
        else "Insertion policy unavailable"
    )
    transforms = _list_field(fields.get("transform_ids"))
    boundary_changes: list[str] = []
    adjustment = fields.get("space_adjustment", "not_requested")
    planned_total = _integer_field(
        fields,
        "space_adjustment_planned_left",
    ) + _integer_field(fields, "space_adjustment_planned_right")
    if adjustment == "fallback" and planned_total:
        boundary_changes.append(
            "kept existing spacing (range adjustment unavailable)"
        )
    elif adjustment == "indeterminate" and planned_total:
        boundary_changes.append(
            "spacing adjustment outcome uncertain "
            "(range adjustment may have started)"
        )
    elif adjustment == "not_requested" and planned_total:
        boundary_changes.append(
            "kept existing spacing (range adjustment not executed)"
        )

    for side, position in (("left", "leading"), ("right", "trailing")):
        removed = _integer_field(
            fields,
            f"space_adjustment_removed_{side}",
        )
        if adjustment == "applied" and removed:
            boundary_changes.append(
                f"removed {position} {_quoted_ascii_spaces(removed)}"
            )
        plan_status = fields.get(f"space_plan_{side}_status")
        adjacent = _integer_field(
            fields,
            f"space_plan_{side}_adjacent_count",
        )
        plan_reason = fields.get(
            f"space_plan_{side}_reason",
            "protected_spacing",
        )
        if plan_status == "protected" and (
            adjacent or plan_reason == "adjacent_whitespace_protected"
        ):
            protection = {
                "run_exceeds_limit": "protected run",
                "run_extent_unproven": "unproven run",
                "adjacent_whitespace_protected": "protected whitespace",
                "list_marker_spacing_protected": "list marker separator",
                "unknown_adjacent_context": "uncertain edge",
                "context_not_captured": "context unavailable",
                "selection_unreliable": "unreliable selection",
                "punctuation_preserve": "punctuation preserve rule",
                "no_space_directive": "no-space directive",
                "unsupported_boundary_spacing": "unsupported spacing policy",
            }.get(plan_reason, plan_reason.replace("_", " "))
            boundary_changes.append(
                f"kept {position} spacing ({protection})"
            )
        status = fields.get(f"boundary_{side}_status")
        characters = fields.get(f"boundary_{side}_characters", "")
        if status == "insert":
            boundary_changes.append(
                f"added {position} {_quoted(characters)}"
            )
        elif status == "suppressed_by_no_space":
            boundary_changes.append(
                f"suppressed {position} {_quoted(characters)}"
            )
    # Protected whitespace describes preservation, not a capitalization veto.
    # Keep casing evidence visible even when spacing already has an explanation.
    capitalization_changes = list(
        _capitalization_sentences(fields, transforms)
    )
    if policy == "exact":
        # Exact policy can coexist with an explicit casing directive. Keep both
        # visible instead of returning before the directive result is described.
        rule = fields.get("insertion_policy_rule_id")
        application = fields.get("insertion_policy_application", "none")
        rule_suffix = (
            f" (rule {rule})"
            if not _missing(rule)
            else f" ({application} types exactly)"
            if application != "none"
            else ""
        )
        bypass = "automatic sentence capitalization was bypassed"
        matching_index = next(
            (
                index
                for index, sentence in enumerate(capitalization_changes)
                if sentence == bypass
            ),
            None,
        )
        if matching_index is None:
            capitalization_changes.append(f"{bypass}{rule_suffix}")
        else:
            capitalization_changes[matching_index] += rule_suffix
    boundary_changes.extend(capitalization_changes)
    if boundary_changes:
        return f"{policy_wording}: {' and '.join(boundary_changes)}"
    return f"{policy_wording}: no user-visible changes"


@dataclass(frozen=True)
class _CapitalizationEvidence:
    operation: str
    disposition: str
    reason: str
    count: int
    origin_id: str


def _capitalization_sentences(
    fields: dict[str, str],
    transforms: tuple[str, ...],
) -> tuple[str, ...]:
    outcomes = _capitalization_evidence(fields)
    if outcomes:
        return _capitalization_outcome_sentences(outcomes)
    legacy = _legacy_capitalization_sentence(fields, transforms)
    return () if legacy is None else (legacy,)


def _capitalization_evidence(
    fields: dict[str, str],
) -> tuple[_CapitalizationEvidence, ...]:
    count = min(
        _integer_field(fields, "capitalization_outcome_count"),
        64,
    )
    outcomes: list[_CapitalizationEvidence] = []
    for index in range(count):
        prefix = f"capitalization_{index}_"
        operation = fields.get(f"{prefix}operation")
        disposition = fields.get(f"{prefix}disposition")
        reason = fields.get(f"{prefix}reason")
        if (
            operation is None
            or disposition is None
            or reason is None
            or _missing(operation)
            or _missing(disposition)
            or _missing(reason)
        ):
            continue
        outcomes.append(
            _CapitalizationEvidence(
                operation=operation,
                disposition=disposition,
                reason=reason,
                count=max(
                    _integer_field(fields, f"{prefix}count"),
                    1,
                ),
                origin_id=fields.get(f"{prefix}origin_id", "none"),
            )
        )
    return tuple(outcomes)


def _capitalization_display_values(
    fields: dict[str, str],
) -> tuple[GuiDisplayValue, ...]:
    return tuple(
        GuiDisplayValue(
            f"formatting.capitalization_{index}_{name}",
            fields.get(f"capitalization_{index}_{name}", default),
        )
        for index in range(
            min(
                _integer_field(fields, "capitalization_outcome_count"),
                64,
            )
        )
        for name, default in (
            ("operation", "unavailable"),
            ("disposition", "unavailable"),
            ("reason", "unavailable"),
            ("count", "0"),
            ("origin_id", "none"),
        )
    )


def _capitalization_outcome_sentences(
    outcomes: tuple[_CapitalizationEvidence, ...],
) -> tuple[str, ...]:
    changed_operations = {
        (outcome.operation, outcome.origin_id)
        for outcome in outcomes
        if outcome.disposition == "changed"
    }
    suppressed: set[int] = set()
    suffixes: dict[int, str] = {}
    outer_index = next(
        (
            index
            for index, outcome in enumerate(outcomes)
            if outcome.operation == "sentence_initial"
            and outcome.disposition in {"changed", "already_satisfied"}
            and outcome.reason
            in {"document_start", "preceding_terminal_punctuation"}
        ),
        None,
    )
    next_index = next(
        (
            index
            for index, outcome in enumerate(outcomes)
            if outcome.operation.startswith("next_token_")
        ),
        None,
    )
    if outer_index is not None and next_index is not None:
        next_outcome = outcomes[next_index]
        if (
            next_outcome.disposition != "skipped"
            and next_outcome.operation
            in {"next_token_upper", "next_token_lower"}
        ):
            suppressed.add(outer_index)
            suffixes[next_index] = ", overriding automatic sentence capitalization"
        elif (
            next_outcome.disposition != "skipped"
            and next_outcome.operation == "next_token_capitalized"
        ):
            # Both rules target the same initial letter. Prefer the rule that
            # actually changed it over a redundant already-satisfied outcome.
            if outcomes[outer_index].disposition == "changed":
                suppressed.add(next_index)
            else:
                suppressed.add(outer_index)

    override_index = next(
        (
            index
            for index, outcome in enumerate(outcomes)
            if outcome.operation == "sentence_initial"
            and outcome.disposition == "skipped"
            and outcome.reason == "persistent_override"
        ),
        None,
    )
    persistent_index = (
        None
        if override_index is None
        else min(
            (
                index
                for index, outcome in enumerate(outcomes)
                if outcome.operation.startswith("persistent_")
                and outcome.origin_id == outcomes[override_index].origin_id
            ),
            key=lambda index: {
                "changed": 0,
                "already_satisfied": 1,
                "skipped": 2,
            }.get(outcomes[index].disposition, 3),
            default=None,
        )
    )
    if persistent_index is not None and override_index is not None:
        suppressed.add(override_index)
        suffixes[persistent_index] = ", overriding automatic sentence capitalization"

    sentences: list[str] = []
    for index, outcome in enumerate(outcomes):
        if index in suppressed:
            continue
        # A changed directive already summarizes all of its segments; a second
        # no-op clause for the same mode would read like a contradiction.
        if (
            outcome.disposition == "already_satisfied"
            and (outcome.operation, outcome.origin_id) in changed_operations
            and outcome.operation != "sentence_initial"
        ):
            continue
        sentence = _capitalization_outcome_sentence(outcome) + suffixes.get(index, "")
        if sentence not in sentences:
            sentences.append(sentence)
    return tuple(sentences)


def _capitalization_outcome_sentence(
    outcome: _CapitalizationEvidence,
) -> str:
    operation = outcome.operation
    disposition = outcome.disposition
    reason = outcome.reason
    count = outcome.count
    if operation == "sentence_initial":
        if disposition == "changed":
            if count > 1:
                suffix = (
                    " after spoken punctuation"
                    if reason == "spoken_terminal_punctuation"
                    else ""
                )
                return f"capitalized {count} sentence starts{suffix}"
            if reason == "spoken_terminal_punctuation":
                return "capitalized the first letter after spoken punctuation"
            return "capitalized the first letter of the sentence"
        if disposition == "already_satisfied":
            if count > 1:
                return (
                    "no capitalization change—"
                    f"{count} sentence starts were already capitalized"
                )
            return (
                "no capitalization change—the sentence already began "
                "with a capital letter"
            )
        return {
            "continuation": (
                "no automatic capitalization—this continues the current sentence"
            ),
            "context_unavailable": (
                "no automatic capitalization—the sentence position could not "
                "be determined because adjacent context was unavailable"
            ),
            "context_gapped": (
                "no automatic capitalization—the sentence position could not "
                "be determined because captured context did not reach the "
                "insertion point"
            ),
            "guideline_disabled": "automatic sentence capitalization is disabled",
            "spoken_terminal_punctuation_disabled": (
                "did not capitalize after spoken punctuation because that "
                "guideline is disabled"
            ),
            "persistent_override": (
                "automatic sentence capitalization was superseded by the active "
                "capitalization mode"
            ),
            "no_cased_character": (
                "no capitalization change—there was no letter to capitalize"
            ),
            "exact_policy": "automatic sentence capitalization was bypassed",
            "not_applicable": "kept the recognized capitalization unchanged",
        }.get(reason, "kept the recognized capitalization unchanged")

    persistent = {
        "persistent_upper": (
            "converted dictated text to uppercase",
            "persistent uppercase was active; text was already uppercase",
            "persistent uppercase was active, but there was no letter to change",
        ),
        "persistent_lower": (
            "converted dictated text to lowercase",
            "persistent lowercase was active; text was already lowercase",
            "persistent lowercase was active, but there was no letter to change",
        ),
        "persistent_initial": (
            "capitalized the first letter of each dictated word",
            "initial-capitals mode was active; the words were already capitalized",
            "initial-capitals mode was active, but there was no letter to change",
        ),
    }.get(operation)
    if persistent is not None:
        return persistent[
            0
            if disposition == "changed"
            else 1
            if disposition == "already_satisfied"
            else 2
        ]

    next_token = {
        "next_token_upper": (
            "converted the next dictated word to uppercase",
            "the next dictated word was already uppercase",
            "could not apply next-word uppercase—there was no word with letters",
        ),
        "next_token_lower": (
            "converted the next dictated word to lowercase",
            "the next dictated word was already lowercase",
            "could not apply next-word lowercase—there was no word with letters",
        ),
        "next_token_capitalized": (
            "capitalized the next dictated word",
            "the next dictated word was already capitalized",
            "could not capitalize the next word—there was no word with letters",
        ),
    }.get(operation)
    if next_token is not None:
        return next_token[
            0
            if disposition == "changed"
            else 1
            if disposition == "already_satisfied"
            else 2
        ]

    if operation == "positional_initial_lower":
        if disposition == "already_satisfied":
            return "kept the recognized initial letter lowercase"
        if disposition == "skipped":
            return "kept the recognized capitalization unchanged"
        if reason == "continuation":
            return (
                "changed the first letter to lowercase because this continues "
                "the current sentence"
            )
        if reason == "guideline_disabled":
            return (
                "changed the first letter to lowercase because automatic sentence "
                "capitalization is disabled"
            )
        if reason == "context_unavailable":
            return (
                "changed the first letter to lowercase because adjacent context "
                "was unavailable"
            )
        if reason == "context_gapped":
            return (
                "changed the first letter to lowercase because captured context "
                "did not reach the insertion point"
            )
        return (
            "changed the first letter to lowercase because no sentence start "
            "was established"
        )
    return "kept the recognized capitalization unchanged"


def _legacy_capitalization_sentence(
    fields: dict[str, str],
    transforms: tuple[str, ...],
) -> str | None:
    # Older events did not retain whether a transform changed text, so describe
    # only the rule or directive that is proven to have been active.
    if any(
        transform.startswith("lowercase_positional_initial:")
        for transform in transforms
    ):
        return "initial-letter case normalization ran"

    caps_mode = fields.get("initial_caps_mode")
    if caps_mode is not None and caps_mode not in {"normal", "unavailable"}:
        return {
            "upper": "persistent uppercase was active",
            "lower": "persistent lowercase was active",
            "initial": "persistent initial-capitals mode was active",
        }.get(caps_mode, f"persistent capitalization {caps_mode} was active")

    next_case = fields.get("pending_next_token_case")
    if next_case is not None and next_case not in {"none", "unavailable"}:
        return {
            "upper": "uppercase was requested for the next dictated word",
            "lower": "lowercase was requested for the next dictated word",
            "capitalized": "capitalization was requested for the next dictated word",
        }.get(next_case, f"{next_case} was requested for the next dictated word")

    if any(
        transform.startswith("capitalize_initial:")
        for transform in transforms
    ):
        return "sentence-start capitalization rule ran"
    if fields.get("guideline_sentence_initial_caps") == "false":
        return "automatic sentence capitalization is disabled"
    return None


def _integer_field(fields: dict[str, str], name: str) -> int:
    value = fields.get(name, "0")
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return max(parsed, 0)


def _quoted_ascii_spaces(count: int) -> str:
    # Removal is bounded to two spaces, so show each exact removed character.
    return f'"{"[SPACE]" * count}"'


def _execution_lines(
    entries: tuple[ExplanationEntry, ...],
    integrity: list[str],
) -> list[GuiLine]:
    lines: list[GuiLine] = []
    steps = tuple(
        entry for entry in entries if entry.code == "effects.program_step"
    )
    unstarted = [
        entry
        for entry in steps
        if _fields(entry).get("status") == "not_started_after_failure"
    ]
    for entry in steps:
        fields = _fields(entry)
        status = fields.get("status", "unknown")
        if status == "not_started_after_failure":
            continue
        command = fields.get("command_id", "unknown")
        executed = fields.get("platform_ops_executed", "0")
        total = fields.get("platform_ops_total", "0")
        evidence = fields.get("effect_evidence", "not_applicable")
        evidence_wording = EFFECT_EVIDENCE_WORDING.get(evidence, evidence)
        step_index = fields.get("step_index", str(entry.sequence))
        human_step = _int_field(
            step_index,
            integrity,
            f"{entry.code}.step_index",
        ) + 1
        sentence = (
            f"{command} — "
            f"{EXECUTION_STATUS_WORDING.get(status, status)}; "
            f"{executed}/{total} platform effects"
        )
        if evidence_wording:
            sentence += f", {evidence_wording}"
        details = fields.get("details")
        if not _missing(details) and details != status:
            sentence += f"; {details}"
        lines.append(
            _line(
                entry,
                line_id=f"execution.step.{step_index}",
                label=f"Step {human_step}",
                sentence=sentence,
                values=(
                    GuiDisplayValue("execution.command_id", command),
                    GuiDisplayValue("execution.step.status", status),
                    GuiDisplayValue(
                        "execution.step.effect_evidence",
                        evidence,
                    ),
                ),
            )
        )
    if unstarted:
        first = unstarted[0]
        lines.append(
            _line(
                first,
                line_id="execution.unstarted_steps",
                role="detail",
                tone="muted",
                label="Steps",
                sentence=f"{len(unstarted)} later steps not run",
                values=(
                    GuiDisplayValue(
                        "execution.unstarted_steps",
                        str(len(unstarted)),
                    ),
                ),
                extra_evidence=tuple(unstarted[1:]),
            )
        )

    for index, entry in enumerate(
        value
        for value in entries
        if value.code == "effects.plan_executed"
    ):
        fields = _fields(entry)
        status = fields.get("status", "unknown")
        command = fields.get("command_id", "unknown")
        executed = fields.get("platform_ops_executed", "0")
        total = fields.get("platform_ops_total", "0")
        evidence = fields.get("effect_evidence", "not_applicable")
        evidence_wording = EFFECT_EVIDENCE_WORDING.get(evidence, evidence)
        sentence = (
            f"{command} — {EXECUTION_STATUS_WORDING.get(status, status)}; "
            f"{executed}/{total} platform effects"
        )
        if evidence_wording:
            sentence += f", {evidence_wording}"
        details = fields.get("details")
        if not _missing(details) and details != status:
            sentence += f"; {details}"
        lines.append(
            _line(
                entry,
                line_id=f"execution.plan.{index}",
                label="Executed",
                sentence=sentence,
                values=(
                    GuiDisplayValue("execution.command_id", command),
                    GuiDisplayValue("execution.status", status),
                    GuiDisplayValue("execution.effect_evidence", evidence),
                    GuiDisplayValue(
                        "execution.ops_summary",
                        fields.get("ops_summary", "unavailable"),
                    ),
                    GuiDisplayValue(
                        "execution.endpoint_to_execution_ms",
                        fields.get("endpoint_to_execution_ms", "unavailable"),
                    ),
                ),
            )
        )
        timing = (
            f"plan {fields.get('plan_ms', 'unavailable')} ms; "
            f"execute {fields.get('execute_ms', 'unavailable')} ms"
        )
        lines.append(
            _line(
                entry,
                line_id=f"execution.plan_timing.{index}",
                role="detail",
                tone="info",
                label="Timing",
                sentence=timing,
                values=(
                    GuiDisplayValue(
                        "timing.plan_ms",
                        fields.get("plan_ms", "unavailable"),
                    ),
                    GuiDisplayValue(
                        "timing.execute_ms",
                        fields.get("execute_ms", "unavailable"),
                    ),
                ),
            )
        )

    program = _last(entries, "outcome.program")
    if program is not None:
        fields = _fields(program)
        program_timing = fields.get("endpoint_to_terminal_ms")
        if not _missing(program_timing):
            lines.append(
                _line(
                    program,
                    line_id="execution.program_timing",
                    role="detail",
                    tone="info",
                    label="Timing",
                    sentence=f"endpoint to terminal outcome: {program_timing} ms",
                    values=(
                        GuiDisplayValue(
                            "timing.endpoint_to_terminal_ms",
                            program_timing or "unavailable",
                        ),
                    ),
                )
            )
    formatting = _last(entries, "formatting.mixed_text")
    if formatting is not None:
        fields = _fields(formatting)
        render_status = fields.get("render_status", "unknown")
        if render_status != "not_requested":
            lines.append(
                _line(
                    formatting,
                    line_id="execution.formatting",
                    label="Formatting",
                    sentence=_formatting_sentence(fields),
                    values=(
                        GuiDisplayValue(
                            "formatting.render_status",
                            render_status,
                        ),
                        GuiDisplayValue(
                            "formatting.insertion_policy",
                            fields.get("insertion_policy", "unavailable"),
                        ),
                        GuiDisplayValue(
                            "formatting.insertion_policy_source",
                            fields.get(
                                "insertion_policy_source",
                                "unavailable",
                            ),
                        ),
                        GuiDisplayValue(
                            "formatting.insertion_policy_rule_id",
                            fields.get(
                                "insertion_policy_rule_id",
                                "unavailable",
                            ),
                        ),
                        GuiDisplayValue(
                            "formatting.insertion_policy_application_id",
                            fields.get(
                                "insertion_policy_application_id",
                                "unavailable",
                            ),
                        ),
                        GuiDisplayValue(
                            "formatting.initial_caps_mode",
                            fields.get("initial_caps_mode", "unavailable"),
                        ),
                        GuiDisplayValue(
                            "formatting.initial_caps_origin",
                            fields.get("initial_caps_origin", "unavailable"),
                        ),
                        GuiDisplayValue(
                            "formatting.pending_next_token_case",
                            fields.get(
                                "pending_next_token_case",
                                "unavailable",
                            ),
                        ),
                        GuiDisplayValue(
                            "formatting.pending_next_token_case_origin",
                            fields.get(
                                "pending_next_token_case_origin",
                                "unavailable",
                            ),
                        ),
                        GuiDisplayValue(
                            "formatting.sentence_initial_caps",
                            fields.get(
                                "guideline_sentence_initial_caps",
                                "unavailable",
                            ),
                        ),
                        GuiDisplayValue(
                            "formatting.after_terminal_punctuation",
                            fields.get(
                                "guideline_after_terminal_punctuation",
                                "unavailable",
                            ),
                        ),
                        GuiDisplayValue(
                            "formatting.transforms",
                            fields.get("transform_ids", "none"),
                        ),
                        *_capitalization_display_values(fields),
                        GuiDisplayValue(
                            "formatting.boundary_left_status",
                            fields.get("boundary_left_status", "unavailable"),
                        ),
                        GuiDisplayValue(
                            "formatting.boundary_left_characters",
                            fields.get("boundary_left_characters", ""),
                            quoted=True,
                        ),
                        GuiDisplayValue(
                            "formatting.boundary_right_status",
                            fields.get("boundary_right_status", "unavailable"),
                        ),
                        GuiDisplayValue(
                            "formatting.boundary_right_characters",
                            fields.get("boundary_right_characters", ""),
                            quoted=True,
                        ),
                        GuiDisplayValue(
                            "formatting.space_adjustment",
                            fields.get("space_adjustment", "not_requested"),
                        ),
                        GuiDisplayValue(
                            "formatting.space_adjustment_planned_left",
                            fields.get("space_adjustment_planned_left", "0"),
                        ),
                        GuiDisplayValue(
                            "formatting.space_adjustment_planned_right",
                            fields.get("space_adjustment_planned_right", "0"),
                        ),
                        GuiDisplayValue(
                            "formatting.space_adjustment_removed_left",
                            fields.get("space_adjustment_removed_left", "0"),
                        ),
                        GuiDisplayValue(
                            "formatting.space_adjustment_removed_right",
                            fields.get("space_adjustment_removed_right", "0"),
                        ),
                        GuiDisplayValue(
                            "formatting.space_adjustment_reason",
                            fields.get("space_adjustment_reason", "not_requested"),
                        ),
                        GuiDisplayValue(
                            "formatting.space_adjustment_strategy",
                            fields.get("space_adjustment_strategy", "none"),
                        ),
                        GuiDisplayValue(
                            "formatting.space_plan_left_status",
                            fields.get("space_plan_left_status", "not_requested"),
                        ),
                        GuiDisplayValue(
                            "formatting.space_plan_left_reason",
                            fields.get("space_plan_left_reason", "not_requested"),
                        ),
                        GuiDisplayValue(
                            "formatting.space_plan_left_adjacent_count",
                            fields.get("space_plan_left_adjacent_count", "0"),
                        ),
                        GuiDisplayValue(
                            "formatting.space_plan_left_remove_count",
                            fields.get("space_plan_left_remove_count", "0"),
                        ),
                        GuiDisplayValue(
                            "formatting.space_plan_left_required_count",
                            fields.get("space_plan_left_required_count", "unavailable"),
                        ),
                        GuiDisplayValue(
                            "formatting.space_plan_left_provenance",
                            fields.get("space_plan_left_provenance", "unavailable"),
                        ),
                        GuiDisplayValue(
                            "formatting.space_plan_right_status",
                            fields.get("space_plan_right_status", "not_requested"),
                        ),
                        GuiDisplayValue(
                            "formatting.space_plan_right_reason",
                            fields.get("space_plan_right_reason", "not_requested"),
                        ),
                        GuiDisplayValue(
                            "formatting.space_plan_right_adjacent_count",
                            fields.get("space_plan_right_adjacent_count", "0"),
                        ),
                        GuiDisplayValue(
                            "formatting.space_plan_right_remove_count",
                            fields.get("space_plan_right_remove_count", "0"),
                        ),
                        GuiDisplayValue(
                            "formatting.space_plan_right_required_count",
                            fields.get("space_plan_right_required_count", "unavailable"),
                        ),
                        GuiDisplayValue(
                            "formatting.space_plan_right_provenance",
                            fields.get("space_plan_right_provenance", "unavailable"),
                        ),
                        GuiDisplayValue(
                            "formatting.guideline_overlays",
                            fields.get("guideline_overlays", "none"),
                        ),
                    ),
                )
            )
    mixed = _last(entries, "effects.mixed_text")
    if mixed is not None:
        fields = _fields(mixed)
        evidence = fields.get("effect_evidence", "not_applicable")
        evidence_wording = EFFECT_EVIDENCE_WORDING.get(evidence, evidence)
        delivered_text = fields.get("text", "unavailable")
        text_prefix = (
            ""
            if _missing(delivered_text)
            else f"{_quoted(delivered_text)} — "
        )
        sentence = (
            f"{text_prefix}{fields.get('delivery_status', 'unknown')}; confirmed "
            f"{fields.get('utf16_units_confirmed', '0')}/"
            f"{fields.get('utf16_units_total', '0')} UTF-16 units"
        )
        if evidence_wording:
            sentence += f", {evidence_wording}"
        termination = fields.get("delivery_termination", "unavailable")
        details = fields.get("delivery_details", "unavailable")
        if fields.get("delivery_status") != "complete":
            if not _missing(termination):
                sentence += f"; termination={termination}"
            if not _missing(details):
                sentence += f"; details={_quoted(details)}"
        lines.append(
            _line(
                mixed,
                line_id="execution.text_delivery",
                label="Text delivery",
                sentence=sentence,
                values=(
                    GuiDisplayValue(
                        "execution.text_delivery_status",
                        fields.get("delivery_status", "unknown"),
                    ),
                    GuiDisplayValue("execution.text_delivery_termination", termination),
                    GuiDisplayValue(
                        "execution.text_delivery_details",
                        details,
                        quoted=not _missing(details),
                    ),
                    GuiDisplayValue(
                        "execution.text_effect_evidence",
                        evidence,
                    ),
                    GuiDisplayValue(
                        "execution.delivery.text",
                        delivered_text,
                        quoted=not _missing(delivered_text),
                    ),
                    GuiDisplayValue(
                        "execution.endpoint_to_text_delivery_ms",
                        fields.get("endpoint_to_text_delivery_ms", "unavailable"),
                    ),
                ),
            )
        )

    for entry in entries:
        if not entry.code.startswith("dictation.record."):
            continue
        fields = _fields(entry)
        disposition = fields.get("disposition", entry.reason or "unknown")
        sentence = RECORD_WORDING.get(disposition, disposition)
        visible = fields.get("visible_text")
        if not _missing(visible):
            sentence += f": {_quoted(visible or '')}"
        lines.append(
            _line(
                entry,
                line_id=f"dictation.record.{entry.sequence}",
                role="detail",
                label="Remembered",
                sentence=sentence,
                values=(
                    GuiDisplayValue(
                        "dictation.record.disposition",
                        disposition,
                    ),
                ),
            )
        )
    for entry in entries:
        if entry.code not in {
            "dictation.command_resolved",
            "dictation.guard_refused",
            "dictation.guard_failed",
        }:
            continue
        fields = _fields(entry)
        target = fields.get("target_source", "unresolved")
        verb = fields.get("verb", "command")
        if entry.code == "dictation.command_resolved":
            sentence = f"{verb} completed for {target}"
        else:
            reason = entry.reason or fields.get("reason_code", "unknown")
            wording = DICTATION_REASON_WORDING.get(reason, reason)
            if entry.code == "dictation.guard_failed":
                sentence = (
                    f"{wording}; the target may already have changed and "
                    "the last-dictation record was cleared"
                )
            else:
                sentence = f"{wording}; no effect was sent"
        lines.append(
            _line(
                entry,
                line_id=f"dictation.command.{entry.sequence}",
                tone=(
                    "error"
                    if entry.code == "dictation.guard_failed"
                    else None
                ),
                label="Previous dictation",
                sentence=sentence,
                values=(
                    GuiDisplayValue("dictation.target_source", target),
                    GuiDisplayValue("dictation.verb", verb),
                ),
            )
        )
    return lines


def _outcome_lines(
    explanation: UtteranceExplanation,
    integrity: list[str],
) -> list[GuiLine]:
    lines: list[GuiLine] = []
    terminal = _last(explanation.entries, "outcome.utterance")
    if terminal is not None:
        fields = _fields(terminal)
        program = _last(explanation.entries, "outcome.program")
        program_fields = {} if program is None else _fields(program)
        status = fields.get(
            "status",
            explanation.terminal_status or "unknown",
        )
        executed = fields.get("executed_ops", "0")
        total = fields.get("total_ops", "0")
        primary = fields.get("primary_failure_reason")
        human_reason = (
            ""
            if _missing(primary)
            else ROUTING_REASON_WORDING.get(
                primary or "",
                (primary or "").replace("_", " "),
            )
        )
        reason_suffix = (
            "" if not human_reason else f" — {human_reason}"
        )
        if status == "success":
            if program is None:
                sentence = f"success ({executed}/{total} platform effects)"
            else:
                completed = _int_field(
                    program_fields.get("completed_steps"),
                    integrity,
                    "outcome.program.completed_steps",
                )
                unstarted = _int_field(
                    program_fields.get("unstarted_steps"),
                    integrity,
                    "outcome.program.unstarted_steps",
                )
                failed = not _missing(
                    program_fields.get("failed_step_index")
                )
                step_total = completed + unstarted + (1 if failed else 0)
                sentence = (
                    f"success ({completed}/{step_total} steps; "
                    f"{program_fields.get('platform_effects_executed', executed)}/"
                    f"{program_fields.get('platform_effects_total', total)} "
                    "platform effects)"
                )
        elif status == "partial_failure":
            failed_step = program_fields.get("failed_step_index")
            if _missing(failed_step):
                sentence = "partial failure" + reason_suffix
            else:
                step_number = _int_field(
                    failed_step,
                    integrity,
                    "outcome.program.failed_step_index",
                ) + 1
                sentence = f"partial failure — step {step_number}{reason_suffix}"
        elif status in {"rejected", "unmatched", "mic_asleep"}:
            sentence = "rejected before any effect" + reason_suffix
        else:
            sentence = f"{status}{reason_suffix}"
        if status != "success" and _int_field(
            executed,
            integrity,
            "outcome.utterance.executed_ops",
        ) > 0:
            sentence += "; an effect may already have changed the target"
        lines.append(
            _line(
                terminal,
                line_id="outcome.terminal",
                label="Outcome",
                sentence=sentence,
                values=(
                    GuiDisplayValue("outcome.status", status),
                    GuiDisplayValue(
                        "outcome.primary_failure_reason",
                        primary or "unavailable",
                    ),
                ),
            )
        )
    if not explanation.finalized:
        integrity.append("Terminal outcome has not arrived")
    if explanation.truncated:
        integrity.append("Entry cap reached; some evidence was omitted")
    if explanation.projection_errors:
        integrity.append(
            f"{explanation.projection_errors} event projections failed"
        )
    for gap in explanation.collection_gaps:
        integrity.append(_collection_gap_message(gap))
    for index, message in enumerate(dict.fromkeys(integrity)):
        lines.append(
            GuiLine(
                line_id=f"integrity.{index}",
                role="detail",
                outcome="failed",
                tone=(
                    "info"
                    if message == "Terminal outcome has not arrived"
                    else "warning"
                ),
                label="Log",
                sentence=message,
                values=(),
                evidence=(),
            )
        )
    return lines


def _timing_lines(entries: tuple[ExplanationEntry, ...]) -> list[GuiLine]:
    """One compact `Timing` line; its values keep every ledger field for Copy."""

    ledger = _last(entries, "timing.ledger")
    if ledger is None:
        return []
    return [
        _line(
            ledger,
            line_id="timing.ledger",
            role="detail",
            tone="info",
            label="Timing",
            sentence=ledger_summary(_fields(ledger)),
            values=tuple(
                GuiDisplayValue(f"timing.ledger.{name}", value)
                for name, value in ledger.fields
            ),
        )
    ]


def _line(
    entry: ExplanationEntry,
    *,
    line_id: str,
    label: str,
    sentence: str,
    values: tuple[GuiDisplayValue, ...] = (),
    role: GuiLineRole = "headline",
    tone: GuiTone | None = None,
    subcode: str | None = None,
    extra_evidence: tuple[ExplanationEntry, ...] = (),
) -> GuiLine:
    return GuiLine(
        line_id=line_id,
        role=role,
        outcome=entry.outcome,
        tone=_OUTCOME_TONE[entry.outcome] if tone is None else tone,
        label=label,
        sentence=sentence,
        values=values,
        evidence=tuple(
            _evidence(value, subcode if value is entry else None)
            for value in (entry, *extra_evidence)
        ),
        late=entry.late or any(value.late for value in extra_evidence),
    )


def _section(
    section_id: str,
    title: str,
    lines: list[GuiLine],
) -> GuiSection:
    outcome = max(
        (line.outcome for line in lines),
        key=_OUTCOME_PRECEDENCE.__getitem__,
    )
    tone = max(
        (line.tone for line in lines),
        key=_TONE_PRECEDENCE.__getitem__,
    )
    return GuiSection(section_id, title, outcome, tone, tuple(lines))


def _evidence(
    entry: ExplanationEntry,
    subcode: str | None = None,
) -> GuiEvidenceRef:
    return GuiEvidenceRef(
        entry.sequence,
        entry.code,
        entry.reason,
        subcode,
    )


def _fields(entry: ExplanationEntry) -> dict[str, str]:
    return dict(entry.fields)


def _last(
    entries: tuple[ExplanationEntry, ...],
    code: str,
) -> ExplanationEntry | None:
    return next(
        (entry for entry in reversed(entries) if entry.code == code),
        None,
    )


def _last_prefix(
    entries: tuple[ExplanationEntry, ...],
    prefix: str,
) -> ExplanationEntry | None:
    return next(
        (
            entry
            for entry in reversed(entries)
            if entry.code.startswith(prefix)
            and entry.code
            not in {
                "dictation.continuity_counters",
                "dictation.continuity_text",
            }
        ),
        None,
    )


def _matching_trace(
    entry: ExplanationEntry,
    entries: tuple[ExplanationEntry, ...],
) -> ExplanationEntry | None:
    if entry.code.startswith("recognition.quality_suppressed."):
        code = entry.code.replace(
            "recognition.quality_suppressed.",
            "recognition.quality_suppressed_trace.",
            1,
        )
    else:
        code = entry.code.replace(
            "recognition.quality.",
            "recognition.quality_trace.",
            1,
        )
    return next(
        (
            candidate
            for candidate in entries
            if candidate.code == code and candidate.group == entry.group
        ),
        None,
    )


def _trace_published(entry: ExplanationEntry | None) -> str | None:
    if entry is None:
        return None
    value = _fields(entry).get("published")
    return None if _missing(value) else value


def _published_immediate_text(
    entries: tuple[ExplanationEntry, ...],
) -> str | None:
    for source in ("general", "command_bias"):
        published = _published_recognition_source_text(entries, source)
        if published is not None:
            return published
    return None


def _published_recognition_source_text(
    entries: tuple[ExplanationEntry, ...],
    source: str,
) -> str | None:
    """Return one recognition lane's published text, preferring its exact trace."""

    trace = _last(entries, f"recognition.trace.{source}")
    published = _trace_published(trace)
    if published is not None:
        return published
    immediate = _last(entries, f"recognition.immediate.{source}")
    if immediate is None:
        return None
    text = _fields(immediate).get("text")
    return None if _missing(text) else text


def _quoted(value: str) -> str:
    if _redacted(value):
        return value
    return quote_gui_text(value)


def _quoted_or_unavailable(value: str) -> str:
    if _missing(value):
        return "Unavailable"
    return _quoted(value)


def _redacted(value: str) -> bool:
    return value.startswith("<redacted")


def _missing(value: str | None) -> bool:
    return value is None or value in _MISSING_VALUES


def _list_field(value: str | None) -> tuple[str, ...]:
    if _missing(value):
        return ()
    assert value is not None
    return tuple(item for item in value.split(",") if item)


def _int_field(
    value: str | None,
    integrity: list[str],
    name: str,
) -> int:
    try:
        result = int(value or "0")
    except ValueError:
        integrity.append(f"{name} is not an integer: {value!r}")
        return 0
    if result < 0:
        integrity.append(f"{name} is negative: {result}")
        return 0
    return result


def _live_label(source: str) -> str:
    return {
        "general": "Fast-General",
        "command_bias": "Fast-Command",
        "quality": "High Accuracy",
    }.get(source, f"Fast-{source.replace('_', ' ').title()}")


def _terminal_tone(status: str | None) -> GuiTone:
    if status is None:
        return "info"
    if status in {"success", "transcribed"}:
        return "success"
    if status in {"partial_failure", "cancelled"}:
        return "warning"
    if status in {"rejected", "unmatched", "mic_asleep"}:
        return "warning"
    return "error"


def _id_fragment(value: str | None) -> str:
    if not value:
        return "none"
    return "".join(
        character if character.isalnum() else f"_{ord(character):04x}_"
        for character in value
    )


def _known_entry_code(code: str) -> bool:
    return code in _KNOWN_ENTRY_CODES or any(
        code.startswith(prefix) for prefix in _KNOWN_ENTRY_CODE_PREFIXES
    )


def _render_value(value: GuiDisplayValue) -> str:
    text = _quoted(value.text) if value.quoted else value.text
    comparison = "" if value.compare_to is None else f" -> {value.compare_to}"
    return f"{value.key}={text}{comparison}"


def _render_evidence(reference: GuiEvidenceRef) -> str:
    result = f"#{reference.sequence:03d} {reference.code}"
    if reference.reason:
        result += f" reason={reference.reason}"
    if reference.subcode:
        result += f" subcode={reference.subcode}"
    return result


def _raw_evidence_sentence(entry: ExplanationEntry) -> str:
    result = f"{entry.code}: {entry.outcome}"
    if entry.reason:
        result += f" ({entry.reason})"
    return result


def _all_field_values(
    entry: ExplanationEntry,
) -> tuple[GuiDisplayValue, ...]:
    return tuple(
        GuiDisplayValue(
            f"raw.{entry.sequence}.{name}",
            value,
        )
        for name, value in entry.fields
    )


def _collection_gap_message(gap: str) -> str:
    return {
        "queue_overflow": (
            "Log incomplete: collector queue overflow; some evidence may be "
            "missing"
        ),
        "entry_cap": (
            "Log incomplete: entry cap reached; lower-priority detail was "
            "omitted"
        ),
        "projection_error": (
            "Log incomplete: an event could not be projected"
        ),
        "shutdown_undrained": (
            "Log incomplete: shutdown left diagnostic events undrained"
        ),
        "collector_not_accepting": (
            "Log incomplete: the collector was no longer accepting events"
        ),
        "duplicate_terminal_event": (
            "Log integrity warning: a duplicate terminal event was ignored"
        ),
    }.get(gap, f"Log incomplete: {gap}")


__all__ = [
    "GUI_LINE_ROLES",
    "GUI_TONES",
    "GuiDisplayValue",
    "GuiEvidenceRef",
    "GuiExplanation",
    "GuiLine",
    "GuiLineRole",
    "GuiSection",
    "GuiTone",
    "build_gui_explanation",
    "quote_gui_text",
    "render_gui",
    "render_gui_delta",
]
