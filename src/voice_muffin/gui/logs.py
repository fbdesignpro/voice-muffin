# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Headless policies and adapters for the recognition logs on Debug."""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol, TypeAlias

from voice_muffin.runtime.context_diagnostics import context_source_label
from voice_muffin.runtime.explanation import UtteranceExplanation
from voice_muffin.runtime.explanation_gui import (
    GuiExplanation,
    GuiLine,
    GuiTone,
    quote_gui_text,
)

GuiPage: TypeAlias = Literal["home", "debug"]
GuiLogKey: TypeAlias = tuple[int, str]
GuiEmphasisStyle: TypeAlias = Literal["bold", "underline"]

GUI_PAGES: tuple[GuiPage, ...] = ("home", "debug")
LOG_CARD_LIMIT = 10
# Collector retention includes filtered no-text/no-speech utterances; GUI
# retention includes only admitted cards. Four times the card limit leaves room
# for 30 intervening filtered records while all ten visible cards stay watchable.
GUI_EXPLANATION_RETENTION_FLOOR = LOG_CARD_LIMIT * 4
LOGS_TARGET_WIDTH = 1280
LOGS_TARGET_HEIGHT = 800
LOGS_SCREEN_MARGIN = 32
COPY_FEEDBACK_MS = 1_500
CONTEXT_PANEL_TEXT_LIMIT = 100
_CONTEXT_TEXT_LINE_IDS = frozenset(
    {
        "context.left", "context.right", "context.text_target.before",
        "context.text_target.selection", "context.text_target.after",
    }
)

_FILTERED_RECOGNITION_STATUSES = frozenset({"no_speech", "no_text"})
_CARD_SECTION_ORDER = {
    "recognition": 0,
    "quality": 1,
    "context": 2,
    # Rendering substitutes after context capture and before delivery.
    "replacements": 3,
    "execution": 4,
    "outcome": 5,
}
_CARD_SECTION_TITLES = {
    "recognition": "Fast recognizer",
    "quality": "High accuracy",
    "context": "Context",
    "replacements": "Replacements",
    "execution": "Execution",
    "outcome": "Outcome",
}
_CARD_TONE_PRECEDENCE: dict[GuiTone, int] = {
    "error": 5,
    "warning": 4,
    "success": 3,
    "info": 2,
    "muted": 1,
}
_CARD_UNAVAILABLE_TEXT = frozenset(
    {"", "redacted", "redacted_or_unavailable", "unavailable"}
)


@dataclass(frozen=True)
class GuiLogRecord:
    """One immutable revision shared by card rendering and exact Copy output."""

    session_generation: int
    utterance_id: str
    ordinal: int
    revision: int
    terminal_transcript: str | None
    terminal_text_length: int
    explanation: GuiExplanation
    concise_text: str
    primary_failure_reason: str | None = None
    copy_text: str | None = None

    def __post_init__(self) -> None:
        for name, value, minimum in (
            ("session_generation", self.session_generation, 1),
            ("ordinal", self.ordinal, 1),
            ("revision", self.revision, 0),
            ("terminal_text_length", self.terminal_text_length, 0),
        ):
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not self.utterance_id:
            raise ValueError("utterance_id must not be empty")
        if self.terminal_transcript is not None and not isinstance(
            self.terminal_transcript, str
        ):
            raise TypeError("terminal_transcript must be text or None")
        if not isinstance(self.concise_text, str):
            raise TypeError("concise_text must be text")
        if self.copy_text is not None and not isinstance(self.copy_text, str):
            raise TypeError("copy_text must be text or None")
        if self.explanation.utterance_id != self.utterance_id:
            raise ValueError("GUI explanation belongs to a different utterance")
        if self.explanation.revision != self.revision:
            raise ValueError("GUI explanation revision does not match the record")

    @property
    def stable_key(self) -> GuiLogKey:
        return (self.session_generation, self.utterance_id)


@dataclass(frozen=True)
class GuiLogCardLine:
    line_id: str
    role: Literal["headline", "detail"]
    tone: GuiTone
    label: str
    sentence: str
    accent_text: str | None = None
    accent_tone: GuiTone | None = None
    emphasis_text: str | None = None
    emphasis_style: GuiEmphasisStyle = "bold"
    error_text: str | None = None
    success_text: str | None = None


@dataclass(frozen=True)
class GuiLogCardSection:
    section_id: str
    title: str
    tone: GuiTone
    lines: tuple[GuiLogCardLine, ...]


@dataclass(frozen=True)
class GuiLogCard:
    stable_key: GuiLogKey
    revision: int
    terminal_status: str
    terminal_tone: GuiTone
    title: str
    execution_start_latency_ms: float | None
    transcript: str | None
    transcript_length: int
    sections: tuple[GuiLogCardSection, ...]


def build_gui_log_record(
    snapshot: UtteranceExplanation,
    *,
    session_generation: int,
    ordinal: int,
) -> GuiLogRecord:
    """Project both card and Copy forms from exactly the same snapshot."""

    if not snapshot.finalized:
        raise ValueError("GUI log records require a finalized explanation")
    explanation = snapshot.to_gui()
    return GuiLogRecord(
        session_generation=session_generation,
        utterance_id=snapshot.utterance_id,
        ordinal=ordinal,
        revision=snapshot.revision,
        terminal_transcript=snapshot.terminal_text,
        terminal_text_length=snapshot.terminal_text_length,
        explanation=explanation,
        concise_text=snapshot.render_concise(),
        # Copy is a diagnostic export, independent of compact card presentation.
        copy_text=snapshot.render_concise() + "\n\nDetailed evidence\n" + snapshot.render_detailed(),
        primary_failure_reason=snapshot.primary_failure_reason,
    )


def record_is_meaningful(record: GuiLogRecord) -> bool:
    """Use the same admission policy for watched outcomes and projected cards."""

    return outcome_is_meaningful(
        text=record.terminal_transcript,
        text_length=record.terminal_text_length,
        status=record.explanation.terminal_status,
        primary_failure_reason=record.primary_failure_reason,
    )


def outcome_is_meaningful(
    *,
    text: str | None,
    text_length: int,
    status: str | None,
    primary_failure_reason: str | None,
) -> bool:
    """Keep failures visible even when routing could not select a transcript."""

    if text_length > 0 and (not text or bool(text.strip())):
        return True
    # Arbitration conflicts have no selected text; treating them as noise hides
    # both recognizers' words and the reason nothing was inserted.
    return status not in {None, "success", "transcribed", "unmatched", "mic_asleep"} and (
        primary_failure_reason not in {"recognition_no_speech", "recognition_no_text"}
    )


def curate_log_card(record: GuiLogRecord) -> GuiLogCard:
    """Project the full explanation into the compact user-facing card."""

    grouped_lines: dict[
        str,
        list[tuple[tuple[int, int], GuiLogCardLine]],
    ] = {}
    section_titles: dict[str, str] = {}
    section_tones: dict[str, GuiTone] = {}
    high_accuracy_used = any(
        _line_uses_high_accuracy(line)
        for section in record.explanation.sections
        for line in section.lines
    )
    payload_high_accuracy_used = any(
        line.line_id == "payload.selected"
        and _line_value(line, "payload.use") in {"timely_quality_payload", "whole_utterance_candidate"}
        for section in record.explanation.sections
        for line in section.lines
    )
    ordinal = 0
    empty_failure = record.terminal_text_length == 0 and record_is_meaningful(record)
    for section in record.explanation.sections:
        # The complete model and Copy output retain timing, focus classification,
        # terminal authority, and integrity evidence; cards keep the useful flow.
        if section.section_id == "timing" or (section.section_id == "outcome" and not empty_failure):
            continue
        base_section_id = (
            "recognition"
            if section.section_id == "arbitration"
            else section.section_id
        )
        for line in section.lines:
            # A failure before text selection may have only terminal evidence.
            if section.section_id == "outcome" and line.line_id != "outcome.terminal":
                continue
            if _hide_card_line(line):
                continue
            if payload_high_accuracy_used and (
                line.line_id.startswith("quality.q0.")
                and _line_value(line, "quality.q0.use")
                == "discarded_because_payload"
            ):
                # The selected command-text result makes the internal Q0 restart noise.
                continue
            error_text = _line_value(line, f"{line.line_id}.error")
            # An empty modal result can still explain why a spoken cell was refused.
            if error_text is None and any(
                value.key.startswith("recognition.")
                and value.key.endswith(".status")
                and value.text in _FILTERED_RECOGNITION_STATUSES
                for value in line.values
            ):
                continue
            # Punctuation is rendered once from the final selected text, so keep
            # its card evidence with a selected high-accuracy result when present.
            section_id = (
                "quality"
                if _line_uses_high_accuracy(line)
                or (
                    payload_high_accuracy_used
                    and line.line_id in {"routing.rejected", "routing.rejection_detail"}
                )
                or (
                    high_accuracy_used
                    and line.line_id == "recognition.punctuation"
                )
                else base_section_id
            )
            accent_text, accent_tone = _card_line_accent(line)
            card_sentence = _card_description_sentence(
                line,
                _card_line_sentence(line),
            )
            grouped_lines.setdefault(section_id, []).append(
                (
                    (_card_line_rank(section_id, line.line_id), ordinal),
                    GuiLogCardLine(
                        line_id=line.line_id,
                        role=line.role,
                        tone=line.tone,
                        label=_card_line_label(line),
                        sentence=card_sentence,
                        accent_text=accent_text,
                        accent_tone=accent_tone,
                        emphasis_text=_card_line_emphasis(line, card_sentence),
                        emphasis_style=_card_line_emphasis_style(line),
                        error_text=error_text,
                        success_text=_line_value(line, f"{line.line_id}.success"),
                    ),
                )
            )
            ordinal += 1
            section_titles.setdefault(
                section_id,
                _CARD_SECTION_TITLES.get(section_id, section.title),
            )
            current_tone = section_tones.get(section_id, "muted")
            section_tones[section_id] = (
                "success"
                if section_id == "quality"
                else max(
                    (current_tone, section.tone, line.tone),
                    key=_CARD_TONE_PRECEDENCE.__getitem__,
                )
            )
    sections = tuple(
        GuiLogCardSection(
            section_id=section_id,
            title=section_titles[section_id],
            tone=section_tones[section_id],
            lines=tuple(
                line
                for _rank, line in sorted(
                    lines,
                    key=lambda ranked: ranked[0],
                )
            ),
        )
        for section_id, lines in sorted(
            grouped_lines.items(),
            key=lambda item: (
                _CARD_SECTION_ORDER.get(item[0], len(_CARD_SECTION_ORDER)),
                item[0],
            ),
        )
    )
    return GuiLogCard(
        stable_key=record.stable_key,
        revision=record.revision,
        terminal_status=record.explanation.terminal_status or "unknown",
        terminal_tone=record.explanation.terminal_tone,
        title=_card_title(record),
        execution_start_latency_ms=_execution_start_latency_ms(record),
        transcript=record.terminal_transcript,
        transcript_length=record.terminal_text_length,
        sections=sections,
    )


def _hide_card_line(line: GuiLine) -> bool:
    if line.line_id.startswith("integrity.raw."):
        return True
    if line.line_id.startswith("dictation.record."):
        return True
    if line.line_id.startswith("execution.step."):
        return True
    if line.line_id == "context.password":
        return True
    if line.label == "Timing" or line.line_id.startswith(
        ("arbitration.timing", "execution.plan_timing.")
    ):
        return True
    if line.line_id == "execution.program_timing":
        return True
    return any(
        value.key.startswith("timing.")
        or value.key.endswith((".lateness_ms", ".latency_ms"))
        for value in line.values
    )


def _card_line_rank(section_id: str, line_id: str) -> int:
    if section_id == "quality":
        if line_id == "recognition.punctuation":
            return 10
        if line_id == "routing.rejected":
            # Qpayload resolved before semantic command validation; keep that
            # causal order visible when the selected text is later rejected.
            return 20
        if line_id == "routing.rejection_detail":
            return 21
        return 0
    if section_id == "recognition":
        if line_id == "recognition.command_bias":
            return 0
        if line_id == "recognition.general":
            return 10
        if line_id.startswith("recognition."):
            return 20
        if line_id.startswith("quality."):
            return 30
        if line_id == "arbitration.headline":
            return 40
        if line_id == "routing.command":
            return 50
        if line_id == "routing.rejection_detail":
            return 61
        return 60
    if section_id == "context":
        if line_id == "context.status":
            # An overview of what the target supports precedes its evidence.
            return -10
        if line_id.startswith("context.text_target."):
            return {
                "summary": 40, "before": 50, "selection": 60,
                "after": 70, "search": 80, "note": 90,
            }.get(line_id.rsplit(".", 1)[-1], 100)
        if line_id == "context.left":
            return 0
        if line_id in {"context.note", "context.selection_note"}:
            return 10
        if line_id == "context.right":
            return 20
        if line_id == "context.right_note":
            return 25
        if line_id.startswith("context.hint."):
            return 30
    return 100


def _card_line_label(line: GuiLine) -> str:
    labels = {
        "recognition.command_bias": "As Command",
        "recognition.general": "As Text",
        "arbitration.headline": "Verdict",
        "routing.command": "Selected",
        "routing.show_recognition": "Show",
        "state.show_mode_changed": "Show mode",
        "state.show_targets_changed": "Show hints",
        "state.show_transition_refused": "Show",
        "context.left": "Before",
        "context.note": "Before note",
        "context.selection_note": "Context note",
        "context.right": "After",
        "context.right_note": "After note",
        "execution.text_delivery": "Delivery",
    }
    if line.line_id.startswith("context.hint."):
        return "Special"
    if _line_uses_high_accuracy(line):
        if (
            line.line_id == "payload.selected"
            and _line_value(line, "payload.owner") == "open_tail_command"
        ):
            # Distinguish a command's high-quality tail from whole-utterance HQ.
            return "HQ payload"
        return "HQ"
    return labels.get(line.line_id, line.label)


def _card_line_sentence(line: GuiLine) -> str:
    # Modal resolution already includes the label and the final action error.
    if line.line_id in {"recognition.grid_label", "recognition.show_number"} and (
        _line_value(line, f"{line.line_id}.reason") is not None
    ):
        return line.sentence
    if line.line_id in _CONTEXT_TEXT_LINE_IDS:
        return _clamp_context_panel_sentence(line)
    if line.line_id.startswith("recognition."):
        transformed = _recognition_transform_sentence(line)
        if transformed is not None:
            return transformed
    # Failed deliveries must retain progress and the backend reason on the card.
    if line.line_id == "execution.text_delivery" and line.outcome == "ok":
        delivered_text = _line_value(line, "execution.delivery.text")
        if (
            delivered_text is not None
            and delivered_text not in _CARD_UNAVAILABLE_TEXT
        ):
            return quote_gui_text(delivered_text)
    if (
        line.line_id == "payload.selected"
        and _line_value(line, "payload.use") in {"timely_quality_payload", "whole_utterance_candidate"}
    ):
        payload_text = _line_value(line, "payload.text")
        if payload_text is not None and payload_text not in _CARD_UNAVAILABLE_TEXT:
            return quote_gui_text(payload_text)
    if line.line_id == "routing.command":
        command_id = _line_value(line, "routing.command_id")
        sentence = (
            line.sentence.removeprefix("selected command ")
            if command_id is None
            else command_id
        )
        selected_text = _line_value(line, "routing.selected_text")
        if (
            selected_text is not None
            and selected_text not in _CARD_UNAVAILABLE_TEXT
        ):
            sentence = f"{quote_gui_text(selected_text)} → {sentence}"
        repairs = _line_value(line, "routing.repairs")
        if repairs not in {None, "none", "unavailable"}:
            sentence += f" — fixes: {repairs}"
        return sentence
    if line.line_id.startswith("execution.plan."):
        status = _line_value(line, "execution.status")
        command_id = _line_value(line, "execution.command_id")
        # `mixed_text` names an internal pipeline, not a useful user action.
        if status == "success" and command_id == "mixed_text":
            return "Text input sent"
        ops_summary = _line_value(line, "execution.ops_summary")
        # Semantic selection keeps exhaustive diagnostics, but the card only
        # needs the successful operation and exact bounded target text.
        selected_text = _single_text_operation_argument(
            ops_summary,
            "select_text",
        )
        if status == "success" and selected_text is not None:
            return f"Selected {quote_gui_text(selected_text)}"
    return line.sentence


def _clamp_context_panel_sentence(line: GuiLine) -> str:
    """Bound adjacent context displayed on a compact Logs card."""

    context_text = _line_value(line, f"{line.line_id}.text")
    if context_text is None or len(context_text) <= CONTEXT_PANEL_TEXT_LIMIT:
        return line.sentence
    if line.line_id in {"context.left", "context.text_target.before"}:
        # The text nearest the caret is the useful part of preceding context.
        displayed_text = "…" + context_text[-(CONTEXT_PANEL_TEXT_LIMIT - 1) :]
    else:
        displayed_text = context_text[: CONTEXT_PANEL_TEXT_LIMIT - 1] + "…"
    return line.sentence.replace(
        quote_gui_text(context_text),
        quote_gui_text(displayed_text),
        1,
    )


def _card_description_sentence(line: GuiLine, sentence: str) -> str:
    """Sentence-case prose without changing quoted recognition or command ids."""

    if not sentence or not sentence[0].islower():
        return sentence
    if line.line_id == "context.status":
        # Axis tokens are exact field names, and the accent must stay a prefix.
        return sentence
    command_id = _line_value(line, "routing.command_id") or _line_value(
        line,
        "execution.command_id",
    )
    if command_id is not None and sentence.startswith(command_id):
        return sentence
    return sentence[0].upper() + sentence[1:]


def _card_line_accent(line: GuiLine) -> tuple[str | None, GuiTone | None]:
    if line.line_id == "context.status":
        # The insertion-mode clause shares the blue context accent with the
        # source labels of the other context lines; the selection clause and
        # the axis codes (detail values) stay plain.
        prefix, separator, _ = line.sentence.partition("; Selection:")
        if separator and prefix.startswith("Insertion mode:"):
            return prefix, "info"
        # Older immutable GUI records still carry the axis-code summary prefix.
        summary = _line_value(line, "context.status.summary")
        if summary and line.sentence.startswith(summary):
            return summary, "info"
        return None, None
    if line.line_id not in _CONTEXT_TEXT_LINE_IDS:
        return None, None
    source = _line_value(line, f"{line.line_id}.source")
    source_label = _line_value(line, f"{line.line_id}.source_label") or context_source_label(
        source or "unavailable",
        _line_value(line, f"{line.line_id}.capture_source") or "unknown",
    )
    # Context source labels use blue to match their section header.
    accent_map: dict[str, tuple[str, GuiTone]] = {
        "captured": (source_label, "info"),
        "dictation_continuity": ("Inferred from last dictation", "info"),
        "app_rule": ("Application rule", "info"),
        "unavailable": (source_label, "info"),
    }
    accent = accent_map.get(source or "")
    # Older immutable GUI records can still carry the original prefixes.
    if source == "captured" and line.sentence.startswith("Captured:"):
        return "Captured:", "info"
    if source == "unavailable" and line.sentence == "Unavailable":
        return "Unavailable", "info"
    if accent is None or not line.sentence.startswith(accent[0]):
        return None, None
    return accent


def _card_line_emphasis(line: GuiLine, card_sentence: str) -> str | None:
    """Return the high-signal result text that the card should emphasize."""

    if line.line_id == "execution.text_delivery":
        delivered_text = _line_value(line, "execution.delivery.text")
        if delivered_text is None or delivered_text in _CARD_UNAVAILABLE_TEXT:
            return None
        quoted_text = quote_gui_text(delivered_text)
        return quoted_text if line.sentence.startswith(quoted_text) else None
    if line.line_id.startswith("quality.q0."):
        quality_text = _line_value(line, "quality.q0.text")
        if quality_text is None or quality_text in _CARD_UNAVAILABLE_TEXT:
            return None
        quoted_text = quote_gui_text(quality_text)
        return quoted_text if card_sentence.startswith(quoted_text) else None
    if (
        line.line_id == "payload.selected"
        and _line_value(line, "payload.use") in {"timely_quality_payload", "whole_utterance_candidate"}
    ):
        payload_text = _line_value(line, "payload.text")
        if payload_text is None or payload_text in _CARD_UNAVAILABLE_TEXT:
            return None
        quoted_text = quote_gui_text(payload_text)
        return quoted_text if card_sentence.startswith(quoted_text) else None
    if line.line_id in {
        "recognition.command_bias",
        "recognition.general",
        "arbitration.headline",
    }:
        return card_sentence
    if line.line_id in _CONTEXT_TEXT_LINE_IDS:
        source = _line_value(line, f"{line.line_id}.source")
        accent, _ = _card_line_accent(line)
        if source == "captured" and accent is not None:
            # Cards may clamp context, so emphasize their rendered text rather
            # than the longer diagnostic sentence stored on the source line.
            return card_sentence.removeprefix(accent).lstrip()
    return None


def _card_line_emphasis_style(line: GuiLine) -> GuiEmphasisStyle:
    # A verdict is a classification, so underline it without giving it result weight.
    return "underline" if line.line_id == "arbitration.headline" else "bold"


def _line_uses_high_accuracy(line: GuiLine) -> bool:
    if line.line_id.startswith("quality.q0."):
        return _line_value(line, "quality.q0.use") == "fast_plain_payload" or (
            _line_value(line, "quality.q0.use") == "whole_utterance_candidate"
            and _line_value(line, "quality.q0.fallback_decision") in {"command", "dictation", "quality"}
        )
    return (
        line.line_id == "payload.selected"
        and _line_value(line, "payload.use") in {"timely_quality_payload", "whole_utterance_candidate"}
    )


def _execution_start_latency_ms(record: GuiLogRecord) -> float | None:
    """Return the first endpoint-to-effect delay recorded for this card."""

    for section in record.explanation.sections:
        for line in section.lines:
            if not line.line_id.startswith("execution.plan."):
                continue
            value = _line_value(line, "execution.endpoint_to_execution_ms")
            if value is None:
                continue
            try:
                latency_ms = float(value)
            except ValueError:
                continue
            if latency_ms >= 0:
                return latency_ms
    for section in record.explanation.sections:
        for line in section.lines:
            if line.line_id != "execution.text_delivery":
                continue
            value = _line_value(line, "execution.endpoint_to_text_delivery_ms")
            if value is None:
                continue
            try:
                latency_ms = float(value)
            except ValueError:
                continue
            if latency_ms >= 0:
                return latency_ms
    return None


def _card_title(record: GuiLogRecord) -> str:
    """Choose the delivered text or command name that identifies a log card."""

    delivered_text: str | None = None
    command_id: str | None = None
    fallback_text: str | None = None
    program_step_ids: list[str] = []
    plan_command_ids: list[str] = []
    for section in record.explanation.sections:
        for line in section.lines:
            if line.line_id == "execution.text_delivery":
                delivered_text = _line_value(line, "execution.delivery.text")
            elif line.line_id.startswith("execution.step."):
                command = _line_value(line, "execution.command_id")
                if command is not None and command not in _CARD_UNAVAILABLE_TEXT:
                    program_step_ids.append(command)
            elif line.line_id.startswith("execution.plan."):
                command = _line_value(line, "execution.command_id")
                if command is not None and command not in _CARD_UNAVAILABLE_TEXT:
                    plan_command_ids.append(command)
            elif line.line_id == "routing.command":
                command_id = _line_value(line, "routing.command_id")
            elif line.line_id == "recognition.general":
                fallback_text = _line_value(
                    line,
                    "recognition.general.published",
                )

    # A multi-step program needs every executed command in its title. Prefer
    # step evidence because plan lines can duplicate the same program steps.
    commands = (
        program_step_ids if len(program_step_ids) > 1 else plan_command_ids
    )
    if len(commands) > 1:
        return "[Multiple commands] " + ", ".join(commands)

    # Delivery is authoritative; recognition text is only a fallback when a
    # text attempt never reached the delivery event.
    if (
        delivered_text is not None
        and delivered_text not in _CARD_UNAVAILABLE_TEXT
    ):
        return quote_gui_text(delivered_text)
    if command_id is not None and command_id not in _CARD_UNAVAILABLE_TEXT:
        return command_id
    if (
        fallback_text is not None
        and fallback_text not in _CARD_UNAVAILABLE_TEXT
    ):
        return quote_gui_text(fallback_text)
    if record.terminal_transcript is not None:
        return quote_gui_text(record.terminal_transcript)
    return quote_gui_text("unavailable")


def _recognition_transform_sentence(line: GuiLine) -> str | None:
    prefix = f"{line.line_id}."
    raw = _line_value(line, prefix + "raw")
    canonical = _line_value(line, prefix + "canonical")
    published = _line_value(line, prefix + "published")
    if published is None or published in _CARD_UNAVAILABLE_TEXT:
        return None
    if (
        raw is None
        or canonical is None
        or raw in _CARD_UNAVAILABLE_TEXT
        or canonical in _CARD_UNAVAILABLE_TEXT
    ):
        return quote_gui_text(published)

    transforms: list[str] = []
    if raw != canonical:
        transforms.append("TEXT CLEANUP")
    repair_count = _line_value(line, prefix + "casing_repair_count")
    if published != canonical or repair_count not in {None, "0"}:
        # Recognition casing repairs restore capitalization, not the words themselves.
        transforms.append("CASING")
    if not transforms:
        return quote_gui_text(published)
    return (
        f"{quote_gui_text(raw)} → [{' + '.join(transforms)}] → "
        f"{quote_gui_text(published)}"
    )


def _line_value(line: GuiLine, key: str) -> str | None:
    return next(
        (value.text for value in line.values if value.key == key),
        None,
    )


def _single_text_operation_argument(
    summary: str | None,
    operation: str,
) -> str | None:
    """Extract one quoted text argument from a bounded operation summary."""

    prefix = f"{operation}("
    if summary is None or not summary.startswith(prefix) or not summary.endswith(")"):
        return None
    try:
        value = ast.literal_eval(summary[len(prefix) : -1])
    except (SyntaxError, ValueError):
        return None
    return value if isinstance(value, str) else None


def logs_window_size(
    current_width: int,
    current_height: int,
    screen_width: int,
    screen_height: int,
    *,
    target_width: int = LOGS_TARGET_WIDTH,
    target_height: int = LOGS_TARGET_HEIGHT,
    screen_margin: int = LOGS_SCREEN_MARGIN,
) -> tuple[int, int]:
    """Expand toward the Logs target without ever shrinking a user-sized window."""

    values = (
        current_width,
        current_height,
        screen_width,
        screen_height,
        target_width,
        target_height,
    )
    if any(value <= 0 for value in values) or screen_margin < 0:
        raise ValueError("window and screen dimensions must be positive")
    available_width = max(1, screen_width - (screen_margin * 2))
    available_height = max(1, screen_height - (screen_margin * 2))
    return (
        max(current_width, min(target_width, available_width)),
        max(current_height, min(target_height, available_height)),
    )


class ClipboardAdapter(Protocol):
    def copy_text(self, text: str) -> None: ...


class SchedulerAdapter(Protocol):
    def call_later(self, delay_ms: int, callback: Callable[[], None]) -> object: ...

    def cancel(self, handle: object) -> None: ...


CopyFeedbackCallback: TypeAlias = Callable[[GuiLogKey, str | None], None]


class LogCopyController:
    """Copy exact concise text and manage adapter-driven inline feedback."""

    def __init__(
        self,
        clipboard: ClipboardAdapter,
        scheduler: SchedulerAdapter,
        feedback: CopyFeedbackCallback,
        *,
        feedback_ms: int = COPY_FEEDBACK_MS,
    ) -> None:
        if feedback_ms <= 0:
            raise ValueError("feedback_ms must be positive")
        self._clipboard = clipboard
        self._scheduler = scheduler
        self._feedback = feedback
        self._feedback_ms = feedback_ms
        self._pending: dict[GuiLogKey, object] = {}

    def copy(self, record: GuiLogRecord) -> bool:
        key = record.stable_key
        self._cancel(key)
        try:
            self._clipboard.copy_text(record.copy_text if record.copy_text is not None else record.concise_text)
        except Exception as exc:  # noqa: BLE001
            detail = " ".join(str(exc).split()) or type(exc).__name__
            self._feedback(key, f"Copy failed: {detail}")
            return False
        self._feedback(key, "Copied")

        def clear() -> None:
            self._pending.pop(key, None)
            self._feedback(key, None)

        self._pending[key] = self._scheduler.call_later(
            self._feedback_ms,
            clear,
        )
        return True

    def close(self) -> None:
        for key in tuple(self._pending):
            self._cancel(key)

    def _cancel(self, key: GuiLogKey) -> None:
        handle = self._pending.pop(key, None)
        if handle is not None:
            self._scheduler.cancel(handle)


__all__ = [
    "COPY_FEEDBACK_MS",
    "GUI_EXPLANATION_RETENTION_FLOOR",
    "GUI_PAGES",
    "LOGS_SCREEN_MARGIN",
    "LOGS_TARGET_HEIGHT",
    "LOGS_TARGET_WIDTH",
    "LOG_CARD_LIMIT",
    "ClipboardAdapter",
    "GuiEmphasisStyle",
    "GuiLogCard",
    "GuiLogCardLine",
    "GuiLogCardSection",
    "GuiLogKey",
    "GuiLogRecord",
    "GuiPage",
    "LogCopyController",
    "SchedulerAdapter",
    "build_gui_log_record",
    "curate_log_card",
    "logs_window_size",
    "outcome_is_meaningful",
    "record_is_meaningful",
]
