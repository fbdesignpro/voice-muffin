# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias

from voice_muffin.commands.numbers import (
    IntegerReading,
    IntegerTokenRepair,
    integer_readings,
    spoken_integer_vocabulary,
)
from voice_muffin.core.show_numbers import is_show_target_number, show_target_numbers
from voice_muffin.number_parsing import (
    NUMBER_MAX_VALUE,
    NumberCatalog,
    canonicalize_integer_homophone,
    load_default_number_catalog,
)
from voice_muffin.recognition.model import (
    RECOGNITION_ROUTING_MODES,
    RecognitionRoutingMode,
    canonicalize_recognition_text,
)
from voice_muffin.recognition.overlay_actions import (
    DEFAULT_POINTER_ACTION,
    OVERLAY_ACTION_VOCABULARY,
    PointerAction,
    parse_pointer_prefix,
    parse_standalone_pointer_action,
)

ShowUtteranceDisposition: TypeAlias = Literal[
    "number",
    "number_unavailable",
    "number_out_of_range",
    "number_ambiguous",
    "pointer",
    "fall_through",
    "dismiss_unknown",
    "turn_off",
    "stale_mode",
    "show_not_ready",
]
TransientShowTopology: TypeAlias = Literal[
    "constrained_only",
    "general_safety_veto",
]

SHOW_UTTERANCE_DISPOSITIONS: tuple[ShowUtteranceDisposition, ...] = (
    "number",
    "number_unavailable",
    "number_out_of_range",
    "number_ambiguous",
    "pointer",
    "fall_through",
    "dismiss_unknown",
    "turn_off",
    "stale_mode",
    "show_not_ready",
)
SHOW_GRAMMAR_CONTROL_WORDS = ("show", "off", "[unk]")

# Both Show modes use exclusive numeric input. The optional general veto remains
# available to the comparative recognition probe only.
SHIPPED_TRANSIENT_SHOW_TOPOLOGY: TransientShowTopology = "constrained_only"


@dataclass(frozen=True)
class ShowUtteranceResolution:
    """One pure modal routing decision made before ordinary arbitration."""

    disposition: ShowUtteranceDisposition
    routing_mode: RecognitionRoutingMode
    routing_generation: int
    number: int | None
    constrained_text: str | None
    general_veto: bool
    reason: str
    action: PointerAction = DEFAULT_POINTER_ACTION

    def __post_init__(self) -> None:
        if not isinstance(self.action, PointerAction):
            raise TypeError("Show pointer action must be a PointerAction")
        if self.disposition not in SHOW_UTTERANCE_DISPOSITIONS:
            raise ValueError(
                f"unsupported Show utterance disposition: {self.disposition!r}"
            )
        if self.routing_mode not in RECOGNITION_ROUTING_MODES:
            raise ValueError(
                f"unsupported recognition routing mode: {self.routing_mode!r}"
            )
        if self.routing_mode == "normal":
            raise ValueError("a Show utterance resolution requires an active Show route")
        if (
            not isinstance(self.routing_generation, int)
            or isinstance(self.routing_generation, bool)
            or self.routing_generation < 0
        ):
            raise ValueError("Show routing generation must be non-negative")
        if self.number is not None and (
            not isinstance(self.number, int) or isinstance(self.number, bool)
        ):
            raise TypeError("resolved Show number must be an integer or None")
        if self.constrained_text is not None and not isinstance(
            self.constrained_text,
            str,
        ):
            raise TypeError("constrained Show text must be a string or None")
        if not isinstance(self.general_veto, bool):
            raise TypeError("Show general_veto must be a boolean")
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("Show resolution reason must not be empty")


def build_show_number_grammar(
    catalog: NumberCatalog | None = None,
    *,
    maximum: int,
) -> tuple[str, ...]:
    """Build a target-independent grammar through the largest assignable label."""

    if not isinstance(maximum, int) or isinstance(maximum, bool):
        raise TypeError("Show grammar maximum must be an integer")
    if maximum <= 0:
        raise ValueError("Show grammar maximum must be positive")
    selected = catalog or load_default_number_catalog()
    integer_words = spoken_integer_vocabulary(
        selected,
        minimum=1,
        maximum=maximum,
    )
    # Show labels never contain zero, so do not bias this lane toward the
    # confusing 'oh' forms. The shared dictation parser still accepts them.
    # Pointer verbs share the Grid vocabulary so both overlays are spoken alike.
    return tuple(
        dict.fromkeys(
            (
                *(word for word in integer_words if word not in selected.year_zero_words),
                *SHOW_GRAMMAR_CONTROL_WORDS,
                *sorted(OVERLAY_ACTION_VOCABULARY),
            )
        )
    )


def show_number_grammar_digest(grammar: Sequence[str]) -> str:
    """Return the stable identity printed by the live recognition probe."""

    words = tuple(grammar)
    if not words or not all(isinstance(word, str) and word for word in words):
        raise ValueError("Show grammar must contain nonempty string tokens")
    encoded = json.dumps(words, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def complete_integer_readings(
    text_or_tokens: str | Sequence[str],
    *,
    allow_homophones: bool,
    catalog: NumberCatalog | None = None,
) -> tuple[IntegerReading, ...]:
    """Keep complete cardinal readings and digit-by-digit Show label readings."""

    tokens = _normalized_tokens(text_or_tokens)
    selected = catalog or load_default_number_catalog()
    readings = tuple(
        reading
        for reading in integer_readings(
            tokens,
            allow_homophones=allow_homophones,
            catalog=selected,
        )
        if reading.tokens_consumed == len(tokens)
    )
    digits = _complete_digit_reading(tokens, allow_homophones, selected)
    return readings if digits is None or digits in readings else (*readings, digits)


def _complete_digit_reading(
    tokens: tuple[str, ...],
    allow_homophones: bool,
    catalog: NumberCatalog,
) -> IntegerReading | None:
    """Join complete single-digit tokens without changing ordinary dictation parsing."""

    # Show labels can be spelled out; ordinary adjacent numbers must remain text.
    if not 2 <= len(tokens) <= len(str(NUMBER_MAX_VALUE)):
        return None
    units = catalog.unit_values
    number = 0
    repairs: list[IntegerTokenRepair] = []
    for offset, token in enumerate(tokens):
        canonical = canonicalize_integer_homophone(token) if allow_homophones else token
        digit = units.get(canonical)
        if digit is None and len(canonical) == 1 and "0" <= canonical <= "9":
            digit = int(canonical)
        if digit is None:
            # Never accept a numeric prefix, mixed cardinal phrase, or trailing word.
            return None
        number = number * 10 + digit
        if canonical != token:
            repairs.append(IntegerTokenRepair(offset, token, canonical))
    return IntegerReading(number, len(tokens), tuple(repairs))


def resolve_complete_spoken_integer(
    text_or_tokens: str | Sequence[str],
    *,
    allow_homophones: bool,
    catalog: NumberCatalog | None = None,
) -> int | None:
    """Resolve exactly one distinct full-token integer, or fail closed."""

    readings = complete_integer_readings(
        text_or_tokens,
        allow_homophones=allow_homophones,
        catalog=catalog,
    )
    values = {reading.value for reading in readings}
    return next(iter(values)) if len(values) == 1 else None


def resolve_show_utterance(
    *,
    routing_mode: RecognitionRoutingMode,
    routing_generation: int,
    constrained_text: str | None,
    general_text: str | None = None,
    target_count: int | None = None,
    transient_general_safety_veto: bool = False,
    current_routing_mode: RecognitionRoutingMode | None = None,
    current_routing_generation: int | None = None,
    catalog: NumberCatalog | None = None,
    navigation_enabled: bool = False,
    off_phrases: frozenset[str] = frozenset(),
) -> ShowUtteranceResolution:
    """Resolve Show controls and complete numbers without ordinary arbitration.

    `off_phrases` are the effective phrases of the commands that turn Show off,
    so a renamed or disabled one changes what ends Show here too.
    """

    if routing_mode not in {"show_transient", "show_sticky"}:
        raise ValueError("Show resolution requires a transient or sticky route")
    if (
        not isinstance(routing_generation, int)
        or isinstance(routing_generation, bool)
        or routing_generation < 0
    ):
        raise ValueError("Show routing generation must be non-negative")
    if not isinstance(transient_general_safety_veto, bool):
        raise TypeError("transient general safety-veto flag must be a boolean")
    if transient_general_safety_veto and routing_mode != "show_transient":
        raise ValueError("the general safety veto applies only to transient Show")
    if target_count is not None and (
        not isinstance(target_count, int)
        or isinstance(target_count, bool)
        or target_count < 0
    ):
        raise ValueError("Show target count must be non-negative or None")
    if current_routing_mode is not None and current_routing_mode not in (
        RECOGNITION_ROUTING_MODES
    ):
        raise ValueError("current recognition routing mode is unsupported")
    if current_routing_generation is not None and (
        not isinstance(current_routing_generation, int)
        or isinstance(current_routing_generation, bool)
        or current_routing_generation < 0
    ):
        raise ValueError("current routing generation must be non-negative")

    constrained = _canonical_optional(constrained_text)
    general = (
        _canonical_optional(general_text)
        if transient_general_safety_veto else None
    )
    if (
        current_routing_mode is not None
        and current_routing_mode != routing_mode
    ) or (
        current_routing_generation is not None
        and current_routing_generation != routing_generation
    ):
        return ShowUtteranceResolution(
            "stale_mode",
            routing_mode,
            routing_generation,
            None,
            constrained,
            False,
            "routing_changed",
        )

    if constrained is not None and " ".join(constrained.casefold().split()) in off_phrases:
        return ShowUtteranceResolution(
            "turn_off",
            routing_mode,
            routing_generation,
            None,
            constrained,
            False,
            "show_off",
        )

    constrained_tokens = () if constrained is None else _normalized_tokens(constrained)
    standalone_action = parse_standalone_pointer_action(constrained_tokens)
    if standalone_action is not None:
        return ShowUtteranceResolution(
            "pointer",
            routing_mode,
            routing_generation,
            None,
            constrained,
            False,
            "complete_pointer_action",
            standalone_action,
        )

    # An optional spoken pointer verb precedes the label, exactly as in Grid;
    # what remains must still address one target on its own.
    constrained_prefix = (
        None if constrained is None else parse_pointer_prefix(constrained_tokens)
    )
    if constrained_prefix is not None and constrained_prefix.action is None:
        assert constrained_prefix.reason is not None
        return ShowUtteranceResolution(
            "dismiss_unknown",
            routing_mode,
            routing_generation,
            None,
            constrained,
            transient_general_safety_veto,
            constrained_prefix.reason,
        )
    action = DEFAULT_POINTER_ACTION if constrained_prefix is None else constrained_prefix.action
    assert action is not None
    verb = len(action.modifiers)
    if (
        navigation_enabled
        and routing_mode == "show_sticky"
        and constrained_tokens[verb:verb + 1] in {("left",), ("right",), ("write",)}
        and constrained_tokens[verb + 1:verb + 2] != ("click",)
    ):
        # An invalid arrow count must not fall through to a different pointer effect.
        return ShowUtteranceResolution(
            "dismiss_unknown", routing_mode, routing_generation, None,
            constrained, False, "horizontal_click_requires_explicit_click",
        )
    # The modal lane supplies numeric intent even when ASR emits a control-word
    # homophone such as "to"; only a complete number can survive these repairs.
    constrained_number = (
        None
        if constrained_prefix is None
        else resolve_complete_spoken_integer(
            constrained_prefix.body,
            allow_homophones=True,
            catalog=catalog,
        )
    )
    if constrained_number is None:
        return ShowUtteranceResolution(
            "dismiss_unknown",
            routing_mode,
            routing_generation,
            None,
            constrained,
            transient_general_safety_veto,
            "unknown_consumed",
        )

    if routing_mode == "show_transient" and transient_general_safety_veto:
        if general is None:
            return ShowUtteranceResolution(
                "dismiss_unknown",
                routing_mode,
                routing_generation,
                constrained_number,
                constrained,
                True,
                "general_unavailable",
                action,
            )
        general_prefix = parse_pointer_prefix(_normalized_tokens(general))
        general_number = (
            None
            if general_prefix.action is None
            else resolve_complete_spoken_integer(
                general_prefix.body,
                allow_homophones=True,
                catalog=catalog,
            )
        )
        if general_number != constrained_number:
            return ShowUtteranceResolution(
                "dismiss_unknown",
                routing_mode,
                routing_generation,
                constrained_number,
                constrained,
                True,
                (
                    "general_non_numeric"
                    if general_number is None
                    else "general_number_mismatch"
                ),
                action,
            )
        # The veto must agree on the effect, not just the target: a disagreement
        # about the button or click count is as unsafe as a wrong number.
        if general_prefix.action != action:
            return ShowUtteranceResolution(
                "dismiss_unknown",
                routing_mode,
                routing_generation,
                constrained_number,
                constrained,
                True,
                "general_action_mismatch",
                action,
            )

    # A target count bounds the assigned sequence, not the numeric label itself.
    if not is_show_target_number(constrained_number) or (
        target_count is not None
        and constrained_number not in show_target_numbers(target_count)
    ):
        return ShowUtteranceResolution(
            "number_out_of_range",
            routing_mode,
            routing_generation,
            constrained_number,
            constrained,
            False,
            "number_out_of_range",
            action,
        )
    return ShowUtteranceResolution(
        "number",
        routing_mode,
        routing_generation,
        constrained_number,
        constrained,
        False,
        "complete_integer",
        action,
    )


def _normalized_tokens(text_or_tokens: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(text_or_tokens, str):
        normalized = canonicalize_recognition_text(text_or_tokens)
        return () if not normalized else tuple(normalized.casefold().split(" "))
    if not isinstance(text_or_tokens, Sequence) or not all(
        isinstance(token, str) and token for token in text_or_tokens
    ):
        raise TypeError("integer input must be text or a sequence of nonempty tokens")
    return tuple(token.casefold() for token in text_or_tokens)


def _canonical_optional(text: str | None) -> str | None:
    if text is None:
        return None
    if not isinstance(text, str):
        raise TypeError("recognition text must be a string or None")
    normalized = canonicalize_recognition_text(text)
    return normalized or None


__all__ = [
    "SHIPPED_TRANSIENT_SHOW_TOPOLOGY",
    "SHOW_GRAMMAR_CONTROL_WORDS",
    "SHOW_UTTERANCE_DISPOSITIONS",
    "ShowUtteranceDisposition",
    "ShowUtteranceResolution",
    "TransientShowTopology",
    "build_show_number_grammar",
    "complete_integer_readings",
    "resolve_complete_spoken_integer",
    "resolve_show_utterance",
    "show_number_grammar_digest",
]
