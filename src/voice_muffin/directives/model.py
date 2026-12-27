# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Literal, TypeAlias

from voice_muffin.context.directive_state import DirectiveAxis, coerce_directive_axis
from voice_muffin.spoken_normalization import normalize_utterance

if TYPE_CHECKING:
    from voice_muffin.commands.model import InterpretationRepair, TokenSpan


DirectiveLifetime: TypeAlias = Literal["one_shot", "persistent"]


@dataclass(frozen=True, order=True)
class DirectiveHomophone:
    """One reviewed locale-scoped observed-to-canonical token repair."""

    observed_token: str
    canonical_token: str

    def __post_init__(self) -> None:
        for name in ("observed_token", "canonical_token"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"directive homophone {name} must be a string")
            normalized = normalize_utterance(value)
            if normalized != (value,):
                raise ValueError(
                    f"directive homophone {name} must be one normalized token"
                )
        if self.observed_token == self.canonical_token:
            raise ValueError("directive homophone repair must change one token")


@dataclass(frozen=True)
class DirectiveSpec:
    """The recognition view of one validated catalog declaration."""

    id: str
    spoken_patterns: tuple[str, ...]
    axis: DirectiveAxis
    lifetime: DirectiveLifetime
    priority: int = 0
    inline: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("directive id must not be empty")
        if not isinstance(self.axis, str):
            raise TypeError("directive axis must be a string")
        if self.lifetime not in {"one_shot", "persistent"}:
            raise ValueError(f"unsupported directive lifetime: {self.lifetime!r}")
        if type(self.inline) is not bool:
            raise TypeError("directive inline eligibility must be a boolean")
        if not isinstance(self.priority, int) or isinstance(self.priority, bool):
            raise TypeError("directive priority must be an integer")
        if not isinstance(self.spoken_patterns, tuple) or not self.spoken_patterns:
            raise ValueError("directive spoken_patterns must be a nonempty tuple")

        normalized: list[str] = []
        for pattern in self.spoken_patterns:
            if not isinstance(pattern, str):
                raise TypeError("directive spoken patterns must be strings")
            tokens = normalize_utterance(pattern)
            if not tokens:
                raise ValueError("directive spoken patterns must not be empty")
            phrase = " ".join(tokens)
            if phrase not in normalized:
                normalized.append(phrase)
        object.__setattr__(self, "id", self.id.strip())
        object.__setattr__(self, "axis", coerce_directive_axis(self.axis.strip()))
        object.__setattr__(self, "spoken_patterns", tuple(normalized))


@dataclass(frozen=True)
class DirectiveStep:
    """One ordered directive match in a single recognition candidate."""

    index: int
    token_span: TokenSpan
    directive_id: str
    axis: DirectiveAxis
    lifetime: DirectiveLifetime
    repairs: tuple[InterpretationRepair, ...] = ()
    matched_tokens: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        from voice_muffin.commands.model import InterpretationRepair, TokenSpan

        if not isinstance(self.index, int) or isinstance(self.index, bool):
            raise TypeError("directive step index must be an integer")
        if self.index < 0:
            raise ValueError("directive step index must be non-negative")
        if not isinstance(self.token_span, TokenSpan):
            raise TypeError("directive step token_span must be a TokenSpan")
        if not self.directive_id:
            raise ValueError("directive step directive_id must not be empty")
        if not isinstance(self.axis, str):
            raise TypeError("directive step axis must be a string")
        object.__setattr__(self, "axis", coerce_directive_axis(self.axis))
        if self.lifetime not in {"one_shot", "persistent"}:
            raise ValueError(f"unsupported directive lifetime: {self.lifetime!r}")
        if not isinstance(self.repairs, tuple) or not all(
            isinstance(repair, InterpretationRepair) for repair in self.repairs
        ):
            raise TypeError("directive step repairs must be an immutable tuple")
        if len(self.repairs) > 1:
            raise ValueError(
                "directive phrases may contain at most one homophone repair"
            )
        repaired_spans: set[tuple[int, int]] = set()
        for repair in self.repairs:
            if repair.kind != "directive_homophone":
                raise ValueError(
                    "directive steps may contain only directive homophone repairs"
                )
            if repair.directive_id != self.directive_id:
                raise ValueError(
                    "directive repair target differs from its directive step"
                )
            if (
                repair.token_span.start < self.token_span.start
                or repair.token_span.end > self.token_span.end
            ):
                raise ValueError(
                    "directive repair span lies outside its directive step"
                )
            if (
                len(repair.observed_tokens) != 1
                or len(repair.canonical_tokens) != 1
                or repair.changed_token_count != 1
            ):
                raise ValueError(
                    "directive homophone repair must change exactly one token"
                )
            span = (repair.token_span.start, repair.token_span.end)
            if span in repaired_spans:
                raise ValueError("directive homophone repair spans must not overlap")
            repaired_spans.add(span)
        if not isinstance(self.matched_tokens, tuple) or not all(
            isinstance(token, str) and token
            for token in self.matched_tokens
        ):
            raise TypeError(
                "directive matched tokens must be an immutable text tuple"
            )
        if self.matched_tokens and len(self.matched_tokens) != (
            self.token_span.end - self.token_span.start
        ):
            raise ValueError(
                "directive matched tokens must exactly cover its token span"
            )

    @property
    def matched_phrase(self) -> str:
        return " ".join(self.matched_tokens)

    @property
    def kind(self) -> Literal["directive"]:
        return "directive"


@dataclass(frozen=True)
class InlineDirectiveChain:
    """One contiguous inline chain at a payload timeline position."""

    entry_index: int
    steps: tuple[DirectiveStep, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.entry_index, int)
            or isinstance(self.entry_index, bool)
            or self.entry_index < 0
        ):
            raise ValueError("inline chain entry_index must be non-negative")
        if (
            not isinstance(self.steps, tuple)
            or not self.steps
            or not all(isinstance(step, DirectiveStep) for step in self.steps)
        ):
            raise TypeError(
                "inline chain steps must be a nonempty immutable tuple"
            )
        if any(
            current.index >= following.index
            or current.token_span.end != following.token_span.start
            for current, following in zip(
                self.steps,
                self.steps[1:],
                strict=False,
            )
        ):
            raise ValueError(
                "inline chain steps must retain strict, contiguous spoken order"
            )

    @property
    def token_span(self) -> TokenSpan:
        from voice_muffin.commands.model import TokenSpan

        return TokenSpan(
            self.steps[0].token_span.start,
            self.steps[-1].token_span.end,
        )


@dataclass(frozen=True)
class PayloadTextSegment:
    """One nonempty payload-token span rendered under one effective state."""

    entry_index: int
    token_span: TokenSpan
    escaped_token_indices: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        from voice_muffin.commands.model import TokenSpan

        if (
            not isinstance(self.entry_index, int)
            or isinstance(self.entry_index, bool)
            or self.entry_index < 0
        ):
            raise ValueError("payload segment entry_index must be non-negative")
        if not isinstance(self.token_span, TokenSpan):
            raise TypeError("payload segment token_span must be a TokenSpan")
        if self.token_span.end <= self.token_span.start:
            raise ValueError("payload text segments must not be empty")
        if (
            not isinstance(self.escaped_token_indices, tuple)
            or not all(
                isinstance(index, int)
                and not isinstance(index, bool)
                and self.token_span.start <= index < self.token_span.end
                for index in self.escaped_token_indices
            )
        ):
            raise TypeError(
                "escaped payload token indices must be an immutable in-span tuple"
            )
        if tuple(sorted(set(self.escaped_token_indices))) != (
            self.escaped_token_indices
        ):
            raise ValueError(
                "escaped payload token indices must be unique and ordered"
            )


DirectiveTimelineEntry: TypeAlias = PayloadTextSegment | InlineDirectiveChain


@dataclass(frozen=True)
class DirectiveTimeline:
    """Leading controls plus the payload's ordered text/directive alternation."""

    leading: tuple[DirectiveStep, ...]
    entries: tuple[DirectiveTimelineEntry, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.leading, tuple) or not all(
            isinstance(step, DirectiveStep) for step in self.leading
        ):
            raise TypeError(
                "directive timeline leading steps must be an immutable tuple"
            )
        if any(
            current.index >= following.index
            for current, following in zip(
                self.leading,
                self.leading[1:],
                strict=False,
            )
        ):
            raise ValueError(
                "directive timeline leading steps must retain strict spoken order"
            )
        if not isinstance(self.entries, tuple) or not all(
            isinstance(entry, PayloadTextSegment | InlineDirectiveChain)
            for entry in self.entries
        ):
            raise TypeError(
                "directive timeline entries must be an immutable typed tuple"
            )
        if tuple(entry.entry_index for entry in self.entries) != tuple(
            range(len(self.entries))
        ):
            raise ValueError(
                "directive timeline entry indexes must be contiguous"
            )
        if any(
            isinstance(current, type(following))
            for current, following in zip(
                self.entries,
                self.entries[1:],
                strict=False,
            )
        ):
            raise ValueError(
                "directive timeline must alternate text segments and inline chains"
            )
        previous_end = 0
        for entry in self.entries:
            span = entry.token_span
            if span.start != previous_end:
                raise ValueError(
                    "directive timeline entries must cover payload tokens "
                    "without gaps or overlap"
                )
            previous_end = span.end
        inline_steps = tuple(
            step
            for entry in self.entries
            if isinstance(entry, InlineDirectiveChain)
            for step in entry.steps
        )
        all_steps = (*self.leading, *inline_steps)
        if any(
            current.index >= following.index
            for current, following in pairwise(all_steps)
        ):
            raise ValueError(
                "directive timeline steps must retain one strict global order"
            )

    @property
    def inline_chains(self) -> tuple[InlineDirectiveChain, ...]:
        return tuple(
            entry
            for entry in self.entries
            if isinstance(entry, InlineDirectiveChain)
        )

    @property
    def text_segments(self) -> tuple[PayloadTextSegment, ...]:
        return tuple(
            entry
            for entry in self.entries
            if isinstance(entry, PayloadTextSegment)
        )

    @property
    def all_steps(self) -> tuple[DirectiveStep, ...]:
        return (
            *self.leading,
            *(
                step
                for chain in self.inline_chains
                for step in chain.steps
            ),
        )


__all__ = [
    "DirectiveHomophone",
    "DirectiveLifetime",
    "DirectiveSpec",
    "DirectiveStep",
    "DirectiveTimeline",
    "DirectiveTimelineEntry",
    "InlineDirectiveChain",
    "PayloadTextSegment",
]
