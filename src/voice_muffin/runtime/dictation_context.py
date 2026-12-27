# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal, TypeAlias
from uuid import uuid4

from voice_muffin.context.model import ElementRef, QuoteRole, WindowRef
from voice_muffin.insertion.context_view import (
    EFFECTIVE_INSERTION_CONTEXT_MAX_CHARS,
    EffectiveInsertionContext,
)

DictationContextMode: TypeAlias = Literal[
    "captured",
    "exact_seed",
    "app_rule_seed",
    "inferred_left",
    "exact",
]
DictationContextUpdate: TypeAlias = Literal[
    "seeded",
    "extended",
    "cleared",
    "none",
]
DictationTargetMatch: TypeAlias = Literal[
    "element",
    "window_fallback",
    "none",
]


@dataclass(frozen=True)
class DictationInputCounts:
    foreground: int
    keyboard: int
    mouse_button: int
    mouse_wheel: int = 0

    def __post_init__(self) -> None:
        for name in (
            "foreground",
            "keyboard",
            "mouse_button",
            "mouse_wheel",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(
                    f"dictation input count {name} must be a non-negative integer"
                )

    @property
    def relevant(self) -> tuple[int, int, int]:
        return self.foreground, self.keyboard, self.mouse_button

    @classmethod
    def from_mapping(
        cls,
        counts: dict[str, int],
    ) -> DictationInputCounts | None:
        required = ("foreground", "keyboard", "mouse_button")
        if any(name not in counts for name in required):
            return None
        values = {
            name: counts.get(name, 0)
            for name in (*required, "mouse_wheel")
        }
        if any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < 0
            for value in values.values()
        ):
            return None
        return cls(**values)


@dataclass(frozen=True)
class DictationContextChain:
    chain_id: str
    tail: str
    window_ref: WindowRef
    element_ref: ElementRef | None
    input_counts: DictationInputCounts
    source_utterance_id: str
    trailing_quote_role: QuoteRole | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.chain_id, str) or not self.chain_id:
            raise ValueError("dictation context chain id must not be empty")
        if not isinstance(self.tail, str) or not self.tail:
            raise ValueError("dictation context tail must not be empty")
        if len(self.tail) > EFFECTIVE_INSERTION_CONTEXT_MAX_CHARS:
            raise ValueError("dictation context tail exceeds the reviewed bound")
        if self.trailing_quote_role not in {None, "opening", "closing"}:
            raise ValueError("dictation context trailing quote role is invalid")
        if self.trailing_quote_role is not None and self.tail[-1] not in {"\"", "'", "’"}:
            raise ValueError("dictation context quote intent needs a trailing quote")
        if not isinstance(self.window_ref, WindowRef):
            raise TypeError("dictation context window must be a WindowRef")
        if self.element_ref is not None and not isinstance(
            self.element_ref,
            ElementRef,
        ):
            raise TypeError(
                "dictation context element must be an ElementRef or None"
            )
        if not isinstance(self.input_counts, DictationInputCounts):
            raise TypeError(
                "dictation context input counts must be DictationInputCounts"
            )
        if (
            not isinstance(self.source_utterance_id, str)
            or not self.source_utterance_id
        ):
            raise ValueError(
                "dictation context source utterance must not be empty"
            )

    @classmethod
    def seed(
        cls,
        *,
        rendered_text: str,
        window_ref: WindowRef,
        element_ref: ElementRef | None,
        input_counts: DictationInputCounts,
        source_utterance_id: str,
        trailing_quote_role: QuoteRole | None = None,
    ) -> DictationContextChain:
        return cls(
            chain_id=f"dictation-context:{uuid4().hex}",
            tail=rendered_text[-EFFECTIVE_INSERTION_CONTEXT_MAX_CHARS:],
            window_ref=window_ref,
            element_ref=element_ref,
            input_counts=input_counts,
            source_utterance_id=source_utterance_id,
            trailing_quote_role=trailing_quote_role,
        )

    def extend(
        self,
        *,
        rendered_text: str,
        element_ref: ElementRef | None,
        input_counts: DictationInputCounts,
        source_utterance_id: str,
        trailing_quote_role: QuoteRole | None = None,
    ) -> DictationContextChain:
        return replace(
            self,
            tail=(self.tail + rendered_text)[
                -EFFECTIVE_INSERTION_CONTEXT_MAX_CHARS:
            ],
            element_ref=element_ref,
            input_counts=input_counts,
            source_utterance_id=source_utterance_id,
            # Appending text replaces the adjacent edge, including its intent.
            trailing_quote_role=trailing_quote_role,
        )


@dataclass(frozen=True)
class DictationContextCandidate:
    enabled: bool
    monitor_running: bool
    current_counts: DictationInputCounts | None
    chain: DictationContextChain | None
    had_preceding_effects: bool = False
    reason: str = ""
    unavailable_reason: str | None = None

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("dictation context candidate enabled must be boolean")
        if type(self.monitor_running) is not bool:
            raise TypeError(
                "dictation context candidate monitor_running must be boolean"
            )
        if self.current_counts is not None and not isinstance(
            self.current_counts,
            DictationInputCounts,
        ):
            raise TypeError(
                "dictation context candidate counts must be DictationInputCounts"
            )
        if self.chain is not None and not isinstance(
            self.chain,
            DictationContextChain,
        ):
            raise TypeError(
                "dictation context candidate chain must be DictationContextChain"
            )
        if type(self.had_preceding_effects) is not bool:
            raise TypeError(
                "dictation context candidate preceding-effects flag must be boolean"
            )
        if not isinstance(self.reason, str):
            raise TypeError("dictation context candidate reason must be a string")
        if self.unavailable_reason is not None and (
            not isinstance(self.unavailable_reason, str) or not self.unavailable_reason
        ):
            raise ValueError("dictation context unavailable reason must not be empty")


@dataclass(frozen=True)
class DictationContextResolution:
    mode: DictationContextMode
    reason: str
    chain_id: str | None
    target_match: DictationTargetMatch
    counts_before: DictationInputCounts | None
    counts_current: DictationInputCounts | None
    tail_before: str
    effective_left: str
    seed_eligible: bool
    used_chain: bool
    source_utterance_id: str | None = None
    unavailable_reason: str | None = None
    seed_ineligible_reason: str | None = None
    # M124: the selection state was not captured, so the lease counters were
    # the only proof that no user-made selection exists. Recorded, never a gate.
    selection_unavailable: bool = False

    def __post_init__(self) -> None:
        if self.mode not in {
            "captured",
            "exact_seed",
            "app_rule_seed",
            "inferred_left",
            "exact",
        }:
            raise ValueError(
                f"unsupported dictation context mode: {self.mode!r}"
            )
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("dictation context reason must not be empty")
        if type(self.selection_unavailable) is not bool:
            raise TypeError("dictation context selection_unavailable must be boolean")
        if self.target_match not in {
            "element",
            "window_fallback",
            "none",
        }:
            raise ValueError(
                f"unsupported dictation target match: {self.target_match!r}"
            )
        if type(self.seed_eligible) is not bool:
            raise TypeError(
                "dictation context seed eligibility must be boolean"
            )
        if type(self.used_chain) is not bool:
            raise TypeError("dictation context used_chain must be boolean")
        for name in ("source_utterance_id", "unavailable_reason", "seed_ineligible_reason"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"dictation context {name} must be non-empty text or None")


def resolve_dictation_context(
    context: EffectiveInsertionContext,
    *,
    smart_policy: bool,
    selection_available: bool,
    candidate: DictationContextCandidate | None,
) -> tuple[EffectiveInsertionContext, DictationContextResolution]:
    """Resolve the left boundary from captured text, the retained chain, or nothing.

    An unknown selection state is recorded but never refuses continuity
    (M124): an intact monitor lease already proves no click, drag, or key
    press happened since the seed, so no user-made selection can exist. Only
    a *known* selection (``replacing_selection``) refuses.
    """

    resolved, resolution = _resolve_dictation_context(
        context,
        smart_policy=smart_policy,
        candidate=candidate,
    )
    return resolved, replace(resolution, selection_unavailable=not selection_available)


def _resolve_dictation_context(
    context: EffectiveInsertionContext,
    *,
    smart_policy: bool,
    candidate: DictationContextCandidate | None,
) -> tuple[EffectiveInsertionContext, DictationContextResolution]:
    if context.left_context_source == "captured":
        # Captured text remains authoritative now, but a guarded standby may
        # bridge a capture failure on the very next dictation.
        seed_eligible = (
            smart_policy
            and not context.replacing_selection
            and candidate is not None
            and candidate.enabled
            and candidate.monitor_running
            and candidate.current_counts is not None
            and not candidate.had_preceding_effects
        )
        resolution = _resolution(
            "captured",
            "captured_context_available",
            candidate,
            seed_eligible=seed_eligible,
            effective_left=context.left_text,
            seed_ineligible_reason=(
                None
                if seed_eligible
                else _seed_ineligible_reason(context, smart_policy, candidate)
            ),
        )
        if seed_eligible and candidate is not None:
            quote_role = _captured_left_quote_role(context, candidate)
            if quote_role is not None:
                chain = candidate.chain
                assert chain is not None
                return replace(context, left_quote_role=quote_role), replace(
                    resolution,
                    used_chain=True,
                    target_match=(
                        "element"
                        if context.final_target.focus_element is not None
                        and chain.element_ref is not None
                        else "window_fallback"
                    ),
                )
        return context, resolution
    if context.left_context_source == "app_rule":
        return _resolve_app_rule_context(
            context,
            smart_policy=smart_policy,
            candidate=candidate,
        )
    if not smart_policy:
        return context, _resolution("exact", "policy_exact", candidate)
    exact_context = exact_boundary_context(context)
    if candidate is None or not candidate.enabled:
        return exact_context, _resolution(
            "exact",
            "fallback_disabled",
            candidate,
        )
    if not candidate.monitor_running or candidate.current_counts is None:
        return exact_context, _resolution(
            "exact",
            candidate.reason or "monitor_unavailable",
            candidate,
        )
    if context.replacing_selection:
        # A known selection will be replaced, so no retained tail can be
        # adjacent to the new text. An unknown state is not a refusal (M124).
        return exact_context, _resolution("exact", "selection_replacement", candidate)
    if candidate.had_preceding_effects:
        return exact_context, _resolution(
            "exact_seed",
            "preceding_voice_muffin_effect",
            candidate,
            seed_eligible=True,
        )

    chain = candidate.chain
    if chain is None:
        return exact_context, _resolution(
            "exact_seed",
            candidate.reason or "no_chain",
            candidate,
            seed_eligible=True,
        )

    target_match: DictationTargetMatch = "none"
    if context.final_target.active_window != chain.window_ref:
        return exact_context, _resolution(
            "exact_seed",
            "active_window_changed",
            candidate,
            seed_eligible=True,
        )
    current_element = context.final_target.focus_element
    if current_element is not None and chain.element_ref is not None:
        if current_element != chain.element_ref:
            return exact_context, _resolution(
                "exact_seed",
                "focused_element_changed",
                candidate,
                seed_eligible=True,
            )
        target_match = "element"
    else:
        target_match = "window_fallback"

    if chain.input_counts.relevant != candidate.current_counts.relevant:
        return exact_context, _resolution(
            "exact_seed",
            dictation_input_change_reason(chain.input_counts, candidate.current_counts),
            candidate,
            seed_eligible=True,
            target_match=target_match,
        )

    inferred = replace(
        exact_context,
        left_text=chain.tail,
        left_edge="contiguous",
        left_context_source="dictation_continuity",
        left_quote_role=chain.trailing_quote_role,
        # The retained chain tail has no proof about earlier document text.
        left_text_reaches_document_start=False,
    )
    return inferred, DictationContextResolution(
        mode="inferred_left",
        reason="chain_valid",
        chain_id=chain.chain_id,
        target_match=target_match,
        counts_before=chain.input_counts,
        counts_current=candidate.current_counts,
        tail_before=chain.tail,
        effective_left=chain.tail,
        seed_eligible=True,
        used_chain=True,
        source_utterance_id=chain.source_utterance_id,
    )


def _resolve_app_rule_context(
    context: EffectiveInsertionContext,
    *,
    smart_policy: bool,
    candidate: DictationContextCandidate | None,
) -> tuple[EffectiveInsertionContext, DictationContextResolution]:
    """Prefer proven continuity, otherwise start a fresh adjudicated target."""

    if not smart_policy:
        return context, _resolution(
            "app_rule_seed",
            "policy_exact",
            candidate,
        )
    if candidate is None or not candidate.enabled:
        return context, _resolution(
            "app_rule_seed",
            "fallback_disabled",
            candidate,
        )
    if not candidate.monitor_running or candidate.current_counts is None:
        return context, _resolution(
            "app_rule_seed",
            candidate.reason or "monitor_unavailable",
            candidate,
        )
    if context.replacing_selection:
        # Same rule as the main path: only a known selection refuses (M124).
        return context, _resolution("app_rule_seed", "selection_replacement", candidate)
    if candidate.had_preceding_effects:
        return context, _resolution(
            "app_rule_seed",
            "preceding_voice_muffin_effect",
            candidate,
            seed_eligible=True,
        )

    chain = candidate.chain
    if chain is None:
        return context, _resolution(
            "app_rule_seed",
            candidate.reason or "no_chain",
            candidate,
            seed_eligible=True,
        )

    target_match: DictationTargetMatch = "none"
    if context.final_target.active_window != chain.window_ref:
        return context, _resolution(
            "app_rule_seed",
            "active_window_changed",
            candidate,
            seed_eligible=True,
        )
    current_element = context.final_target.focus_element
    if current_element is not None and chain.element_ref is not None:
        if current_element != chain.element_ref:
            return context, _resolution(
                "app_rule_seed",
                "focused_element_changed",
                candidate,
                seed_eligible=True,
            )
        target_match = "element"
    else:
        target_match = "window_fallback"

    if chain.input_counts.relevant != candidate.current_counts.relevant:
        return context, _resolution(
            "app_rule_seed",
            dictation_input_change_reason(chain.input_counts, candidate.current_counts),
            candidate,
            seed_eligible=True,
            target_match=target_match,
        )

    inferred = replace(
        context,
        left_text=chain.tail,
        left_edge="contiguous",
        left_context_source="dictation_continuity",
        left_quote_role=chain.trailing_quote_role,
        # A retained tail proves adjacency but never the target's earlier text.
        left_text_reaches_document_start=False,
    )
    return inferred, DictationContextResolution(
        mode="inferred_left",
        reason="chain_valid",
        chain_id=chain.chain_id,
        target_match=target_match,
        counts_before=chain.input_counts,
        counts_current=candidate.current_counts,
        tail_before=chain.tail,
        effective_left=chain.tail,
        seed_eligible=True,
        used_chain=True,
        source_utterance_id=chain.source_utterance_id,
    )


def exact_boundary_context(
    context: EffectiveInsertionContext,
) -> EffectiveInsertionContext:
    """Return the same guarded target with both outer boundaries unknown."""

    # This clears boundary evidence, not the insertion policy: smart rendering
    # still normalizes Whisper's optional leading capital to Vosk-style casing.
    return replace(
        context,
        left_text="",
        right_text="",
        left_edge="unknown",
        right_edge="unknown",
        left_object_barrier_applied=False,
        right_object_barrier_applied=False,
        left_context_source="unavailable",
        right_context_source="unavailable",
        left_text_reaches_document_start=False,
        right_text_reaches_document_end=False,
        left_quote_role=None,
    )


def continuity_lease_is_current(
    resolution: DictationContextResolution | None,
    counts: DictationInputCounts | None,
) -> bool:
    if (
        resolution is None
        or not resolution.used_chain
        or resolution.counts_current is None
        or counts is None
    ):
        return resolution is None or not resolution.used_chain
    return resolution.counts_current.relevant == counts.relevant


def _captured_left_quote_role(
    context: EffectiveInsertionContext,
    candidate: DictationContextCandidate,
) -> QuoteRole | None:
    """Borrow intent only when captured text agrees with the guarded retained edge."""

    chain = candidate.chain
    if (
        chain is None
        or chain.trailing_quote_role is None
        or candidate.current_counts is None
        or context.left_edge != "contiguous"
        or not context.left_text
        or context.final_target.active_window != chain.window_ref
        or candidate.current_counts.relevant != chain.input_counts.relevant
    ):
        return None
    element = context.final_target.focus_element
    if element is not None and chain.element_ref is not None and element != chain.element_ref:
        return None
    # Capture may expose less text than the bounded chain, or vice versa.
    overlap = min(len(context.left_text), len(chain.tail))
    if context.left_text[-overlap:] != chain.tail[-overlap:]:
        return None
    return chain.trailing_quote_role


def _resolution(
    mode: DictationContextMode,
    reason: str,
    candidate: DictationContextCandidate | None,
    *,
    seed_eligible: bool = False,
    target_match: DictationTargetMatch = "none",
    effective_left: str = "",
    seed_ineligible_reason: str | None = None,
) -> DictationContextResolution:
    chain = None if candidate is None else candidate.chain
    return DictationContextResolution(
        mode=mode,
        reason=reason,
        chain_id=None if chain is None else chain.chain_id,
        target_match=target_match,
        counts_before=None if chain is None else chain.input_counts,
        counts_current=(
            None if candidate is None else candidate.current_counts
        ),
        tail_before="" if chain is None else chain.tail,
        effective_left=effective_left,
        seed_eligible=seed_eligible,
        used_chain=False,
        source_utterance_id=None if chain is None else chain.source_utterance_id,
        unavailable_reason=(
            candidate.unavailable_reason
            if candidate is not None and chain is None
            else None
        ),
        seed_ineligible_reason=seed_ineligible_reason,
    )


def _seed_ineligible_reason(
    context: EffectiveInsertionContext,
    smart_policy: bool,
    candidate: DictationContextCandidate | None,
) -> str:
    """Explain standby retention without changing the captured-context decision."""

    if not smart_policy:
        return "policy_exact"
    if context.replacing_selection:
        return "selection_replacement"
    if candidate is None or not candidate.enabled:
        return "fallback_disabled"
    if not candidate.monitor_running or candidate.current_counts is None:
        return candidate.reason or "monitor_unavailable"
    return "preceding_voice_muffin_effect"


def dictation_input_change_reason(
    before: DictationInputCounts,
    current: DictationInputCounts,
) -> str:
    """Name the first relevant counter change; wheel input never breaks continuity."""

    if before.foreground != current.foreground:
        return "external_foreground_changed"
    if before.keyboard != current.keyboard:
        return "external_keyboard_changed"
    if before.mouse_button != current.mouse_button:
        return "external_mouse_button_changed"
    return "external_input_changed"


__all__ = [
    "DictationContextCandidate",
    "DictationContextChain",
    "DictationContextMode",
    "DictationContextResolution",
    "DictationContextUpdate",
    "DictationInputCounts",
    "DictationTargetMatch",
    "continuity_lease_is_current",
    "dictation_input_change_reason",
    "exact_boundary_context",
    "resolve_dictation_context",
]
