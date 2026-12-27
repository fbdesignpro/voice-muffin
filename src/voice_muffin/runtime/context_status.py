# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Advisory context status: one pure classification shared by every display surface.

A status describes what the current target would support before speaking. It
is never attached to an utterance and never substitutes for endpoint capture.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal, TypeAlias, get_args

from voice_muffin.commands.slots import (
    field_unreliable,
    selection_is_reliably_collapsed,
    text_search_scope,
)
from voice_muffin.context.execution_observation import (
    ObservationRequirements,
    observation_field_evidence,
)
from voice_muffin.context.model import (
    ContextCaptureReceipt,
    ContextSnapshot,
    FocusContext,
    WindowCatalog,
)
from voice_muffin.insertion.context_view import (
    TARGET_SAFETY_FIELDS,
    FinalTargetReliability,
    captured_left_context_available,
    classify_target_reliability,
    endpoint_platform_snapshot,
)
from voice_muffin.platform.base import CaptureGroup, PlatformContextSnapshot
from voice_muffin.runtime.explanation_wording import (
    continuity_reason_wording,
    target_status_reason_wording,
    text_status_reason_wording,
)

TargetStatus: TypeAlias = Literal["ok", "noneditable", "unknown_editability", "no_target"]
TextStatus: TypeAlias = Literal["document", "near_caret", "none", "unknown"]
ContinuityStatus: TypeAlias = Literal["live", "none"]
# Presenter-owned rendering state (M122); the classifier never computes it.
Freshness: TypeAlias = Literal["fresh", "stale", "sampling_off"]
StatusSource: TypeAlias = Literal[
    "endpoint",
    "execution_observation",
    "status_sample",
    "continuity",
    "generation",
    # The foreground left the window of the last status and nothing has
    # sampled the new one yet (session post-utterance check or sampler tick).
    "foreground_change",
]

# The dot is hidden, but its insertion and selection summary still drives the tooltip.
TrayDotState: TypeAlias = Literal["smart_select", "smart_no_select", "exact", "unknown"]

TARGET_STATUSES: frozenset[str] = frozenset(get_args(TargetStatus))
TEXT_STATUSES: frozenset[str] = frozenset(get_args(TextStatus))
CONTINUITY_STATUSES: frozenset[str] = frozenset(get_args(ContinuityStatus))
STATUS_SOURCES: frozenset[str] = frozenset(get_args(StatusSource))
# Continuity and generation notices reuse a published status; only these
# sources carry fresh platform evidence to classify.
CLASSIFIED_SOURCES: frozenset[str] = frozenset(
    {"endpoint", "execution_observation", "status_sample"}
)
# Sources the session keeps as its last status (a notice never replaces it).
RECORDED_SOURCES: frozenset[str] = CLASSIFIED_SOURCES | {"foreground_change"}

# Text-axis reason codes.
TEXT_DOCUMENT_COMPLETE = "document_complete"
TEXT_SURROUNDING_CONTIGUOUS = "surrounding_contiguous"
TEXT_SURROUNDING_DOCUMENT_EDGE = "surrounding_document_edge"
TEXT_GROUP_NOT_OBTAINED = "text_group_not_obtained"
TEXT_SURROUNDING_UNAVAILABLE = "surrounding_unavailable"
TEXT_BEFORE_UNRELIABLE = "before_unreliable"
TEXT_SELECTION_NOT_COLLAPSED = "selection_not_reliably_collapsed"
TEXT_BEFORE_TRUNCATED = "before_truncated"
TEXT_BEFORE_EDGE_PREFIX = "before_edge_"
# M123 sampler-only reason codes (target and text axes).
STATUS_CAPTURE_TIMED_OUT = "status_capture_timed_out"
TEXT_SLOW_WINDOW_BACKOFF = "slow_window_backoff"
# The window changed and no capture has looked at the new one yet; every
# axis is "to be determined", which is not an error about the target.
NOT_SAMPLED_YET = "not_sampled_yet"
# Causes for a missing text group, read from the capture's error codes.
TEXT_CAPTURE_UNSUPPORTED = "text_capture_unsupported"
TEXT_CAPTURE_TIMED_OUT = "text_capture_timed_out"
TEXT_CAPTURE_BLOCKED = "text_capture_blocked"
_TEXT_ERROR_PREFIXES = ("text", "document", "surrounding_text")

# Continuity-axis reason codes; counter and monitor reasons reuse the
# dictation-continuity vocabulary (for example external_keyboard_changed).
CONTINUITY_CHAIN_VALID = "chain_valid"
CONTINUITY_CAPTURED_WORDING = "captured text takes precedence"
CONTINUITY_NO_CHAIN = "no_chain"
CONTINUITY_ACTIVE_WINDOW_CHANGED = "active_window_changed"
CONTINUITY_FOREGROUND_UNAVAILABLE = "foreground_unavailable"
CONTINUITY_CAPTURED_CONTEXT_AVAILABLE = "captured_context_available"

_TARGET_BY_RELIABILITY: dict[FinalTargetReliability, TargetStatus] = {
    "reliable": "ok",
    "known_noneditable": "noneditable",
    "insufficient": "unknown_editability",
    "conflicting": "no_target",
}
_STATUS_REQUIREMENTS = ObservationRequirements(
    required_fields=TARGET_SAFETY_FIELDS,
    advisory_fields=frozenset(
        {"surrounding_text.content", "surrounding_text.left_edge"}
    ),
    required_groups=frozenset({CaptureGroup.WINDOWS, CaptureGroup.FOCUS}),
    advisory_only_groups=frozenset({CaptureGroup.TEXT}),
)
_SELECTION_LINES: dict[TextStatus, str] = {
    "document": "Anywhere in the document",
    "near_caret": "Near the caret",
    "none": "Unavailable",
    "unknown": "Unknown",
}


@dataclass(frozen=True)
class ContextStatus:
    target: TargetStatus
    target_reason: str
    text: TextStatus
    text_reason: str
    continuity: ContinuityStatus
    continuity_reason: str
    environment_generation: int
    # Observe-only: recorded for display, never consulted by any axis
    # (see AGENTS.md core design decision).
    is_password: bool | None
    # Whether the renderer would take its left boundary from captured text,
    # which takes precedence over retained continuity.
    captured_left_context: bool = False

    def __post_init__(self) -> None:
        for name, allowed in (
            ("target", TARGET_STATUSES),
            ("text", TEXT_STATUSES),
            ("continuity", CONTINUITY_STATUSES),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(
                    f"unsupported context status {name}: {getattr(self, name)!r}"
                )
        for name in ("target_reason", "text_reason", "continuity_reason"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"context status {name} must not be empty")
        if (
            not isinstance(self.environment_generation, int)
            or isinstance(self.environment_generation, bool)
            or self.environment_generation < 0
        ):
            raise ValueError(
                "context status environment_generation must be non-negative"
            )
        if self.is_password is not None and type(self.is_password) is not bool:
            raise TypeError("context status is_password must be a boolean or None")
        if type(self.captured_left_context) is not bool:
            raise TypeError("context status captured_left_context must be a boolean")


@dataclass(frozen=True)
class ChainState:
    """Session-provided dictation-chain validity without platform objects."""

    present: bool
    window_matches: bool | None
    counts_match: bool | None
    reason: str

    def __post_init__(self) -> None:
        if type(self.present) is not bool:
            raise TypeError("chain state present must be a boolean")
        for name in ("window_matches", "counts_match"):
            value = getattr(self, name)
            if value is not None and type(value) is not bool:
                raise TypeError(f"chain state {name} must be a boolean or None")
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("chain state reason must not be empty")


NO_CHAIN = ChainState(
    present=False,
    window_matches=None,
    counts_match=None,
    reason=CONTINUITY_NO_CHAIN,
)


def classify_context_status(
    snapshot: ContextSnapshot | PlatformContextSnapshot,
    *,
    chain: ChainState,
    source: StatusSource,
    receipt: ContextCaptureReceipt | None = None,
    environment_generation: int | None = None,
    allow_unknown_editability: bool = True,
) -> ContextStatus:
    """Classify one capture with the same predicates the command paths use.

    An endpoint ``ContextSnapshot`` needs its capture receipt for obtained
    groups and foreground consistency; a raw platform snapshot needs the
    environment generation that validated it.
    """

    if source not in CLASSIFIED_SOURCES:
        raise ValueError(f"context status source {source!r} carries no capture")
    if isinstance(snapshot, ContextSnapshot):
        if receipt is None:
            raise ValueError("an endpoint snapshot status needs its capture receipt")
        platform = endpoint_platform_snapshot(snapshot, receipt)
        generation = snapshot.environment_generation
    else:
        if environment_generation is None:
            raise ValueError(
                "a platform snapshot status needs its environment generation"
            )
        platform = snapshot
        generation = environment_generation

    statuses = {
        row.field: row.status
        for row in observation_field_evidence(
            platform,
            _STATUS_REQUIREMENTS,
            source="endpoint",
        )
    }
    reliability = classify_target_reliability(
        platform,
        statuses,
        allow_unknown_editability=allow_unknown_editability,
    )
    target: TargetStatus
    if isinstance(reliability, tuple):
        target, target_reason = "no_target", reliability[0]
    else:
        # known_password is registered but unreachable (observe-only rule).
        target = _TARGET_BY_RELIABILITY.get(reliability, "no_target")
        target_reason = reliability

    text, text_reason = _text_axis(platform)
    captured_left = captured_left_context_available(platform, statuses)
    continuity, continuity_reason = continuity_from_chain(
        chain,
        captured_left_context=captured_left,
    )
    focus = platform.focus
    return ContextStatus(
        target=target,
        target_reason=target_reason,
        text=text,
        text_reason=text_reason,
        continuity=continuity,
        continuity_reason=continuity_reason,
        environment_generation=generation,
        is_password=None if focus is None else focus.is_password,
        captured_left_context=captured_left,
    )


def continuity_from_chain(
    chain: ChainState,
    *,
    captured_left_context: bool,
) -> tuple[ContinuityStatus, str]:
    """Would the next smart insertion infer its left boundary from the chain?"""

    if not chain.present:
        return "none", chain.reason
    if chain.window_matches is not True or chain.counts_match is not True:
        return "none", chain.reason
    # The renderer prefers captured left text over a still-valid chain, so a
    # valid chain is only live when capture would not supply the boundary.
    if captured_left_context:
        return "none", CONTINUITY_CAPTURED_CONTEXT_AVAILABLE
    return "live", CONTINUITY_CHAIN_VALID


def unavailable_status(
    reason: str,
    *,
    chain: ChainState,
    environment_generation: int,
) -> ContextStatus:
    """Status for a sample that produced no evidence (for example a timeout)."""

    continuity, continuity_reason = continuity_from_chain(
        chain,
        captured_left_context=False,
    )
    return ContextStatus(
        target="no_target",
        target_reason=reason,
        text="unknown",
        text_reason=reason,
        continuity=continuity,
        continuity_reason=continuity_reason,
        environment_generation=environment_generation,
        is_password=None,
    )


def not_sampled_status(
    *,
    chain: ChainState,
    environment_generation: int,
) -> ContextStatus:
    """Status after a foreground change before any sample of the new window."""

    return unavailable_status(
        NOT_SAMPLED_YET,
        chain=chain,
        environment_generation=environment_generation,
    )


def is_not_sampled(status: ContextStatus) -> bool:
    return status.target_reason == NOT_SAMPLED_YET


def with_continuity(status: ContextStatus, chain: ChainState) -> ContextStatus:
    """Recompute only the continuity axis of an already published status."""

    continuity, reason = continuity_from_chain(
        chain,
        captured_left_context=status.captured_left_context,
    )
    return replace(status, continuity=continuity, continuity_reason=reason)


def context_status_labels(
    windows: WindowCatalog,
    focus: FocusContext | None,
) -> tuple[str | None, str | None, str | None]:
    """App name, window title, and focus role for a status event (unredacted)."""

    active = windows.active_info()
    return (
        None if active is None else active.app_name or None,
        None if active is None else active.title or None,
        None if focus is None else focus.role,
    )


def tray_dot_state(status: ContextStatus) -> TrayDotState:
    """Summarize insertion mode and selection support for the tray tooltip."""

    if is_not_sampled(status):
        return "unknown"
    if status.target in {"noneditable", "no_target"}:
        return "exact"
    smart = status.continuity == "live" or status.captured_left_context
    if not smart:
        return "exact"
    if status.text in {"document", "near_caret"}:
        return "smart_select"
    # Even with unknown selection support, smart insertion is known.
    return "smart_no_select"


def what_works(status: ContextStatus) -> tuple[str, str]:
    """Return the insertion-mode and selection sentences shown beside a status.

    The first names the insertion mode the next dictation would get and, for
    exact mode, why neither captured text nor retained dictation can supply
    the left boundary. The second says where "select <phrase>" could search.
    Reason wording is shared with the explanation log so both surfaces agree.
    """

    if is_not_sampled(status):
        # Not an error: the target may be fine, it just has not been looked at.
        return "TBD: not sampled yet, the window changed", "TBD: not sampled yet"
    if status.target == "noneditable":
        insertion = "Refused: the target is not editable"
    elif status.target == "no_target":
        insertion = (
            "Unavailable: no reliable target, "
            f"{target_status_reason_wording(status.target_reason)}"
        )
    else:
        if status.continuity == "live":
            insertion = "Smart, left boundary from the last dictation"
        elif status.captured_left_context:
            insertion = "Smart, left boundary from captured text"
        else:
            insertion = (
                f"Exact: {text_status_reason_wording(status.text_reason)}; "
                f"{continuity_reason_wording(status.continuity_reason)}"
            )
        if status.target == "unknown_editability":
            insertion += " (editability unknown)"
    selection = _SELECTION_LINES[status.text]
    if status.text in {"none", "unknown"}:
        selection += f": {text_status_reason_wording(status.text_reason)}"
    return insertion, selection


def _text_axis(platform: PlatformContextSnapshot) -> tuple[TextStatus, str]:
    if CaptureGroup.TEXT not in platform.obtained_groups:
        return _missing_text_group_axis(platform)
    scope = text_search_scope(platform)
    if scope == "document":
        return "document", TEXT_DOCUMENT_COMPLETE
    surrounding = platform.surrounding_text
    if scope == "surrounding" and surrounding is not None:
        return "near_caret", (
            TEXT_SURROUNDING_DOCUMENT_EDGE
            if surrounding.before_edge == "document_edge"
            else TEXT_SURROUNDING_CONTIGUOUS
        )
    # The decision above came from the shared predicate; this only names the
    # first missing piece of near-caret evidence for diagnostics.
    if surrounding is None:
        return "none", TEXT_SURROUNDING_UNAVAILABLE
    if field_unreliable(platform, "surrounding_text.before"):
        return "none", TEXT_BEFORE_UNRELIABLE
    if not selection_is_reliably_collapsed(platform):
        return "none", TEXT_SELECTION_NOT_COLLAPSED
    if surrounding.before_truncated:
        return "none", TEXT_BEFORE_TRUNCATED
    return "none", f"{TEXT_BEFORE_EDGE_PREFIX}{surrounding.before_edge}"


def _missing_text_group_axis(
    platform: PlatformContextSnapshot,
) -> tuple[TextStatus, str]:
    """Name why the text group is missing from the capture's own error codes.

    A provider with no text pattern is a positive "none" (nothing to search);
    a timeout or focus-safety block only says the group was not inspected.
    """

    codes = [
        error.partition(":")[0].strip().lower()
        for error in platform.quality.errors
    ]
    text_codes = [code for code in codes if code.startswith(_TEXT_ERROR_PREFIXES)]
    if any("unsupported" in code or "not_supported" in code for code in text_codes):
        return "none", TEXT_CAPTURE_UNSUPPORTED
    # The UIA rich capture gives up on the optional text fields when the
    # request deadline leaves no budget; that is a timeout, not a refusal.
    if any("timed_out" in code or "timeout" in code for code in text_codes) or any(
        "budget_exhausted" in code for code in codes
    ):
        return "unknown", TEXT_CAPTURE_TIMED_OUT
    if any("blocked" in code for code in text_codes):
        return "unknown", TEXT_CAPTURE_BLOCKED
    return "unknown", TEXT_GROUP_NOT_OBTAINED


__all__ = [
    "CLASSIFIED_SOURCES",
    "CONTINUITY_ACTIVE_WINDOW_CHANGED",
    "CONTINUITY_CAPTURED_CONTEXT_AVAILABLE",
    "CONTINUITY_CHAIN_VALID",
    "CONTINUITY_FOREGROUND_UNAVAILABLE",
    "CONTINUITY_NO_CHAIN",
    "CONTINUITY_STATUSES",
    "NOT_SAMPLED_YET",
    "NO_CHAIN",
    "RECORDED_SOURCES",
    "STATUS_CAPTURE_TIMED_OUT",
    "STATUS_SOURCES",
    "TARGET_STATUSES",
    "TEXT_BEFORE_EDGE_PREFIX",
    "TEXT_BEFORE_TRUNCATED",
    "TEXT_BEFORE_UNRELIABLE",
    "TEXT_CAPTURE_BLOCKED",
    "TEXT_CAPTURE_TIMED_OUT",
    "TEXT_CAPTURE_UNSUPPORTED",
    "TEXT_DOCUMENT_COMPLETE",
    "TEXT_GROUP_NOT_OBTAINED",
    "TEXT_SELECTION_NOT_COLLAPSED",
    "TEXT_SLOW_WINDOW_BACKOFF",
    "TEXT_STATUSES",
    "TEXT_SURROUNDING_CONTIGUOUS",
    "TEXT_SURROUNDING_DOCUMENT_EDGE",
    "TEXT_SURROUNDING_UNAVAILABLE",
    "ChainState",
    "ContextStatus",
    "ContinuityStatus",
    "Freshness",
    "StatusSource",
    "TargetStatus",
    "TextStatus",
    "TrayDotState",
    "classify_context_status",
    "context_status_labels",
    "continuity_from_chain",
    "is_not_sampled",
    "not_sampled_status",
    "tray_dot_state",
    "unavailable_status",
    "what_works",
    "with_continuity",
]
