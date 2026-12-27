# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, TypeAlias

from voice_muffin.context.directive_state import DirectiveState

if TYPE_CHECKING:
    from voice_muffin.platform.base import CaptureGroup

ContextConsistencyStatus: TypeAlias = Literal[
    "consistent",
    "changed_during_capture",
    "partially_consistent",
]
ContextCaptureSource: TypeAlias = Literal["prefetch", "fresh", "degraded", "disabled"]
AdjacentEdgeStatus: TypeAlias = Literal[
    "document_edge",
    "contiguous",
    "gapped",
    "unknown",
]
QuoteRole: TypeAlias = Literal["opening", "closing"]
MicState: TypeAlias = Literal["awake", "asleep"]
ShowMode: TypeAlias = Literal["off", "transient", "sticky"]
GridMode: TypeAlias = Literal["off", "transient", "sticky"]
LastDictationExecutionMode: TypeAlias = Literal["live", "simulated", "recording"]
TextEntryMode: TypeAlias = Literal["replace_entire_target"]


@dataclass(frozen=True)
class WindowRef:
    """Opaque backend-owned identity for a top-level window."""

    backend: str
    opaque_id: str


@dataclass(frozen=True)
class ContextCaptureReceipt:
    """Bounded immutable evidence projected from the endpoint capture."""

    snapshot_id: str
    environment_generation: int
    requested_groups: frozenset[CaptureGroup]
    obtained_groups: frozenset[CaptureGroup]
    foreground_consistent: bool
    active_window: WindowRef | None
    source: ContextCaptureSource | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.snapshot_id, str) or not self.snapshot_id:
            raise ValueError("capture receipt snapshot_id must not be empty")
        if (
            not isinstance(self.environment_generation, int)
            or isinstance(self.environment_generation, bool)
            or self.environment_generation < 0
        ):
            raise ValueError(
                "capture receipt environment_generation must be non-negative"
            )
        for name in ("requested_groups", "obtained_groups"):
            if not isinstance(getattr(self, name), frozenset):
                raise TypeError(f"capture receipt {name} must be a frozenset")
        if not self.obtained_groups.issubset(self.requested_groups):
            raise ValueError(
                "capture receipt obtained groups must be requested"
            )
        if not isinstance(self.foreground_consistent, bool):
            raise TypeError(
                "capture receipt foreground_consistent must be a boolean"
            )
        if self.active_window is not None and not isinstance(
            self.active_window, WindowRef
        ):
            raise TypeError("capture receipt active_window must be a WindowRef")
        if self.source not in {None, "prefetch", "fresh", "degraded", "disabled"}:
            raise ValueError("unsupported capture receipt source")


@dataclass(frozen=True)
class DocumentRef:
    """Opaque backend-owned identity for a document."""

    backend: str
    opaque_id: str


@dataclass(frozen=True)
class ElementRef:
    """Opaque backend-owned identity for a UI element."""

    backend: str
    opaque_id: str


@dataclass(frozen=True)
class TextRangeRef:
    """Opaque backend-owned identity for a document text range."""

    backend: str
    opaque_id: str
    document_version: str | None = None


@dataclass(frozen=True)
class Rect:
    x: int = 0
    y: int = 0
    width: int = 0
    height: int = 0


@dataclass(frozen=True)
class PlatformContext:
    """Stable, platform-level facts that do not belong to a richer subcontext."""

    backend: str = "unknown"
    operating_system: str | None = None
    operating_system_version: str | None = None
    architecture: str | None = None


@dataclass(frozen=True)
class WindowInfo:
    ref: WindowRef
    title: str = ""
    app_name: str = ""
    app_id: str | None = None
    process_id: int | None = None
    is_active: bool = False
    is_visible: bool = False
    is_minimized: bool = False
    z_order: int | None = None
    bounds: Rect | None = None
    workspace: str | None = None
    display_id: str | None = None
    document_hint: str | None = None


@dataclass(frozen=True)
class WindowCatalog:
    active_window: WindowRef | None = None
    windows: tuple[WindowInfo, ...] = ()
    previous_active_windows: tuple[WindowRef, ...] = ()

    def active_info(self) -> WindowInfo | None:
        """Resolve the active reference to its canonical catalog entry."""

        active = self.active_window
        if active is None:
            return None
        return next((window for window in self.windows if window.ref == active), None)


@dataclass(frozen=True)
class FocusContext:
    element_ref: ElementRef | None = None
    role: str | None = None
    name: str | None = None
    value_preview: str | None = None
    is_editable: bool | None = None
    is_password: bool | None = None
    # M17 retains the canonical top-level owner separately from the opaque
    # element id.  ``compare=False`` preserves equality for pre-M17 fixtures
    # that intentionally model only the older focus fields.
    owner_window: WindowRef | None = field(default=None, compare=False)
    text_entry_mode: TextEntryMode | None = None

    def __post_init__(self) -> None:
        if self.text_entry_mode not in {None, "replace_entire_target"}:
            raise ValueError(
                f"unsupported focus text-entry mode: {self.text_entry_mode!r}"
            )


@dataclass(frozen=True)
class SelectionContext:
    text: str | None = None
    text_hash: str | None = None
    range_ref: TextRangeRef | None = None
    is_collapsed: bool | None = None
    text_truncated: bool = False


@dataclass(frozen=True)
class DocumentContext:
    ref: DocumentRef | None = None
    uri: str | None = None
    title: str | None = None
    language_id: str | None = None
    version: str | None = None
    full_text: str | None = None
    full_text_available: bool = False
    full_text_truncated: bool = False


@dataclass(frozen=True)
class SurroundingTextContext:
    before: str = ""
    selected: str = ""
    after: str = ""
    before_truncated: bool = False
    after_truncated: bool = False
    cursor_offset: int | None = None
    document_version: str | None = None
    # Truncation can describe omitted *distant* text while the retained
    # suffix/prefix still touches the caret.  These fields record adjacency
    # independently.  They do not participate in equality so existing
    # pre-M17 context fixtures remain source compatible.
    before_edge: AdjacentEdgeStatus = field(default="unknown", compare=False)
    after_edge: AdjacentEdgeStatus = field(default="unknown", compare=False)

    def __post_init__(self) -> None:
        supported = {"document_edge", "contiguous", "gapped", "unknown"}
        if self.before_edge not in supported:
            raise ValueError(
                f"unsupported surrounding-text before edge: {self.before_edge!r}"
            )
        if self.after_edge not in supported:
            raise ValueError(
                f"unsupported surrounding-text after edge: {self.after_edge!r}"
            )


@dataclass(frozen=True)
class SyntaxContext:
    """Reserved syntax contribution; Phase 2 backends leave it absent."""

    scope: str | None = None
    enclosing_scopes: tuple[str, ...] = ()
    programming_language: str | None = None
    symbol_at_cursor: str | None = None


@dataclass(frozen=True)
class LastDictationSummary:
    """Text-free public projection of the session-owned dictation record."""

    present: bool
    intrinsic_length: int
    visible_length: int
    execution_mode: LastDictationExecutionMode
    source_utterance_id: str

    def __post_init__(self) -> None:
        if self.present is not True:
            raise ValueError("a last-dictation summary must describe a present record")
        for name in ("intrinsic_length", "visible_length"):
            value = getattr(self, name)
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value <= 0
            ):
                raise ValueError(
                    f"last-dictation summary {name} must be positive"
                )
        if self.intrinsic_length > self.visible_length:
            raise ValueError(
                "last-dictation intrinsic length cannot exceed visible length"
            )
        if self.execution_mode not in {"live", "simulated", "recording"}:
            raise ValueError(
                f"unsupported last-dictation execution mode: {self.execution_mode!r}"
            )
        if (
            not isinstance(self.source_utterance_id, str)
            or not self.source_utterance_id
        ):
            raise ValueError(
                "last-dictation summary source utterance id must not be empty"
            )


@dataclass(frozen=True)
class VoiceMuffinContext:
    locale: str = "en-US"
    active_profile_id: str = "default"
    recognition_strategy: Literal["mixed"] = "mixed"
    mic_state: MicState = "awake"
    show_mode: ShowMode = "off"
    grid_mode: GridMode = "off"
    prior_utterance: object | None = None
    prior_command: object | None = None
    recent_actions: tuple[object, ...] = ()
    directive_state: DirectiveState = field(default_factory=DirectiveState)
    last_dictation: LastDictationSummary | None = None
    pending_revision_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.recognition_strategy != "mixed":
            raise ValueError("recognition_strategy has the single supported value 'mixed'")
        if self.show_mode not in {"off", "transient", "sticky"}:
            raise ValueError(f"unsupported Show mode: {self.show_mode!r}")
        if self.grid_mode not in {"off", "transient", "sticky"}:
            raise ValueError(f"unsupported Grid mode: {self.grid_mode!r}")
        if self.show_mode != "off" and self.grid_mode != "off":
            raise ValueError("Show and Grid modes are mutually exclusive")
        if not isinstance(self.directive_state, DirectiveState):
            raise TypeError("directive_state must be a DirectiveState")
        if self.last_dictation is not None and not isinstance(
            self.last_dictation,
            LastDictationSummary,
        ):
            raise TypeError(
                "last_dictation must be a LastDictationSummary or None"
            )

    @property
    def voice_mode(self) -> Literal["mixed"]:
        """Deprecated read-only alias; recognition has no selectable user mode."""

        return "mixed"


@dataclass(frozen=True)
class CapabilityReport:
    """Static backend/configuration capabilities, not per-capture quality."""

    can_list_windows: bool = False
    can_activate_window: bool = False
    can_set_window_state: bool = False
    can_get_focused_element: bool = False
    can_get_selection_text: bool = False
    can_get_full_document_text: bool = False
    can_get_surrounding_text: bool = False
    can_get_syntax_scope: bool = False
    can_select_text_range: bool = False
    can_move_caret_to_text: bool = False
    can_replace_selection: bool = False
    can_replace_text_range: bool = False
    can_send_keys: bool = False
    can_insert_text: bool = False
    can_control_mouse: bool = False
    can_enumerate_show_targets: bool = False


HintSeverity: TypeAlias = Literal["info", "warning"]


@dataclass(frozen=True)
class ContextHint:
    """Structured per-capture advisory for downstream consumers and UI.

    ``id`` is a stable message key (e.g. ``"docs_braille_off_or_empty"``);
    display wording belongs to the presentation layer, never to this model.
    A hint from an application entry names that entry; a warning also carries
    the entry's note, the user's or author's own words, shown as written.
    """

    id: str
    severity: HintSeverity = "warning"
    rule_id: str = ""
    app_name: str | None = None
    application_id: str | None = None
    application_label: str = ""
    application_note: str = ""


CaretSourceKind: TypeAlias = Literal[
    "none",
    "legacy_selection",
    # Reserved for the TextPattern2 focused caret (plan Steps 1-2); never
    # emitted until that capture path exists.
    "focused_text_pattern2",
]
CaretRepairKind: TypeAlias = Literal[
    "none",
    "unknown",
    "not_attempted",
    "caret_clamped",
    "selection_clamped",
    "boundary_text_mismatch",
    "repaired_text_mismatch",
    "repair_failed",
]
CaretRetryDisposition: TypeAlias = Literal[
    "not_attempted",
    "repaired",
    "still_mismatched",
]
CaretRetrySkipReason: TypeAlias = Literal[
    "",
    "no_trigger",
    "identity_changed",
    "deadline_insufficient",
    "reacquire_failed",
]


@dataclass(frozen=True)
class CaretDiagnostics:
    """Typed caret provenance and retry outcome for one capture attempt.

    Categorical/bool/int only; text evidence stays in the bounded
    ``ContextQuality.errors`` strings so existing privacy gating applies.
    """

    source: CaretSourceKind = "none"
    active: bool | None = None
    contained: bool | None = None
    repair: CaretRepairKind = "unknown"
    retry_disposition: CaretRetryDisposition = "not_attempted"
    retry_skip_reason: CaretRetrySkipReason = ""
    retry_yield_applied_ms: int = 0


@dataclass(frozen=True)
class ContextQuality:
    """Availability and fidelity of one capture attempt."""

    unavailable_fields: tuple[str, ...] = ()
    approximate_fields: tuple[str, ...] = ()
    permission_denied_fields: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    hints: tuple[ContextHint, ...] = ()
    caret: CaretDiagnostics = CaretDiagnostics()


@dataclass(frozen=True)
class ContextConsistency:
    status: ContextConsistencyStatus = "consistent"
    details: tuple[str, ...] = ()


@dataclass(frozen=True)
class ContextSnapshot:
    """The complete immutable evaluation input for one utterance."""

    schema_version: int = 1
    snapshot_id: str = ""
    utterance_id: str = ""
    captured_at: float = 0.0
    capture_duration_ms: float = 0.0
    voice_muffin_state_epoch: int = 0
    environment_generation: int = 0
    platform: PlatformContext = field(default_factory=PlatformContext)
    windows: WindowCatalog = field(default_factory=WindowCatalog)
    focus: FocusContext | None = None
    selection: SelectionContext | None = None
    document: DocumentContext | None = None
    surrounding_text: SurroundingTextContext | None = None
    syntax: SyntaxContext | None = None
    voice_muffin: VoiceMuffinContext = field(default_factory=VoiceMuffinContext)
    capabilities: CapabilityReport = field(default_factory=CapabilityReport)
    quality: ContextQuality = field(default_factory=ContextQuality)
    consistency: ContextConsistency = field(default_factory=ContextConsistency)
