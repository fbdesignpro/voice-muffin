# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, cast

from voice_muffin.audio.spans import SampleSpan
from voice_muffin.context.model import DocumentRef, ElementRef, GridMode, ShowMode, WindowRef
from voice_muffin.recognition.model import (
    CandidateTiming,
    RecognitionSource,
    is_canonical_recognition_text,
)

if TYPE_CHECKING:
    from voice_muffin.directives.model import DirectiveStep


ActiveSlotType: TypeAlias = Literal[
    "integer",
    "choice",
    "dictation",
    "key_chord",
    "open_window",
    "document_text",
    "character_sequence",
]
SlotType: TypeAlias = ActiveSlotType
ConditionKey: TypeAlias = Literal["app", "window_title"]

ModifierName: TypeAlias = Literal["ctrl", "shift", "alt", "win"]
RiskLevel: TypeAlias = Literal["low", "medium", "high"]
MicState: TypeAlias = Literal["awake", "asleep"]
GridModeRequest: TypeAlias = GridMode | Literal["toggle"]
ListensWhen: TypeAlias = Literal["awake", "asleep", "always"]
MouseAction: TypeAlias = Literal["click"]
MouseButton: TypeAlias = Literal["left", "right", "middle"]
MouseWheelDirection: TypeAlias = Literal["up", "down"]
MouseWheelPointerTarget: TypeAlias = Literal["current", "active_window_center"]
# Wheel notches are paced one input event at a time, so bound the command's duration.
MAX_MOUSE_WHEEL_NOTCHES = 99
WindowSpokenFormProvenance: TypeAlias = Literal[
    "literal",
    "digit_word",
    "cardinal_0_99",
    "digit_sequence",
    "alphanumeric_split",
]
WindowTieBreakClass: TypeAlias = Literal[
    "unique_score",
    "active_window",
    "z_order",
    "stable_ref",
]
IdentifierCase: TypeAlias = Literal[
    "lower",
    "upper",
    "camel",
    "pascal",
    "capitalize_first",
    "title",
]
LastDictationTransform: TypeAlias = Literal[
    "cap",
    "upper",
    "lower",
    "quote",
    "snake",
    "kebab",
    "camel",
    "pascal",
    "title",
]
ReservedVerb: TypeAlias = Literal[
    "transform_last_dictation",
    "delete_last_dictation",
]
LastDictationVerb: TypeAlias = Literal[
    "select",
    "correct",
    "correction",
    "cap",
    "upper",
    "lower",
    "quote",
    "snake",
    "kebab",
    "camel",
    "pascal",
    "title",
    "delete",
]
EmitTokenKind: TypeAlias = Literal["operator", "punctuation", "literal"]
ExecutionStatus: TypeAlias = Literal[
    "success",
    "precondition_failed",
    "unsupported",
    "error",
    "interrupted",
    "internal_error",
    "permission_denied",
    "target_disappeared",
]
KeyDirection: TypeAlias = Literal["tap", "down", "up"]
SequencePolicy: TypeAlias = Literal["alone_only", "single_only", "sequence_safe"]
ProgramStepKind: TypeAlias = Literal["closed_command", "directive"]
PayloadOwner: TypeAlias = Literal["plain", "open_tail_command", "directive_prefix"]
PayloadTextPolicy: TypeAlias = Literal[
    "general_fallback_allowed",
    "quality_required",
]
PayloadBoundaryStatus: TypeAlias = Literal[
    "not_computed",
    "whole_utterance",
    "validated",
    "timing_unavailable",
    "invalid_boundary",
]
PAYLOAD_BOUNDARY_STATUSES: tuple[PayloadBoundaryStatus, ...] = (
    "not_computed",
    "whole_utterance",
    "validated",
    "timing_unavailable",
    "invalid_boundary",
)
ProgramForm: TypeAlias = Literal[
    "closed_commands",
    "open_tail_command_payload",
    "directive_prefix",
    "directive_prefix_payload",
    "plain_payload",
]
TextTargetSource: TypeAlias = Literal[
    "document",
    "surrounding",
    "dictation_continuity",
]
TextTargetDirection: TypeAlias = Literal["overlap", "forward", "backward"]
TextAnchorEdge: TypeAlias = Literal["collapsed", "selection_start", "selection_end"]
TextSourceSegment: TypeAlias = Literal["document", "contiguous", "before", "after"]
TextTargetEvidence: TypeAlias = Literal[
    "captured_match",
    "definitive_miss",
    "incomplete_left_miss",
    "context_unavailable",
    "contradiction",
]
TextTargetOverlapStatus: TypeAlias = Literal[
    "not_checked",
    "no_overlap",
    "match",
    "contradiction",
]
CaretTargetEdge: TypeAlias = Literal["before", "after"]
WindowStateAction: TypeAlias = Literal["maximize", "minimize", "restore"]

DICTATION_CONTINUITY_TAIL_MAX_CHARS = 256


@dataclass(frozen=True)
class Chord:
    key: str
    mods: frozenset[ModifierName] = field(default_factory=frozenset)


@dataclass(frozen=True)
class KeySegment:
    chord: Chord
    repeat: int | str | None = None
    interval_ms: int | None = None
    direction: KeyDirection = "tap"


@dataclass(frozen=True)
class IdentifierStyle:
    case: IdentifierCase
    join: str | None = None
    prefix: str = ""
    suffix: str = ""


@dataclass(frozen=True)
class SlotSpec:
    name: str
    type: SlotType
    min: int | None = None
    max: int | None = None
    default: Any | None = None
    choices: Mapping[str, Any] = field(default_factory=dict)
    homophone_repair: bool = True
    max_items: int | None = None
    allowed_keys: frozenset[str] | None = None
    allowed_modifiers: frozenset[ModifierName] | None = None
    require_modifier: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.homophone_repair, bool):
            raise TypeError("slot homophone_repair must be a boolean")
        if self.type != "integer" and self.homophone_repair:
            object.__setattr__(self, "homophone_repair", False)
        if self.max_items is not None and (
            not isinstance(self.max_items, int)
            or isinstance(self.max_items, bool)
            or self.max_items <= 0
        ):
            raise ValueError("slot max_items must be a positive integer")
        if self.type != "character_sequence" and self.max_items is not None:
            raise ValueError("slot max_items is only valid for character_sequence slots")
        if not isinstance(self.require_modifier, bool):
            raise TypeError("slot require_modifier must be a boolean")
        for attribute in ("allowed_keys", "allowed_modifiers"):
            value = getattr(self, attribute)
            if value is None:
                continue
            if isinstance(value, str) or not isinstance(value, Iterable):
                raise TypeError(f"slot {attribute} must be a collection of names")
            object.__setattr__(self, attribute, frozenset(value))
            if not getattr(self, attribute):
                raise ValueError(f"slot {attribute} must not be empty")
        if self.type != "key_chord" and (
            self.allowed_keys is not None
            or self.allowed_modifiers is not None
            or self.require_modifier
        ):
            raise ValueError(
                "slot allowed_keys, allowed_modifiers, and require_modifier are only "
                "valid for key_chord slots"
            )


@dataclass(frozen=True)
class CharacterSequenceItem:
    stable_id: str
    kind: Literal["character", "local_modifier"]
    output: str
    spoken_token_count: int
    local_cap_applied: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.stable_id, str) or not self.stable_id:
            raise ValueError("character-sequence item stable_id must not be empty")
        if self.kind not in {"character", "local_modifier"}:
            raise ValueError("character-sequence item kind is invalid")
        if not isinstance(self.output, str):
            raise TypeError("character-sequence item output must be a string")
        if self.kind == "character":
            if len(self.output) != 1:
                raise ValueError("character-sequence character items must output one character")
        elif self.output or self.local_cap_applied:
            raise ValueError("character-sequence modifiers cannot output or carry local case")
        if (
            not isinstance(self.spoken_token_count, int)
            or isinstance(self.spoken_token_count, bool)
            or self.spoken_token_count <= 0
        ):
            raise ValueError("character-sequence item token count must be positive")
        if type(self.local_cap_applied) is not bool:
            raise TypeError("character-sequence local_cap_applied must be boolean")


@dataclass(frozen=True)
class CharacterSequence:
    characters: tuple[str, ...]
    items: tuple[CharacterSequenceItem, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.characters, tuple) or not self.characters:
            raise ValueError("character sequence must contain immutable output characters")
        if not all(isinstance(value, str) and len(value) == 1 for value in self.characters):
            raise ValueError("character-sequence output contains an invalid character")
        if not isinstance(self.items, tuple) or not self.items:
            raise ValueError("character sequence must contain immutable typed items")
        if not all(isinstance(value, CharacterSequenceItem) for value in self.items):
            raise TypeError("character sequence contains an invalid item")
        outputs = tuple(value.output for value in self.items if value.kind == "character")
        if outputs != self.characters:
            raise ValueError("character-sequence characters must equal ordered item outputs")

    @property
    def text(self) -> str:
        return "".join(self.characters)


@dataclass(frozen=True)
class ContextCondition:
    key: ConditionKey
    value: str


@dataclass(frozen=True)
class CommandComposition:
    """Declare how a command participates in utterance programs.

    ``alone_only`` is visible only to whole-utterance matching, ``single_only``
    rejects a complete attempted chain, and ``sequence_safe`` may execute in one.
    """

    sequence_policy: SequencePolicy = "single_only"
    requires_followup_observation: bool = False


@dataclass(frozen=True)
class KeyStep:
    chord: Chord | str
    repeat_expr: int | str | None = None
    interval_ms: int = 0


@dataclass(frozen=True)
class KeysStep:
    sequence: str


@dataclass(frozen=True)
class TextStep:
    text: str


@dataclass(frozen=True)
class SnippetStep:
    template: str


@dataclass(frozen=True)
class PauseStep:
    ms: int


@dataclass(frozen=True)
class MouseStep:
    action: MouseAction
    button: MouseButton
    click_count: int = 1


@dataclass(frozen=True)
class MouseWheelStep:
    direction: MouseWheelDirection
    notches_expr: int | str = 1
    pointer_target: MouseWheelPointerTarget = "current"


@dataclass(frozen=True)
class ModifierStep:
    hold: ModifierName | None = None
    release: ModifierName | None = None


@dataclass(frozen=True)
class InsertDictationStep:
    slot: str


@dataclass(frozen=True)
class InsertIdentifierStep:
    slot: str
    style: IdentifierStyle


@dataclass(frozen=True)
class InsertCharactersStep:
    slot: str
    apply_persistent_caps: bool = False
    all_caps: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.slot, str) or not self.slot:
            raise ValueError("insert-characters slot must not be empty")
        if type(self.apply_persistent_caps) is not bool:
            raise TypeError("apply_persistent_caps must be a boolean")
        if type(self.all_caps) is not bool:
            raise TypeError("all_caps must be a boolean")


@dataclass(frozen=True)
class EmitTokenStep:
    kind: EmitTokenKind
    value: str


@dataclass(frozen=True)
class SetMicStateStep:
    state: MicState


@dataclass(frozen=True)
class SetShowModeStep:
    mode: ShowMode

    def __post_init__(self) -> None:
        if self.mode not in {"off", "transient", "sticky"}:
            raise ValueError(f"unsupported Show mode: {self.mode!r}")


@dataclass(frozen=True)
class SetGridModeStep:
    mode: GridModeRequest

    def __post_init__(self) -> None:
        if self.mode not in {"off", "transient", "sticky", "toggle"}:
            raise ValueError(f"unsupported Grid mode: {self.mode!r}")


@dataclass(frozen=True)
class RememberApplicationStep:
    pass


@dataclass(frozen=True)
class ActivateWindowStep:
    slot: str


@dataclass(frozen=True)
class SetWindowStateStep:
    state: WindowStateAction


@dataclass(frozen=True)
class SelectTextRangeStep:
    slot: str


@dataclass(frozen=True)
class MoveCaretToTextStep:
    slot: str
    edge: CaretTargetEdge


@dataclass(frozen=True)
class SelectLastDictationStep:
    pass


@dataclass(frozen=True)
class CorrectLastDictationStep:
    pass


@dataclass(frozen=True)
class TransformLastDictationStep:
    transform: LastDictationTransform


@dataclass(frozen=True)
class DeleteLastDictationStep:
    pass


@dataclass(frozen=True)
class ReservedStep:
    verb: ReservedVerb
    args: Mapping[str, Any] = field(default_factory=dict)


ActionStep: TypeAlias = (
    KeyStep
    | KeysStep
    | TextStep
    | SnippetStep
    | PauseStep
    | MouseStep
    | MouseWheelStep
    | ModifierStep
    | InsertDictationStep
    | InsertIdentifierStep
    | InsertCharactersStep
    | EmitTokenStep
    | SetMicStateStep
    | SetShowModeStep
    | SetGridModeStep
    | RememberApplicationStep
    | ActivateWindowStep
    | SetWindowStateStep
    | SelectTextRangeStep
    | MoveCaretToTextStep
    | SelectLastDictationStep
    | CorrectLastDictationStep
    | TransformLastDictationStep
    | DeleteLastDictationStep
    | ReservedStep
)


@dataclass(frozen=True)
class CommandSpec:
    id: str
    spoken_patterns: tuple[str, ...]
    slots: Mapping[str, SlotSpec]
    steps: tuple[ActionStep, ...]
    priority: int = 0
    risk: RiskLevel = "low"
    auto_release: bool = True
    listens_when: ListensWhen = "awake"
    active: bool = True
    inactive_reason: str | None = None
    window_precondition: bool = True
    conditions: tuple[ContextCondition, ...] = ()
    variant_group: str | None = None
    variant_order: int = 0
    composition: CommandComposition = field(default_factory=CommandComposition)


@dataclass(frozen=True)
class InterpretationRepair:
    """A selected typed reading derived from raw candidate tokens."""

    kind: Literal["integer_homophone", "directive_homophone"]
    slot_name: str | None
    token_span: TokenSpan
    observed_tokens: tuple[str, ...]
    canonical_tokens: tuple[str, ...]
    directive_id: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"integer_homophone", "directive_homophone"}:
            raise ValueError(f"unsupported interpretation repair kind: {self.kind!r}")
        if self.kind == "integer_homophone":
            if not isinstance(self.slot_name, str) or not self.slot_name:
                raise ValueError("integer homophone repair slot_name must not be empty")
            if self.directive_id is not None:
                raise ValueError("integer homophone repair cannot target a directive")
        else:
            if self.slot_name is not None:
                raise ValueError("directive homophone repair cannot target a slot")
            if not isinstance(self.directive_id, str) or not self.directive_id:
                raise ValueError("directive homophone repair directive_id must not be empty")
        if not isinstance(self.token_span, TokenSpan):
            raise TypeError("interpretation repair token_span must be a TokenSpan")
        if not self.observed_tokens:
            raise ValueError("interpretation repair tokens must not be empty")
        if len(self.observed_tokens) != len(self.canonical_tokens):
            raise ValueError("observed and canonical repair tokens must align")
        if len(self.observed_tokens) != self.token_span.end - self.token_span.start:
            raise ValueError("repair tokens must cover the declared token span")
        if self.observed_tokens == self.canonical_tokens:
            raise ValueError("interpretation repair must change at least one token")

    @property
    def changed_token_count(self) -> int:
        return sum(
            observed != canonical
            for observed, canonical in zip(
                self.observed_tokens,
                self.canonical_tokens,
                strict=True,
            )
        )


@dataclass(frozen=True)
class CommandMatch:
    command_id: str
    slot_values: Mapping[str, Any]
    literal_tokens_matched: int
    priority: int
    repairs: tuple[InterpretationRepair, ...] = ()

    @property
    def repair_cost(self) -> int:
        return sum(repair.changed_token_count for repair in self.repairs)

    def apply_repairs(self, source_text: str) -> str:
        """Apply every typed interpretation repair to its source-token span."""

        if not isinstance(source_text, str):
            raise TypeError("interpretation repair source must be text")
        tokens = source_text.split()
        previous_end = 0
        for repair in sorted(
            self.repairs,
            key=lambda value: (
                value.token_span.start,
                value.token_span.end,
            ),
        ):
            start = repair.token_span.start
            end = repair.token_span.end
            if start < previous_end:
                raise ValueError("interpretation repair spans must not overlap")
            if end > len(tokens):
                raise ValueError("interpretation repair span exceeds source text")
            observed = tuple(token.casefold() for token in tokens[start:end])
            if observed != repair.observed_tokens:
                raise ValueError(
                    "interpretation repair source differs from observed tokens"
                )
            tokens[start:end] = repair.canonical_tokens
            previous_end = end
        return " ".join(tokens)


@dataclass(frozen=True)
class OpKeyTap:
    chord: Chord
    repeat: int = 1
    interval_ms: int = 0


@dataclass(frozen=True)
class OpText:
    text: str


@dataclass(frozen=True)
class OpMouseClick:
    """One in-place click batch at wherever the pointer already is."""

    button: MouseButton
    click_count: int = 1

    def __post_init__(self) -> None:
        if self.button not in {"left", "right", "middle"}:
            raise ValueError(f"unsupported mouse click button: {self.button!r}")
        # Two is the double-click ceiling shared with OpMouseClickAt; longer
        # runs are not a spoken effect and would race the system click timer.
        if type(self.click_count) is not int or self.click_count not in {1, 2}:
            raise ValueError("mouse click count must be one or two")


@dataclass(frozen=True)
class OpMouseWheel:
    """One bounded vertical wheel batch with an optional foreground-center move."""

    direction: MouseWheelDirection
    notches: int = 1
    pointer_target: MouseWheelPointerTarget = "current"

    def __post_init__(self) -> None:
        if self.direction not in {"up", "down"}:
            raise ValueError(f"unsupported mouse wheel direction: {self.direction!r}")
        if type(self.notches) is not int:
            raise TypeError("mouse wheel notches must be an integer")
        if not 1 <= self.notches <= MAX_MOUSE_WHEEL_NOTCHES:
            raise ValueError(
                f"mouse wheel notches must be between 1 and {MAX_MOUSE_WHEEL_NOTCHES}"
            )
        if self.pointer_target not in {"current", "active_window_center"}:
            raise ValueError(
                f"unsupported mouse wheel pointer target: {self.pointer_target!r}"
            )


@dataclass(frozen=True)
class OpMouseClickAt:
    """One atomic physical-pixel action authorized by a displayed overlay label."""

    x: int
    y: int
    button: MouseButton = "left"
    click_count: int = 1
    modifiers: tuple[ModifierName, ...] = ()

    def __post_init__(self) -> None:
        for name in ("x", "y"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"coordinate click {name} must be an integer")
        if self.button not in {"left", "right", "middle"}:
            raise ValueError(f"unsupported coordinate click button: {self.button!r}")
        if type(self.click_count) is not int or self.click_count not in {1, 2}:
            raise ValueError("coordinate click count must be one or two")
        if not isinstance(self.modifiers, tuple) or len(set(self.modifiers)) != len(self.modifiers):
            raise ValueError("coordinate modifiers must be a tuple without duplicates")
        if any(mod not in {"ctrl", "shift", "alt"} for mod in self.modifiers):
            raise ValueError("unsupported coordinate modifier")


@dataclass(frozen=True)
class OpMouseMoveAt:
    x: int
    y: int

    def __post_init__(self) -> None:
        if type(self.x) is not int or type(self.y) is not int:
            raise TypeError("pointer coordinates must be integers")


@dataclass(frozen=True)
class OpSleep:
    ms: int


@dataclass(frozen=True)
class OpModifierDown:
    mod: ModifierName


@dataclass(frozen=True)
class OpModifierUp:
    mod: ModifierName


@dataclass(frozen=True)
class OpSetMicState:
    state: MicState


@dataclass(frozen=True)
class OpSetShowMode:
    mode: ShowMode

    def __post_init__(self) -> None:
        if self.mode not in {"off", "transient", "sticky"}:
            raise ValueError(f"unsupported Show mode: {self.mode!r}")


@dataclass(frozen=True)
class OpSetGridMode:
    mode: GridModeRequest

    def __post_init__(self) -> None:
        if self.mode not in {"off", "transient", "sticky", "toggle"}:
            raise ValueError(f"unsupported Grid mode: {self.mode!r}")


@dataclass(frozen=True)
class ResolvedWindowTarget:
    ref: WindowRef
    title: str
    app_name: str
    score: int
    spoken_tokens: tuple[str, ...]
    spoken_form_provenance: tuple[WindowSpokenFormProvenance, ...] = ()
    tie_break_class: WindowTieBreakClass = "unique_score"
    preference_details: str = ""


@dataclass(frozen=True)
class TextTargetSignature:
    """A bounded exact-normalized relocation signature around one target."""

    raw_text: str
    normalized_text: str
    normalized_target_start: int
    normalized_target_end: int
    left_complete: bool = True
    right_complete: bool = True

    def __post_init__(self) -> None:
        if type(self.left_complete) is not bool or type(self.right_complete) is not bool:
            raise TypeError("text target signature completeness flags must be booleans")
        if not (
            0
            <= self.normalized_target_start
            < self.normalized_target_end
            <= len(self.normalized_text)
        ):
            raise ValueError("text target signature boundaries must be nonempty and in range")


@dataclass(frozen=True)
class DictationContinuityLease:
    """Bounded selection authority tied to one retained dictation chain."""

    chain_id: str
    source_utterance_id: str
    retained_tail: str
    expected_foreground_count: int
    expected_keyboard_count: int
    expected_mouse_button_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.chain_id, str) or not self.chain_id:
            raise ValueError("dictation continuity lease chain id must not be empty")
        if not isinstance(self.source_utterance_id, str) or not self.source_utterance_id:
            raise ValueError(
                "dictation continuity lease source utterance must not be empty"
            )
        if not isinstance(self.retained_tail, str) or not self.retained_tail:
            raise ValueError("dictation continuity lease tail must not be empty")
        if len(self.retained_tail) > DICTATION_CONTINUITY_TAIL_MAX_CHARS:
            raise ValueError("dictation continuity lease tail exceeds the reviewed bound")
        for name in (
            "expected_foreground_count",
            "expected_keyboard_count",
            "expected_mouse_button_count",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"dictation continuity lease {name} must be non-negative")

    @property
    def expected_counts(self) -> tuple[int, int, int]:
        return (
            self.expected_foreground_count,
            self.expected_keyboard_count,
            self.expected_mouse_button_count,
        )


@dataclass(frozen=True)
class ResolvedTextTarget:
    text: str
    source: TextTargetSource
    start_offset: int
    end_offset: int
    context_before: str
    context_after: str
    occurrence_index: int
    total_occurrences: int
    focus_ref: ElementRef | None
    anchor_start_offset: int = 0
    anchor_end_offset: int = 0
    anchor_collapsed: bool = True
    anchor_edge: TextAnchorEdge = "collapsed"
    direction: TextTargetDirection = "overlap"
    boundary_distance: int = 0
    match_strategy: Literal["exact_normalized", "phonetic"] = "exact_normalized"
    source_segment: TextSourceSegment = "document"
    source_text_length: int = 0
    gap_before: bool = False
    gap_after: bool = False
    signature: TextTargetSignature | None = None
    estimated_target_start: int | None = None
    estimated_target_end: int | None = None
    estimated_anchor_start: int | None = None
    estimated_anchor_end: int | None = None
    evidence: TextTargetEvidence = "captured_match"
    overlap_status: TextTargetOverlapStatus = "not_checked"
    continuity_lease: DictationContinuityLease | None = None

    def __post_init__(self) -> None:
        if self.evidence not in {
            "captured_match",
            "definitive_miss",
            "incomplete_left_miss",
            "context_unavailable",
            "contradiction",
        }:
            raise ValueError(f"unsupported text target evidence: {self.evidence!r}")
        if self.overlap_status not in {
            "not_checked",
            "no_overlap",
            "match",
            "contradiction",
        }:
            raise ValueError(
                f"unsupported text target overlap status: {self.overlap_status!r}"
            )
        carries_lease = self.continuity_lease is not None
        if (self.source == "dictation_continuity") != carries_lease:
            raise ValueError(
                "dictation continuity targets must carry exactly one continuity lease"
            )
        if carries_lease and not isinstance(
            self.continuity_lease,
            DictationContinuityLease,
        ):
            raise TypeError("text target continuity lease has an invalid type")


@dataclass(frozen=True)
class OpRememberApplication:
    pass


@dataclass(frozen=True)
class OpActivateWindow:
    target: ResolvedWindowTarget


@dataclass(frozen=True)
class OpSetWindowState:
    state: WindowStateAction


@dataclass(frozen=True)
class OpSelectText:
    target: ResolvedTextTarget


@dataclass(frozen=True)
class OpMoveCaretToText:
    target: ResolvedTextTarget
    edge: CaretTargetEdge


ExecutionOp: TypeAlias = (
    OpKeyTap
    | OpText
    | OpMouseClick
    | OpMouseClickAt
    | OpMouseMoveAt
    | OpMouseWheel
    | OpSleep
    | OpModifierDown
    | OpModifierUp
    | OpSetMicState
    | OpSetShowMode
    | OpSetGridMode
    | OpRememberApplication
    | OpActivateWindow
    | OpSetWindowState
    | OpSelectText
    | OpMoveCaretToText
)


@dataclass(frozen=True)
class ActionPreconditions:
    expected_active_window: WindowRef | None = None
    expected_document: DocumentRef | None = None
    expected_document_version: str | None = None
    expected_selection_hash: str | None = None
    expected_target_text_hash: str | None = None
    expected_dictation_commit_id: str | None = None
    expected_dictation_commit_version: int | None = None


@dataclass(frozen=True)
class GuardedTextIntent:
    intent_id: str
    identity: ProgramExecutionIdentity
    purpose: Literal["spell"]
    endpoint_capture_id: str
    configuration_generation: str
    expected_state_epoch: int
    directive_state_fingerprint: str
    modifier_policy: Literal["require_neutral"] = "require_neutral"

    def __post_init__(self) -> None:
        if not isinstance(self.intent_id, str) or not self.intent_id:
            raise ValueError("guarded text intent id must not be empty")
        if len(self.intent_id) > 256:
            raise ValueError("guarded text intent id exceeds its bound")
        if not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError("guarded text intent identity is invalid")
        if self.purpose != "spell":
            raise ValueError("guarded command text intent purpose must be spell")
        for name in (
            "endpoint_capture_id",
            "configuration_generation",
            "directive_state_fingerprint",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or len(value) > 256:
                raise ValueError(f"guarded text intent {name} is invalid")
        if self.endpoint_capture_id != self.identity.endpoint_context_id:
            raise ValueError("guarded text intent endpoint identity differs")
        if (
            not isinstance(self.expected_state_epoch, int)
            or isinstance(self.expected_state_epoch, bool)
            or self.expected_state_epoch < 0
        ):
            raise ValueError("guarded text intent state epoch is invalid")
        if self.modifier_policy != "require_neutral":
            raise ValueError("guarded text intent requires neutral modifiers")


@dataclass(frozen=True)
class ActionPlan:
    plan_id: str
    ops: tuple[ExecutionOp, ...]
    source_utterance_id: str
    risk: RiskLevel
    preconditions: ActionPreconditions = field(default_factory=ActionPreconditions)
    endpoint_context_id: str = ""
    endpoint_generation: int | None = None
    guarded_text_intent: GuardedTextIntent | None = None
    last_dictation_verb: LastDictationVerb | None = None
    # Set only by an admitted chooser choice; authored transforms cannot bind it.
    correction_replacement: str | None = None


@dataclass(frozen=True)
class TokenSpan:
    """A nonempty half-open range in one normalized recognition candidate."""

    start: int
    end: int

    def __post_init__(self) -> None:
        for name in ("start", "end"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"token span {name} must be an integer")
        if self.start < 0:
            raise ValueError("token span start must be non-negative")
        if self.end <= self.start:
            raise ValueError("token span must be nonempty")


@dataclass(frozen=True)
class ProgramExecutionIdentity:
    """Stable identity shared by every stage of one selected program."""

    utterance_id: str
    program_id: str
    candidate_id: str
    program_source: RecognitionSource
    endpoint_context_id: str
    endpoint_generation: int

    def __post_init__(self) -> None:
        for name in (
            "utterance_id",
            "program_id",
            "candidate_id",
            "endpoint_context_id",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"program identity {name} must not be empty")
        if self.program_source not in {"general", "command_bias", "quality", "grid_label", "show_number"}:
            raise ValueError(f"unsupported program identity source: {self.program_source!r}")
        if (
            not isinstance(self.endpoint_generation, int)
            or isinstance(self.endpoint_generation, bool)
            or self.endpoint_generation < 0
        ):
            raise ValueError("program identity endpoint_generation must be a non-negative integer")


# M15 originally used this narrower name.  Later Phase 4 contracts use the
# phase-neutral identity, so retain the compatibility spelling as a true alias.
MixedTextProgramIdentity: TypeAlias = ProgramExecutionIdentity
_PROGRAM_IDENTITY_UNSET = object()


@dataclass(frozen=True)
class ClosedCommandStep:
    """One fully resolved, effect-free-to-construct closed command step."""

    index: int
    token_span: TokenSpan
    command_id: str
    slot_values: Mapping[str, object]
    action_plan: ActionPlan
    risk: RiskLevel
    repairs: tuple[InterpretationRepair, ...] = ()

    @property
    def kind(self) -> Literal["closed_command"]:
        return "closed_command"

    def __post_init__(self) -> None:
        if not isinstance(self.index, int) or isinstance(self.index, bool):
            raise TypeError("closed command step index must be an integer")
        if self.index < 0:
            raise ValueError("closed command step index must be non-negative")
        if not self.command_id:
            raise ValueError("closed command step command_id must not be empty")
        object.__setattr__(
            self,
            "slot_values",
            MappingProxyType(dict(self.slot_values)),
        )


@dataclass(frozen=True)
class OpenTailCommandStep:
    """One exact command prefix that owns a trailing free-text slot."""

    index: int
    token_span: TokenSpan
    command_id: str
    payload_slot_name: str
    slot_values: Mapping[str, object]
    action_plan: ActionPlan | None
    risk: RiskLevel
    repairs: tuple[InterpretationRepair, ...] = ()

    def __post_init__(self) -> None:
        if self.index != 0:
            raise ValueError("an open-tail command step index must be zero")
        if not self.command_id:
            raise ValueError("open-tail command_id must not be empty")
        if not self.payload_slot_name:
            raise ValueError("open-tail payload slot name must not be empty")
        object.__setattr__(
            self,
            "slot_values",
            MappingProxyType(dict(self.slot_values)),
        )


@dataclass(frozen=True)
class DeclaredPayload:
    """Immutable selected-candidate token and canonical-audio ownership."""

    owner: PayloadOwner
    slot_name: str | None
    token_span: TokenSpan
    fallback_text: str
    payload_word_span: SampleSpan | None = None
    recognizer_input_span: SampleSpan | None = None
    boundary_status: PayloadBoundaryStatus = "not_computed"
    text_policy: PayloadTextPolicy = "general_fallback_allowed"

    def __post_init__(self) -> None:
        if self.owner not in {"plain", "open_tail_command", "directive_prefix"}:
            raise ValueError(f"unsupported payload owner: {self.owner!r}")
        if self.owner == "open_tail_command":
            if not self.slot_name:
                raise ValueError("open-tail payloads require a slot name")
        elif self.slot_name is not None:
            raise ValueError("only open-tail payloads may declare a slot name")
        if not isinstance(self.token_span, TokenSpan):
            raise TypeError("payload token_span must be a TokenSpan")
        if not isinstance(self.fallback_text, str):
            raise TypeError("payload fallback_text must be a string")
        if not is_canonical_recognition_text(self.fallback_text):
            raise ValueError("payload fallback_text must be nonempty canonical recognition text")
        if self.text_policy not in {
            "general_fallback_allowed",
            "quality_required",
        }:
            raise ValueError(f"unsupported payload text policy: {self.text_policy!r}")
        if self.boundary_status not in PAYLOAD_BOUNDARY_STATUSES:
            raise ValueError(
                f"unsupported payload boundary status: {self.boundary_status!r}"
            )
        has_payload_span = self.payload_word_span is not None
        has_input_span = self.recognizer_input_span is not None
        if has_payload_span != has_input_span:
            raise ValueError("payload boundaries must expose both sample spans or neither")
        if has_payload_span:
            assert self.payload_word_span is not None
            assert self.recognizer_input_span is not None
            if self.boundary_status in {
                "not_computed",
                "timing_unavailable",
                "invalid_boundary",
            }:
                raise ValueError("an unsuccessful payload boundary cannot expose spans")
            if (
                self.recognizer_input_span.start_sample > self.payload_word_span.start_sample
                or self.recognizer_input_span.end_sample != self.payload_word_span.end_sample
            ):
                raise ValueError("recognizer input must cover the declared payload on one timeline")
        elif self.boundary_status in {"validated", "whole_utterance"}:
            raise ValueError("a validated payload boundary requires both sample spans")
        if not self.boundary_status:
            raise ValueError("payload boundary_status must not be empty")


@dataclass(frozen=True)
class UtteranceProgram:
    """One source-consistent candidate classified into the accepted grammar."""

    program_id: str
    utterance_id: str
    candidate_id: str
    source: RecognitionSource
    endpoint_context_id: str
    endpoint_generation: int
    normalized_tokens: tuple[str, ...]
    closed_commands: tuple[ClosedCommandStep, ...] = ()
    open_tail_command: OpenTailCommandStep | None = None
    candidate_timing: CandidateTiming | None = None
    directives: tuple[DirectiveStep, ...] = ()
    payload: DeclaredPayload | None = None
    identity: ProgramExecutionIdentity = field(
        default=cast(ProgramExecutionIdentity, _PROGRAM_IDENTITY_UNSET),
        repr=False,
    )

    def __post_init__(self) -> None:
        if not self.program_id or not self.utterance_id or not self.candidate_id:
            raise ValueError("program, utterance, and candidate ids must not be empty")
        if not self.endpoint_context_id:
            raise ValueError("endpoint context id must not be empty")
        if self.endpoint_generation < 0:
            raise ValueError("endpoint generation must be non-negative")
        if self.identity is _PROGRAM_IDENTITY_UNSET:
            object.__setattr__(
                self,
                "identity",
                ProgramExecutionIdentity(
                    utterance_id=self.utterance_id,
                    program_id=self.program_id,
                    candidate_id=self.candidate_id,
                    program_source=self.source,
                    endpoint_context_id=self.endpoint_context_id,
                    endpoint_generation=self.endpoint_generation,
                ),
            )
        elif not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError("program identity must be a ProgramExecutionIdentity")
        elif (
            self.identity.utterance_id != self.utterance_id
            or self.identity.program_id != self.program_id
            or self.identity.candidate_id != self.candidate_id
            or self.identity.program_source != self.source
            or self.identity.endpoint_context_id != self.endpoint_context_id
            or self.identity.endpoint_generation != self.endpoint_generation
        ):
            raise ValueError("program identity fields differ from the selected program")
        if not self.normalized_tokens:
            raise ValueError("utterance program tokens must not be empty")
        if not (self.closed_commands or self.open_tail_command or self.directives or self.payload):
            raise ValueError("utterance program must contain a control or payload")
        if self.source in {"grid_label", "show_number"} and (
            not self.closed_commands or self.open_tail_command or self.directives or self.payload
        ):
            # Sticky overlay lanes authorize closed navigation, never a text payload.
            raise ValueError("overlay program must contain only closed commands")
        if self.closed_commands and self.open_tail_command is not None:
            raise ValueError("open-tail commands cannot join a closed-command block")
        if self.open_tail_command is not None and self.directives:
            raise ValueError("open-tail commands cannot join directive controls")

        expected_start = 0
        for index, closed_step in enumerate(self.closed_commands):
            if closed_step.index != index:
                raise ValueError("program step indices must be contiguous from zero")
            if closed_step.token_span.start != expected_start:
                raise ValueError("program token spans must be ordered and adjacent")
            if closed_step.action_plan.source_utterance_id != self.utterance_id:
                raise ValueError("program action plans must share the utterance id")
            if closed_step.action_plan.endpoint_context_id != self.endpoint_context_id:
                raise ValueError("program action plans must share the endpoint context")
            if closed_step.action_plan.endpoint_generation != self.endpoint_generation:
                raise ValueError("program action plans must share the endpoint generation")
            expected_start = closed_step.token_span.end

        if self.open_tail_command is not None:
            open_tail = self.open_tail_command
            if open_tail.token_span.start != 0:
                raise ValueError("open-tail command prefixes must begin at token zero")
            if open_tail.action_plan is not None:
                if open_tail.action_plan.source_utterance_id != self.utterance_id:
                    raise ValueError("program action plans must share the utterance id")
                if open_tail.action_plan.endpoint_context_id != self.endpoint_context_id:
                    raise ValueError("program action plans must share the endpoint context")
                if open_tail.action_plan.endpoint_generation != self.endpoint_generation:
                    raise ValueError("program action plans must share the endpoint generation")
            expected_start = open_tail.token_span.end

        from voice_muffin.directives.model import DirectiveStep

        for offset, directive_step in enumerate(self.directives):
            if not isinstance(directive_step, DirectiveStep):
                raise TypeError("program directives must be DirectiveStep values")
            if directive_step.index != len(self.closed_commands) + offset:
                raise ValueError("program control indices must be contiguous from zero")
            if directive_step.token_span.start != expected_start:
                raise ValueError("program token spans must be ordered and adjacent")
            expected_start = directive_step.token_span.end

        if self.payload is not None:
            if self.payload.token_span.start != expected_start:
                raise ValueError("payload must begin at the first token after controls")
            expected_start = self.payload.token_span.end

        if expected_start != len(self.normalized_tokens):
            raise ValueError("program token spans must cover the complete candidate")
        if self.open_tail_command is not None:
            if self.payload is None or self.payload.owner != "open_tail_command":
                raise ValueError("open-tail commands require their declared payload")
            if self.payload.slot_name != self.open_tail_command.payload_slot_name:
                raise ValueError("open-tail command and payload slot names must match")
        elif self.directives:
            if self.payload is not None and self.payload.owner != "directive_prefix":
                raise ValueError("directive payloads require directive-prefix ownership")
        elif self.closed_commands:
            if self.payload is not None:
                raise ValueError("closed commands do not license arbitrary payload")
        elif self.payload is None or self.payload.owner != "plain":
            raise ValueError("a control-free program must be one plain payload")
        if self.candidate_timing is not None:
            if self.candidate_timing.utterance_id != self.utterance_id:
                raise ValueError("program timing must share the utterance id")
            if self.candidate_timing.source != self.source:
                raise ValueError("program timing must share the recognition source")

    @property
    def effect_count(self) -> int:
        """Return the number of planned ops without erasing step boundaries."""

        open_tail_effects = (
            0
            if self.open_tail_command is None or self.open_tail_command.action_plan is None
            else len(self.open_tail_command.action_plan.ops)
        )
        return open_tail_effects + sum(len(step.action_plan.ops) for step in self.closed_commands)

    @property
    def form(self) -> ProgramForm:
        if self.open_tail_command is not None:
            return "open_tail_command_payload"
        if self.directives:
            return "directive_prefix_payload" if self.payload is not None else "directive_prefix"
        if self.closed_commands:
            return "closed_commands"
        return "plain_payload"

    @property
    def control_count(self) -> int:
        return (
            len(self.closed_commands)
            + len(self.directives)
            + int(self.open_tail_command is not None)
        )

    @property
    def has_controls(self) -> bool:
        return self.control_count > 0

    @property
    def requires_directive_consumer(self) -> bool:
        """Deprecated directive-only view retained for Phase 3 callers."""

        return bool(self.directives)

    @property
    def requires_mixed_text_consumer(self) -> bool:
        """Whether this program must cross the common Phase 4 text boundary."""

        return bool(self.directives) or (self.payload is not None and self.payload.owner == "plain")

    def equivalence_key(self) -> tuple[object, ...]:
        """Canonical semantics used to deduplicate parses and recognition sources."""

        closed_key = tuple(
            (
                step.command_id,
                tuple((name, repr(value)) for name, value in sorted(step.slot_values.items())),
                step.action_plan,
            )
            for step in self.closed_commands
        )
        open_tail_key: tuple[object, ...] = ()
        if self.open_tail_command is not None:
            step = self.open_tail_command
            open_tail_key = (
                step.command_id,
                step.payload_slot_name,
                tuple((name, repr(value)) for name, value in sorted(step.slot_values.items())),
                step.action_plan,
            )
        directive_key = tuple(
            (
                step.directive_id,
                step.axis,
                step.lifetime,
                step.token_span,
            )
            for step in self.directives
        )
        payload_key: tuple[object, ...] = ()
        if self.payload is not None:
            payload_key = (
                self.payload.owner,
                self.payload.slot_name,
                self.payload.token_span,
                self.payload.fallback_text,
                self.payload.text_policy,
            )
        return (
            self.form,
            closed_key,
            open_tail_key,
            directive_key,
            payload_key,
        )
