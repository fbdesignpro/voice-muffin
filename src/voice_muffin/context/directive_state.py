# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Literal, TypeAlias, cast

CapsMode: TypeAlias = Literal["normal", "initial", "upper", "lower"]
NextTokenCase: TypeAlias = Literal["capitalized", "upper", "lower"]
WordJoinMode: TypeAlias = Literal["preserve", "join"]
NumberStyle: TypeAlias = Literal["digits"]
DirectiveStateSchemaVersion: TypeAlias = Literal[1]
DirectiveAxis: TypeAlias = Literal[
    "capitalization",
    "spacing",
    "numbers",
    "literals",
]
DirectiveStateSlot: TypeAlias = Literal[
    "persistent_capitalization",
    "next_token_capitalization",
    "next_boundary_spacing",
    "next_number",
    "next_literal",
]
DirectiveTransitionKind: TypeAlias = Literal[
    "set_persistent_caps",
    "set_next_token_case",
    "suppress_next_boundary",
    "set_next_number_style",
    "set_literal_next",
]
BuiltInDirectiveStateOriginId: TypeAlias = Literal[
    "voice_muffin.default.persistent_capitalization.normal"
]
DirectiveStateValue: TypeAlias = CapsMode | NextTokenCase | NumberStyle | Literal[True]
DIRECTIVE_STATE_SCHEMA_VERSION: DirectiveStateSchemaVersion = 1


_AXES = frozenset({"capitalization", "spacing", "numbers", "literals"})
_CAPS_MODES = frozenset({"normal", "initial", "upper", "lower"})
_NEXT_TOKEN_CASES = frozenset({"capitalized", "upper", "lower"})
_WORD_JOIN_MODES = frozenset({"preserve", "join"})
_NUMBER_STYLES = frozenset({"digits"})
_SLOT_ORDER: dict[DirectiveStateSlot, int] = {
    "persistent_capitalization": 0,
    "next_token_capitalization": 1,
    "next_boundary_spacing": 2,
    "next_number": 3,
    "next_literal": 4,
}
_SLOT_AXES: dict[DirectiveStateSlot, DirectiveAxis] = {
    "persistent_capitalization": "capitalization",
    "next_token_capitalization": "capitalization",
    "next_boundary_spacing": "spacing",
    "next_number": "numbers",
    "next_literal": "literals",
}
_SLOT_TRANSITIONS: dict[DirectiveStateSlot, DirectiveTransitionKind] = {
    "persistent_capitalization": "set_persistent_caps",
    "next_token_capitalization": "set_next_token_case",
    "next_boundary_spacing": "suppress_next_boundary",
    "next_number": "set_next_number_style",
    "next_literal": "set_literal_next",
}


@dataclass(frozen=True)
class BuiltInDirectiveStateOrigin:
    """Stable provenance for an active state slot supplied by Voice Muffin."""

    kind: Literal["built_in_default"] = field(
        default="built_in_default",
        init=False,
    )
    default_id: BuiltInDirectiveStateOriginId = (
        "voice_muffin.default.persistent_capitalization.normal"
    )
    state_slot: Literal["persistent_capitalization"] = (
        "persistent_capitalization"
    )

    def __post_init__(self) -> None:
        if (
            self.default_id
            != "voice_muffin.default.persistent_capitalization.normal"
        ):
            raise ValueError("unsupported built-in directive-state origin")
        if self.state_slot != "persistent_capitalization":
            raise ValueError(
                "the built-in directive-state origin belongs to persistent capitalization"
            )

    @property
    def axis(self) -> Literal["capitalization"]:
        return "capitalization"

    @property
    def active_value(self) -> Literal["normal"]:
        return "normal"

    @property
    def origin_id(self) -> str:
        return self.default_id


@dataclass(frozen=True)
class AppliedDirectiveStateOrigin:
    """Bounded provenance for the directive currently owning one active slot."""

    directive_id: str
    utterance_id: str
    program_id: str
    original_step_index: int
    transition_kind: DirectiveTransitionKind
    axis: DirectiveAxis
    state_slot: DirectiveStateSlot
    active_value: DirectiveStateValue
    kind: Literal["applied_directive"] = field(
        default="applied_directive",
        init=False,
    )

    def __post_init__(self) -> None:
        for name in ("directive_id", "utterance_id", "program_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"directive-state origin {name} must not be empty")
            object.__setattr__(self, name, value.strip())
        if (
            not isinstance(self.original_step_index, int)
            or isinstance(self.original_step_index, bool)
            or self.original_step_index < 0
        ):
            raise ValueError(
                "directive-state origin original_step_index must be non-negative"
            )
        if self.axis not in _AXES:
            raise ValueError(f"unsupported directive-state origin axis: {self.axis!r}")
        if self.state_slot not in _SLOT_AXES:
            raise ValueError(
                f"unsupported directive-state origin slot: {self.state_slot!r}"
            )
        if self.axis != _SLOT_AXES[self.state_slot]:
            raise ValueError("directive-state origin axis does not match its slot")
        if self.transition_kind != _SLOT_TRANSITIONS[self.state_slot]:
            raise ValueError(
                "directive-state origin transition kind does not match its slot"
            )
        _validate_origin_value(self.state_slot, self.active_value)

    @property
    def origin_id(self) -> str:
        return self.directive_id


DirectiveAxisProvenance: TypeAlias = (
    BuiltInDirectiveStateOrigin | AppliedDirectiveStateOrigin
)
DirectiveStateProvenance: TypeAlias = DirectiveAxisProvenance


def default_directive_state_provenance() -> tuple[DirectiveAxisProvenance, ...]:
    return (BuiltInDirectiveStateOrigin(),)


@dataclass(frozen=True)
class DirectiveState:
    """All bounded Voice Muffin directive state effective at one state epoch."""

    caps: CapsMode = "normal"
    next_token_case: NextTokenCase | None = None
    word_join: WordJoinMode = "preserve"
    suppress_next_boundary: bool = False
    next_number_style: NumberStyle | None = None
    literal_next: bool = False
    provenance: tuple[DirectiveAxisProvenance, ...] = field(
        default_factory=default_directive_state_provenance
    )

    def __post_init__(self) -> None:
        if self.caps not in _CAPS_MODES:
            raise ValueError(f"unsupported directive capitalization mode: {self.caps!r}")
        if (
            self.next_token_case is not None
            and self.next_token_case not in _NEXT_TOKEN_CASES
        ):
            raise ValueError(
                f"unsupported next-token capitalization: {self.next_token_case!r}"
            )
        if self.word_join not in _WORD_JOIN_MODES:
            raise ValueError(f"unsupported directive word-join mode: {self.word_join!r}")
        if type(self.suppress_next_boundary) is not bool:
            raise TypeError("suppress_next_boundary must be a boolean")
        if (
            self.next_number_style is not None
            and self.next_number_style not in _NUMBER_STYLES
        ):
            raise ValueError(
                f"unsupported next-number style: {self.next_number_style!r}"
            )
        if type(self.literal_next) is not bool:
            raise TypeError("literal_next must be a boolean")
        if not isinstance(self.provenance, tuple):
            raise TypeError("directive-state provenance must be an immutable tuple")
        if not all(
            isinstance(
                origin,
                BuiltInDirectiveStateOrigin | AppliedDirectiveStateOrigin,
            )
            for origin in self.provenance
        ):
            raise TypeError("directive-state provenance contains an unsupported value")

        seen: set[tuple[DirectiveAxis, DirectiveStateSlot]] = set()
        for origin in self.provenance:
            key = (origin.axis, origin.state_slot)
            if key in seen:
                raise ValueError(
                    "directive-state provenance contains duplicate active slot origins"
                )
            seen.add(key)

        ordered = tuple(
            sorted(
                self.provenance,
                key=lambda origin: (
                    _SLOT_ORDER[origin.state_slot],
                    origin.kind,
                    origin.origin_id,
                ),
            )
        )
        object.__setattr__(self, "provenance", ordered)
        self._validate_active_origins()

    def _validate_active_origins(self) -> None:
        active: dict[DirectiveStateSlot, object] = {
            "persistent_capitalization": self.caps,
        }
        if self.next_token_case is not None:
            active["next_token_capitalization"] = self.next_token_case
        if self.suppress_next_boundary:
            active["next_boundary_spacing"] = True
        if self.next_number_style is not None:
            active["next_number"] = self.next_number_style
        if self.literal_next:
            active["next_literal"] = True

        origins = {origin.state_slot: origin for origin in self.provenance}
        if set(origins) != set(active):
            missing = sorted(set(active) - set(origins))
            inactive = sorted(set(origins) - set(active))
            details = []
            if missing:
                details.append(f"missing={','.join(missing)}")
            if inactive:
                details.append(f"inactive={','.join(inactive)}")
            raise ValueError(
                "directive-state provenance does not match active slots"
                + (f": {'; '.join(details)}" if details else "")
            )

        for slot, expected in active.items():
            origin = origins[slot]
            if origin.active_value != expected:
                raise ValueError(
                    f"directive-state origin value does not match active slot {slot!r}"
                )
            if isinstance(origin, BuiltInDirectiveStateOrigin) and (
                slot != "persistent_capitalization" or self.caps != "normal"
            ):
                raise ValueError(
                    "the built-in origin describes only normal persistent capitalization"
                )

    def origin_for(
        self,
        state_slot: DirectiveStateSlot,
    ) -> DirectiveAxisProvenance | None:
        return next(
            (
                origin
                for origin in self.provenance
                if origin.state_slot == state_slot
            ),
            None,
        )

    @property
    def active_slots(self) -> frozenset[DirectiveStateSlot]:
        return frozenset(origin.state_slot for origin in self.provenance)


def validate_directive_state(state: DirectiveState) -> DirectiveState:
    if not isinstance(state, DirectiveState):
        raise TypeError("directive state must be a DirectiveState")
    # Frozen dataclasses can still be fabricated through untyped serialization
    # seams. Reconstructing provides one explicit, complete validation pass.
    return DirectiveState(
        caps=state.caps,
        next_token_case=state.next_token_case,
        word_join=state.word_join,
        suppress_next_boundary=state.suppress_next_boundary,
        next_number_style=state.next_number_style,
        literal_next=state.literal_next,
        provenance=state.provenance,
    )


def migrate_legacy_directive_state(
    value: DirectiveState | None,
) -> DirectiveState:
    """The sole compatibility boundary for pre-M16 ``None`` fixtures."""

    if value is None:
        return DirectiveState()
    return validate_directive_state(value)


def directive_state_fingerprint(state: DirectiveState) -> str:
    validated = validate_directive_state(state)
    provenance: list[dict[str, object]] = []
    for origin in validated.provenance:
        if isinstance(origin, BuiltInDirectiveStateOrigin):
            provenance.append(
                {
                    "kind": origin.kind,
                    "default_id": origin.default_id,
                    "axis": origin.axis,
                    "state_slot": origin.state_slot,
                    "active_value": origin.active_value,
                }
            )
        else:
            provenance.append(
                {
                    "kind": origin.kind,
                    "directive_id": origin.directive_id,
                    "utterance_id": origin.utterance_id,
                    "program_id": origin.program_id,
                    "original_step_index": origin.original_step_index,
                    "transition_kind": origin.transition_kind,
                    "axis": origin.axis,
                    "state_slot": origin.state_slot,
                    "active_value": origin.active_value,
                }
            )
    canonical = {
        "schema_version": DIRECTIVE_STATE_SCHEMA_VERSION,
        "caps": validated.caps,
        "next_token_case": validated.next_token_case,
        "word_join": validated.word_join,
        "suppress_next_boundary": validated.suppress_next_boundary,
        "next_number_style": validated.next_number_style,
        "literal_next": validated.literal_next,
        "provenance": provenance,
    }
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return sha256(b"voice-muffin.directive-state.v1\0" + encoded).hexdigest()


def directive_axis_for_slot(state_slot: DirectiveStateSlot) -> DirectiveAxis:
    try:
        return _SLOT_AXES[state_slot]
    except KeyError as exc:
        raise ValueError(f"unsupported directive-state slot: {state_slot!r}") from exc


def _validate_origin_value(
    state_slot: DirectiveStateSlot,
    value: DirectiveStateValue,
) -> None:
    if state_slot == "persistent_capitalization":
        valid = isinstance(value, str) and value in _CAPS_MODES
    elif state_slot == "next_token_capitalization":
        valid = isinstance(value, str) and value in _NEXT_TOKEN_CASES
    elif state_slot == "next_boundary_spacing":
        valid = value is True
    elif state_slot == "next_number":
        valid = isinstance(value, str) and value in _NUMBER_STYLES
    elif state_slot == "next_literal":
        valid = value is True
    else:
        valid = False
    if not valid:
        raise ValueError(
            f"directive-state origin has an invalid value for slot {state_slot!r}"
        )


def coerce_directive_axis(value: str) -> DirectiveAxis:
    if value not in _AXES:
        raise ValueError(f"unsupported directive axis: {value!r}")
    return cast(DirectiveAxis, value)


__all__ = [
    "DIRECTIVE_STATE_SCHEMA_VERSION",
    "AppliedDirectiveStateOrigin",
    "BuiltInDirectiveStateOrigin",
    "BuiltInDirectiveStateOriginId",
    "CapsMode",
    "DirectiveAxis",
    "DirectiveAxisProvenance",
    "DirectiveState",
    "DirectiveStateProvenance",
    "DirectiveStateSchemaVersion",
    "DirectiveStateSlot",
    "DirectiveStateValue",
    "DirectiveTransitionKind",
    "NextTokenCase",
    "NumberStyle",
    "WordJoinMode",
    "coerce_directive_axis",
    "default_directive_state_provenance",
    "directive_axis_for_slot",
    "directive_state_fingerprint",
    "migrate_legacy_directive_state",
    "validate_directive_state",
]
