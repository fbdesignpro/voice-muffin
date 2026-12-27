# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The pointer-action prefix shared by the Grid and Show overlay lanes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    # commands.model imports recognition.model, so a runtime import here would
    # close a cycle; only the Literal aliases are needed and never at runtime.
    from voice_muffin.commands.model import ModifierName, MouseButton

# "write" is not a second verb: constrained ASR emits either spelling for the
# same spoken word, so both must address the right mouse button. "left" names
# the button an unprefixed target already uses; it earns its place because
# saying it must not cost the speaker anything.
_BUTTON_VERBS: dict[str, MouseButton] = {
    "left": "left", "right": "right", "write": "right", "middle": "middle",
}
OVERLAY_ACTION_WORDS = frozenset({"click", "double", "move", *_BUTTON_VERBS})
OVERLAY_MODIFIERS: dict[str, ModifierName] = {
    "control": "ctrl", "ctrl": "ctrl", "shift": "shift", "alt": "alt",
}
OVERLAY_ACTION_VOCABULARY = frozenset(OVERLAY_ACTION_WORDS | OVERLAY_MODIFIERS.keys())
# A redundant "click" after a button or count verb is swallowed rather than
# rejected; being more specific than necessary must never cost the speaker.
_CLICK_SUFFIX_VERBS = frozenset({"double", *_BUTTON_VERBS})


@dataclass(frozen=True)
class PointerAction:
    """One overlay-authorized pointer effect, independent of how it was addressed."""

    kind: Literal["click", "move"] = "click"
    button: MouseButton = "left"
    click_count: int = 1
    modifiers: tuple[ModifierName, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in {"click", "move"} or self.button not in {"left", "right", "middle"}:
            raise ValueError("unsupported overlay pointer action")
        if type(self.click_count) is not int or self.click_count not in {1, 2}:
            raise ValueError("overlay click count must be one or two")
        if not isinstance(self.modifiers, tuple) or len(set(self.modifiers)) != len(self.modifiers) or any(
            mod not in {"ctrl", "alt", "shift"} for mod in self.modifiers
        ):
            raise ValueError("unsupported or repeated overlay modifier")
        if self.kind == "move" and (self.modifiers or self.click_count != 1 or self.button != "left"):
            raise ValueError("pointer moves cannot click or change modifiers")


# One shared immutable default, so dataclass fields and keyword defaults can
# name a plain single left click without constructing one at definition time.
DEFAULT_POINTER_ACTION = PointerAction()


@dataclass(frozen=True)
class PointerPrefix:
    """The consumed pointer verb, the tokens still addressing a target, or a refusal."""

    action: PointerAction | None
    body: tuple[str, ...]
    explicit: bool = False
    reason: str | None = None

    def __post_init__(self) -> None:
        if (self.action is None) == (self.reason is None):
            raise ValueError("a pointer prefix carries exactly one of an action or a reason")


def parse_pointer_prefix(tokens: Sequence[str]) -> PointerPrefix:
    """Consume leading modifiers and one pointer verb; the rest addresses a target."""
    offset = 0
    modifiers: set[ModifierName] = set()
    while offset < len(tokens) and tokens[offset] in OVERLAY_MODIFIERS:
        modifier = OVERLAY_MODIFIERS[tokens[offset]]
        if modifier in modifiers:
            return PointerPrefix(None, tuple(tokens), True, "repeated_modifier")
        modifiers.add(modifier)
        offset += 1
    kind: Literal["click", "move"] = "click"
    button: MouseButton = "left"
    count = 1
    explicit = offset < len(tokens) and tokens[offset] in OVERLAY_ACTION_WORDS
    if explicit:
        verb = tokens[offset]
        offset += 1
        if verb == "move":
            kind = "move"
        elif verb == "double":
            count = 2
        else:
            button = _BUTTON_VERBS.get(verb, button)
        if verb in _CLICK_SUFFIX_VERBS and tuple(tokens[offset:offset + 1]) == ("click",):
            offset += 1
    if modifiers and (not explicit or kind == "move"):
        return PointerPrefix(None, tuple(tokens), explicit, "modifier_requires_click")
    # Modifier ordering is canonical so recognition lanes compare semantics.
    ordered = tuple(mod for mod in ("ctrl", "alt", "shift") if mod in modifiers)
    return PointerPrefix(PointerAction(kind, button, count, ordered), tuple(tokens[offset:]), explicit)


def parse_standalone_pointer_action(tokens: Sequence[str]) -> PointerAction | None:
    """Accept only the explicit click forms that may act at the current pointer."""

    normalized = tuple(token.casefold() for token in tokens)
    if normalized not in {
        ("click",),
        ("left", "click"),
        ("double", "click"),
        ("right", "click"),
        ("write", "click"),
        ("middle", "click"),
    }:
        return None
    parsed = parse_pointer_prefix(normalized)
    return parsed.action if parsed.action is not None and not parsed.body else None


__all__ = [
    "DEFAULT_POINTER_ACTION",
    "OVERLAY_ACTION_VOCABULARY",
    "OVERLAY_ACTION_WORDS",
    "OVERLAY_MODIFIERS",
    "PointerAction",
    "PointerPrefix",
    "parse_pointer_prefix",
    "parse_standalone_pointer_action",
]
