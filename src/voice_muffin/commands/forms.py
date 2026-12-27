# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Typed forms for every part of a command definition, without any GUI.

A definition is the dict a pack or `commands.json` stores. The Commands
window edits it as a *draft*: plain field values (text, choices, checks) and
small immutable records for parameters, actions and variants. This module
converts both ways and is the only place that knows how; the GUI only draws
the fields listed here. Every action verb and parameter type the loader
accepts has a form (a test holds the two lists equal), and every shipped
declaration survives a round trip unchanged in behavior.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, TypeAlias, cast

from voice_muffin.commands.loader import (
    CommandDeclaration,
    CommandSchema,
    DeclarationKind,
    FormatterSchema,
    SlotSchema,
)

FieldKind: TypeAlias = Literal[
    "text",  # one line
    "multiline",  # exact text, whitespace and newlines kept
    "integer",  # whole number typed as text
    "count",  # whole number or a {parameter} reference; empty uses the default
    "choice",  # one of `choices`
    "check",  # on or off
    "chord",  # key chord syntax (c-z) or a {key_chord parameter}
    "keys",  # key sequence syntax (home, s-down:{n}, del)
    "parameter",  # the name of a parameter of one of `slot_types`
    "list",  # several lines of text
]


class FormError(ValueError):
    """A draft value that cannot become a definition; `field` names where."""

    def __init__(self, field_name: str, message: str) -> None:
        self.field = field_name
        self.fields = (field_name,)
        super().__init__(message)


@dataclass(frozen=True)
class FormField:
    name: str
    label: str
    kind: FieldKind
    choices: tuple[tuple[str, str], ...] = ()
    # For `parameter` fields: the parameter types it may name.
    slot_types: frozenset[str] = frozenset()
    default: object = ""


@dataclass(frozen=True)
class ActionForm:
    """The form of one action verb, and how its fields map to the stored payload."""

    verb: str
    label: str
    group: str
    fields: tuple[FormField, ...]
    to_payload: Callable[[Mapping[str, object]], object]
    from_payload: Callable[[object], dict[str, object]]
    describe: Callable[[Mapping[str, object]], str]

    def defaults(self) -> dict[str, object]:
        return {value.name: value.default for value in self.fields}


@dataclass(frozen=True)
class ActionDraft:
    """One action of a draft: its verb and its form's field values."""

    verb: str
    values: Mapping[str, object] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))

    @property
    def form(self) -> ActionForm:
        return ACTION_FORMS[self.verb]

    def summary(self) -> str:
        return self.form.describe(self.values)


@dataclass(frozen=True)
class SlotDraft:
    """One parameter: its name, type and its type form's field values."""

    name: str
    type: str
    values: Mapping[str, object] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))

    def summary(self) -> str:
        return SLOT_FORMS[self.type].describe(self.values)


@dataclass(frozen=True)
class VariantDraft:
    """One per-application version of a command's actions; no condition means Otherwise."""

    app: str = ""
    window_title: str = ""
    actions: tuple[ActionDraft, ...] = ()

    @property
    def unconditional(self) -> bool:
        return not self.app and not self.window_title


@dataclass(frozen=True)
class SlotForm:
    type: str
    label: str
    fields: tuple[FormField, ...]
    to_schema: Callable[[Mapping[str, object]], dict[str, object]]
    from_schema: Callable[[Mapping[str, object]], dict[str, object]]
    describe: Callable[[Mapping[str, object]], str]

    def defaults(self) -> dict[str, object]:
        return {value.name: value.default for value in self.fields}


# ---------------------------------------------------------------------------
# Small conversions


_PLACEHOLDER_RE = re.compile(r"^\{([A-Za-z_][A-Za-z0-9_]*)\}$")


def _text(values: Mapping[str, object], name: str) -> str:
    value = values.get(name, "")
    return "" if value is None else str(value)


def _required(values: Mapping[str, object], name: str, label: str) -> str:
    value = _text(values, name)
    if not value.strip():
        raise FormError(name, f"{label} is required")
    return value


def _integer(values: Mapping[str, object], name: str, label: str) -> int:
    text = _text(values, name).strip()
    try:
        return int(text)
    except ValueError:
        raise FormError(name, f"{label} must be a whole number") from None


def _optional_integer(values: Mapping[str, object], name: str, label: str) -> int | None:
    return None if not _text(values, name).strip() else _integer(values, name, label)


def _count(values: Mapping[str, object], name: str, label: str) -> int | str | None:
    """A whole number, a `{parameter}` reference, or nothing (the default)."""

    text = _text(values, name).strip()
    if not text:
        return None
    if _PLACEHOLDER_RE.fullmatch(text):
        return text
    try:
        return int(text)
    except ValueError:
        raise FormError(
            name, f"{label} must be a whole number or a parameter such as {{n}}"
        ) from None


def _shown(value: object) -> str:
    return "" if value is None else str(value)


def _choice(field_name: str, label: str, options: tuple[str, ...], default: str) -> FormField:
    return FormField(
        field_name, label, "choice", tuple((value, value.replace("_", " ")) for value in options),
        default=default,
    )


def _quoted(text: str, limit: int = 40) -> str:
    shown = text.replace("\n", "↵")
    return repr(shown if len(shown) <= limit else shown[: limit - 1] + "…")


# ---------------------------------------------------------------------------
# Actions


def _key_to(values: Mapping[str, object]) -> object:
    payload: dict[str, object] = {"chord": _required(values, "chord", "Keys").strip()}
    repeat = _count(values, "repeat", "Repeat")
    if repeat is not None:
        payload["repeat"] = repeat
    interval = _optional_integer(values, "interval_ms", "Interval")
    if interval:
        payload["interval_ms"] = interval
    return payload


def _key_from(payload: object) -> dict[str, object]:
    if isinstance(payload, str):
        return {"chord": payload, "repeat": "", "interval_ms": ""}
    data = cast(Mapping[str, object], payload)
    interval = data.get("interval_ms", 0)
    return {
        "chord": _shown(data.get("chord")),
        "repeat": _shown(data.get("repeat")),
        "interval_ms": "" if not interval else _shown(interval),
    }


def _key_describe(values: Mapping[str, object]) -> str:
    text = _text(values, "chord")
    repeat = _text(values, "repeat")
    return f"{text} × {repeat}" if repeat else text


def _plain(name: str) -> tuple[Callable[[Mapping[str, object]], object], Callable[[object], dict[str, object]]]:
    """A verb whose payload is one string field, kept exactly."""

    def to(values: Mapping[str, object]) -> object:
        value = _text(values, name)
        if not value:
            raise FormError(name, "A value is required")
        return value

    def back(payload: object) -> dict[str, object]:
        return {name: _shown(payload)}

    return to, back


def _mapping(
    names: tuple[str, ...],
    convert: Mapping[str, Callable[[Mapping[str, object]], object]] | None = None,
) -> tuple[Callable[[Mapping[str, object]], object], Callable[[object], dict[str, object]]]:
    """A verb whose payload is a mapping of these fields."""

    converters = convert or {}

    def to(values: Mapping[str, object]) -> object:
        return {
            name: converters[name](values) if name in converters else values.get(name)
            for name in names
        }

    def back(payload: object) -> dict[str, object]:
        data = cast(Mapping[str, object], payload)
        return {name: data.get(name) for name in names}

    return to, back


def _empty() -> tuple[Callable[[Mapping[str, object]], object], Callable[[object], dict[str, object]]]:
    return (lambda _values: {}), (lambda _payload: {})


def _enum(name: str) -> tuple[Callable[[Mapping[str, object]], object], Callable[[object], dict[str, object]]]:
    """A verb whose payload is one closed value (`set_mic_state: asleep`)."""

    return (lambda values: _text(values, name)), (lambda payload: {name: _shown(payload)})


def _wheel_to(values: Mapping[str, object]) -> object:
    payload: dict[str, object] = {"direction": _text(values, "direction")}
    notches = _count(values, "notches", "Notches")
    if notches is not None:
        payload["notches"] = notches
    target = _text(values, "pointer_target")
    if target and target != "current":
        payload["pointer_target"] = target
    return payload


def _wheel_from(payload: object) -> dict[str, object]:
    data = cast(Mapping[str, object], payload)
    return {
        "direction": _shown(data.get("direction")),
        "notches": _shown(data.get("notches", "")),
        "pointer_target": _shown(data.get("pointer_target", "current")),
    }


def _mouse_to(values: Mapping[str, object]) -> object:
    payload: dict[str, object] = {"button": _text(values, "button")}
    count = _integer(values, "count", "Clicks")
    if count != 1:
        payload["count"] = count
    return payload


def _mouse_from(payload: object) -> dict[str, object]:
    data = cast(Mapping[str, object], payload)
    return {"button": _shown(data.get("button")), "count": _shown(data.get("count", 1))}


def _modifier_to(values: Mapping[str, object]) -> object:
    return {_text(values, "operation"): _text(values, "modifier")}


def _modifier_from(payload: object) -> dict[str, object]:
    data = cast(Mapping[str, object], payload)
    operation = "hold" if data.get("hold") is not None else "release"
    return {"operation": operation, "modifier": _shown(data.get(operation))}


def style_to(values: Mapping[str, object]) -> dict[str, object]:
    """The identifier style of a formatter or a Type identifier action."""

    style: dict[str, object] = {"case": _text(values, "case")}
    # Default join depends on the case (none for camel/Pascal, a space
    # otherwise), so "default" and an explicit empty join are different.
    if _text(values, "join_mode") == "custom":
        style["join"] = _text(values, "join")
    for name in ("prefix", "suffix"):
        if _text(values, name):
            style[name] = _text(values, name)
    return style


def style_from(data: Mapping[str, object]) -> dict[str, object]:
    join = data.get("join")
    return {
        "case": _shown(data.get("case")),
        "join_mode": "default" if join is None else "custom",
        "join": "" if join is None else str(join),
        "prefix": _shown(data.get("prefix", "")),
        "suffix": _shown(data.get("suffix", "")),
    }


# How each case reads, written in that case.
CASE_LABELS = (
    ("lower", "lower case"),
    ("upper", "UPPER CASE"),
    ("camel", "camelCase"),
    ("pascal", "PascalCase"),
    ("capitalize_first", "Capitalize first"),
    ("title", "Title Case"),
)

STYLE_FIELDS = (
    FormField("case", "Case", "choice", CASE_LABELS, default="lower"),
    FormField(
        "join_mode",
        "Separator",
        "choice",
        (("default", "Default for the case"), ("custom", "Custom")),
        default="default",
    ),
    FormField("join", "Custom separator", "text"),
    FormField("prefix", "Prefix", "text"),
    FormField("suffix", "Suffix", "text"),
)


def _identifier_to(values: Mapping[str, object]) -> object:
    return {"slot": _required(values, "slot", "Parameter"), "style": style_to(values)}


def _identifier_from(payload: object) -> dict[str, object]:
    data = cast(Mapping[str, object], payload)
    return {"slot": _shown(data.get("slot")), **style_from(cast(Mapping[str, object], data.get("style") or {}))}


def _characters_to(values: Mapping[str, object]) -> object:
    return {
        "slot": _required(values, "slot", "Parameter"),
        "apply_persistent_caps": bool(values.get("apply_persistent_caps")),
        "all_caps": bool(values.get("all_caps")),
    }


def _characters_from(payload: object) -> dict[str, object]:
    data = cast(Mapping[str, object], payload)
    return {
        "slot": _shown(data.get("slot")),
        "apply_persistent_caps": bool(data.get("apply_persistent_caps")),
        "all_caps": bool(data.get("all_caps", False)),
    }


def _action(
    verb: str,
    label: str,
    group: str,
    fields: tuple[FormField, ...],
    convert: tuple[Callable[[Mapping[str, object]], object], Callable[[object], dict[str, object]]],
    describe: Callable[[Mapping[str, object]], str] | None = None,
) -> ActionForm:
    def default_describe(values: Mapping[str, object]) -> str:
        parts = [
            _quoted(_text(values, value.name)) if value.kind == "multiline"
            else _text(values, value.name)
            for value in fields
            if value.kind != "check" and _text(values, value.name)
        ]
        return ", ".join(parts)

    return ActionForm(
        verb, label, group, fields, convert[0], convert[1], describe or default_describe
    )


_PARAMETER_DICTATION = frozenset({"dictation"})
_PARAMETER_DOCUMENT = frozenset({"document_text"})

ACTION_FORMS: Mapping[str, ActionForm] = MappingProxyType({
    form.verb: form
    for form in (
        _action(
            "key", "Press keys", "Keyboard",
            (
                FormField("chord", "Keys", "chord", default=""),
                FormField("repeat", "Repeat", "count"),
                FormField("interval_ms", "Interval (ms)", "integer"),
            ),
            (_key_to, _key_from), _key_describe,
        ),
        _action(
            "keys", "Key sequence", "Keyboard",
            (FormField("sequence", "Sequence", "keys"),), _plain("sequence"),
        ),
        _action(
            "modifier", "Hold or release a modifier", "Keyboard",
            (
                FormField(
                    "operation", "Operation", "choice",
                    (("hold", "Hold"), ("release", "Release")), default="hold",
                ),
                _choice("modifier", "Modifier", ("ctrl", "shift", "alt", "win"), "shift"),
            ),
            (_modifier_to, _modifier_from),
        ),
        _action(
            "text", "Type text", "Text",
            (FormField("text", "Text", "multiline"),), _plain("text"),
        ),
        _action(
            "snippet", "Insert snippet", "Text",
            (FormField("template", "Template ($0 marks the cursor)", "multiline"),),
            _plain("template"),
        ),
        _action(
            "insert_dictation", "Type dictation", "Text",
            (FormField("slot", "Parameter", "parameter", slot_types=_PARAMETER_DICTATION),),
            _plain("slot"),
        ),
        _action(
            "insert_identifier", "Type identifier", "Text",
            (
                FormField("slot", "Parameter", "parameter", slot_types=_PARAMETER_DICTATION),
                *STYLE_FIELDS,
            ),
            (_identifier_to, _identifier_from),
        ),
        _action(
            "insert_characters", "Type spelled characters", "Text",
            (
                FormField(
                    "slot", "Parameter", "parameter",
                    slot_types=frozenset({"character_sequence"}),
                ),
                FormField(
                    "apply_persistent_caps", "Follow caps lock state", "check", default=True
                ),
                FormField("all_caps", "All capitals", "check", default=False),
            ),
            (_characters_to, _characters_from),
        ),
        _action(
            "emit_token", "Type token", "Text",
            (
                _choice("kind", "Kind", ("operator", "punctuation", "literal"), "literal"),
                FormField("value", "Value", "text"),
            ),
            _mapping(("kind", "value")),
        ),
        _action(
            "pause", "Wait", "Timing",
            (FormField("ms", "Milliseconds", "integer", default="100"),),
            (
                lambda values: {"ms": _integer(values, "ms", "Milliseconds")},
                lambda payload: {"ms": _shown(cast(Mapping[str, object], payload).get("ms"))},
            ),
            lambda values: f"{_text(values, 'ms')} ms",
        ),
        _action(
            "mouse", "Mouse click", "Mouse",
            (
                _choice("button", "Button", ("left", "right", "middle"), "left"),
                FormField(
                    "count", "Clicks", "choice", (("1", "Single"), ("2", "Double")), default="1"
                ),
            ),
            (_mouse_to, _mouse_from),
        ),
        _action(
            "wheel", "Scroll", "Mouse",
            (
                _choice("direction", "Direction", ("up", "down"), "down"),
                FormField("notches", "Notches", "count"),
                _choice(
                    "pointer_target", "Where", ("current", "active_window_center"), "current"
                ),
            ),
            (_wheel_to, _wheel_from),
        ),
        _action(
            "set_mic_state", "Microphone", "Voice Muffin",
            (_choice("state", "Microphone", ("awake", "asleep"), "asleep"),), _enum("state"),
        ),
        _action(
            "set_show_mode", "Show mode", "Voice Muffin",
            (_choice("mode", "Show", ("off", "transient", "sticky"), "transient"),),
            _enum("mode"),
        ),
        _action(
            "set_grid_mode", "Grid mode", "Voice Muffin",
            (_choice("mode", "Grid", ("off", "transient", "sticky", "toggle"), "toggle"),),
            _enum("mode"),
        ),
        _action(
            "remember_application", "Remember application", "Windows", (), _empty(),
            lambda _values: "",
        ),
        _action(
            "activate_window", "Switch to window", "Windows",
            (FormField("slot", "Parameter", "parameter", slot_types=frozenset({"open_window"})),),
            _plain("slot"),
        ),
        _action(
            "set_window_state", "Window size", "Windows",
            (_choice("state", "Window", ("maximize", "minimize", "restore"), "maximize"),),
            _enum("state"),
        ),
        _action(
            "select_text_range", "Select text", "Document",
            (FormField("slot", "Parameter", "parameter", slot_types=_PARAMETER_DOCUMENT),),
            _plain("slot"),
        ),
        _action(
            "move_caret_to_text", "Move cursor to text", "Document",
            (
                FormField("target", "Parameter", "parameter", slot_types=_PARAMETER_DOCUMENT),
                _choice("edge", "Side", ("before", "after"), "before"),
            ),
            _mapping(("target", "edge")),
        ),
        _action(
            "select_last_dictation", "Select last dictation", "Last dictation", (), _empty(),
            lambda _values: "",
        ),
        _action(
            "correct_last_dictation", "Correct last dictation", "Last dictation", (), _empty(),
            lambda _values: "",
        ),
        _action(
            "transform_last_dictation", "Transform last dictation", "Last dictation",
            (
                _choice(
                    "transform", "Transform",
                    ("cap", "upper", "lower", "quote", "snake", "kebab", "camel", "pascal", "title"),
                    "cap",
                ),
            ),
            _mapping(("transform",)),
        ),
        _action(
            "delete_last_dictation", "Delete last dictation", "Last dictation", (), _empty(),
            lambda _values: "",
        ),
    )
})


def action_to_data(action: ActionDraft) -> dict[str, object]:
    """One stored action step, `{verb: payload}`."""

    return {action.verb: action.form.to_payload(action.values)}


def action_from_data(data: Mapping[str, object]) -> ActionDraft:
    if len(data) != 1:
        raise ValueError("an action step names exactly one verb")
    verb, payload = next(iter(data.items()))
    form = ACTION_FORMS.get(verb)
    if form is None:
        raise ValueError(f"unknown action verb: {verb!r}")
    return ActionDraft(verb, form.from_payload(payload))


def new_action(verb: str) -> ActionDraft:
    return ActionDraft(verb, ACTION_FORMS[verb].defaults())


# ---------------------------------------------------------------------------
# Parameters (slots)


def _slot_integer_to(values: Mapping[str, object]) -> dict[str, object]:
    schema: dict[str, object] = {"type": "integer"}
    for name, label in (("min", "Minimum"), ("max", "Maximum"), ("default", "Default")):
        value = _optional_integer(values, name, label)
        if value is not None:
            schema[name] = value
    if not values.get("homophone_repair", True):
        # Repair is on unless switched off, so only "off" is written.
        schema["homophone_repair"] = False
    return schema


def _slot_integer_from(data: Mapping[str, object]) -> dict[str, object]:
    return {
        "min": _shown(data.get("min")),
        "max": _shown(data.get("max")),
        "default": _shown(data.get("default")),
        "homophone_repair": data.get("homophone_repair") is not False,
    }


def _choice_rows(values: Mapping[str, object]) -> tuple[tuple[str, object], ...]:
    rows = values.get("choices") or ()
    return tuple(cast(tuple[tuple[str, object], ...], rows))


def _slot_choice_to(values: Mapping[str, object]) -> dict[str, object]:
    choices: dict[str, object] = {}
    for spoken, value in _choice_rows(values):
        words = " ".join(str(spoken).split())
        if not words:
            raise FormError("choices", "Every choice needs spoken words")
        if words in choices:
            raise FormError("choices", f"The choice {words!r} is listed twice")
        # Values keep their stored type until edited; edited values are text.
        choices[words] = value
    if not choices:
        raise FormError("choices", "A choice parameter needs at least one choice")
    schema: dict[str, object] = {"type": "choice", "choices": choices}
    if _text(values, "default"):
        schema["default"] = _text(values, "default")
    return schema


def _slot_choice_from(data: Mapping[str, object]) -> dict[str, object]:
    choices = cast(Mapping[str, object], data.get("choices") or {})
    return {
        "choices": tuple(choices.items()),
        "default": _shown(data.get("default")),
    }


def _slot_key_chord_to(values: Mapping[str, object]) -> dict[str, object]:
    schema: dict[str, object] = {"type": "key_chord"}
    keys = [value.strip() for value in cast(tuple[str, ...], values.get("allowed_keys") or ())]
    keys = [value for value in keys if value]
    if keys:
        schema["allowed_keys"] = keys
    modifiers = [
        name for name in ("ctrl", "shift", "alt", "win") if values.get(f"modifier_{name}")
    ]
    # No modifier ticked means every modifier is allowed.
    if modifiers and len(modifiers) < 4:
        schema["allowed_modifiers"] = modifiers
    if values.get("require_modifier"):
        schema["require_modifier"] = True
    return schema


def _slot_key_chord_from(data: Mapping[str, object]) -> dict[str, object]:
    allowed = cast(list[str] | None, data.get("allowed_modifiers"))
    return {
        "allowed_keys": tuple(cast(list[str], data.get("allowed_keys") or ())),
        **{
            f"modifier_{name}": allowed is None or name in allowed
            for name in ("ctrl", "shift", "alt", "win")
        },
        "require_modifier": bool(data.get("require_modifier")),
    }


def _slot_plain(type_name: str) -> tuple[
    Callable[[Mapping[str, object]], dict[str, object]],
    Callable[[Mapping[str, object]], dict[str, object]],
]:
    return (lambda _values: {"type": type_name}), (lambda _data: {})


def _range_describe(values: Mapping[str, object]) -> str:
    low, high, default = (_text(values, name) for name in ("min", "max", "default"))
    parts = []
    if low or high:
        parts.append(f"{low or '…'} to {high or '…'}")
    if default:
        parts.append(f"default {default}")
    return ", ".join(parts) or "any number"


SLOT_FORMS: Mapping[str, SlotForm] = MappingProxyType({
    form.type: form
    for form in (
        SlotForm(
            "integer", "Number",
            (
                FormField("min", "Minimum", "integer"),
                FormField("max", "Maximum", "integer"),
                FormField("default", "Default (makes it optional)", "integer"),
                FormField("homophone_repair", "Accept words that sound like numbers", "check",
                          default=True),
            ),
            _slot_integer_to, _slot_integer_from, _range_describe,
        ),
        SlotForm(
            "choice", "Choice",
            (
                FormField("choices", "Spoken words and values", "list", default=()),
                FormField("default", "Default", "text"),
            ),
            _slot_choice_to, _slot_choice_from,
            lambda values: f"{len(_choice_rows(values))} choices",
        ),
        SlotForm(
            "dictation", "Free dictation (must come last)", (), *_slot_plain("dictation"),
            lambda _values: "the words that follow",
        ),
        SlotForm(
            "key_chord", "Key combination",
            (
                FormField("allowed_keys", "Only these keys (empty: any)", "list", default=()),
                *(
                    FormField(f"modifier_{name}", name.title(), "check", default=True)
                    for name in ("ctrl", "shift", "alt", "win")
                ),
                FormField("require_modifier", "Require a modifier", "check", default=False),
            ),
            _slot_key_chord_to, _slot_key_chord_from,
            lambda values: "a spoken key combination",
        ),
        SlotForm(
            "open_window", "Open window (must come last)", (), *_slot_plain("open_window"),
            lambda _values: "a window by name",
        ),
        SlotForm(
            "document_text", "Text in the document (must come last)", (),
            *_slot_plain("document_text"),
            lambda _values: "text to find",
        ),
        SlotForm(
            "character_sequence", "Spelled characters (must come last)",
            (FormField("max_items", "Most characters (1 to 64)", "integer", default="64"),),
            lambda values: {
                "type": "character_sequence",
                "max_items": _integer(values, "max_items", "Most characters"),
            },
            lambda data: {"max_items": _shown(data.get("max_items"))},
            lambda values: f"up to {_text(values, 'max_items')} characters",
        ),
    )
})


def slot_to_data(slot: SlotDraft) -> dict[str, object]:
    return SLOT_FORMS[slot.type].to_schema(slot.values)


def slot_from_data(name: str, data: Mapping[str, object]) -> SlotDraft:
    type_name = str(data.get("type"))
    form = SLOT_FORMS.get(type_name)
    if form is None:
        raise ValueError(f"unknown parameter type: {type_name!r}")
    return SlotDraft(name, type_name, form.from_schema(data))


def new_slot(name: str, type_name: str) -> SlotDraft:
    return SlotDraft(name, type_name, SLOT_FORMS[type_name].defaults())


# ---------------------------------------------------------------------------
# Whole definitions


ADVANCED_DEFAULTS: Mapping[str, object] = MappingProxyType({
    "priority": "0",
    "risk": "low",
    "listens_when": "awake",
    "window_precondition": True,
    "auto_release": True,
    "sequence_policy": "single_only",
    "requires_followup_observation": False,
})
_FORMATTER_ADVANCED = ("priority", "risk", "listens_when", "window_precondition", "auto_release")


def declaration_definition(declaration: CommandDeclaration) -> dict[str, object]:
    """A built-in's complete definition as a user override would store it.

    Inherited pack defaults are written in only when a phrase or an action uses
    them: the pack injects them into every command, and an invisible unused
    `n` would block turning the command into one that takes no parameters.
    """

    data = schema_to_data(declaration.definition)
    if declaration.kind == "command" and declaration.slot_defaults:
        slots = cast(dict[str, object], data.setdefault("slots", {}))
        used = _used_slot_names(data)
        for name, schema in declaration.slot_defaults.items():
            if name not in slots and name in used:
                slots[name] = schema_to_data(schema)
        if not slots:
            data.pop("slots")
    return data


def schema_to_data(schema: CommandSchema | FormatterSchema | SlotSchema) -> dict[str, object]:
    """A schema object as stored JSON: aliases, no unset optionals."""

    data = cast(dict[str, object], schema.model_dump(by_alias=True, exclude_none=True, mode="json"))
    if isinstance(schema, CommandSchema):
        # Always explicit: some actions require `auto_release: false` written out.
        data["auto_release"] = schema.auto_release
    return json.loads(json.dumps(data))


def _used_slot_names(data: Mapping[str, object]) -> set[str]:
    used = {
        match
        for pattern in cast(list[str], data.get("spoken") or [])
        for match in re.findall(r"<([^<>]+)>", pattern)
    }
    actions = list(cast(list[object], data.get("do") or []))
    for variant in cast(list[Mapping[str, object]], data.get("variants") or []):
        actions.extend(cast(list[object], variant.get("do") or []))
    for value in _strings(actions):
        used.update(re.findall(r"\{([^{}]+)\}", value))
        used.add(value)  # a parameter named directly (insert_dictation: text)
    return used


def _strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [text for item in value.values() for text in _strings(item)]
    if isinstance(value, list | tuple):
        return [text for item in value for text in _strings(item)]
    return []


def definition_to_draft(kind: DeclarationKind, data: Mapping[str, object]) -> dict[str, object]:
    """The editor's fields for a stored definition."""

    fields: dict[str, object] = {
        "kind": kind,
        "spoken": tuple(cast(list[str], data.get("spoken") or [])),
        **{
            name: _advanced_value(name, data.get(name, ADVANCED_DEFAULTS[name]))
            for name in ADVANCED_DEFAULTS
        },
    }
    if kind == "formatter":
        fields.update(style_from(cast(Mapping[str, object], data.get("style") or {})))
        return fields
    when = cast(Mapping[str, str], data.get("when") or {})
    variants = cast(list[Mapping[str, object]], data.get("variants") or [])
    fields.update({
        "slots": tuple(
            slot_from_data(name, cast(Mapping[str, object], value))
            for name, value in cast(Mapping[str, object], data.get("slots") or {}).items()
        ),
        "app": when.get("app", ""),
        "window_title": when.get("window_title", ""),
        "uses_variants": bool(variants),
        "actions": tuple(
            action_from_data(cast(Mapping[str, object], value))
            for value in cast(list[object], data.get("do") or [])
        ),
        "variants": tuple(
            VariantDraft(
                cast(Mapping[str, str], variant.get("when") or {}).get("app", ""),
                cast(Mapping[str, str], variant.get("when") or {}).get("window_title", ""),
                tuple(
                    action_from_data(cast(Mapping[str, object], value))
                    for value in cast(list[object], variant.get("do") or [])
                ),
            )
            for variant in variants
        ),
    })
    return fields


def _advanced_value(name: str, value: object) -> object:
    return str(value) if name == "priority" else value


def new_draft(kind: DeclarationKind) -> dict[str, object]:
    """Fields of a new command (one Type text action) or formatter."""

    if kind == "formatter":
        return definition_to_draft(
            "formatter",
            {"spoken": [], "style": {"case": "lower"}},
        )
    return definition_to_draft("command", {"spoken": [], "do": [{"text": ""}]})


# -- the three kinds of entries the Commands window lists separately -----------------

EntryKind: TypeAlias = Literal["macro", "builtin_action", "formatter"]

# Steps a macro strings together in any order: keys, text, waits, the mouse.
MACRO_VERBS: frozenset[str] = frozenset({
    "key", "keys", "modifier", "text", "snippet", "insert_dictation", "insert_identifier",
    "emit_token", "pause", "mouse", "wheel",
})
# Voice Muffin's own abilities. Each is a command's only step, with settings the
# loader requires, so the editor picks one instead of listing steps.
BUILTIN_ACTION_VERBS: tuple[str, ...] = (
    "set_mic_state", "set_show_mode", "set_grid_mode",
    "set_window_state", "activate_window", "remember_application",
    "select_text_range", "move_caret_to_text", "insert_characters",
    "select_last_dictation", "correct_last_dictation", "transform_last_dictation",
    "delete_last_dictation",
)


@dataclass(frozen=True)
class BuiltinActionRule:
    """What a built-in action fixes on its command: settings, and its one parameter."""

    settings: Mapping[str, object] = field(default_factory=lambda: MappingProxyType({}))
    # (name, type, values) of the parameter the phrases must contain; None: no parameter.
    slot: tuple[str, str, Mapping[str, object]] | None = None
    hint: str = ""


_ALONE = {"sequence_policy": "single_only"}
_NO_WINDOW = {"window_precondition": False}
_TARGETED = {"window_precondition": True, "auto_release": False}
BUILTIN_ACTION_RULES: Mapping[str, BuiltinActionRule] = MappingProxyType({
    "set_mic_state": BuiltinActionRule(_ALONE),
    "set_show_mode": BuiltinActionRule({**_ALONE, **_NO_WINDOW}),
    "set_grid_mode": BuiltinActionRule({**_ALONE, **_NO_WINDOW}),
    "set_window_state": BuiltinActionRule({**_ALONE, **_TARGETED}),
    "activate_window": BuiltinActionRule(
        {**_NO_WINDOW, "auto_release": False},
        ("target", "open_window", {}),
        "Every phrase names the window with <{slot}>, as in switch to <{slot}>.",
    ),
    "remember_application": BuiltinActionRule(
        {**_ALONE, **_NO_WINDOW, "auto_release": False}
    ),
    "select_text_range": BuiltinActionRule(
        _TARGETED, ("target", "document_text", {}),
        "Every phrase ends with the text to find, <{slot}>, as in select <{slot}>.",
    ),
    "move_caret_to_text": BuiltinActionRule(
        _TARGETED, ("target", "document_text", {}),
        "Every phrase ends with the text to find, <{slot}>, as in before <{slot}>.",
    ),
    "insert_characters": BuiltinActionRule(
        {**_ALONE, **_TARGETED}, ("characters", "character_sequence", {"max_items": "64"}),
        "Every phrase ends with the spelled letters, <{slot}>.",
    ),
    "select_last_dictation": BuiltinActionRule({**_ALONE, **_TARGETED}),
    "correct_last_dictation": BuiltinActionRule({**_ALONE, **_TARGETED}),
    "transform_last_dictation": BuiltinActionRule({**_ALONE, **_TARGETED}),
    "delete_last_dictation": BuiltinActionRule({**_ALONE, **_TARGETED}),
})


def entry_kind(kind: DeclarationKind, definition: Mapping[str, object]) -> EntryKind:
    """Which list an entry belongs to: any built-in action step makes it one."""

    if kind == "formatter":
        return "formatter"
    steps = list(cast(list[Mapping[str, object]], definition.get("do") or []))
    for variant in cast(list[Mapping[str, object]], definition.get("variants") or []):
        steps.extend(cast(list[Mapping[str, object]], variant.get("do") or []))
    if any(verb in BUILTIN_ACTION_RULES for step in steps for verb in step):
        return "builtin_action"
    return "macro"


def builtin_action_fields(
    verb: str,
    values: Mapping[str, object] | None = None,
    current_slots: tuple[SlotDraft, ...] = (),
) -> dict[str, object]:
    """The draft fields a built-in action sets: its one action, parameter and settings.

    `values` are the action's own options (None: its defaults). A parameter of
    the right type the command already has is kept, name included (shipped
    commands say <phrase> where a new one says <target>); parameter references
    always name it.
    """

    rule = BUILTIN_ACTION_RULES[verb]
    form = ACTION_FORMS[verb]
    options = {**form.defaults(), **(values or {})}
    slots: tuple[SlotDraft, ...] = ()
    if rule.slot is not None:
        name, type_name, slot_values = rule.slot
        kept = next((value for value in current_slots if value.type == type_name), None)
        slots = (
            (kept,) if kept is not None
            else (SlotDraft(name, type_name, {**SLOT_FORMS[type_name].defaults(), **slot_values}),)
        )
        name = slots[0].name
        for spec in form.fields:
            if spec.kind == "parameter":
                options[spec.name] = name
    settings = dict(rule.settings)
    if verb == "set_mic_state":
        # Waking must be heard while asleep; anything else while listening.
        settings["listens_when"] = "asleep" if options.get("state") == "awake" else "awake"
    return {
        "actions": (ActionDraft(verb, options),),
        "slots": slots,
        "uses_variants": False,
        "variants": (),
        **settings,
    }


def builtin_action_hint(verb: str, slots: tuple[SlotDraft, ...]) -> str:
    """What the phrases of a built-in action must contain, naming its parameter."""

    rule = BUILTIN_ACTION_RULES[verb]
    if rule.slot is None:
        return ""
    name = next((value.name for value in slots if value.type == rule.slot[1]), rule.slot[0])
    return rule.hint.format(slot=name)


def new_entry_draft(entry: EntryKind) -> dict[str, object]:
    """Fields of a new macro (one Type text step), built-in action, or formatter."""

    if entry == "formatter":
        return new_draft("formatter")
    fields = new_draft("command")
    if entry == "builtin_action":
        fields.update(builtin_action_fields(BUILTIN_ACTION_VERBS[0]))
    return fields


def draft_to_definition(fields: Mapping[str, object]) -> tuple[DeclarationKind, dict[str, object]]:
    """The stored definition for the editor's fields; raises FormError naming the field."""

    kind = cast(DeclarationKind, fields.get("kind", "command"))
    spoken = [" ".join(str(value).split()) for value in cast(tuple[str, ...], fields.get("spoken") or ())]
    spoken = [value for value in spoken if value]
    if not spoken:
        raise FormError("spoken", "Add at least one spoken phrase")
    data: dict[str, object] = {"spoken": spoken}
    advanced = ADVANCED_DEFAULTS if kind == "command" else {
        name: ADVANCED_DEFAULTS[name] for name in _FORMATTER_ADVANCED
    }
    for name in advanced:
        value = fields.get(name, ADVANCED_DEFAULTS[name])
        if name == "priority":
            value = _integer(fields, "priority", "Priority")
        # Defaults are left out, except auto_release, which some actions require written.
        if value != _typed_default(name) or name == "auto_release":
            data[name] = value
    if kind == "formatter":
        data["style"] = style_to(fields)
        return kind, data
    slots = cast(tuple[SlotDraft, ...], fields.get("slots") or ())
    names = [slot.name for slot in slots]
    if len(names) != len(set(names)):
        raise FormError("slots", "Two parameters have the same name")
    if slots:
        data["slots"] = {slot.name: _slot_data(slot) for slot in slots}
    when = _when(fields.get("app"), fields.get("window_title"))
    if when:
        data["when"] = when
    if fields.get("uses_variants"):
        variants = cast(tuple[VariantDraft, ...], fields.get("variants") or ())
        if not variants:
            raise FormError("variants", "Add at least one version")
        data["variants"] = [_variant_data(index, value) for index, value in enumerate(variants)]
    else:
        data["do"] = _actions_data("actions", cast(tuple[ActionDraft, ...], fields.get("actions") or ()))
    return kind, data


def _typed_default(name: str) -> object:
    value = ADVANCED_DEFAULTS[name]
    return int(cast(str, value)) if name == "priority" else value


def _slot_data(slot: SlotDraft) -> dict[str, object]:
    try:
        return slot_to_data(slot)
    except FormError as exc:
        raise FormError(f"slots.{slot.name}.{exc.field}", f"Parameter {slot.name}: {exc}") from None


def _actions_data(field_name: str, actions: tuple[ActionDraft, ...]) -> list[dict[str, object]]:
    if not actions:
        raise FormError(field_name, "Add at least one action")
    result = []
    for index, action in enumerate(actions):
        try:
            result.append(action_to_data(action))
        except FormError as exc:
            raise FormError(
                f"{field_name}[{index}].{exc.field}",
                f"Action {index + 1} ({action.form.label}): {exc}",
            ) from None
    return result


def _variant_data(index: int, variant: VariantDraft) -> dict[str, object]:
    data: dict[str, object] = {}
    when = _when(variant.app, variant.window_title)
    if when:
        data["when"] = when
    data["do"] = _actions_data(f"variants[{index}].do", variant.actions)
    return data


def _when(app: object, window_title: object) -> dict[str, str]:
    when: dict[str, str] = {}
    if app and str(app).strip():
        when["app"] = str(app).strip()
    if window_title:
        # Kept as typed: a leading space (" - Google Sheets") is intentional.
        when["window_title"] = str(window_title)
    return when


def draft_field_of(diagnostic_field: str | None) -> str | None:
    """The editor field a definition path such as `do[1].key` belongs to."""

    if diagnostic_field is None:
        return None
    head = re.split(r"[.\[]", diagnostic_field, maxsplit=1)[0]
    return {
        "do": "actions",
        "variants": "variants",
        "spoken": "spoken",
        "slots": "slots",
        "when": "app",
        "style": "case",
    }.get(head, head)


def summarize_actions(fields: Mapping[str, object]) -> str:
    """One line describing what a command does, for search and the list."""

    actions = cast(tuple[ActionDraft, ...], fields.get("actions") or ())
    if fields.get("uses_variants"):
        actions = tuple(
            action
            for variant in cast(tuple[VariantDraft, ...], fields.get("variants") or ())
            for action in variant.actions
        )
    return "; ".join(
        f"{action.form.label}: {action.summary()}" if action.summary() else action.form.label
        for action in actions
    )


__all__ = [
    "ACTION_FORMS",
    "ADVANCED_DEFAULTS",
    "BUILTIN_ACTION_RULES",
    "BUILTIN_ACTION_VERBS",
    "CASE_LABELS",
    "MACRO_VERBS",
    "SLOT_FORMS",
    "STYLE_FIELDS",
    "ActionDraft",
    "ActionForm",
    "BuiltinActionRule",
    "EntryKind",
    "FieldKind",
    "FormError",
    "FormField",
    "SlotDraft",
    "SlotForm",
    "VariantDraft",
    "action_from_data",
    "action_to_data",
    "builtin_action_fields",
    "builtin_action_hint",
    "declaration_definition",
    "definition_to_draft",
    "draft_field_of",
    "draft_to_definition",
    "entry_kind",
    "new_action",
    "new_draft",
    "new_entry_draft",
    "new_slot",
    "schema_to_data",
    "slot_from_data",
    "slot_to_data",
    "style_from",
    "style_to",
    "summarize_actions",
]

