# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M133B: typed forms cover every action and parameter, and round-trip faithfully."""

from __future__ import annotations

from pathlib import Path
from typing import get_args

import pytest

from voice_muffin.commands.forms import (
    ACTION_FORMS,
    BUILTIN_ACTION_VERBS,
    SLOT_FORMS,
    ActionDraft,
    FormError,
    SlotDraft,
    VariantDraft,
    action_from_data,
    action_to_data,
    builtin_action_fields,
    declaration_definition,
    definition_to_draft,
    draft_field_of,
    draft_to_definition,
    entry_kind,
    new_action,
    new_draft,
    new_entry_draft,
    slot_from_data,
    slot_to_data,
)
from voice_muffin.commands.loader import (
    ActionSchema,
    CommandDeclaration,
    SlotSchema,
    compile_declarations,
    definition_from_data,
    read_pack_tree,
)
from voice_muffin.commands.user_layer import behaves_like_builtin
from voice_muffin.directives.catalog import load_default_directive_catalog

DIRECTIVES = load_default_directive_catalog()
SHIPPED = read_pack_tree(Path("config/commands")).declarations


def test_every_action_verb_has_a_form() -> None:
    # A new verb in the loader must come with a form, or the editor could not show it.
    assert set(ACTION_FORMS) == set(ActionSchema.model_fields)


def test_every_parameter_type_has_a_form() -> None:
    assert set(SLOT_FORMS) == set(get_args(SlotSchema.model_fields["type"].annotation))


@pytest.mark.parametrize("declaration", SHIPPED, ids=lambda value: value.id)
def test_every_shipped_declaration_round_trips_through_the_forms(declaration) -> None:  # type: ignore[no-untyped-def]
    definition = declaration_definition(declaration)
    kind, back = draft_to_definition(definition_to_draft(declaration.kind, definition))

    assert kind == declaration.kind
    assert behaves_like_builtin(declaration, back, DIRECTIVES, source=Path("commands.json"))


@pytest.mark.parametrize(
    "data",
    [
        {"key": {"chord": "{keys}"}},
        {"key": {"chord": "c-z", "repeat": "{n}", "interval_ms": 20}},
        {"keys": "home, s-down:{n}, del"},
        {"text": "  two spaces\n\tand a tab "},
        {"snippet": "call($0)"},
        {"pause": {"ms": 250}},
        {"mouse": {"button": "right", "count": 2}},
        {"wheel": {"direction": "up", "notches": "{n}", "pointer_target": "active_window_center"}},
        {"modifier": {"release": "ctrl"}},
        {"insert_dictation": "text"},
        {"insert_identifier": {"slot": "text", "style": {"case": "lower", "join": ""}}},
        {"insert_identifier": {"slot": "text", "style": {"case": "camel"}}},
        {"insert_characters": {"slot": "chars", "apply_persistent_caps": True, "all_caps": True}},
        {"emit_token": {"kind": "operator", "value": "=="}},
        {"set_mic_state": "awake"},
        {"set_show_mode": "off"},
        {"set_grid_mode": "toggle"},
        {"remember_application": {}},
        {"activate_window": "target"},
        {"set_window_state": "restore"},
        {"select_text_range": "target"},
        {"move_caret_to_text": {"target": "target", "edge": "after"}},
        {"select_last_dictation": {}},
        {"correct_last_dictation": {}},
        {"transform_last_dictation": {"transform": "snake"}},
        {"delete_last_dictation": {}},
    ],
    ids=lambda value: next(iter(value)),
)
def test_each_action_payload_survives_its_form(data: dict[str, object]) -> None:
    once = action_to_data(action_from_data(data))

    assert action_to_data(action_from_data(once)) == once
    assert ActionSchema.model_validate(once) == ActionSchema.model_validate(data)


def test_new_actions_of_every_verb_have_a_usable_form() -> None:
    for verb, form in ACTION_FORMS.items():
        action = new_action(verb)
        assert action.verb == verb
        assert set(action.values) == {value.name for value in form.fields}


def test_an_explicit_empty_separator_differs_from_the_default() -> None:
    explicit = action_from_data({"insert_identifier": {"slot": "t", "style": {"case": "lower", "join": ""}}})
    default = action_from_data({"insert_identifier": {"slot": "t", "style": {"case": "lower"}}})

    assert action_to_data(explicit)["insert_identifier"] == {
        "slot": "t", "style": {"case": "lower", "join": ""}
    }
    assert action_to_data(default)["insert_identifier"] == {"slot": "t", "style": {"case": "lower"}}


def test_choice_values_keep_their_type_until_edited() -> None:
    slot = slot_from_data("size", {"type": "choice", "choices": {"small": 1, "big": "B"}})

    assert slot_to_data(slot) == {"type": "choice", "choices": {"small": 1, "big": "B"}}
    edited = SlotDraft("size", "choice", {**slot.values, "choices": (("small", "1"), ("big", "B"))})
    assert slot_to_data(edited)["choices"] == {"small": "1", "big": "B"}


def test_form_errors_name_the_draft_field() -> None:
    fields = new_draft("command")
    with pytest.raises(FormError) as missing:
        draft_to_definition(fields)
    assert missing.value.field == "spoken"

    fields = {
        **fields,
        "spoken": ("wait a bit",),
        "actions": (ActionDraft("pause", {"ms": "soon"}),),
    }
    with pytest.raises(FormError) as bad_number:
        draft_to_definition(fields)
    assert bad_number.value.field == "actions[0].ms"
    assert draft_field_of(bad_number.value.field) == "actions"

    fields = {
        **fields,
        "uses_variants": True,
        "variants": (VariantDraft("code", "", ()),),
    }
    with pytest.raises(FormError) as empty_variant:
        draft_to_definition(fields)
    assert empty_variant.value.field == "variants[0].do"


def test_definition_paths_map_to_editor_fields() -> None:
    assert draft_field_of("do[1].key") == "actions"
    assert draft_field_of("variants[0].when") == "variants"
    assert draft_field_of("spoken[2]") == "spoken"
    assert draft_field_of("slots.n.max") == "slots"
    assert draft_field_of("when") == "app"
    assert draft_field_of("sequence_policy") == "sequence_policy"
    assert draft_field_of(None) is None


def test_a_new_formatter_compiles_once_named() -> None:
    fields = {**new_draft("formatter"), "spoken": ("shout <dictation>",), "case": "upper"}

    kind, data = draft_to_definition(fields)

    assert kind == "formatter"
    assert data["style"] == {"case": "upper"}
    assert data["spoken"] == ["shout <dictation>"]


def test_every_verb_belongs_to_macros_or_built_in_actions() -> None:
    from voice_muffin.commands.forms import BUILTIN_ACTION_RULES, BUILTIN_ACTION_VERBS, MACRO_VERBS

    builtin = set(BUILTIN_ACTION_VERBS)
    assert MACRO_VERBS | builtin == set(ACTION_FORMS)
    assert not MACRO_VERBS & builtin
    assert builtin == set(BUILTIN_ACTION_RULES)


@pytest.mark.parametrize(
    "declaration",
    [
        value for value in SHIPPED
        if entry_kind(value.kind, declaration_definition(value)) == "builtin_action"
    ],
    ids=lambda value: value.id,
)
def test_shipped_built_in_actions_already_have_their_settings(declaration) -> None:  # type: ignore[no-untyped-def]
    fields = definition_to_draft(declaration.kind, declaration_definition(declaration))
    (action,) = fields["actions"]

    updates = builtin_action_fields(action.verb, action.values, fields["slots"])

    # Opening one and choosing its own action again changes nothing.
    assert {name: fields[name] for name in updates} == updates


def test_new_built_in_actions_compile() -> None:
    for verb in BUILTIN_ACTION_VERBS:
        fields = {**new_entry_draft("builtin_action"), **builtin_action_fields(verb)}
        slot = next(iter(fields["slots"]), None)  # type: ignore[call-overload]
        phrase = f"do it <{slot.name}>" if slot is not None else "do it"
        fields["spoken"] = (phrase,)
        kind, data = draft_to_definition(fields)
        schema, problems = definition_from_data(
            kind, data, source=Path("commands.json"), declared_id="user.do_it"
        )
        assert schema is not None and not problems, verb
        compiled = compile_declarations(
            (CommandDeclaration("user.do_it", kind, schema, Path("commands.json"), "general"),),
            DIRECTIVES,
        )
        assert not compiled.has_errors, (verb, compiled.diagnostics)
