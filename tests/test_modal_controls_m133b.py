# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M133B: modal controls and reserved spelling words follow the effective commands."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from voice_muffin.commands.loader import (
    CommandDeclaration,
    compile_declarations,
    definition_from_data,
    load_command_packs,
    read_pack_tree,
)
from voice_muffin.commands.model import (
    ActivateWindowStep,
    CommandSpec,
    ContextCondition,
    SetGridModeStep,
    SetMicStateStep,
    SetShowModeStep,
    SlotSpec,
)
from voice_muffin.commands.pattern import literal_phrases, trailing_slot_prefixes
from voice_muffin.commands.reserved import reserved_spell_prefix
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.context.model import ContextSnapshot
from voice_muffin.directives.catalog import load_default_directive_catalog
from voice_muffin.recognition.grid import GridCodeParser, resolve_grid_utterance
from voice_muffin.recognition.model import RecognitionCandidate
from voice_muffin.recognition.overlay_controls import (
    microphone_control_phrases,
    mode_control_phrases,
    overlay_control_phrases,
    show_off_phrases,
)
from voice_muffin.recognition.show_numbers import resolve_show_utterance
from voice_muffin.runtime.application_controller import _switch_prefixes

DIRECTIVES = load_default_directive_catalog()


def _spec(spec_id: str, patterns: tuple[str, ...], step: object, **fields: object) -> CommandSpec:
    return CommandSpec(spec_id, patterns, {}, (step,), **fields)  # type: ignore[arg-type]


def test_literal_phrases_expand_options_and_alternatives() -> None:
    assert literal_phrases("[please] (grid | grid on)", {}) == (
        "grid",
        "grid on",
        "please grid",
        "please grid on",
    )
    # A reading that needs a value is skipped, and so is the empty one.
    slots = {"n": SlotSpec("n", "integer")}
    assert literal_phrases("[go] <n>", slots) == ()
    assert literal_phrases("stop [<n>]", slots) == ("stop",)


def test_trailing_slot_prefixes_cover_every_reading() -> None:
    slots = {"target": SlotSpec("target", "open_window")}

    assert trailing_slot_prefixes("[please] (switch | go) to <target>", slots, "target") == (
        "switch to",
        "go to",
        "please switch to",
        "please go to",
    )


def test_mode_controls_are_the_mode_commands_own_phrases() -> None:
    specs = (
        _spec("grid.off", ("(grid | grid) off", "close the grid"), SetGridModeStep("off")),
        _spec("show.off", ("hide numbers",), SetShowModeStep("off")),
        _spec("show.on", ("show",), SetShowModeStep("transient")),
        # Conditional or variant mode commands are not modal controls.
        _spec(
            "grid.code",
            ("grid code",),
            SetGridModeStep("toggle"),
            conditions=(ContextCondition("app", "code"),),
        ),
        _spec("grid.v", ("grid variant",), SetGridModeStep("sticky"), variant_group="grid.v"),
        _spec("mic.sleep", ("(go to | time to) sleep",), SetMicStateStep("asleep")),
    )

    assert mode_control_phrases(specs) == {"grid off", "close the grid", "hide numbers", "show"}
    assert show_off_phrases(specs) == {"hide numbers"}
    assert microphone_control_phrases(specs) == {"go to sleep", "time to sleep"}
    assert overlay_control_phrases(specs) == (
        mode_control_phrases(specs) | microphone_control_phrases(specs)
    )


def test_renamed_and_disabled_controls_change_grid_and_show_resolution() -> None:
    shipped = load_command_packs("config/commands").specs
    renamed = tuple(
        replace(spec, spoken_patterns=("close the grid",)) if spec.id == "grid.mode.off" else spec
        for spec in shipped
        if spec.id != "show.mode.off"  # disabled
    )
    parser = GridCodeParser()

    def grid(text: str) -> str:
        return resolve_grid_utterance(
            parser,
            sticky=True,
            constrained_text=text,
            general_text=None,
            controls=mode_control_phrases(renamed),
        ).disposition

    assert grid("close the grid") == "control"
    assert grid("grid off") != "control"

    def show(text: str) -> str:
        return resolve_show_utterance(
            routing_mode="show_sticky",
            routing_generation=1,
            constrained_text=text,
            target_count=10,
            off_phrases=show_off_phrases(renamed),
        ).disposition

    assert show("show off") != "turn_off"
    assert show_off_phrases(shipped) == {"show off"}


def test_switch_prefixes_follow_an_edited_switch_command() -> None:
    spec = CommandSpec(
        "window.switch_to",
        ("(switch | go) to <target>",),
        {"target": SlotSpec("target", "open_window")},
        (ActivateWindowStep("target"),),
    )

    assert _switch_prefixes("(switch | go) to <target>", spec, "target") == (
        "switch to",
        "go to",
    )


def _resolve_program(resolver: CommandResolver, text: str) -> object:
    snapshot = ContextSnapshot(
        snapshot_id="m133b:endpoint", utterance_id="m133b", environment_generation=1
    )
    candidate = RecognitionCandidate(
        source="general", text=text, tokens=tuple(text.split())
    )
    exact = resolver.resolve(
        text, "m133b", snapshot, program_source="general", source_candidate_id="m133b:c"
    )
    return resolver.resolve_program(candidate, "m133b", snapshot, exact_resolution=exact)


def test_disabled_spelling_commands_free_their_words() -> None:
    shipped = load_command_packs("config/commands").specs
    without_spelling = tuple(
        spec for spec in shipped if spec.id not in {"text.spell", "text.acronym"}
    )

    assert reserved_spell_prefix(("spell", "it"), frozenset()) is None
    kept = CommandResolver(without_spelling, configuration_generation="m133b")
    freed = CommandResolver(
        without_spelling, configuration_generation="m133b", reserved_spell_ids=frozenset()
    )

    assert getattr(_resolve_program(kept, "spell it out"), "reason", None) == "spell_malformed"
    assert getattr(_resolve_program(freed, "spell it out"), "reason", None) != "spell_malformed"
    # A resolver for one microphone state keeps the catalog-wide reserved words.
    assert kept.for_listens_when({"asleep"}).reserved_spell_ids == kept.reserved_spell_ids


def test_a_command_may_not_start_with_reserved_spelling_words() -> None:
    tree = read_pack_tree(Path("config/commands"))
    schema, problems = definition_from_data(
        "command",
        {"spoken": ["[please] spell check"], "do": [{"key": "f7"}]},
        source=Path("commands.json"),
        declared_id="user.spell_check",
    )
    assert schema is not None and not problems
    user = CommandDeclaration("user.spell_check", "command", schema, Path("commands.json"), "general")

    compiled = compile_declarations((*tree.declarations, user), DIRECTIVES)

    (error,) = [value for value in compiled.diagnostics if value.severity == "error"]
    assert error.code == "reserved_prefix"
    assert error.ids == ("user.spell_check", "text.spell")
    assert error.field == "spoken[0]"
    # Once spelling is disabled, the words are free for other commands.
    freed = compile_declarations(
        (*(value for value in tree.declarations if value.id != "text.spell"), user), DIRECTIVES
    )
    assert not freed.has_errors
