# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace

import pytest

from voice_muffin.commands.characters import DEFAULT_CHARACTER_VOCABULARY
from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.matcher import CommandMatcher
from voice_muffin.commands.model import Chord, CommandSpec, OpKeyTap, OpModifierUp, OpText
from voice_muffin.commands.planner import build_plan
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.context.model import CapabilityReport, ContextSnapshot, FocusContext
from voice_muffin.core.config import SensitiveDebugPolicy
from voice_muffin.recognition.arbitration import CandidateArbitrator
from voice_muffin.recognition.grammar import grammar_word_sources, grammar_words_for_specs
from voice_muffin.recognition.model import RecognitionCandidate, RecognitionSource
from voice_muffin.runtime.events import CommandMatched
from voice_muffin.runtime.session import _privacy_safe_runtime_event

_UTTERANCE = "press-symbols"
_SYMBOL_ALIASES = {
    "at": "@",
    "at sign": "@",
    "hash": "#",
    "pound": "#",
    "hash sign": "#",
    "pound sign": "#",
    "number sign": "#",
    "underscore": "_",
    "dash": "-",
    "hyphen": "-",
    "dot": ".",
    "period": ".",
    "slash": "/",
    "backslash": "\\",
    "back slash": "\\",
    "plus": "+",
    "star": "*",
    "asterisk": "*",
    "colon": ":",
    "semicolon": ";",
    "equals": "=",
}


@pytest.fixture(scope="module")
def shipped_specs() -> tuple[CommandSpec, ...]:
    loaded = load_command_packs("config/commands")
    assert not loaded.has_errors
    assert loaded.diagnostics == ()
    return loaded.specs


@pytest.fixture(scope="module")
def resolver(shipped_specs: tuple[CommandSpec, ...]) -> CommandResolver:
    # Symbol insertion needs no semantic document-text or selection capability.
    return CommandResolver(
        shipped_specs,
        capabilities=CapabilityReport(can_send_keys=True, can_insert_text=True),
    )


def _candidate(source: RecognitionSource, text: str) -> RecognitionCandidate:
    return RecognitionCandidate(
        source=source,
        text=text,
        tokens=tuple(text.split()),
        candidate_id=f"{_UTTERANCE}:{source}:top",
        utterance_id=_UTTERANCE,
        bias_vocabulary_mode="command" if source == "command_bias" else None,
    )


def test_symbol_slot_is_finite_and_agrees_with_existing_spelling(
    shipped_specs: tuple[CommandSpec, ...],
) -> None:
    symbol = next(spec for spec in shipped_specs if spec.id == "key.press_symbol")
    assert symbol.spoken_patterns == ("press <symbol>",)
    assert set(symbol.slots) == {"symbol"}
    slot = symbol.slots["symbol"]
    assert slot.type == "choice"
    assert slot.choices == _SYMBOL_ALIASES
    assert all(len(value) == 1 for value in slot.choices.values())
    assert len(set(slot.choices.values())) == 12
    assert symbol.composition.sequence_policy == "single_only"
    assert symbol.auto_release
    assert symbol.risk == "medium"
    for item in DEFAULT_CHARACTER_VOCABULARY:
        if item.stable_id.startswith("symbol_"):
            for alias in item.spoken_patterns:
                assert slot.choices[alias] == item.output


@pytest.mark.parametrize(("alias", "symbol"), _SYMBOL_ALIASES.items())
@pytest.mark.parametrize("sources", (("general",), ("command_bias",), ("general", "command_bias")))
def test_each_symbol_alias_is_a_closed_literal_command(
    shipped_specs: tuple[CommandSpec, ...],
    resolver: CommandResolver,
    alias: str,
    symbol: str,
    sources: tuple[RecognitionSource, ...],
) -> None:
    text = f"press {alias}"
    matches = CommandMatcher(shipped_specs).match(text)
    assert len(matches) == 1
    assert matches[0].command_id == "key.press_symbol"
    assert matches[0].slot_values == {"symbol": symbol}

    result = CandidateArbitrator().resolve(
        tuple(_candidate(source, text) for source in sources),
        resolver,
        _UTTERANCE,
        ContextSnapshot(),
    )

    assert result.status == "selected"
    assert result.selected_source == ("command_bias" if "command_bias" in sources else "general")
    assert result.deduplicated is (len(sources) == 2)
    if len(sources) == 2:
        assert result.reason == "equivalent_plans_deduplicated"
    selected = result.selected
    assert selected is not None and selected.shape == "closed"
    assert selected.command is not None and selected.command.id == "key.press_symbol"
    assert selected.program is None
    assert not selected.quality_payload_required
    assert selected.plan is not None
    assert selected.plan.ops == (OpModifierUp("shift"), OpModifierUp("ctrl"), OpText(symbol))
    assert selected.plan.guarded_text_intent is None


@pytest.mark.parametrize(
    ("text", "chord"),
    (
        ("press enter", Chord("enter")),
        ("press space", Chord("space")),
        ("press back", Chord("backspace")),
        ("press one", Chord("1")),
        ("press four", Chord("4")),
        ("press 4", Chord("4")),
        ("press for", Chord("4")),
        ("press fore", Chord("4")),
        ("press control for", Chord("4", frozenset({"ctrl"}))),
        ("press control zed", Chord("z", frozenset({"ctrl"}))),
        ("press shift a", Chord("a", frozenset({"shift"}))),
        ("press alt home", Chord("home", frozenset({"alt"}))),
        ("press f five", Chord("f5")),
        ("press alpha", Chord("a")),
        ("press control bravo", Chord("b", frozenset({"ctrl"}))),
        ("press shift x ray", Chord("x", frozenset({"shift"}))),
    ),
)
def test_existing_key_presses_keep_chords_and_held_modifiers(
    resolver: CommandResolver,
    text: str,
    chord: Chord,
) -> None:
    result = CandidateArbitrator().resolve(
        (_candidate("general", text), _candidate("command_bias", text)),
        resolver,
        _UTTERANCE,
        ContextSnapshot(),
    )

    assert result.reason == "equivalent_plans_deduplicated"
    selected = result.selected
    assert selected is not None and selected.shape == "closed"
    assert selected.command is not None and selected.command.id == "key.press"
    assert not selected.command.auto_release
    assert selected.command.composition.sequence_policy == "single_only"
    assert selected.plan is not None and selected.plan.ops == (OpKeyTap(chord),)


@pytest.mark.parametrize("sources", (("general",), ("command_bias",), ("general", "command_bias")))
def test_press_for_recovers_the_four_key_instead_of_dictation(
    resolver: CommandResolver,
    sources: tuple[RecognitionSource, ...],
) -> None:
    result = CandidateArbitrator().resolve(
        tuple(_candidate(source, "press for") for source in sources),
        resolver,
        _UTTERANCE,
        ContextSnapshot(),
    )

    assert result.status == "selected"
    selected = result.selected
    assert selected is not None and selected.shape == "closed"
    assert selected.program is None
    assert selected.plan is not None and selected.plan.ops == (OpKeyTap(Chord("4")),)
    assert selected.candidate.text == "press for"
    assert selected.resolution.matches[0].apply_repairs(selected.candidate.text) == "press four"


def test_press_for_and_press_four_deduplicate_to_the_same_key_press(
    resolver: CommandResolver,
) -> None:
    result = CandidateArbitrator().resolve(
        (_candidate("general", "press four"), _candidate("command_bias", "press for")),
        resolver,
        _UTTERANCE,
        ContextSnapshot(),
    )

    assert result.reason == "equivalent_plans_deduplicated"
    assert result.deduplicated and result.selected_source == "command_bias"
    assert result.selected is not None and result.selected.plan is not None
    assert result.selected.plan.ops == (OpKeyTap(Chord("4")),)


def test_symbol_press_uses_configured_text_modifier_releases(
    shipped_specs: tuple[CommandSpec, ...],
) -> None:
    spec = next(spec for spec in shipped_specs if spec.id == "key.press_symbol")
    match = CommandMatcher(shipped_specs).match("press at sign")[0]
    plan = build_plan(match, spec, _UTTERANCE, auto_release_modifiers=("alt", "win"))

    assert plan.ops == (OpModifierUp("alt"), OpModifierUp("win"), OpText("@"))


@pytest.mark.parametrize(
    "text",
    (
        "press",
        "press at signature",
        "press pound cake",
        "press at sign please",
        "press control pound",
        "press comma",
        "press cap at",
        "press cap alpha",
        "press alpha bravo",
        "press x ray please",
        "press for details",
        "please press for details",
    ),
)
def test_unmatched_press_speech_keeps_existing_plain_payload_routing(
    resolver: CommandResolver,
    text: str,
) -> None:
    result = CandidateArbitrator().resolve(
        (_candidate("general", text), _candidate("command_bias", text)),
        resolver,
        _UTTERANCE,
        ContextSnapshot(),
    )

    assert all(not value.resolution.lexical_match for value in result.evaluations)
    assert result.reason == "general_plain_payload_preferred"
    selected = result.selected
    assert selected is not None and selected.plan is None
    assert selected.program is not None and selected.program.form == "plain_payload"
    assert selected.program.closed_commands == ()
    assert selected.program.payload is not None
    assert selected.program.payload.fallback_text == text


@pytest.mark.parametrize("source", ("general", "command_bias"))
@pytest.mark.parametrize("other_text", ("the press reported it", "select text all back"))
def test_symbol_commands_win_over_plain_text_or_open_tails_from_either_source(
    resolver: CommandResolver,
    source: RecognitionSource,
    other_text: str,
) -> None:
    other_source: RecognitionSource = "command_bias" if source == "general" else "general"
    result = CandidateArbitrator().resolve(
        (_candidate(source, "press pound"), _candidate(other_source, other_text)),
        resolver,
        _UTTERANCE,
        ContextSnapshot(),
    )

    assert result.status == "selected" and result.selected_source == source
    selected = result.selected
    assert selected is not None and selected.shape == "closed"
    assert selected.plan is not None and selected.plan.ops[-1] == OpText("#")
    if other_text.startswith("select"):
        assert result.reason == "closed_over_open_tail_preferred"


def test_different_aliases_deduplicate_the_same_literal_plan(resolver: CommandResolver) -> None:
    result = CandidateArbitrator().resolve(
        (_candidate("general", "press pound"), _candidate("command_bias", "press hash")),
        resolver,
        _UTTERANCE,
        ContextSnapshot(),
    )

    assert result.reason == "equivalent_plans_deduplicated"
    assert result.deduplicated and result.selected_source == "command_bias"


@pytest.mark.parametrize(
    ("general", "bias", "command_id", "op"),
    (
        ("press at sign", "press pound", "key.press_symbol", OpText("#")),
        ("press pound", "press enter", "key.press", OpKeyTap(Chord("enter"))),
        ("press enter", "press pound", "key.press_symbol", OpText("#")),
    ),
)
def test_symbols_keep_existing_bias_preference_between_different_closed_plans(
    resolver: CommandResolver,
    general: str,
    bias: str,
    command_id: str,
    op: OpText | OpKeyTap,
) -> None:
    result = CandidateArbitrator().resolve(
        (_candidate("general", general), _candidate("command_bias", bias)),
        resolver,
        _UTTERANCE,
        ContextSnapshot(),
    )

    assert result.status == "selected" and result.selected_source == "command_bias"
    assert result.reason == "command_bias_closed_preferred" and not result.deduplicated
    selected = result.selected
    assert selected is not None and selected.command is not None
    assert selected.command.id == command_id
    assert selected.plan is not None and selected.plan.ops[-1] == op


@pytest.mark.parametrize("source", ("general", "command_bias"))
def test_symbol_versus_different_closed_chain_remains_ambiguous(
    resolver: CommandResolver,
    source: RecognitionSource,
) -> None:
    other_source: RecognitionSource = "command_bias" if source == "general" else "general"
    result = CandidateArbitrator().resolve(
        (_candidate(source, "press pound"), _candidate(other_source, "select all back")),
        resolver,
        _UTTERANCE,
        ContextSnapshot(),
    )

    assert result.status == "recognition_ambiguous"
    assert result.reason == "incompatible_actionable_programs"
    assert result.selected is None


@pytest.mark.parametrize("source", ("general", "command_bias"))
def test_symbol_candidate_token_mismatch_is_a_terminal_refusal(
    resolver: CommandResolver,
    source: RecognitionSource,
) -> None:
    candidate = _candidate(source, "press pound")
    with pytest.raises(ValueError, match="tokens must exactly partition canonical text"):
        replace(candidate, tokens=("press", "at"))
    # Fault injection also exercises arbitration's defense behind constructor validation.
    object.__setattr__(candidate, "tokens", ("press", "at"))
    result = CandidateArbitrator().resolve((candidate,), resolver, _UTTERANCE, ContextSnapshot())

    assert result.status == "program_rejected"
    assert result.reason == "program_candidate_token_mismatch"
    assert result.selected is not None and result.selected.terminal_control_refusal
    assert result.selected.plan is None and result.selected.program is None


@pytest.mark.parametrize("text", ("press [unk] pound", "press pound [unk]"))
def test_constrained_unknown_cannot_manufacture_a_symbol_command(
    resolver: CommandResolver,
    text: str,
) -> None:
    candidate = replace(_candidate("command_bias", text), contains_unknown=True)
    result = CandidateArbitrator().resolve((candidate,), resolver, _UTTERANCE, ContextSnapshot())

    assert result.status == "no_action"
    assert not any(value.actionable_control for value in result.evaluations)
    assert all(not value.resolution.lexical_match for value in result.evaluations)


@pytest.mark.parametrize("text", ("press pound", "press enter"))
def test_unknown_metadata_keeps_the_existing_exact_closed_command_policy(
    resolver: CommandResolver,
    text: str,
) -> None:
    # Exact closed commands already ignore an unknown flag when every token matches.
    candidate = _candidate("command_bias", text)
    arbitrator = CandidateArbitrator()
    baseline = arbitrator.resolve((candidate,), resolver, _UTTERANCE, ContextSnapshot())
    result = arbitrator.resolve(
        (replace(candidate, contains_unknown=True),),
        resolver,
        _UTTERANCE,
        ContextSnapshot(),
    )

    assert result.status == baseline.status == "selected"
    assert result.selected is not None and baseline.selected is not None
    assert result.selected.plan == baseline.selected.plan


@pytest.mark.parametrize("source", ("general", "command_bias"))
def test_press_and_symbol_words_from_different_sources_are_never_combined(
    resolver: CommandResolver,
    source: RecognitionSource,
) -> None:
    other_source: RecognitionSource = "command_bias" if source == "general" else "general"
    result = CandidateArbitrator().resolve(
        (_candidate(source, "press"), _candidate(other_source, "pound")),
        resolver,
        _UTTERANCE,
        ContextSnapshot(),
    )

    assert result.reason == "general_plain_payload_preferred"
    assert not any(value.actionable_closed_command for value in result.evaluations)


@pytest.mark.parametrize(
    "text",
    ("press at sign press pound", "press pound back", "select all press pound"),
)
def test_symbol_presses_remain_standalone(resolver: CommandResolver, text: str) -> None:
    result = CandidateArbitrator().resolve(
        (_candidate("general", text), _candidate("command_bias", text)),
        resolver,
        _UTTERANCE,
        ContextSnapshot(),
    )

    assert result.status == "program_rejected"
    assert result.reason == "program_step_not_sequence_safe"
    assert result.selected is not None and result.selected.terminal_control_refusal
    assert result.selected.plan is None and result.selected.program is None


def test_symbol_grammar_contains_only_alias_words_and_their_sources(
    shipped_specs: tuple[CommandSpec, ...],
) -> None:
    spec = next(spec for spec in shipped_specs if spec.id == "key.press_symbol")
    words = {word for alias in _SYMBOL_ALIASES for word in alias.split()}

    assert set(grammar_words_for_specs((spec,), directive_specs=())) == words | {"press", "[unk]"}
    assert grammar_word_sources((spec,), directive_specs=()) == {
        "press": ("key.press_symbol",),
        **{word: ("key.press_symbol:symbol",) for word in words},
    }


@pytest.mark.parametrize("allow_text", (False, True))
@pytest.mark.parametrize("is_password", (False, True, None))
def test_symbol_slot_diagnostics_follow_text_policy_not_password_signals(
    shipped_specs: tuple[CommandSpec, ...],
    allow_text: bool,
    is_password: bool | None,
) -> None:
    match = CommandMatcher(shipped_specs).match("press pound")[0]
    event = CommandMatched(_UTTERANCE, match.command_id, match.slot_values, (match,))
    exposed = _privacy_safe_runtime_event(
        event,
        policy=SensitiveDebugPolicy(allow_sensitive_transcript_text=allow_text),
        snapshot=ContextSnapshot(focus=FocusContext(is_password=is_password)),
    )

    expected = "#" if allow_text else ("redacted_text", 1, ("punctuation_or_symbol",))
    assert isinstance(exposed, CommandMatched)
    assert exposed.slot_values == {"symbol": expected}
    assert exposed.ranked_alternatives[0].slot_values == {"symbol": expected}
