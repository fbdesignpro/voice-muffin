# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import pytest

from tests.test_command_session_m19 import DeterministicLiveBackend, _one, _run
from tests.test_mixed_programs import config
from tests.test_spell_command import _candidate, _snapshot
from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.model import Chord, CommandSpec, KeyStep, OpText
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.recognition.arbitration import Phase3CandidateArbitrator
from voice_muffin.recognition.grammar import grammar_words_for_specs
from voice_muffin.runtime.events import CommandProgramResolved, PlanExecuted
from voice_muffin.runtime.explanation import ExplanationCollector
from voice_muffin.runtime.explanation_gui import render_gui
from voice_muffin.runtime.live_mixed_text import LiveMixedTextConsumer
from voice_muffin.runtime.session import CommandSession

UPPERCASE_PREFIXES = ("acronym", "spell all caps", "all caps spell")


def _spelling_specs() -> tuple[CommandSpec, ...]:
    loaded = load_command_packs("config/commands")
    assert not loaded.has_errors
    specs = tuple(
        spec for spec in loaded.specs if spec.id in {"text.spell", "text.acronym"}
    )
    assert len(specs) == 2
    return specs


def _session(
    backend: DeterministicLiveBackend | None = None,
) -> tuple[CommandSession, DeterministicLiveBackend]:
    """Exercise live spelling delivery with deterministic effects and context."""
    selected = backend or DeterministicLiveBackend()
    app_config = config()
    return (
        CommandSession(
            app_config,
            _spelling_specs(),
            selected,
            mixed_text_consumer=LiveMixedTextConsumer(app_config, selected.info()),
        ),
        selected,
    )


@pytest.mark.parametrize("prefix", UPPERCASE_PREFIXES)
@pytest.mark.parametrize(
    ("characters", "expected"),
    [
        ("a t r", "ATR"),
        ("alpha tango romeo", "ATR"),
        ("alpha three underscore cap bravo dash x ray", "A3_B-X"),
    ],
)
def test_uppercase_spell_aliases_plan_one_guarded_text_effect(
    prefix: str, characters: str, expected: str,
) -> None:
    resolver = CommandResolver(_spelling_specs(), configuration_generation="acronym")
    phrase = f"{prefix} {characters}"
    snapshot = _snapshot("acronym")
    exact = resolver.resolve(phrase, "acronym", snapshot)
    program = resolver.resolve_program(
        _candidate("general", phrase), "acronym", snapshot, exact_resolution=exact,
    )

    assert exact.matches[0].command_id == "text.acronym"
    assert exact.plan is not None
    assert exact.plan.ops == (OpText(expected),)
    assert exact.plan.guarded_text_intent is not None
    assert exact.plan.guarded_text_intent.purpose == "spell"
    assert exact.plan.guarded_text_intent.modifier_policy == "require_neutral"
    assert program.reason == "exact_single_precedence"
    assert program.reserved_refusal is None


def test_acronym_stays_closed_and_exports_its_own_recognition_words() -> None:
    specs = _spelling_specs()
    acronym = next(spec for spec in specs if spec.id == "text.acronym")
    words = grammar_words_for_specs((acronym,), directive_specs=())

    assert acronym.composition.sequence_policy == "single_only"
    assert acronym.auto_release is False
    assert acronym.window_precondition is True
    assert acronym.slots["characters"].type == "character_sequence"
    assert {"acronym", "spell", "all", "caps", "a", "t", "r"} <= set(words)
    assert {"alpha", "tango", "romeo"} <= set(words)


@pytest.mark.parametrize("prefix", UPPERCASE_PREFIXES)
@pytest.mark.parametrize(
    ("state_phrase", "next_spelling"),
    [
        ("caps off", "atr"),
        ("no caps on cap numeral literal", "atr"),
        ("caps on", "Atr"),
        ("all caps on", "ATR"),
    ],
)
def test_uppercase_spelling_overrides_but_preserves_retained_directives(
    prefix: str, state_phrase: str, next_spelling: str,
) -> None:
    session, backend = _session()
    state_outcome, _ = _run(session, "state", state_phrase)
    assert state_outcome.status == "success"
    # Seed this separately to stay within the four-directive utterance limit.
    boundary_outcome, _ = _run(session, "boundary", "no space")
    assert boundary_outcome.status == "success"
    before = session.state_store.snapshot().voice_muffin.directive_state

    outcome, events = _run(session, "uppercase", f"{prefix} a t r")

    assert outcome.status == "success"
    assert backend.plans[-1].ops == (OpText("ATR"),)
    assert _one(events, PlanExecuted).platform_ops_executed == 1
    assert session.state_store.snapshot().voice_muffin.directive_state == before

    next_outcome, _ = _run(session, "next-spelling", "spell alpha tango romeo")

    assert next_outcome.status == "success"
    assert backend.plans[-1].ops == (OpText(next_spelling),)
    assert session.state_store.snapshot().voice_muffin.directive_state == before
    assert backend.text_calls == 2


@pytest.mark.parametrize("prefix", UPPERCASE_PREFIXES)
@pytest.mark.parametrize(
    ("characters", "detail"),
    [
        ("", "missing_characters"),
        ("cap", "dangling_modifier"),
        ("cap cap alpha", "repeated_modifier"),
        ("alpha mystery", "unknown_item"),
        ("[unk]", "unknown_token"),
        (" ".join(["alpha"] * 65), "item_bound"),
    ],
)
def test_malformed_uppercase_aliases_refuse_the_whole_utterance(
    prefix: str, characters: str, detail: str,
) -> None:
    resolver = CommandResolver(_spelling_specs(), configuration_generation="acronym")
    phrase = f"{prefix} {characters}".strip()
    snapshot = _snapshot("bad-acronym")
    exact = resolver.resolve(phrase, "bad-acronym", snapshot)
    program = resolver.resolve_program(
        _candidate("general", phrase), "bad-acronym", snapshot, exact_resolution=exact,
    )

    assert exact.plan is None
    assert program.program is None
    assert program.reason == "spell_malformed"
    assert program.terminal_control_refusal
    assert program.reserved_refusal is not None
    assert program.reserved_refusal.command_id == "text.acronym"
    assert program.reserved_refusal.detail_code == detail
    assert program.reserved_refusal.token_count == len(characters.split())


@pytest.mark.parametrize("prefix", UPPERCASE_PREFIXES)
def test_unplannable_uppercase_alias_reports_planning_failure(prefix: str) -> None:
    resolver = CommandResolver(_spelling_specs(), configuration_generation="acronym")
    phrase = f"{prefix} a t r"
    exact = resolver.resolve(phrase, "unplanned", None)
    program = resolver.resolve_program(
        _candidate("general", phrase), "unplanned", _snapshot("unplanned"),
        exact_resolution=exact,
    )

    assert exact.matches
    assert exact.plan is None
    assert program.reserved_refusal is not None
    assert program.reserved_refusal.command_id == "text.acronym"
    assert program.reserved_refusal.detail_code == "plan_unavailable"
    assert program.reserved_refusal.token_count == 3
    assert program.reserved_refusal.output_count == 3


@pytest.mark.parametrize(
    ("malformed", "valid", "expected"),
    [
        ("spell all kappa alpha", "spell all caps alpha", "A"),
        ("acronym mystery", "spell alpha", "a"),
        ("acronym mystery", "all caps spell alpha", "A"),
    ],
)
def test_valid_spelling_supersedes_a_malformed_alias_from_the_other_source(
    malformed: str, valid: str, expected: str,
) -> None:
    resolver = CommandResolver(_spelling_specs(), configuration_generation="acronym")
    result = Phase3CandidateArbitrator().resolve(
        (_candidate("general", malformed), _candidate("command_bias", valid)),
        resolver, "cross-source", _snapshot("cross-source"),
    )

    assert result.status == "selected"
    assert result.selected_source == "command_bias"
    assert result.selected is not None
    assert result.selected.plan is not None
    assert result.selected.plan.ops == (OpText(expected),)


def test_acronym_repairs_see_when_the_other_source_mishears_i_as_eye() -> None:
    resolver = CommandResolver(_spelling_specs(), configuration_generation="acronym")
    result = Phase3CandidateArbitrator().resolve(
        (
            _candidate("general", "acronym see i"),
            _candidate("command_bias", "acronym c eye"),
        ),
        resolver,
        "see-repair",
        _snapshot("see-repair"),
    )

    assert result.status == "selected"
    assert result.selected_source == "general"
    assert result.selected is not None
    assert result.selected.plan is not None
    assert result.selected.plan.ops == (OpText("CI"),)


def test_malformed_acronym_still_outranks_an_unrelated_control() -> None:
    up = CommandSpec(
        id="navigation.up", spoken_patterns=("up",), slots={},
        steps=(KeyStep(Chord(key="up")),), auto_release=False,
    )
    resolver = CommandResolver((*_spelling_specs(), up), configuration_generation="acronym")
    result = Phase3CandidateArbitrator().resolve(
        (_candidate("general", "acronym mystery"), _candidate("command_bias", "up")),
        resolver, "unrelated", _snapshot("unrelated"),
    )

    assert result.status == "program_rejected"
    assert result.reason == "spell_malformed"


def test_acronym_keeps_the_neutral_modifier_precondition() -> None:
    backend = DeterministicLiveBackend()
    backend._held_modifiers.add("ctrl")
    session, _ = _session(backend)

    outcome, _ = _run(session, "held", "acronym a t r")

    assert outcome.status == "precondition_failed"
    assert outcome.details.startswith("modifiers_not_neutral; held=ctrl; ")
    assert backend.text_calls == 0
    assert backend.ops == []
    assert backend._held_modifiers == {"ctrl"}


def test_malformed_acronym_names_the_command_in_gui_diagnostics() -> None:
    session, backend = _session()
    outcome, events = _run(session, "bad-acronym", "acronym cap")
    resolved = _one(events, CommandProgramResolved)

    assert outcome.status == "rejected"
    assert resolved.reserved_refusal_command_id == "text.acronym"
    assert resolved.reserved_refusal_detail_code == "dangling_modifier"
    assert backend.text_calls == 0

    collector = ExplanationCollector(retention_count=1)
    collector.start()
    try:
        assert all(collector.submit(event) for event in events)
        assert collector.flush(timeout=1)
        explanation = collector.get("bad-acronym")
        assert explanation is not None
        rendered = render_gui(explanation.to_gui())
        assert 'Command rejected: Acronym — "cap" was not followed by a character' in rendered
        assert "routing.spell.detail_code=dangling_modifier" in rendered
    finally:
        assert collector.shutdown(timeout=1)
