# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace

import pytest

from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.matcher import CommandMatcher
from voice_muffin.commands.model import (
    Chord,
    CommandComposition,
    CommandSpec,
    ContextCondition,
    KeyStep,
    OpKeyTap,
    OpText,
    SlotSpec,
    TextStep,
)
from voice_muffin.commands.program import BoundedProgramParser
from voice_muffin.commands.resolver import CommandResolver, ProgramResolution, TextResolution
from voice_muffin.context.model import (
    CapabilityReport,
    ContextSnapshot,
    SelectionContext,
    SurroundingTextContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.recognition.arbitration import CandidateArbitrator
from voice_muffin.recognition.model import RecognitionCandidate, RecognitionSource

_UTTERANCE = "precedence"
_CHAINS = (
    ("select all back", ("core.editing.select_all", "core.editing.backspace")),
    (
        "select all copy cut paste",
        (
            "core.editing.select_all",
            "core.editing.copy",
            "core.editing.cut",
            "core.editing.paste",
        ),
    ),
)


@pytest.fixture(scope="module")
def shipped_specs() -> tuple[CommandSpec, ...]:
    loaded = load_command_packs("config/commands")
    assert not loaded.has_errors
    return loaded.specs


def _snapshot() -> ContextSnapshot:
    active = WindowRef("test", "editor")
    return ContextSnapshot(
        snapshot_id="precedence:endpoint",
        utterance_id=_UTTERANCE,
        environment_generation=1,
        windows=WindowCatalog(
            active_window=active,
            windows=(WindowInfo(active, title="Editor", app_name="test", is_active=True),),
        ),
        selection=SelectionContext(text="", is_collapsed=True),
        surrounding_text=SurroundingTextContext(
            before="alpha all back omega chapter title text field",
            after="",
        ),
    )


def _resolver(
    specs: tuple[CommandSpec, ...],
    *,
    semantic_selection: bool = True,
) -> CommandResolver:
    return CommandResolver(
        specs,
        capabilities=CapabilityReport(
            can_send_keys=True,
            can_select_text_range=semantic_selection,
        ),
    )


def _candidate(
    source: RecognitionSource,
    text: str,
    *,
    contains_unknown: bool = False,
) -> RecognitionCandidate:
    return RecognitionCandidate(
        source=source,
        text=text,
        tokens=tuple(text.split()),
        candidate_id=f"{_UTTERANCE}:{source}:top",
        utterance_id=_UTTERANCE,
        bias_vocabulary_mode="command" if source == "command_bias" else None,
        contains_unknown=contains_unknown,
    )


def _dictation_spec() -> CommandSpec:
    # A real preliminary text plan exercises ownership, not just deferred selection.
    return CommandSpec(
        id="test.copy_text",
        spoken_patterns=("copy <text>",),
        slots={"text": SlotSpec("text", "dictation")},
        steps=(TextStep("{text}"),),
        auto_release=False,
    )


@pytest.mark.parametrize(("text", "command_ids"), _CHAINS)
@pytest.mark.parametrize("source", ("general", "command_bias"))
@pytest.mark.parametrize("allow_quality_payload", (False, True))
@pytest.mark.parametrize("semantic_selection", (False, True))
def test_complete_chain_supersedes_capture_in_both_resolver_modes(
    shipped_specs: tuple[CommandSpec, ...],
    text: str,
    command_ids: tuple[str, ...],
    source: RecognitionSource,
    allow_quality_payload: bool,
    semantic_selection: bool,
) -> None:
    resolver = _resolver(shipped_specs, semantic_selection=semantic_selection)
    candidate = _candidate(source, text)
    snapshot = _snapshot()
    exact = resolver.resolve(
        text,
        _UTTERANCE,
        snapshot,
        defer_document_text=True,
        program_source=source,
        source_candidate_id=candidate.candidate_id,
    )
    result = resolver.resolve_program(
        candidate,
        _UTTERANCE,
        snapshot,
        exact_resolution=exact,
        allow_quality_required_bias_payload=allow_quality_payload,
    )

    assert exact.lexical_match
    assert exact.command is not None and exact.command.id == "edit.select_text"
    assert exact.target_resolution_deferred is semantic_selection
    assert result.supersedes_exact
    assert result.reason == "closed_over_open_tail_preferred"
    assert result.program is not None
    assert result.program.form == "closed_commands"
    assert result.program.payload is None
    assert tuple(step.command_id for step in result.program.closed_commands) == command_ids
    assert result.program.candidate_id == candidate.candidate_id
    assert result.program.endpoint_context_id == snapshot.snapshot_id


@pytest.mark.parametrize(("text", "command_ids"), _CHAINS)
@pytest.mark.parametrize("sources", (("general",), ("command_bias",), ("general", "command_bias")))
@pytest.mark.parametrize("semantic_selection", (False, True))
@pytest.mark.parametrize("allow_quality_payload", (False, True))
def test_production_arbitration_exposes_only_the_winning_chain(
    shipped_specs: tuple[CommandSpec, ...],
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    command_ids: tuple[str, ...],
    sources: tuple[RecognitionSource, ...],
    semantic_selection: bool,
    allow_quality_payload: bool,
) -> None:
    resolver = _resolver(shipped_specs, semantic_selection=semantic_selection)
    resolve_program = resolver.resolve_program

    def resolve_with_payload_policy(
        candidate: RecognitionCandidate,
        utterance_id: str,
        snapshot: ContextSnapshot,
        *,
        exact_resolution: TextResolution | None = None,
        allow_quality_required_bias_payload: bool = True,
    ) -> ProgramResolution:
        # Vary only payload availability; arbitration and parsing remain production code.
        del allow_quality_required_bias_payload
        return resolve_program(
            candidate,
            utterance_id,
            snapshot,
            exact_resolution=exact_resolution,
            allow_quality_required_bias_payload=allow_quality_payload,
        )

    if not allow_quality_payload:
        monkeypatch.setattr(resolver, "resolve_program", resolve_with_payload_policy)
    result = CandidateArbitrator().resolve(
        tuple(_candidate(source, text) for source in sources),
        resolver,
        _UTTERANCE,
        _snapshot(),
    )

    assert result.status == "selected"
    assert result.selected_source == ("command_bias" if "command_bias" in sources else "general")
    assert result.deduplicated is (len(sources) == 2)
    if len(sources) == 2:
        assert result.reason == "equivalent_programs_deduplicated"
    else:
        assert result.reason == "closed_over_open_tail_preferred"
    for evaluation in result.evaluations:
        assert evaluation.resolution.lexical_match
        assert evaluation.resolution.command is not None
        assert evaluation.resolution.command.id == "edit.select_text"
        assert evaluation.program_supersedes_exact
        assert evaluation.shape == "closed"
        assert evaluation.command is None
        assert evaluation.plan is None
        assert not evaluation.quality_payload_required
        assert evaluation.program is not None
        assert tuple(step.command_id for step in evaluation.program.closed_commands) == command_ids


@pytest.mark.parametrize(
    ("text", "payload", "prefix_tokens"),
    (
        ("select chapter title", "chapter title", 1),
        ("select text all back", "all back", 2),
        ("select text text field", "text field", 2),
        ("select text", "text", 1),
        ("select text select all back", "select all back", 2),
        ("select all back please", "all back please", 1),
    ),
)
def test_selection_alias_and_uncovered_tails_remain_standalone(
    shipped_specs: tuple[CommandSpec, ...],
    text: str,
    payload: str,
    prefix_tokens: int,
) -> None:
    result = CandidateArbitrator().resolve(
        (_candidate("general", text), _candidate("command_bias", text)),
        _resolver(shipped_specs),
        _UTTERANCE,
        _snapshot(),
    )

    assert result.status == "selected"
    assert result.selected_source == "general"
    assert result.reason == "general_free_text_preferred"
    selected = result.selected
    assert selected is not None
    assert not selected.program_supersedes_exact
    assert selected.program is not None
    assert selected.program.form == "open_tail_command_payload"
    assert selected.program.closed_commands == ()
    assert selected.program.open_tail_command is not None
    assert selected.program.open_tail_command.command_id == "edit.select_text"
    assert selected.program.open_tail_command.token_span.end == prefix_tokens
    assert selected.program.payload is not None
    assert selected.program.payload.fallback_text == payload


def test_select_all_remains_an_exact_single_command(shipped_specs: tuple[CommandSpec, ...]) -> None:
    result = CandidateArbitrator().resolve(
        (_candidate("general", "select all"), _candidate("command_bias", "select all")),
        _resolver(shipped_specs),
        _UTTERANCE,
        _snapshot(),
    )

    assert result.status == "selected"
    assert result.reason == "equivalent_plans_deduplicated"
    assert result.selected is not None
    assert not result.selected.program_supersedes_exact
    assert result.selected.program is None
    assert result.selected.plan is not None
    assert result.selected.plan.ops[-1] == OpKeyTap(Chord("a", frozenset({"ctrl"})))


@pytest.mark.parametrize("closed_source", ("general", "command_bias"))
@pytest.mark.parametrize("closed_text", ("select all back", "select all"))
@pytest.mark.parametrize("open_text", ("select chapter title", "select text all back"))
@pytest.mark.parametrize("semantic_selection", (False, True))
def test_closed_interpretation_beats_other_source_open_tail(
    shipped_specs: tuple[CommandSpec, ...],
    closed_source: RecognitionSource,
    closed_text: str,
    open_text: str,
    semantic_selection: bool,
) -> None:
    other_source: RecognitionSource = "command_bias" if closed_source == "general" else "general"
    result = CandidateArbitrator().resolve(
        (_candidate(closed_source, closed_text), _candidate(other_source, open_text)),
        _resolver(shipped_specs, semantic_selection=semantic_selection),
        _UTTERANCE,
        _snapshot(),
    )

    assert result.status == "selected"
    assert result.selected_source == closed_source
    assert result.reason == "closed_over_open_tail_preferred"
    assert result.selected is not None and result.selected.actionable_closed_command


def test_different_closed_chains_still_reject(shipped_specs: tuple[CommandSpec, ...]) -> None:
    result = CandidateArbitrator().resolve(
        (
            _candidate("general", "select all copy"),
            _candidate("command_bias", "select all back"),
        ),
        _resolver(shipped_specs),
        _UTTERANCE,
        _snapshot(),
    )

    assert result.status == "recognition_ambiguous"
    assert result.reason == "incompatible_actionable_programs"
    assert result.selected is None


@pytest.mark.parametrize("source", ("general", "command_bias"))
def test_dictation_plan_is_retained_as_evidence_but_never_exposed_for_execution(
    shipped_specs: tuple[CommandSpec, ...],
    source: RecognitionSource,
) -> None:
    result = CandidateArbitrator().resolve(
        (_candidate(source, "copy paste"),),
        _resolver((*shipped_specs, _dictation_spec())),
        _UTTERANCE,
        _snapshot(),
    )

    assert result.status == "selected"
    selected = result.selected
    assert selected is not None
    assert selected.resolution.plan is not None
    assert selected.resolution.plan.ops == (OpText("paste"),)
    assert selected.plan is None
    assert selected.program is not None
    assert [step.command_id for step in selected.program.closed_commands] == [
        "core.editing.copy",
        "core.editing.paste",
    ]


@pytest.mark.parametrize("source", ("general", "command_bias"))
def test_unsafe_chain_cannot_fall_back_to_its_preliminary_dictation_plan(
    shipped_specs: tuple[CommandSpec, ...],
    source: RecognitionSource,
) -> None:
    result = CandidateArbitrator().resolve(
        (_candidate(source, "copy press enter"),),
        _resolver((*shipped_specs, _dictation_spec())),
        _UTTERANCE,
        _snapshot(),
    )

    assert result.status == "program_rejected"
    assert result.reason == "program_step_not_sequence_safe"
    selected = result.selected
    assert selected is not None and selected.terminal_control_refusal
    assert selected.program_supersedes_exact
    assert selected.resolution.plan is not None
    assert selected.plan is None
    assert selected.program is None


def test_invalid_candidate_evidence_is_not_demoted_with_an_open_tail(
    shipped_specs: tuple[CommandSpec, ...],
) -> None:
    malformed = _candidate("general", "copy paste")
    # Simulate corrupt upstream evidence that bypassed the candidate constructor.
    object.__setattr__(malformed, "tokens", ("copy", "cut"))
    result = CandidateArbitrator().resolve(
        (malformed, _candidate("command_bias", "select all back")),
        _resolver((*shipped_specs, _dictation_spec())),
        _UTTERANCE,
        _snapshot(),
    )

    assert result.status == "program_rejected"
    assert result.reason == "program_candidate_token_mismatch"
    assert result.selected is not None
    assert result.selected.resolution.plan is not None
    assert result.selected.plan is None


def test_constrained_unknown_cannot_promote_a_closed_chain(
    shipped_specs: tuple[CommandSpec, ...],
) -> None:
    result = CandidateArbitrator().resolve(
        (_candidate("command_bias", "select all back", contains_unknown=True),),
        _resolver(shipped_specs),
        _UTTERANCE,
        _snapshot(),
    )

    assert result.status == "program_rejected"
    assert result.reason == "program_constrained_unknown"
    assert result.selected is not None and result.selected.program_supersedes_exact
    assert result.selected.program is None


def test_unknowns_confined_to_a_real_open_tail_keep_quality_payload_routing(
    shipped_specs: tuple[CommandSpec, ...],
) -> None:
    result = CandidateArbitrator().resolve(
        (_candidate("command_bias", "select text [unk]", contains_unknown=True),),
        _resolver(shipped_specs),
        _UTTERANCE,
        _snapshot(),
    )

    assert result.status == "selected"
    assert result.reason == "command_bias_free_text_quality_required"
    assert result.selected is not None and result.selected.quality_payload_required
    assert not result.selected.program_supersedes_exact


@pytest.mark.parametrize("failure", ("inactive", "missing_context", "conditions"))
def test_unavailable_capture_does_not_veto_an_independent_chain(
    shipped_specs: tuple[CommandSpec, ...],
    failure: str,
) -> None:
    specs = tuple(
        replace(spec, active=False, inactive_reason="disabled selection")
        if spec.id == "edit.select_text" and failure == "inactive"
        else replace(spec, conditions=(ContextCondition("app", "unrelated-app"),))
        if spec.id == "edit.select_text" and failure == "conditions"
        else spec
        for spec in shipped_specs
    )
    snapshot = ContextSnapshot() if failure == "missing_context" else _snapshot()
    result = CandidateArbitrator().resolve(
        (_candidate("general", "select all back"),),
        _resolver(specs),
        _UTTERANCE,
        snapshot,
    )

    assert result.status == "selected"
    assert result.selected is not None and result.selected.program is not None
    assert len(result.selected.program.closed_commands) == 2


@pytest.mark.parametrize("source", ("general", "command_bias"))
def test_exact_closed_refusal_cannot_be_demoted_with_the_underlying_open_tail(
    shipped_specs: tuple[CommandSpec, ...],
    source: RecognitionSource,
) -> None:
    specs = tuple(
        replace(spec, active=False, inactive_reason="disabled select all")
        if spec.id == "core.editing.select_all"
        else spec
        for spec in shipped_specs
    )
    other_source: RecognitionSource = "command_bias" if source == "general" else "general"
    result = CandidateArbitrator().resolve(
        (_candidate(source, "select all"), _candidate(other_source, "copy paste")),
        _resolver(specs),
        _UTTERANCE,
        _snapshot(),
    )

    assert result.status == "program_rejected"
    assert result.reason == "exact_single_precedence"
    assert result.selected is not None
    assert not result.selected.program_supersedes_exact
    assert result.selected.resolution.rejection_reason == "disabled select all"
    assert result.selected.command is not None
    assert result.selected.command.id == "core.editing.select_all"


def test_reserved_spell_refusal_keeps_ownership_over_a_generic_capture(
    shipped_specs: tuple[CommandSpec, ...],
) -> None:
    spell_capture = replace(
        _dictation_spec(),
        id="test.spell_text",
        spoken_patterns=("spell <text>",),
    )
    result = CandidateArbitrator().resolve(
        (
            _candidate("general", "spell unrecognized"),
            _candidate("command_bias", "select all back"),
        ),
        _resolver((*shipped_specs, spell_capture)),
        _UTTERANCE,
        _snapshot(),
    )

    assert result.status == "program_rejected"
    assert result.reason == "spell_malformed"
    assert result.selected is not None and result.selected.terminal_control_refusal
    assert result.selected.resolution.plan is not None
    assert result.selected.plan is None
    assert result.selected.program_resolution is not None
    assert result.selected.program_resolution.reserved_refusal is not None


def test_closed_prefix_is_never_combined_with_a_standalone_open_tail(
    shipped_specs: tuple[CommandSpec, ...],
) -> None:
    text = "copy select chapter title"
    result = CandidateArbitrator().resolve(
        (_candidate("general", text), _candidate("command_bias", text)),
        _resolver(shipped_specs),
        _UTTERANCE,
        _snapshot(),
    )

    assert result.status == "selected"
    assert result.selected is not None and result.selected.program is not None
    assert result.selected.program.form == "plain_payload"
    assert result.selected.program.closed_commands == ()
    assert result.selected.program.open_tail_command is None
    assert result.selected.program.payload is not None
    assert result.selected.program.payload.fallback_text == text


@pytest.mark.parametrize(
    ("limits", "reason"),
    (
        ({"max_steps": 1}, "program_max_steps_exceeded"),
        ({"max_segmentations": 1}, "program_segmentation_budget_exhausted"),
        ({"max_states": 1}, "program_state_budget_exhausted"),
        ({"max_work": 1}, "program_work_budget_exhausted"),
        ({}, "program_ambiguous"),
    ),
)
def test_closed_parse_failures_remain_refusals_despite_a_valid_dictation_plan(
    shipped_specs: tuple[CommandSpec, ...],
    limits: dict[str, int],
    reason: str,
) -> None:
    combined = CommandSpec(
        id="test.double_copy",
        spoken_patterns=("copy copy",),
        slots={},
        steps=(KeyStep(Chord("x")),),
        composition=CommandComposition("sequence_safe"),
    )
    specs = (*shipped_specs, _dictation_spec(), combined)
    resolver = _resolver(specs)
    # Tight real parser limits exercise every refusal without enormous utterances.
    resolver._program_parser = BoundedProgramParser(CommandMatcher(specs), **limits)
    result = CandidateArbitrator().resolve(
        (_candidate("general", "copy copy paste"),),
        resolver,
        _UTTERANCE,
        _snapshot(),
    )

    assert result.status == "program_rejected"
    assert result.reason == reason
    assert result.selected is not None and result.selected.program_supersedes_exact
    assert result.selected.resolution.plan is not None
    assert result.selected.plan is None
    assert result.selected.program is None
