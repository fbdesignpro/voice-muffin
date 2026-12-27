# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from voice_muffin.commands.model import (
    ActivateWindowStep,
    Chord,
    CommandSpec,
    KeyStep,
    SlotSpec,
    TextStep,
)
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.context.model import (
    CapabilityReport,
    ContextSnapshot,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.recognition.arbitration import Phase3CandidateArbitrator
from voice_muffin.recognition.model import RecognitionCandidate
from voice_muffin.recognition.window_vocabulary import (
    PreparedBiasVocabulary,
    window_vocabulary_input,
)


def test_equivalent_closed_plans_deduplicate_and_bias_wins_without_confidence() -> None:
    resolver = CommandResolver((closed_spec("up", "up"),))
    result = Phase3CandidateArbitrator().resolve(
        (
            candidate("general", "up", confidence=0.99),
            candidate("command_bias", "up", confidence=0.01),
        ),
        resolver,
        "u",
        ContextSnapshot(),
    )

    assert result.status == "selected"
    assert result.selected_source == "command_bias"
    assert result.deduplicated
    assert result.reason == "equivalent_plans_deduplicated"


def test_closed_bias_unmatched_falls_back_to_general() -> None:
    resolver = CommandResolver((closed_spec("up", "up"),))
    result = Phase3CandidateArbitrator().resolve(
        (candidate("general", "up"), candidate("command_bias", "nonsense")),
        resolver,
        "u",
        ContextSnapshot(),
    )

    assert result.status == "selected"
    assert result.selected_source == "general"
    assert result.reason == "general_closed_fallback"


def test_incompatible_actionable_command_families_fail_closed() -> None:
    snapshot = window_snapshot("notepad", "terminal")
    resolver = CommandResolver(
        (closed_spec("up", "up"), window_spec()),
        capabilities=snapshot.capabilities,
    )
    result = Phase3CandidateArbitrator().resolve(
        (
            candidate("general", "switch to notepad"),
            candidate("command_bias", "up"),
        ),
        resolver,
        "u",
        snapshot,
    )

    assert result.status == "recognition_ambiguous"
    assert result.selected is None


def test_stale_bias_window_candidate_is_scoped_and_general_falls_back() -> None:
    snapshot = window_snapshot("notepad", "calculator")
    resolver = CommandResolver(
        (window_spec(),),
        capabilities=snapshot.capabilities,
    )
    vocabulary = prepared(("notepad",), version=4)
    result = Phase3CandidateArbitrator().resolve(
        (
            candidate("general", "switch to notepad"),
            candidate(
                "command_bias",
                "switch to notepad",
                bias_version=4,
            ),
        ),
        resolver,
        "u",
        snapshot,
        bias_vocabulary=vocabulary,
        endpoint_source_candidate_words=("calculator", "notepad"),
    )

    assert result.status == "selected"
    assert result.selected_source == "general"
    assert any(
        value.ineligible_reason == "recognition_context_stale"
        for value in result.evaluations
    )


def test_stale_bias_without_general_fallback_rejects() -> None:
    snapshot = window_snapshot("notepad", "calculator")
    resolver = CommandResolver(
        (window_spec(),),
        capabilities=snapshot.capabilities,
    )
    result = Phase3CandidateArbitrator().resolve(
        (candidate("command_bias", "switch to notepad", bias_version=2),),
        resolver,
        "u",
        snapshot,
        bias_vocabulary=prepared(("notepad",), version=2),
        endpoint_source_candidate_words=("calculator", "notepad"),
    )

    assert result.status == "recognition_context_stale"
    assert result.selected is None


def test_resolved_bias_window_supersedes_general_missing_target_refusal() -> None:
    snapshot = window_snapshot("dev")
    resolver = CommandResolver(
        (window_spec(),),
        capabilities=snapshot.capabilities,
    )
    result = Phase3CandidateArbitrator().resolve(
        (
            candidate("general", "switch to death"),
            candidate("command_bias", "switch to dev", bias_version=1),
        ),
        resolver,
        "u",
        snapshot,
        bias_vocabulary=prepared(("dev",), version=1),
        endpoint_source_candidate_words=("dev",),
    )

    assert result.status == "selected"
    assert result.reason == "command_bias_open_window_preferred"
    assert result.selected_source == "command_bias"
    assert result.selected is not None
    assert result.selected.candidate.text == "switch to dev"
    assert result.selected.plan is not None
    general = next(
        value for value in result.evaluations if value.candidate.source == "general"
    )
    assert general.resolution.rejection_reason == "window_not_found"
    assert general.terminal_control_refusal


def test_missing_window_refusal_still_outranks_unrelated_window_command() -> None:
    snapshot = window_snapshot("dev")
    unrelated = CommandSpec(
        id="window.show",
        spoken_patterns=("show <target>",),
        slots={"target": SlotSpec("target", "open_window")},
        steps=(ActivateWindowStep("target"),),
        auto_release=False,
    )
    resolver = CommandResolver(
        (window_spec(), unrelated),
        capabilities=snapshot.capabilities,
    )
    result = Phase3CandidateArbitrator().resolve(
        (
            candidate("general", "switch to death"),
            candidate("command_bias", "show dev", bias_version=1),
        ),
        resolver,
        "u",
        snapshot,
        bias_vocabulary=prepared(("dev",), version=1),
        endpoint_source_candidate_words=("dev",),
    )

    assert result.status == "program_rejected"
    assert result.reason == "exact_single_precedence"
    assert result.selected_source == "general"
    assert result.selected is not None
    assert result.selected.terminal_control_refusal


def test_generated_term_change_stales_only_bias_and_general_uses_fresh_mapping() -> None:
    old_snapshot = window_snapshot("build7")
    fresh_snapshot = window_snapshot("build8")
    resolver = CommandResolver(
        (window_spec(),),
        capabilities=fresh_snapshot.capabilities,
    )
    old_words = window_vocabulary_input(
        old_snapshot.windows,
        captured_at_ns=1,
    ).source_candidate_words
    fresh_words = window_vocabulary_input(
        fresh_snapshot.windows,
        captured_at_ns=2,
    ).source_candidate_words
    vocabulary = prepared(old_words, version=4)

    result = Phase3CandidateArbitrator().resolve(
        (
            candidate("general", "switch to build eight"),
            candidate(
                "command_bias",
                "switch to build eight",
                bias_version=4,
            ),
        ),
        resolver,
        "u",
        fresh_snapshot,
        bias_vocabulary=vocabulary,
        endpoint_source_candidate_words=fresh_words,
    )

    assert result.status == "selected"
    assert result.selected_source == "general"
    bias = next(
        value for value in result.evaluations if value.candidate.source == "command_bias"
    )
    assert bias.ineligible_reason == "recognition_context_stale"


def test_general_free_text_stays_primary_over_bias_quality_trigger() -> None:
    resolver = CommandResolver((free_text_spec(),))
    result = Phase3CandidateArbitrator().resolve(
        (
            candidate("command_bias", "say [unk]", contains_unknown=True),
            candidate("general", "say hello world"),
        ),
        resolver,
        "u",
        ContextSnapshot(),
    )

    assert result.status == "selected"
    assert result.selected_source == "general"
    bias = next(value for value in result.evaluations if value.candidate.source == "command_bias")
    assert bias.eligible
    assert bias.ineligible_reason is None
    assert bias.quality_payload_required


def test_bias_open_tail_with_content_is_a_quality_required_fallback() -> None:
    resolver = CommandResolver((free_text_spec(),))

    result = Phase3CandidateArbitrator().resolve(
        (candidate("command_bias", "say [unk]", contains_unknown=True),),
        resolver,
        "u",
        ContextSnapshot(),
    )

    assert result.status == "selected"
    assert result.selected_source == "command_bias"
    assert result.reason == "command_bias_free_text_quality_required"
    assert result.selected is not None
    assert result.selected.quality_payload_required
    assert result.selected.plan is None
    assert result.selected.program is not None
    assert result.selected.classified_program is not None
    assert result.selected.classified_program.payload is not None
    assert result.selected.classified_program.payload.fallback_text == "[unk]"


def test_general_directive_payload_stays_primary_over_bias_trigger() -> None:
    result = Phase3CandidateArbitrator().resolve(
        (
            candidate("command_bias", "all caps on [unk]", contains_unknown=True),
            candidate("general", "all caps on quality words"),
        ),
        CommandResolver(()),
        "u",
        ContextSnapshot(),
    )

    assert result.status == "selected"
    assert result.selected_source == "general"
    bias = next(
        value
        for value in result.evaluations
        if value.candidate.source == "command_bias"
    )
    assert bias.eligible
    assert bias.quality_payload_required
    assert bias.classified_program is not None
    assert bias.classified_program.payload is not None
    assert bias.classified_program.payload.text_policy == "quality_required"


def test_repaired_general_and_exact_bias_directives_deduplicate() -> None:
    result = Phase3CandidateArbitrator().resolve(
        (
            candidate("general", "all caps on know caps off"),
            candidate("command_bias", "all caps on no caps off"),
        ),
        CommandResolver(()),
        "u",
        ContextSnapshot(),
    )

    assert result.status == "selected"
    assert result.selected_source == "command_bias"
    assert result.reason == "equivalent_programs_deduplicated"
    assert result.deduplicated
    programs = tuple(
        evaluation.program
        for evaluation in result.evaluations
    )
    assert all(program is not None for program in programs)
    assert (
        programs[0].equivalence_key()  # type: ignore[union-attr]
        == programs[1].equivalence_key()  # type: ignore[union-attr]
    )
    general_program = programs[0]
    bias_program = programs[1]
    assert general_program is not None
    assert bias_program is not None
    assert [step.directive_id for step in general_program.directives] == [
        "all_caps_on",
        "caps_off",
    ]
    assert general_program.directives[1].repairs
    assert not any(step.repairs for step in bias_program.directives)


def test_identical_command_plus_context_homophones_converge() -> None:
    result = Phase3CandidateArbitrator().resolve(
        (
            candidate("general", "all caps on know caps off"),
            candidate("command_bias", "all caps on know caps off"),
        ),
        CommandResolver(()),
        "u",
        ContextSnapshot(),
    )

    assert result.status == "selected"
    assert result.selected_source == "command_bias"
    assert result.reason == "equivalent_programs_deduplicated"
    assert result.deduplicated
    for evaluation in result.evaluations:
        assert evaluation.program is not None
        assert evaluation.program.directives[1].repairs[0].observed_tokens == (
            "know",
        )


def test_general_plain_payload_allows_bias_directive_quality_trigger() -> None:
    result = Phase3CandidateArbitrator().resolve(
        (
            candidate("general", "ordinary unmatched words"),
            candidate("command_bias", "all caps on [unk]", contains_unknown=True),
        ),
        CommandResolver(()),
        "u",
        ContextSnapshot(),
    )

    assert result.status == "selected"
    assert result.selected_source == "command_bias"
    assert result.reason == "command_bias_directive_payload_quality_required"
    assert result.selected is not None
    assert result.selected.quality_payload_required
    assert result.selected.program is not None
    assert result.selected.program.payload is not None
    assert result.selected.program.payload.owner == "directive_prefix"


def test_general_plain_payload_wins_when_bias_has_only_partial_control_text() -> None:
    resolver = CommandResolver((closed_spec("up", "up"),))

    result = Phase3CandidateArbitrator().resolve(
        (
            candidate("general", "ordinary unmatched words"),
            candidate("command_bias", "up nonsense"),
        ),
        resolver,
        "u",
        ContextSnapshot(),
    )

    assert result.status == "selected"
    assert result.selected_source == "general"
    assert result.selected is not None
    assert result.selected.program is not None
    assert result.selected.program.form == "plain_payload"


def test_command_bias_plain_text_is_never_actionable() -> None:
    result = Phase3CandidateArbitrator().resolve(
        (candidate("command_bias", "ordinary unmatched words"),),
        CommandResolver(()),
        "u",
        ContextSnapshot(),
    )

    assert result.status == "no_action"
    assert result.selected is not None
    assert result.selected.eligible
    assert result.selected.classified_program is None
    assert result.selected.program is None


def test_complete_control_wins_over_general_plain_payload() -> None:
    result = Phase3CandidateArbitrator().resolve(
        (
            candidate("general", "ordinary unmatched words"),
            candidate("command_bias", "up"),
        ),
        CommandResolver((closed_spec("up", "up"),)),
        "u",
        ContextSnapshot(),
    )

    assert result.status == "selected"
    assert result.selected_source == "command_bias"
    assert result.selected is not None
    assert result.selected.actionable_control


def test_complete_ineligible_control_refusal_blocks_other_source_plain_payload() -> None:
    unavailable = CommandSpec(
        id="guarded",
        spoken_patterns=("guarded",),
        slots={},
        steps=(KeyStep(Chord(key="g")),),
        active=False,
        inactive_reason="not available",
        auto_release=False,
    )
    result = Phase3CandidateArbitrator().resolve(
        (
            candidate("general", "ordinary unmatched words"),
            candidate("command_bias", "guarded"),
        ),
        CommandResolver((unavailable,)),
        "u",
        ContextSnapshot(),
    )

    assert result.status == "program_rejected"
    assert result.selected_source == "command_bias"
    assert result.selected is not None
    assert result.selected.terminal_control_refusal


def candidate(
    source: str,
    text: str,
    *,
    confidence: float | None = None,
    bias_version: int | None = None,
    contains_unknown: bool = False,
) -> RecognitionCandidate:
    return RecognitionCandidate(
        source=source,  # type: ignore[arg-type]
        text=text,
        tokens=tuple(text.split()),
        confidence=confidence,
        bias_vocabulary_mode=(
            "command_plus_context" if source == "command_bias" else None
        ),
        bias_vocabulary_version=bias_version,
        contains_unknown=contains_unknown,
    )


def closed_spec(command_id: str, spoken: str) -> CommandSpec:
    return CommandSpec(
        id=command_id,
        spoken_patterns=(spoken,),
        slots={},
        steps=(KeyStep(Chord(key="up")),),
        auto_release=False,
    )


def window_spec() -> CommandSpec:
    return CommandSpec(
        id="window.switch",
        spoken_patterns=("switch to <target>",),
        slots={"target": SlotSpec("target", "open_window")},
        steps=(ActivateWindowStep("target"),),
        auto_release=False,
    )


def free_text_spec() -> CommandSpec:
    return CommandSpec(
        id="say",
        spoken_patterns=("say <text>",),
        slots={"text": SlotSpec("text", "dictation")},
        steps=(TextStep("ok"),),
        auto_release=False,
    )


def window_snapshot(*names: str) -> ContextSnapshot:
    windows = tuple(
        WindowInfo(
            WindowRef("fake", str(index)),
            app_name=name,
            title=name,
            is_active=index == len(names) - 1,
            is_visible=True,
            z_order=index,
        )
        for index, name in enumerate(names)
    )
    return ContextSnapshot(
        windows=WindowCatalog(
            active_window=windows[-1].ref,
            windows=windows,
        ),
        capabilities=CapabilityReport(
            can_list_windows=True,
            can_activate_window=True,
        ),
    )


def prepared(words: tuple[str, ...], *, version: int) -> PreparedBiasVocabulary:
    return PreparedBiasVocabulary(
        source_candidate_words=words,
        dynamic_words=words,
        grammar_words=(*words, "switch", "to", "[unk]"),
        version=version,
        prepared_at_ns=1,
        source_window_count=1,
        omitted_oov_count=0,
        truncated_count=0,
    )
