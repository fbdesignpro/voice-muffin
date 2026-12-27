# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.m18_helpers import GENERATION, render_case
from tests.test_command_session_m14f import process as process_quality
from tests.test_command_session_m19 import (
    DeterministicLiveBackend,
    _process,
    _run,
)
from tests.test_command_session_m23a import SelectingLiveBackend
from tests.test_command_session_m23b import (
    _run_record_command,
    _session,
)
from tests.test_mixed_programs import config
from tests.test_mixed_programs import process as process_general
from voice_muffin.commands.model import (
    OpText,
    ProgramExecutionIdentity,
)
from voice_muffin.context.directive_state import DirectiveState
from voice_muffin.devtools import command_repl
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.directives.catalog import load_default_directive_catalog
from voice_muffin.directives.interpreter import DirectiveStateInterpreter
from voice_muffin.directives.matcher import (
    DirectiveMatcher,
    segment_inline_directives,
)
from voice_muffin.directives.model import (
    DirectiveHomophone,
    DirectiveSpec,
    InlineDirectiveChain,
    PayloadTextSegment,
)
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.recognition.quality import QualityAdapterResult
from voice_muffin.runtime.events import MixedTextConsumed
from voice_muffin.runtime.last_dictation import (
    PhaseBRefusal,
    TransformedTarget,
    VerifiedTarget,
    evaluate_phase_b_transform,
)
from voice_muffin.runtime.mixed_text import RecordingMixedTextConsumer
from voice_muffin.transcription.model import (
    TextInsertionProposal,
    TextRenderFailure,
    TextRenderRequest,
)
from voice_muffin.transcription.renderer import TextRenderer


@pytest.mark.parametrize(
    (
        "spoken",
        "directive_id",
        "lifetime",
        "expected",
        "expected_caps",
        "starts_upper",
    ),
    (
        ("cap", "initial_cap_next", "one_shot", "EBay nASA", "normal", False),
        ("caps on", "initial_caps_on", "persistent", "EBay NASA", "initial", False),
        ("caps off", "caps_off", "persistent", "eBay nASA", "normal", True),
        ("all caps", "all_caps_next", "one_shot", "EBAY nASA", "normal", False),
        ("all caps on", "all_caps_on", "persistent", "EBAY NASA", "upper", False),
        ("all caps off", "caps_off", "persistent", "eBay nASA", "normal", True),
        ("no caps", "no_caps_next", "one_shot", "ebay nASA", "normal", False),
        ("no caps on", "no_caps_on", "persistent", "ebay nasa", "lower", False),
        ("no caps off", "caps_off", "persistent", "eBay nASA", "normal", True),
    ),
)
def test_value_scope_matrix_is_exact_in_leading_and_inline_position(
    spoken: str,
    directive_id: str,
    lifetime: str,
    expected: str,
    expected_caps: str,
    starts_upper: bool,
) -> None:
    catalog = load_default_directive_catalog()
    match = DirectiveMatcher(
        catalog.recognition_specs,
        homophones=catalog.homophones,
    ).match_one(spoken, 0)
    assert match.matched
    assert match.end == len(spoken.split())
    assert match.steps[0].directive_id == directive_id
    assert match.steps[0].axis == "capitalization"
    assert match.steps[0].lifetime == lifetime
    assert match.steps[0].matched_phrase == spoken

    before = _upper_state() if starts_upper else DirectiveState()
    leading = _text_proposal(
        "eBay nASA",
        app="code", insertion_policy_default="exact",
        before_state=before,
        directive_ids=(directive_id,),
    )
    inline = _text_proposal(
        f"{spoken} eBay nASA",
        app="code", insertion_policy_default="exact",
        before_state=before,
    )

    assert leading.rendered_text == expected
    assert inline.rendered_text == expected
    assert leading.successor_state_after_success.caps == expected_caps
    assert inline.successor_state_after_success.caps == expected_caps


@pytest.mark.parametrize(
    "source",
    (
        "nASA report",
        "NASA report",
        "123nASA report",
        "éBay report",
        "25",
    ),
)
def test_cap_that_applies_the_cap_directive_rule_to_each_word_without_shared_code(
    source: str,
) -> None:
    # "cap that" capitalizes every word; each word must match what the
    # one-shot "cap" directive renders for that word alone.
    inline = " ".join(
        _text_proposal(
            word,
            app="code", insertion_policy_default="exact",
            directive_ids=("initial_cap_next",),
        ).rendered_text
        for word in source.split(" ")
    )
    transformed = evaluate_phase_b_transform(
        VerifiedTarget("record", source, 0, len(source)),
        "cap",
    )

    if isinstance(transformed, PhaseBRefusal):
        assert transformed.reason_code == "transform_no_op"
        assert inline == source
    else:
        assert isinstance(transformed, TransformedTarget)
        assert inline == transformed.intrinsic_text


def test_initial_mode_caps_every_word_and_composes_with_repairs_and_sentences() -> None:
    function_words = _text_proposal(
        "the end of it",
        directive_ids=("initial_caps_on",),
    )
    contraction = _text_proposal(
        "i'm here",
        directive_ids=("initial_caps_on",),
    )
    sentences = _text_proposal(
        "hello period world and eBay",
        directive_ids=("initial_caps_on",),
    )

    assert function_words.rendered_text == "The End Of It"
    assert contraction.rendered_text == "I'm Here"
    assert sentences.rendered_text == "Hello. World And EBay"


@pytest.mark.parametrize(
    ("text", "expected"),
    (
        ("how long cap is that", "how long Is that"),
        ("all caps warning no caps ahead", "WARNING ahead"),
        ("caps on chapter one begins", "Chapter One Begins"),
        ("all caps on warning ahead", "WARNING AHEAD"),
        ("voice no space muffin", "voicemuffin"),
        ("chapter numeral twenty five begins", "chapter 25 begins"),
        ("chapter numeral to begins", "chapter 2 begins"),
        ("say literal cap now", "say cap now"),
        ("there is no space left", "there isleft"),
        ("all caps on switch", "SWITCH"),
        ("say literal no space now", "say no space now"),
        ("all caps on report cap summary", "REPORT Summary"),
        ("all caps on warning no caps on ahead", "WARNING ahead"),
    ),
)
def test_inline_examples_render_in_spoken_order(
    text: str,
    expected: str,
) -> None:
    assert _text_proposal(text, app="code", insertion_policy_default="exact").rendered_text == expected


def test_inline_numeral_repair_keeps_its_original_payload_token_index() -> None:
    proposal = _text_proposal("start numeral to finish", app="code", insertion_policy_default="exact")

    assert proposal.rendered_text == "start 2 finish"
    assert len(proposal.number_decisions) == 1
    repair = proposal.number_decisions[0].repairs[0]
    assert repair.token_index == 2
    assert (repair.observed_token, repair.canonical_token) == ("to", "two")


@pytest.mark.parametrize(
    ("text", "expected"),
    (
        ("hello cap comma world", "hello, World"),
        ("hello cap period world", "hello. World"),
        ("open quote cap hello close quote", '"Hello"'),
        ("hello hyphen cap world", "hello-World"),
    ),
)
def test_inline_splits_preserve_spoken_punctuation_edge_joins(
    text: str,
    expected: str,
) -> None:
    assert _text_proposal(text, app="code", insertion_policy_default="exact").rendered_text == expected


def test_inline_no_space_skips_a_naturally_joined_punctuation_boundary() -> None:
    proposal = _text_proposal(
        "hello no space comma cap world",
        app="code", insertion_policy_default="exact",
    )

    assert proposal.rendered_text == "hello,World"
    assert not proposal.successor_state_after_success.suppress_next_boundary
    assert tuple(
        change.kind for change in proposal.implicit_changes
    ).count("segment_join_suppression") == 1


def test_inline_no_space_can_suppress_the_following_outer_right_boundary() -> None:
    proposal = _text_proposal(
        "hello no space comma",
        right_text="world",
        right_edge="contiguous",
    )

    assert proposal.rendered_text == "Hello,"
    assert tuple(
        decision.status for decision in proposal.boundary_decisions
    ) == ("no_change", "suppressed_by_no_space")
    assert proposal.one_shot_slots_to_consume_on_success == frozenset(
        {"next_boundary_spacing"}
    )
    assert not proposal.successor_state_after_success.suppress_next_boundary


def test_distinct_no_space_origins_can_suppress_both_outer_boundaries() -> None:
    proposal = _text_proposal(
        "hello no space comma",
        left_text="left",
        left_edge="contiguous",
        right_text="world",
        right_edge="contiguous",
        directive_ids=("no_space",),
    )

    assert proposal.rendered_text == "hello,"
    assert tuple(
        decision.status for decision in proposal.boundary_decisions
    ) == (
        "suppressed_by_no_space",
        "suppressed_by_no_space",
    )
    assert tuple(
        change.kind for change in proposal.implicit_changes
    ).count("boundary_suppression") == 2
    assert not proposal.successor_state_after_success.suppress_next_boundary


def test_piecewise_sentence_state_uses_the_first_cased_segment() -> None:
    proposal = _text_proposal("25 no caps on HELLO")

    assert proposal.rendered_text == "25 hello"
    assert proposal.successor_state_after_success.caps == "lower"


def test_sentence_casing_expansion_does_not_shift_a_later_one_shot_target() -> None:
    proposal = _text_proposal("ß cap eBay")

    assert proposal.rendered_text == "SS EBay"
    one_shot = tuple(
        transform
        for transform in proposal.applied_transforms
        if (
            transform.transform == "capitalize_token"
            and transform.origin_id == "initial_cap_next"
        )
    )
    assert len(one_shot) == 1
    assert one_shot[0].character_index == 3


def test_segmentation_retains_spans_chains_repairs_and_repeated_axis_order() -> None:
    catalog = load_default_directive_catalog()
    interpreter = DirectiveStateInterpreter(catalog)
    timeline = interpreter.build_timeline(
        payload_text=(
            "alpha all caps on warning know caps on "
            "eBay cap no caps summary"
        ),
        leading=(),
        before=DirectiveState(),
    )

    assert tuple(type(entry) for entry in timeline.entries) == (
        PayloadTextSegment,
        InlineDirectiveChain,
        PayloadTextSegment,
        InlineDirectiveChain,
        PayloadTextSegment,
        InlineDirectiveChain,
        PayloadTextSegment,
    )
    assert tuple(
        tuple(step.directive_id for step in chain.steps)
        for chain in timeline.inline_chains
    ) == (
        ("all_caps_on",),
        ("no_caps_on",),
        ("initial_cap_next", "no_caps_next"),
    )
    repaired = timeline.inline_chains[1].steps[0]
    assert repaired.matched_phrase == "know caps on"
    assert tuple(
        (
            repair.observed_tokens,
            repair.canonical_tokens,
            repair.token_span.start,
        )
        for repair in repaired.repairs
    ) == ((("know",), ("no",), 5),)
    assert tuple(
        (segment.token_span.start, segment.token_span.end)
        for segment in timeline.text_segments
    ) == ((0, 1), (4, 5), (8, 9), (12, 13))

    identity = ProgramExecutionIdentity(
        utterance_id="m23c",
        program_id="m23c:program",
        candidate_id="m23c:candidate",
        program_source="general",
        endpoint_context_id="m23c:endpoint",
        endpoint_generation=23,
    )
    proposal = interpreter.prepare(
        before=DirectiveState(),
        directives=(),
        timeline=timeline,
        form="plain_payload",
        has_payload=True,
        identity=identity,
        configuration_generation="m23c-generation",
    )
    assert proposal.applied_directive_ids == (
        "all_caps_on",
        "no_caps_on",
        "initial_cap_next",
        "no_caps_next",
    )
    assert tuple(
        value.original_step_index for value in proposal.applied
    ) == (0, 1, 2, 3)
    assert proposal.final_state.next_token_case == "lower"


@pytest.mark.parametrize(
    ("text", "specs", "homophones"),
    (
        (
            "almost caps please",
            (),
            (),
        ),
        (
            "know know",
            (
                DirectiveSpec(
                    "double_no",
                    ("no no",),
                    "capitalization",
                    "persistent",
                    inline=True,
                ),
            ),
            (DirectiveHomophone("know", "no"),),
        ),
        (
            "leading only",
            (
                DirectiveSpec(
                    "leading_only",
                    ("leading only",),
                    "capitalization",
                    "persistent",
                    inline=False,
                ),
            ),
            (),
        ),
        (
            "change",
            (
                DirectiveSpec(
                    "first",
                    ("change",),
                    "capitalization",
                    "persistent",
                    inline=True,
                ),
                DirectiveSpec(
                    "second",
                    ("change",),
                    "spacing",
                    "one_shot",
                    inline=True,
                ),
            ),
            (),
        ),
    ),
)
def test_inline_recognition_failures_degrade_to_one_exact_text_segment(
    text: str,
    specs: tuple[DirectiveSpec, ...],
    homophones: tuple[DirectiveHomophone, ...],
) -> None:
    timeline = segment_inline_directives(
        text,
        leading=(),
        specs=specs,
        homophones=homophones,
    )

    assert timeline.inline_chains == ()
    assert timeline.text_segments == (
        PayloadTextSegment(
            entry_index=0,
            token_span=replace(
                timeline.text_segments[0].token_span,
                start=0,
                end=len(text.split()),
            ),
        ),
    )


def test_literal_suppresses_leading_and_inline_recognition_and_consumes_once() -> None:
    leading = _text_proposal(
        "literal",
        app="code", insertion_policy_default="exact",
        directive_ids=("literal_next",),
    )
    inline = _text_proposal("say literal literal", app="code", insertion_policy_default="exact")

    assert leading.rendered_text == "literal"
    assert inline.rendered_text == "say literal"
    assert leading.one_shot_slots_to_consume_on_success == frozenset(
        {"next_literal"}
    )
    assert inline.one_shot_slots_to_consume_on_success == frozenset(
        {"next_literal"}
    )
    assert not leading.successor_state_after_success.literal_next
    assert not inline.successor_state_after_success.literal_next


@pytest.mark.parametrize(
    ("spoken", "expected", "escaped"),
    (
        ("literal literal", "literal", (0, "literal")),
        ("literal no space now", "no space now", (0, "no")),
    ),
)
def test_leading_literal_turns_a_reserved_following_phrase_into_live_payload(
    spoken: str,
    expected: str,
    escaped: tuple[int, str],
) -> None:
    outcome, events, _, backend = _process(spoken, diagnostic=True)

    mixed = _one(events, MixedTextConsumed)
    assert outcome.status == "success"
    assert backend.plans[-1].ops == (OpText(expected),)
    assert tuple(
        (step.position, step.directive_id)
        for step in mixed.directive_timeline_steps
    ) == (("leading", "literal_next"),)
    assert mixed.directive_timeline_segments[0].escaped_tokens == (
        escaped,
    )


def test_repeated_inline_no_space_uses_each_distinct_timeline_origin() -> None:
    proposal = _text_proposal(
        "voice no space muffin no space top",
        app="code", insertion_policy_default="exact",
    )

    assert proposal.rendered_text == "voicemuffintop"
    assert tuple(
        change.kind for change in proposal.implicit_changes
    ).count("segment_join_suppression") == 2
    assert not proposal.successor_state_after_success.suppress_next_boundary


def test_trailing_no_space_does_not_share_a_leading_no_space_origin() -> None:
    proposal = _text_proposal(
        "voice no space",
        left_text="left",
        left_edge="contiguous",
        directive_ids=("no_space",),
    )

    assert proposal.rendered_text == "voice"
    assert proposal.boundary_decisions[0].status == (
        "suppressed_by_no_space"
    )
    assert proposal.one_shot_slots_to_consume_on_success == frozenset()
    assert proposal.successor_state_after_success.suppress_next_boundary
    origin = proposal.successor_state_after_success.origin_for(
        "next_boundary_spacing"
    )
    assert origin is not None
    assert origin.origin_id == "no_space"
    assert origin.original_step_index == 1


def test_positional_one_shots_skip_inapplicable_text_and_preserve_pending_slots() -> None:
    cap = _text_proposal("start cap 25 eBay", app="code", insertion_policy_default="exact")
    numeral = _text_proposal(
        "start numeral hello cap twenty five",
        app="code", insertion_policy_default="exact",
    )

    assert cap.rendered_text == "start 25 EBay"
    assert not cap.successor_state_after_success.next_token_case
    assert numeral.rendered_text == "start hello 25"
    assert numeral.successor_state_after_success.next_number_style is None
    assert (
        numeral.successor_state_after_success.next_token_case
        == "capitalized"
    )


@pytest.mark.parametrize(
    ("text", "slot", "value"),
    (
        ("warning cap", "next_token_case", "capitalized"),
        ("warning all caps", "next_token_case", "upper"),
        ("warning no caps", "next_token_case", "lower"),
        ("warning no space", "suppress_next_boundary", True),
        ("warning numeral", "next_number_style", "digits"),
        ("warning literal", "literal_next", True),
    ),
)
def test_trailing_inline_one_shot_remains_pending(
    text: str,
    slot: str,
    value: object,
) -> None:
    proposal = _text_proposal(text, app="code", insertion_policy_default="exact")

    assert proposal.rendered_text == "warning"
    assert getattr(proposal.successor_state_after_success, slot) == value
    assert proposal.one_shot_slots_to_consume_on_success == frozenset()


@pytest.mark.parametrize(
    (
        "trailing",
        "slot",
        "value",
        "following",
        "expected",
    ),
    (
        (
            "cap",
            "next_token_case",
            "capitalized",
            "nASA",
            "NASA",
        ),
        ("all caps", "next_token_case", "upper", "eBay", "EBAY"),
        ("no caps", "next_token_case", "lower", "eBay", "ebay"),
        (
            "no space",
            "suppress_next_boundary",
            True,
            "next",
            "next",
        ),
        (
            "numeral",
            "next_number_style",
            "digits",
            "twenty five",
            "25",
        ),
        ("literal", "literal_next", True, "comma", "comma"),
    ),
)
def test_each_trailing_inline_one_shot_carries_into_the_next_utterance(
    trailing: str,
    slot: str,
    value: object,
    following: str,
    expected: str,
) -> None:
    first, _, session, backend = _process(f"warning {trailing}")
    second, second_events = _run(session, "following", following)

    assert first.status == second.status == "success"
    before = _one(
        second_events,
        MixedTextConsumed,
    ).directive_state_before
    assert before is not None
    assert getattr(before, slot) == value
    assert backend.plans[-1].ops == (OpText(expected),)


def test_open_tail_owned_payload_can_disable_inline_scanning() -> None:
    interpreter = DirectiveStateInterpreter(
        load_default_directive_catalog()
    )
    timeline = interpreter.build_timeline(
        payload_text="alpha cap eBay",
        leading=(),
        before=DirectiveState(),
        allow_inline=False,
    )

    assert timeline.inline_chains == ()
    assert timeline.text_segments == (
        PayloadTextSegment(
            entry_index=0,
            token_span=timeline.text_segments[0].token_span,
        ),
    )
    assert (
        timeline.text_segments[0].token_span.start,
        timeline.text_segments[0].token_span.end,
    ) == (0, 3)


def test_zero_inline_chain_timeline_is_identical_to_scanning_disabled() -> None:
    interpreter = DirectiveStateInterpreter(
        load_default_directive_catalog()
    )
    enabled = interpreter.build_timeline(
        payload_text="ordinary prose",
        leading=(),
        before=DirectiveState(),
    )
    disabled = interpreter.build_timeline(
        payload_text="ordinary prose",
        leading=(),
        before=DirectiveState(),
        allow_inline=False,
    )

    assert enabled == disabled


def test_quality_and_constrained_payloads_share_inline_segmentation_and_rendering() -> None:
    app_config = config()
    quality_consumer = _recording_consumer(app_config)
    constrained_consumer = _recording_consumer(app_config)
    final_payload = "alpha cap eBay"

    quality_outcome, _, _, _ = process_quality(
        bias_text="no space [unk]",
        payload_result=QualityAdapterResult("success", final_payload),
        consumer=quality_consumer,
        app_config=app_config,
    )
    constrained_outcome, _ = process_general(
        f"no space {final_payload}",
        DryRunBackend(),
        consumer=constrained_consumer,
        app_config=app_config,
    )

    quality_handoff = quality_consumer.handoffs[0]
    constrained_handoff = constrained_consumer.handoffs[0]
    assert quality_outcome.status == constrained_outcome.status == "success"
    assert quality_handoff.payload is not None
    assert constrained_handoff.payload is not None
    assert quality_handoff.payload.source == "quality"
    assert constrained_handoff.payload.source == "general_fallback"
    assert quality_handoff.payload.text == constrained_handoff.payload.text == (
        final_payload
    )
    assert quality_handoff.directive_timeline is not None
    assert (
        quality_handoff.directive_timeline
        == constrained_handoff.directive_timeline
    )
    quality_application = quality_consumer.proposal_records[0].application
    constrained_application = (
        constrained_consumer.proposal_records[0].application
    )
    assert isinstance(quality_application, TextInsertionProposal)
    assert isinstance(constrained_application, TextInsertionProposal)
    assert (
        quality_application.rendered_text
        == constrained_application.rendered_text
        == "alpha EBay"
    )


def test_quality_payload_can_begin_with_an_inline_chain() -> None:
    app_config = config()
    consumer = _recording_consumer(app_config)

    outcome, _, _, _ = process_quality(
        bias_text="no space [unk]",
        payload_result=QualityAdapterResult(
            "success",
            "all caps on alpha",
        ),
        consumer=consumer,
        app_config=app_config,
    )

    handoff = consumer.handoffs[0]
    assert outcome.status == "success"
    assert handoff.directive_timeline is not None
    assert tuple(type(entry) for entry in handoff.directive_timeline.entries) == (
        InlineDirectiveChain,
        PayloadTextSegment,
    )
    assert handoff.directive_timeline.inline_chains[
        0
    ].steps[0].directive_id == "all_caps_on"
    application = consumer.proposal_records[0].application
    assert isinstance(application, TextInsertionProposal)
    assert application.rendered_text == "ALPHA"
    assert application.successor_state_after_success.caps == "upper"


@pytest.mark.parametrize(
    ("quality_text", "expected_text", "inline_directive_ids"),
    (
        ("all networking", "All networking", ()),
        ("all caps hello", "HELLO", ("all_caps_next",)),
    ),
)
def test_partial_directive_shaped_bias_tail_defers_to_final_quality_text(
    quality_text: str,
    expected_text: str,
    inline_directive_ids: tuple[str, ...],
) -> None:
    app_config = config()
    consumer = _recording_consumer(app_config)

    outcome, _, _, _ = process_quality(
        bias_text="no space cap all [unk]",
        payload_result=QualityAdapterResult("success", quality_text),
        consumer=consumer,
        app_config=app_config,
    )

    handoff = consumer.handoffs[0]
    assert outcome.status == "success"
    assert tuple(step.directive_id for step in handoff.directives) == (
        "no_space",
        "initial_cap_next",
    )
    assert handoff.payload is not None
    assert handoff.payload.source == "quality"
    assert handoff.payload.text == quality_text
    assert handoff.directive_timeline is not None
    assert tuple(
        step.directive_id
        for chain in handoff.directive_timeline.inline_chains
        for step in chain.steps
    ) == inline_directive_ids
    application = consumer.proposal_records[0].application
    assert isinstance(application, TextInsertionProposal)
    assert application.rendered_text == expected_text


def test_devtools_show_exact_inline_text_and_piecewise_state(
    capsys: pytest.CaptureFixture[str],
) -> None:
    command_repl._handle_utterance(
        command_repl.Console(width=1000),
        (),
        "how long cap is that",
        False,
        (),
        snapshot=command_repl._synthetic_context(None, None),
        backend=DryRunBackend(),
        directive_catalog=load_default_directive_catalog(),
    )
    repl_output = capsys.readouterr().out

    assert "Inline timeline:" in repl_output
    assert "initial_cap_next('cap')" in repl_output
    assert "text='how long'" in repl_output
    assert "text='is that'" in repl_output
    assert "caps=normal/next_case=capitalized" in repl_output

    _, events, _, _ = _process(
        "warning all caps on ahead no caps on normal",
        diagnostic=True,
    )
    runtime_output = _format_event(_one(events, MixedTextConsumed))

    assert "timeline=steps=[" in runtime_output
    assert "text='warning'" in runtime_output
    assert "text='ahead'" in runtime_output
    assert "text='normal'" in runtime_output
    assert "state_fingerprint=" in runtime_output
    assert "effective=v1/caps=upper/" in runtime_output
    assert "effective=v1/caps=lower/" in runtime_output


def test_timeline_fingerprint_mismatch_refuses_rendering() -> None:
    case = render_case(
        "alpha all caps on beta",
        app="code", insertion_policy_default="exact",
    )
    mismatched_plan = replace(
        case.plan,
        directive_state_fingerprint=(
            case.transition.effective_state_fingerprint
        ),
    )
    result = TextRenderer().render(
        TextRenderRequest(
            identity=case.identity,
            plan=mismatched_plan,
            directive_transition=case.transition,
            insertion_policy=case.policy,
            guidelines=case.guidelines,
            insertion_context=case.insertion_context,
            configuration_generation=GENERATION,
        )
    )

    assert isinstance(result, TextRenderFailure)
    assert result.code == "transition_basis_mismatch"
    assert result.details_code == "render_transition_fingerprint_mismatch"


def test_text_plan_segments_cannot_reintroduce_a_split_boundary() -> None:
    case = render_case("alpha cap beta", app="code", insertion_policy_default="exact")
    first, second = case.plan.segments

    with pytest.raises(
        ValueError,
        match="partition intrinsic text",
    ):
        replace(
            case.plan,
            segments=(
                first,
                replace(
                    second,
                    character_span=(
                        first.character_span[1],
                        second.character_span[1],
                    ),
                ),
            ),
        )


def test_inline_persistent_state_commits_atomically_and_carries_across_utterances() -> None:
    first_outcome, first_events, session, backend = _process(
        "warning all caps on",
        diagnostic=True,
    )
    second_outcome, _ = _run(session, "next", "ahead")
    clear_outcome, _ = _run(session, "clear", "all caps off")
    final_outcome, _ = _run(session, "normal", "normal")

    assert (
        first_outcome.status,
        second_outcome.status,
        clear_outcome.status,
        final_outcome.status,
    ) == ("success", "success", "success", "success")
    assert [plan.ops for plan in backend.plans] == [
        (OpText("warning"),),
        (OpText("AHEAD"),),
        (OpText("normal"),),
    ]
    first = _one(first_events, MixedTextConsumed)
    assert tuple(
        (
            step.position,
            step.entry_index,
            step.directive_id,
            step.matched_phrase,
        )
        for step in first.directive_timeline_steps
    ) == (("inline", 1, "all_caps_on", "all caps on"),)
    assert tuple(
        (
            segment.entry_index,
            segment.diagnostic_text,
            segment.effective_state.caps,
        )
        for segment in first.directive_timeline_segments
    ) == ((0, "warning", "normal"),)
    assert session.state_store.snapshot().voice_muffin.directive_state.caps == (
        "normal"
    )


def test_partial_delivery_after_inline_segmentation_commits_no_directive_state() -> None:
    backend = DeterministicLiveBackend(delivery="partial")
    outcome, events, session, _ = _process(
        "hello all caps on world",
        backend=backend,
    )

    mixed = _one(events, MixedTextConsumed)
    assert outcome.status == "partial_failure"
    assert mixed.text_delivery_status == "partial"
    assert mixed.directive_timeline_steps[0].directive_id == "all_caps_on"
    assert (
        session.state_store.snapshot().voice_muffin.directive_state
        == DirectiveState()
    )


def test_render_failure_after_inline_segmentation_commits_no_directive_state() -> None:
    outcome, events, session, backend = _process(
        "hello all caps on numeral twenty 5"
    )

    mixed = _one(events, MixedTextConsumed)
    assert outcome.status == "rejected"
    assert mixed.terminal_stage == "render"
    assert mixed.failure_code == (
        "text_render_malformed_number_phrase_mixed_words_digits"
    )
    assert backend.text_calls == 0
    assert (
        session.state_store.snapshot().voice_muffin.directive_state
        == DirectiveState()
    )


def test_last_dictation_records_rendered_inline_text_and_cap_that_uses_it() -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)

    outcome, events = _run(session, "dictation", "hello cap eBay")
    first_record = session.last_dictation

    assert outcome.status == "success"
    assert first_record is not None
    assert first_record.visible_text == "hello EBay"
    assert first_record.intrinsic_text == "hello EBay"
    assert "cap" not in first_record.intrinsic_text.split()
    assert _one(events, MixedTextConsumed).directive_timeline_steps[
        0
    ].directive_id == "initial_cap_next"

    transformed, _ = _run_record_command(
        session,
        backend,
        "cap-that",
        "cap that",
    )
    final_record = session.last_dictation

    assert transformed.status == "success"
    assert final_record is not None
    assert final_record.visible_text == "Hello EBay"
    assert final_record.intrinsic_text == "Hello EBay"


def _upper_state() -> DirectiveState:
    return render_case(
        "seed",
        app="code", insertion_policy_default="exact",
        directive_ids=("all_caps_on",),
    ).transition.final_state


def _recording_consumer(app_config):  # type: ignore[no-untyped-def]
    return RecordingMixedTextConsumer(
        insertion_policy=app_config.insertion_policy,
        transcription_guidelines=app_config.transcription_guidelines,
        configuration_generation=app_config.configuration_generation,
    )


def _text_proposal(
    text: str,
    **kwargs: object,
) -> TextInsertionProposal:
    result = render_case(text, **kwargs).result
    assert isinstance(result, TextInsertionProposal)
    return result


def _one(
    events: list[object],
    event_type: type[MixedTextConsumed],
) -> MixedTextConsumed:
    selected = tuple(
        event for event in events if isinstance(event, event_type)
    )
    assert len(selected) == 1
    return selected[0]
