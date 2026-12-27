# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import pytest

from tests.m18_helpers import render_case
from tests.test_directive_prefixes import classify
from voice_muffin.commands.model import (
    Chord,
    CommandSpec,
    KeyStep,
    SlotSpec,
)
from voice_muffin.context.directive_state import (
    AppliedDirectiveStateOrigin,
    BuiltInDirectiveStateOrigin,
    DirectiveState,
)
from voice_muffin.core.config import DEFAULT_CONFIG_PATH, load_config
from voice_muffin.runtime.mixed_text import RecordingMixedTextConsumer
from voice_muffin.transcription.model import (
    ReplacementRenderDecision,
    TextInsertionProposal,
)
from voice_muffin.transcription.renderer import TextRenderer
from voice_muffin.transcription.replacements import (
    ReplacementCatalog,
    find_replacement_matches,
    replacement_catalog_from_data,
)

CARRIED_LITERAL = DirectiveState(
    literal_next=True,
    provenance=(
        BuiltInDirectiveStateOrigin(),
        AppliedDirectiveStateOrigin(
            directive_id="literal_next",
            utterance_id="previous",
            program_id="previous:program",
            original_step_index=0,
            transition_kind="set_literal_next",
            axis="literals",
            state_slot="next_literal",
            active_value=True,
        ),
    ),
)


def catalog(**entries: dict[str, object]) -> ReplacementCatalog:
    return replacement_catalog_from_data(
        {
            "schema_version": 1,
            "locale": "en-US",
            "category": {"id": "test", "label": "Test"},
            "replacements": entries,
        }
    )


def render(
    text: str,
    *,
    replacements: ReplacementCatalog | None = None,
    directives: tuple[str, ...] = (),
    policy: str = "exact",
    before_state: DirectiveState | None = None,
    left_text: str = "",
    left_edge: str = "document_edge",
    max_render_chars: int = 16_384,
) -> TextInsertionProposal:
    result = render_case(
        text,
        app="code",
        insertion_policy_default=policy,  # type: ignore[arg-type]
        replacement_catalog=replacements,
        directive_ids=directives,
        before_state=before_state,
        left_text=left_text,
        left_edge=left_edge,  # type: ignore[arg-type]
        max_render_chars=max_render_chars,
    ).result
    assert isinstance(result, TextInsertionProposal), result
    return result


def decision(
    proposal: TextInsertionProposal,
    entry_id: str,
) -> ReplacementRenderDecision:
    selected = [
        value
        for value in proposal.replacement_decisions
        if value.entry_id == entry_id
    ]
    assert len(selected) == 1, proposal.replacement_decisions
    return selected[0]


def literal_targets(proposal: TextInsertionProposal) -> tuple[str, ...]:
    return tuple(
        transform.target_kind or ""
        for transform in proposal.applied_transforms
        if transform.transform == "literal_veto"
    )


# ---------------------------------------------------------------------------
# Core substitution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spoken", "rendered"),
    [
        ("et cetera", "etc."),
        ("etcetera", "etc."),
        ("e g", "e.g."),
        ("eg", "e.g."),
        ("e.g.", "e.g."),
        ("i e", "i.e."),
        ("ie", "i.e."),
        ("i.e.", "i.e."),
        ("three d", "3D"),
        ("3 d", "3D"),
        ("3d", "3D"),
    ],
)
def test_every_shipped_form_reaches_its_written_target(
    spoken: str,
    rendered: str,
) -> None:
    assert render(spoken).rendered_text == rendered


def test_matching_sees_number_output() -> None:
    # A configured form spelled with digits can only match after the number
    # pass converted "twenty five".
    proposal = render(
        "twenty five d",
        replacements=catalog(
            twentyfive_d={
                "forms": ["25 d"],
                "written": "25D",
                "capitalization": "literal",
            }
        ),
    )

    assert proposal.rendered_text == "25D"
    assert decision(proposal, "twentyfive_d").matched_text == "25 d"


@pytest.mark.parametrize(
    ("spoken", "rendered"),
    [
        ("examples e g apples", "examples e.g. apples"),
        ("a term i e this", "a term i.e. this"),
        ("e g comma orange", "e.g., orange"),
        ("I eat apples", "I eat apples"),
    ],
)
def test_abbreviations_use_dictation_spacing_and_preserve_ordinary_words(
    spoken: str, rendered: str,
) -> None:
    assert render(spoken).rendered_text == rendered


def test_standalone_abbreviation_spacing_uses_the_left_context() -> None:
    assert render(
        "e g", policy="smart", left_text="Examples", left_edge="contiguous",
    ).rendered_text == " e.g."
    assert render(
        "i e", policy="smart", left_text="Meaning ", left_edge="contiguous",
    ).rendered_text == "i.e."


def test_no_unlisted_transformed_spelling_is_inferred() -> None:
    # Only "three d" is configured, and number settings produce "25 d"; the
    # system never generalizes one form into another.
    assert render("twenty five d").rendered_text == "25 d"


@pytest.mark.parametrize(
    ("spoken", "rendered"),
    [
        ("three d period", "3D."),
        ("et cetera comma and more", "etc., and more"),
        ("say three d period", "say 3D."),
    ],
)
def test_a_form_matches_although_punctuation_is_joined_onto_it(
    spoken: str,
    rendered: str,
) -> None:
    assert render(spoken).rendered_text == rendered


def test_written_punctuation_is_not_merged_with_spoken_punctuation() -> None:
    # Version 1 performs no de-duplication; documented in
    # docs/hard-replacements.md and pinned here so it cannot change silently.
    assert render("et cetera period").rendered_text == "etc.."


def test_several_non_overlapping_matches_apply_in_one_segment() -> None:
    proposal = render("three d and et cetera")

    assert proposal.rendered_text == "3D and etc."
    assert [value.entry_id for value in proposal.replacement_decisions] == [
        "three_d",
        "et_cetera",
    ]


def test_a_written_target_matching_another_form_is_not_rescanned() -> None:
    proposal = render(
        "alpha",
        replacements=catalog(
            alpha={
                "forms": ["alpha"],
                "written": "beta",
                "capitalization": "normal",
            },
            beta={
                "forms": ["beta"],
                "written": "gamma",
                "capitalization": "normal",
            },
        ),
    )

    assert proposal.rendered_text == "beta"
    assert len(proposal.replacement_decisions) == 1


def test_matching_never_crosses_a_directive_segment_boundary() -> None:
    # The inline "cap" directive splits the payload, so "three" and "d" are in
    # different segments and can never form one match.
    assert render("three cap d").rendered_text == "three D"
    assert render("say three d").rendered_text == "say 3D"


def test_a_no_op_match_stays_observable() -> None:
    proposal = render(
        "etc.",
        replacements=catalog(
            same={
                "forms": ["etc."],
                "written": "etc.",
                "capitalization": "literal",
            }
        ),
    )

    assert proposal.rendered_text == "etc."
    assert decision(proposal, "same").outcome == "unchanged"
    transform = next(
        value
        for value in proposal.applied_transforms
        if value.transform == "hard_replacement"
    )
    assert transform.changed is False


GROWING = {
    "forms": ["three d"],
    "written": "XXXXXXXXXXXXXXXXXXXX",
    "capitalization": "literal",
}


def test_catalog_bounds_do_not_replace_the_render_bound() -> None:
    # The plan fits the bound; only the written target pushes the transformed
    # intrinsic past it, so the existing overflow failure must still fire.
    result = render_case(
        "hello three d",
        app="code",
        insertion_policy_default="exact",
        replacement_catalog=catalog(three_d=GROWING),
        max_render_chars=20,
    ).result

    assert not isinstance(result, TextInsertionProposal)
    assert result.code == "overflow"
    assert result.details_code == "post_transform_intrinsic_exceeds_render_bound"


# ---------------------------------------------------------------------------
# Match runs and the spoken-punctuation barrier
# ---------------------------------------------------------------------------


COM = {"forms": ["com"], "written": "COM", "capitalization": "normal"}


def test_a_run_after_a_barrier_still_matches() -> None:
    proposal = render("example dot com", replacements=catalog(com=COM))

    assert proposal.rendered_text == "example.COM"
    assert decision(proposal, "com").character_start == 8


@pytest.mark.parametrize(
    "forms",
    [[". com"], ["example.com"], ["example . com"]],
)
def test_no_form_crosses_a_spoken_punctuation_output(forms: list[str]) -> None:
    proposal = render(
        "example dot com",
        replacements=catalog(
            spanning={
                "forms": forms,
                "written": "X",
                "capitalization": "normal",
            }
        ),
    )

    assert proposal.rendered_text == "example.com"
    assert proposal.replacement_decisions == ()


def test_matches_on_both_sides_of_one_barrier_apply_with_correct_spans() -> None:
    proposal = render("com dot com", replacements=catalog(com=COM))

    assert proposal.rendered_text == "COM.COM"
    assert [
        (value.character_start, value.character_end)
        for value in proposal.replacement_decisions
    ] == [(0, 3), (4, 7)]


def test_a_punctuation_word_preserved_by_a_literal_veto_is_run_text() -> None:
    # Only spoken-punctuation *output* is a barrier. With the veto the word
    # survives as ordinary text, so a two-token form spanning it matches at all
    # (and is then vetoed because it overlaps the escaped token).
    preserved = render(
        "period alpha",
        replacements=catalog(
            phrase={
                "forms": ["period alpha"],
                "written": "X",
                "capitalization": "normal",
            }
        ),
        before_state=CARRIED_LITERAL,
    )
    interpreted = render(
        "period alpha",
        replacements=catalog(
            phrase={
                "forms": ["period alpha"],
                "written": "X",
                "capitalization": "normal",
            }
        ),
    )

    assert preserved.rendered_text == "period alpha"
    assert decision(preserved, "phrase").matched_text == "period alpha"
    assert interpreted.rendered_text == ". alpha"
    assert interpreted.replacement_decisions == ()


# ---------------------------------------------------------------------------
# Line-break barriers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("separator", ["\n", "\r\n", "", " ", " "])
def test_the_matcher_rejects_every_line_separator(separator: str) -> None:
    # M113's own rule, unchanged by M114 and still the defense for separators
    # that arrive inside recognized text.
    catalog_value = catalog(
        three_d={
            "forms": ["three d"],
            "written": "3D",
            "capitalization": "literal",
        }
    )

    assert find_replacement_matches(f"three{separator}d", catalog_value) == ()


def test_a_dictated_line_break_is_a_hard_barrier() -> None:
    proposal = render("three new line d")

    assert proposal.rendered_text == "three\nd"
    assert proposal.replacement_decisions == ()


def test_matches_on_both_sides_of_a_line_break_still_apply() -> None:
    proposal = render("three d new line et cetera")

    assert proposal.rendered_text == "3D\netc."
    assert [value.entry_id for value in proposal.replacement_decisions] == [
        "three_d",
        "et_cetera",
    ]


# ---------------------------------------------------------------------------
# Literal ownership and consumption
# ---------------------------------------------------------------------------


def test_leading_literal_on_another_token_still_replaces_a_later_form() -> None:
    proposal = render("hello three d", directives=("literal_next",))

    assert proposal.rendered_text == "hello 3D"
    assert literal_targets(proposal) == ()
    assert decision(proposal, "three_d").outcome == "substituted"
    assert proposal.one_shot_slots_to_consume_on_success == frozenset(
        {"next_literal"}
    )


def test_literal_over_a_form_preserves_the_complete_form() -> None:
    proposal = render("three d", directives=("literal_next",))

    assert proposal.rendered_text == "three d"
    assert decision(proposal, "three_d").outcome == "vetoed_by_literal"
    assert decision(proposal, "three_d").rendered_text == "three d"


def test_one_source_span_produces_ordered_veto_kinds() -> None:
    number_then_replacement = render("three d", directives=("literal_next",))
    punctuation_then_replacement = render(
        "period",
        replacements=catalog(
            period={
                "forms": ["period"],
                "written": "PERIOD",
                "capitalization": "normal",
            }
        ),
        directives=("literal_next",),
    )

    assert literal_targets(number_then_replacement) == (
        "number",
        "hard_replacement",
    )
    assert literal_targets(punctuation_then_replacement) == (
        "punctuation",
        "hard_replacement",
    )
    assert punctuation_then_replacement.rendered_text == "period"


def test_a_literal_with_no_lexical_target_still_consumes_without_a_veto() -> None:
    proposal = render("hello", directives=("literal_next",))

    assert proposal.rendered_text == "hello"
    assert literal_targets(proposal) == ()
    assert proposal.one_shot_slots_to_consume_on_success == frozenset(
        {"next_literal"}
    )


def test_the_veto_uses_the_owned_span_not_a_token_index() -> None:
    # Matches report token spans relative to their own run. Here the escaped
    # token is segment token 0 and the later match is run token 0 as well, so a
    # token-index veto would wrongly preserve it.
    proposal = render("hello comma three d", directives=("literal_next",))

    assert proposal.rendered_text == "hello, 3D"
    assert decision(proposal, "three_d").outcome == "substituted"
    assert literal_targets(proposal) == ()


def test_a_length_changing_rewrite_keeps_the_escaped_span_aligned() -> None:
    # The escaped token is resolved to characters and mapped, so the number
    # conversion that shortens the text after it cannot drag the veto onto the
    # later match.
    proposal = render(
        "hello twenty five comma three d",
        directives=("literal_next",),
    )

    assert proposal.rendered_text == "hello 25, 3D"
    assert decision(proposal, "three_d").outcome == "substituted"


def test_a_vetoed_longest_match_does_not_fall_back_to_a_shorter_form() -> None:
    proposal = render(
        "period alpha",
        replacements=catalog(
            phrase={
                "forms": ["period alpha"],
                "written": "X",
                "capitalization": "normal",
            },
            alpha={
                "forms": ["alpha"],
                "written": "Y",
                "capitalization": "normal",
            },
        ),
        before_state=CARRIED_LITERAL,
    )

    assert proposal.rendered_text == "period alpha"
    assert [value.entry_id for value in proposal.replacement_decisions] == [
        "phrase"
    ]


def test_failed_rendering_does_not_commit_literal_consumption() -> None:
    case = render_case(
        "hello three d",
        app="code",
        insertion_policy_default="exact",
        directive_ids=("literal_next",),
        replacement_catalog=catalog(three_d=GROWING),
        max_render_chars=20,
    )

    assert not isinstance(case.result, TextInsertionProposal)
    assert case.result.code == "overflow"
    # No proposal means no successor state, so next_literal stays pending.
    assert case.transition.effective_for_text.literal_next is True


# ---------------------------------------------------------------------------
# Capitalization
# ---------------------------------------------------------------------------


def test_a_normal_written_target_follows_document_initial_casing() -> None:
    assert render("et cetera and more", policy="smart").rendered_text == (
        "Etc. and more"
    )


@pytest.mark.parametrize(
    "directive",
    ["all_caps_on", "no_caps_on", "initial_caps_on"],
)
def test_a_literal_written_target_survives_persistent_casing(
    directive: str,
) -> None:
    proposal = render("say three d now", directives=(directive,))

    assert "3D" in proposal.rendered_text
    assert decision(proposal, "three_d").rendered_text == "3D"


def test_a_normal_written_target_takes_persistent_casing() -> None:
    proposal = render(
        "say plain now",
        directives=("all_caps_on",),
        replacements=catalog(
            plain={
                "forms": ["plain"],
                "written": "written",
                "capitalization": "normal",
            }
        ),
    )

    assert proposal.rendered_text == "SAY WRITTEN NOW"


def test_a_one_shot_aimed_at_a_literal_target_consumes_unchanged() -> None:
    proposal = render("three d", directives=("all_caps_next",))

    assert proposal.rendered_text == "3D"
    assert proposal.one_shot_slots_to_consume_on_success == frozenset(
        {"next_token_capitalization"}
    )
    transform = next(
        value
        for value in proposal.applied_transforms
        if value.transform == "capitalize_token"
    )
    assert transform.changed is False
    assert any(
        outcome.operation == "next_token_upper"
        and outcome.disposition == "already_satisfied"
        for outcome in proposal.capitalization_outcomes
    )


def test_a_caseless_literal_target_does_not_consume_a_one_shot() -> None:
    caseless = catalog(
        plus={"forms": ["plus"], "written": "++", "capitalization": "literal"}
    )
    alone = render("plus", directives=("all_caps_next",), replacements=caseless)
    followed = render(
        "plus word",
        directives=("all_caps_next",),
        replacements=caseless,
    )

    assert alone.rendered_text == "++"
    assert alone.one_shot_slots_to_consume_on_success == frozenset()
    assert followed.rendered_text == "++ WORD"
    assert followed.one_shot_slots_to_consume_on_success == frozenset(
        {"next_token_capitalization"}
    )


def test_earlier_unprotected_text_receives_the_one_shot_first() -> None:
    proposal = render("say three d", directives=("all_caps_next",))

    assert proposal.rendered_text == "SAY 3D"


def test_a_token_with_protected_and_unprotected_parts_changes_only_one() -> None:
    # "x" and the literal written target end up in the same whitespace token
    # because the "no space" directive joins them.
    proposal = render(
        "x plus",
        directives=("all_caps_next",),
        replacements=catalog(
            plus={
                "forms": ["plus"],
                "written": "aB",
                "capitalization": "literal",
            }
        ),
    )

    assert proposal.rendered_text == "X aB"


@pytest.mark.parametrize(
    ("capitalization", "rendered"),
    [("normal", "Example.com"), ("literal", "Example.com")],
)
def test_initial_caps_never_capitalizes_after_a_barrier(
    capitalization: str,
    rendered: str,
) -> None:
    proposal = render(
        "example dot com",
        directives=("initial_caps_on",),
        replacements=catalog(
            com={
                "forms": ["com"],
                "written": "com",
                "capitalization": capitalization,
            }
        ),
    )

    assert proposal.rendered_text == rendered


def test_unicode_expansion_keeps_a_protected_span_exact() -> None:
    proposal = render("ß three d", directives=("all_caps_on",))

    assert proposal.rendered_text == "SS 3D"
    assert (
        decision(proposal, "three_d").character_start,
        decision(proposal, "three_d").character_end,
    ) == (3, 5)


# ---------------------------------------------------------------------------
# Sentence and provenance behavior
# ---------------------------------------------------------------------------


def test_replacement_punctuation_creates_no_intra_payload_boundary() -> None:
    assert render("et cetera and more", policy="smart").rendered_text == (
        "Etc. and more"
    )


def test_cross_utterance_capitalization_reads_the_inserted_period() -> None:
    proposal = render(
        "and more",
        policy="smart",
        left_text="etc.",
        left_edge="contiguous",
    )

    assert proposal.rendered_text.strip() == "And more"


def test_a_later_boundary_survives_an_earlier_length_change() -> None:
    assert render("three d period new sentence", policy="smart").rendered_text == (
        "3D. New sentence"
    )


def test_edge_join_and_quote_evidence_is_identical_with_and_without_a_match() -> None:
    with_match = render("three d comma", policy="smart")
    without_match = render(
        "three d comma",
        policy="smart",
        replacements=catalog(),
    )

    # The casing differs only because the literal target is protected; the
    # punctuation provenance the boundary layer consumes is identical.
    assert with_match.rendered_text == "3D,"
    assert without_match.rendered_text == "Three d,"
    assert [
        (value.side, value.status) for value in with_match.boundary_decisions
    ] == [
        (value.side, value.status) for value in without_match.boundary_decisions
    ]
    assert with_match.space_adjustment == without_match.space_adjustment


def test_omitted_join_metadata_keeps_the_surrounding_spacing() -> None:
    # M126 activated join_left/join_right; the default "policy" must still leave
    # the written target spaced like ordinary text.
    plain = catalog(
        plain={
            "forms": ["plain"],
            "written": "PL",
            "capitalization": "normal",
        }
    )
    explicit = catalog(
        plain={
            "forms": ["plain"],
            "written": "PL",
            "capitalization": "normal",
            "join_left": "policy",
            "join_right": "policy",
        }
    )

    assert (
        render("say plain now", replacements=plain).rendered_text
        == render("say plain now", replacements=explicit).rendered_text
        == "say PL now"
    )
    assert decision(
        render("say plain now", replacements=plain), "plain"
    ).join_left == "policy"


# ---------------------------------------------------------------------------
# Coordinate evidence
# ---------------------------------------------------------------------------


def test_every_replacement_span_selects_its_rendered_text() -> None:
    proposal = render("three d and et cetera and three d", policy="smart")

    for value in proposal.replacement_decisions:
        assert (
            proposal.rendered_text[
                proposal.intrinsic_span[0] + value.character_start : (
                    proposal.intrinsic_span[0] + value.character_end
                )
            ]
            == value.rendered_text
        )


def test_a_number_keeps_its_source_span_and_gains_a_rendered_span() -> None:
    proposal = render(
        "et cetera twenty five",
        replacements=catalog(
            et_cetera={
                "forms": ["et cetera"],
                "written": "etc.",
                "capitalization": "normal",
            }
        ),
    )
    number = proposal.number_decisions[0]

    assert proposal.rendered_text == "etc. 25"
    assert (number.character_start, number.character_end) == (10, 21)
    assert (
        number.rendered_character_start,
        number.rendered_character_end,
    ) == (5, 7)


def test_a_replacement_over_a_number_encloses_its_rendered_span() -> None:
    proposal = render(
        "twenty five d",
        replacements=catalog(
            twentyfive_d={
                "forms": ["25 d"],
                "written": "25D",
                "capitalization": "literal",
            }
        ),
    )
    number = proposal.number_decisions[0]

    assert (number.character_start, number.character_end) == (0, 11)
    assert (
        number.rendered_character_start,
        number.rendered_character_end,
    ) == (0, 3)


def test_a_rejected_number_publishes_no_rendered_span() -> None:
    result = render_case(
        "twenty 5",
        app="code",
        insertion_policy_default="exact",
        directive_ids=("numeral_next",),
    ).result

    assert not isinstance(result, TextInsertionProposal)
    assert result.number_decisions[0].outcome == "rejected"
    assert result.number_decisions[0].rendered_character_start is None
    assert result.number_decisions[0].rendered_character_end is None


def test_a_hard_replacement_transform_anchors_its_written_output() -> None:
    proposal = render("say et cetera now")
    transform = next(
        value
        for value in proposal.applied_transforms
        if value.transform == "hard_replacement"
    )

    assert proposal.rendered_text == "say etc. now"
    assert transform.character_index == 4
    assert transform.input_text == "et cetera"
    assert transform.output_text == "etc."
    assert transform.target_kind == "hard_replacement"


def test_decisions_are_ordered_by_final_position() -> None:
    proposal = render("et cetera three d et cetera")

    assert [
        value.character_start for value in proposal.replacement_decisions
    ] == sorted(value.character_start for value in proposal.replacement_decisions)


# ---------------------------------------------------------------------------
# Pipeline boundaries
# ---------------------------------------------------------------------------


def test_spans_stay_exact_across_assembly_and_several_matches() -> None:
    # An inline "cap" directive splits the payload, so the later spans are only
    # right if each segment's tracked ranges survive assembly.
    proposal = render("three d cap et cetera and three d")

    assert proposal.rendered_text == "3D Etc. and 3D"
    assert [
        (value.entry_id, value.character_start, value.character_end)
        for value in proposal.replacement_decisions
    ] == [("three_d", 0, 2), ("et_cetera", 3, 7), ("three_d", 12, 14)]


def test_a_number_source_span_still_selects_its_own_text() -> None:
    case = render_case(
        "twenty five and three d and thirty six",
        app="code",
        insertion_policy_default="exact",
    )
    proposal = case.result
    assert isinstance(proposal, TextInsertionProposal)

    assert proposal.rendered_text == "25 and 3D and 36"
    for value in proposal.number_decisions:
        assert (
            case.plan.intrinsic_text[
                value.character_start : value.character_end
            ]
            == value.text
        )
    assert [
        (value.rendered_character_start, value.rendered_character_end)
        for value in proposal.number_decisions
    ] == [(0, 2), (7, 9), (14, 16)]


def test_an_empty_catalog_disables_substitution_entirely() -> None:
    proposal = render("three d and et cetera", replacements=catalog())

    assert proposal.rendered_text == "three d and etc cetera".replace(
        "etc cetera", "et cetera"
    )
    assert proposal.replacement_decisions == ()
    assert proposal.number_decisions[0].rendered_character_start == 0


def test_every_renderer_factory_uses_the_configured_catalog_identity() -> None:
    config = load_config(DEFAULT_CONFIG_PATH)
    recording = RecordingMixedTextConsumer(
        replacement_catalog=config.replacement_catalog,
    )

    assert (
        TextRenderer(
            replacement_catalog=config.replacement_catalog
        ).replacement_catalog.identity
        == config.replacement_catalog.identity
    )
    # The standalone default and the configured catalog resolve to the same
    # shipped file, so a focused renderer agrees without extra wiring.
    assert (
        TextRenderer().replacement_catalog.identity
        == config.replacement_catalog.identity
    )
    assert (
        recording._replacement_catalog is config.replacement_catalog
    )


def test_an_open_tail_command_payload_never_reaches_the_replacement_pass() -> None:
    formatter = CommandSpec(
        id="format.mps",
        spoken_patterns=("m p s <dictation>",),
        slots={"dictation": SlotSpec("dictation", "dictation")},
        steps=(KeyStep(Chord("space")),),
    )

    result = classify("m p s three d", (formatter,))

    assert result.program is not None
    assert result.program.payload is not None
    assert result.program.payload.owner == "open_tail_command"
    assert result.program.payload.fallback_text == "three d"
    # Only directive and plain payloads cross into the render path, so the
    # command tail is never matched against the catalog.
    assert result.program.requires_mixed_text_consumer is False


def test_a_mismatched_catalog_locale_is_refused() -> None:
    result = render_case(
        "three d",
        app="code",
        insertion_policy_default="exact",
        replacement_catalog=replacement_catalog_from_data(
            {
                "schema_version": 1,
                "locale": "fr-CA",
                "category": {"id": "test", "label": "Test"},
                "replacements": {},
            }
        ),
    ).result

    assert not isinstance(result, TextInsertionProposal)
    assert result.code == "unsupported_locale"
    assert result.details_code == "replacement_catalog_locale_mismatch"
