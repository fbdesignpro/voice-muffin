# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import pytest

from tests.m18_helpers import GENERATION, render_case
from voice_muffin.transcription.model import (
    CapitalizationGuidelines,
    TextInsertionProposal,
    TextRenderRequest,
)
from voice_muffin.transcription.punctuation import (
    SPOKEN_PUNCTUATION_MAX_ENTRIES,
    SPOKEN_PUNCTUATION_MAX_PATTERNS,
    find_spoken_punctuation,
    load_default_spoken_punctuation_catalog,
    spoken_punctuation_catalog_from_data,
)
from voice_muffin.transcription.renderer import TextRenderer


@pytest.mark.parametrize(
    ("spoken", "rendered"),
    [
        ("hello comma world", "hello, world"),
        ("hello period world", "hello. world"),
        ("hello question mark world", "hello? world"),
        ("hello exclamation mark world", "hello! world"),
        ("hello colon world", "hello: world"),
        ("hello semicolon world", "hello; world"),
        ("hello semi world", "hello; world"),
        ("hello semite world", "hello; world"),
        ("dot com", ".com"),
        ("hello ex tag world", "hello! world"),
        ("hello x tag world", "hello! world"),
        ("hello hex tag world", "hello! world"),
        ("hello coma world", "hello, world"),
        ("hello come up world", "hello, world"),
        ("hello camo world", "hello, world"),
        ("hello colin world", "hello: world"),
        ("50 per cent sign done", "50% done"),
        ("and slash or", "and/or"),
        ("hyphen", "-"),
        ("src slash main slash app", "src/main/app"),
        ("well hyphen known", "well-known"),
        ("snake underscore case", "snake_case"),
        ("hello open paren world close paren now", "hello (world) now"),
        ("hello open parent world close parent now", "hello (world) now"),
        (
            "hello open parenthesis world close parenthesis now",
            "hello (world) now",
        ),
        ("tilde slash documents", "~/documents"),
        ("r ampersand d", "r & d"),
        ("use pound sign here", "use # here"),
        ("50 percent sign done", "50% done"),
        ("costs dollar sign 50", "costs $50"),
        ("hello space bar world", "hello world"),
        ("hello spacebar world", "hello world"),
        ("hello new line world", "hello\nworld"),
        ("hello new line new line world", "hello\n\nworld"),
        ("hello newline world", "hello\nworld"),
        ("hello newline newline world", "hello\n\nworld"),
    ],
)
def test_configured_punctuation_has_exact_output_and_join_behavior(
    spoken: str,
    rendered: str,
) -> None:
    result = render_case(spoken, app="code", insertion_policy_default="exact").result

    assert isinstance(result, TextInsertionProposal)
    assert result.rendered_text == rendered


def test_quote_pair_joins_inward_and_defers_outward() -> None:
    result = render_case(
        "say open quote hello world close quote now",
        app="code", insertion_policy_default="exact",
    ).result

    assert isinstance(result, TextInsertionProposal)
    assert result.rendered_text == 'say "hello world" now'


def test_standalone_hyphen_joins_both_existing_text_boundaries() -> None:
    result = render_case(
        "hyphen", app="code", insertion_policy_default="smart",
        left_text="well", right_text="known",
        left_edge="contiguous", right_edge="contiguous",
    ).result
    assert isinstance(result, TextInsertionProposal)
    assert result.rendered_text == "-"


def test_quote_entries_share_output_but_mirror_their_join_metadata() -> None:
    catalog = load_default_spoken_punctuation_catalog()
    opening = catalog.entry_for("open_quote")
    closing = catalog.entry_for("close_quote")

    assert opening.output == closing.output == '"'
    assert (opening.join_left, opening.join_right) == ("policy", "join")
    assert (closing.join_left, closing.join_right) == ("join", "policy")


def test_parenthesis_entries_mirror_their_join_metadata() -> None:
    catalog = load_default_spoken_punctuation_catalog()
    opening = catalog.entry_for("open_parenthesis")
    closing = catalog.entry_for("close_parenthesis")

    assert opening.output == "("
    assert closing.output == ")"
    assert (opening.join_left, opening.join_right) == ("policy", "join")
    assert (closing.join_left, closing.join_right) == ("join", "policy")


def test_spoken_quote_intent_controls_both_outer_boundaries() -> None:
    opening = render_case(
        "open quote hello",
        left_text="note",
        left_edge="contiguous",
    ).result
    closing = render_case(
        "hello close quote",
        left_text="note ",
        right_text="next",
        left_edge="contiguous",
        right_edge="contiguous",
    ).result
    opening_only = render_case(
        "open quote",
        left_text="note",
        right_text="hello",
        left_edge="contiguous",
        right_edge="contiguous",
    ).result
    closing_only = render_case(
        "close quote",
        left_text="hello",
        right_text="next",
        left_edge="contiguous",
        right_edge="contiguous",
    ).result

    assert isinstance(opening, TextInsertionProposal)
    assert opening.rendered_text == ' "hello'
    assert opening.trailing_quote_role is None
    assert opening.boundary_decisions[0].rule_id == (
        "spacing.smart_word_boundary"
    )
    assert isinstance(closing, TextInsertionProposal)
    assert closing.rendered_text == 'hello" '
    assert closing.trailing_quote_role is None
    assert closing.boundary_decisions[1].rule_id == (
        "spacing.smart_word_boundary"
    )
    assert isinstance(opening_only, TextInsertionProposal)
    assert opening_only.rendered_text == ' "'
    assert opening_only.trailing_quote_role == "opening"
    assert tuple(
        decision.status for decision in opening_only.boundary_decisions
    ) == ("insert", "no_change")
    assert isinstance(closing_only, TextInsertionProposal)
    assert closing_only.rendered_text == '" '
    assert closing_only.trailing_quote_role is None
    assert tuple(
        decision.status for decision in closing_only.boundary_decisions
    ) == ("no_change", "insert")


@pytest.mark.parametrize(
    ("spoken", "expected_role"),
    [("open quote", "opening"), ("close quote", "closing")],
)
def test_spoken_quote_intent_is_retained_at_the_delivered_edge(
    spoken: str,
    expected_role: str,
) -> None:
    result = render_case(spoken).result

    assert isinstance(result, TextInsertionProposal)
    assert result.rendered_text == '"'
    assert result.trailing_quote_role == expected_role


@pytest.mark.parametrize(
    ("payload", "left_text", "expected"),
    [
        ('"hello', "note", ' "hello'),
        ("'s", "boy", "'s"),
        ("\u201chello", "note", " \u201chello"),
    ],
)
def test_literal_payload_edge_quotes_use_contextual_roles(
    payload: str,
    left_text: str,
    expected: str,
) -> None:
    result = render_case(
        payload,
        left_text=left_text,
        left_edge="contiguous",
    ).result

    assert isinstance(result, TextInsertionProposal)
    assert result.rendered_text == expected


def test_selection_replacement_quote_role_ignores_selected_text() -> None:
    result = render_case(
        "open quote hello",
        left_text="note",
        right_text="",
        left_edge="contiguous",
        right_edge="document_edge",
        replacing_selection=True,
        selected_text='misleading"',
    ).result

    assert isinstance(result, TextInsertionProposal)
    assert result.rendered_text == ' "hello'


@pytest.mark.parametrize(
    ("spoken", "entry_id"),
    [
        ("coma", "comma"),
        ("camo", "comma"),
        ("colin", "colon"),
        ("pound sign", "pound_sign"),
        ("per cent sign", "percent_sign"),
    ],
)
def test_homophone_aliases_resolve_to_their_canonical_entry(
    spoken: str,
    entry_id: str,
) -> None:
    catalog = load_default_spoken_punctuation_catalog()
    canonical = catalog.entry_for(entry_id)

    matches = find_spoken_punctuation(spoken, catalog)

    assert len(matches) == 1
    assert matches[0].entry is canonical
    assert matches[0].character_start == 0
    assert matches[0].character_end == len(spoken)


@pytest.mark.parametrize(
    ("spoken", "entry_id"),
    [
        ("open paren", "open_parenthesis"),
        ("open parent", "open_parenthesis"),
        ("open parenthesis", "open_parenthesis"),
        ("close paren", "close_parenthesis"),
        ("close parent", "close_parenthesis"),
        ("close parenthesis", "close_parenthesis"),
    ],
)
def test_parenthesis_spoken_forms_resolve_to_their_canonical_entry(
    spoken: str,
    entry_id: str,
) -> None:
    catalog = load_default_spoken_punctuation_catalog()

    matches = find_spoken_punctuation(spoken, catalog)

    assert len(matches) == 1
    assert matches[0].entry is catalog.entry_for(entry_id)
    assert matches[0].character_start == 0
    assert matches[0].character_end == len(spoken)


@pytest.mark.parametrize("spoken", ["coma", "camo", "colin"])
def test_literal_still_dictates_a_reserved_homophone(spoken: str) -> None:
    result = render_case(
        spoken,
        app="code", insertion_policy_default="exact",
        directive_ids=("literal_next",),
    ).result

    assert isinstance(result, TextInsertionProposal)
    assert result.rendered_text == spoken


def test_exclamation_aliases_resolve_to_the_same_entry() -> None:
    catalog = load_default_spoken_punctuation_catalog()

    matches = find_spoken_punctuation(
        "ex tag x tag hex tag exclamation mark",
        catalog,
    )

    assert [value.entry.id for value in matches] == ["exclamation_mark"] * 4
    assert [(value.token_start, value.token_end) for value in matches] == [
        (0, 2),
        (2, 4),
        (4, 6),
        (6, 8),
    ]


def test_structured_join_owns_only_its_adjacent_separator() -> None:
    result = render_case(
        "before hello period world after",
        app="code", insertion_policy_default="exact",
    ).result

    assert isinstance(result, TextInsertionProposal)
    assert result.rendered_text == "before hello. world after"


def test_longest_match_selects_multiword_punctuation() -> None:
    catalog = load_default_spoken_punctuation_catalog()

    matches = find_spoken_punctuation(
        "question mark exclamation mark",
        catalog,
    )

    assert [value.entry.id for value in matches] == [
        "question_mark",
        "exclamation_mark",
    ]
    assert [(value.token_start, value.token_end) for value in matches] == [
        (0, 2),
        (2, 4),
    ]


def test_period_and_dot_share_output_but_not_join_metadata() -> None:
    catalog = load_default_spoken_punctuation_catalog()
    period = catalog.entry_for("period")
    dot = catalog.entry_for("dot")

    assert period.output == dot.output == "."
    assert period.join_right == "policy"
    assert dot.join_right == "join"

    result = render_case("hello period world", app="code", insertion_policy_default="exact").result
    assert isinstance(result, TextInsertionProposal)
    transform = next(
        value
        for value in result.applied_transforms
        if value.transform == "spoken_punctuation"
    )
    assert transform.origin_id == "spoken_punctuation:period"
    assert transform.target_kind == "punctuation"
    assert transform.join_left == "join"
    assert transform.join_right == "policy"
    assert (transform.input_text, transform.output_text) == ("period", ".")


def test_literal_veto_bypasses_one_punctuation_conversion() -> None:
    result = render_case(
        "comma comma",
        app="code", insertion_policy_default="exact",
        directive_ids=("literal_next",),
    ).result

    assert isinstance(result, TextInsertionProposal)
    assert result.rendered_text == "comma,"
    assert result.one_shot_slots_to_consume_on_success == frozenset(
        {"next_literal"}
    )


def test_no_space_suppression_is_independent_of_dot_join_metadata() -> None:
    """One paired word-boundary fixture, with and without pending `no space`.

    The pair must differ by exactly the one inferred boundary, and `dot com`
    must reach `.com` through the punctuation entry's join metadata rather
    than by consuming a pending no-space.
    """

    without = render_case(
        "world",
        left_text="hello",
        left_edge="contiguous",
    ).result
    with_no_space = render_case(
        "world",
        left_text="hello",
        left_edge="contiguous",
        directive_ids=("no_space",),
    ).result

    assert isinstance(without, TextInsertionProposal)
    assert isinstance(with_no_space, TextInsertionProposal)
    assert without.rendered_text == " world"
    assert with_no_space.rendered_text == "world"
    assert without.one_shot_slots_to_consume_on_success == frozenset()
    assert with_no_space.one_shot_slots_to_consume_on_success == frozenset(
        {"next_boundary_spacing"}
    )
    assert (
        with_no_space.boundary_decisions[0].status == "suppressed_by_no_space"
    )

    dot_without = render_case(
        "dot com",
        left_text="hello",
        left_edge="contiguous",
    ).result
    dot_with_no_space = render_case(
        "dot com",
        left_text="hello",
        left_edge="contiguous",
        directive_ids=("no_space",),
    ).result

    assert isinstance(dot_without, TextInsertionProposal)
    assert isinstance(dot_with_no_space, TextInsertionProposal)
    assert dot_without.rendered_text == dot_with_no_space.rendered_text == ".com"
    assert dot_without.one_shot_slots_to_consume_on_success == frozenset()
    assert dot_with_no_space.one_shot_slots_to_consume_on_success == frozenset()
    assert (
        dot_with_no_space.boundary_decisions[0].status != "suppressed_by_no_space"
    )


@pytest.mark.parametrize(
    ("spoken", "rendered"),
    [
        ("hello period world", "Hello. World"),
        ("hello question mark world", "Hello? World"),
        ("hello exclamation mark world", "Hello! World"),
        ("hello ex tag world", "Hello! World"),
        ("hello comma world", "Hello, world"),
        ("hello colon world", "Hello: world"),
        ("hello semicolon world", "Hello; world"),
        ("hello semi world", "Hello; world"),
        ("hello semite world", "Hello; world"),
        ("hello period world period again", "Hello. World. Again"),
        ("hello period 42 world", "Hello. 42 World"),
        ("hello period", "Hello."),
    ],
)
def test_spoken_terminal_punctuation_starts_a_sentence_inside_one_payload(
    spoken: str,
    rendered: str,
) -> None:
    result = render_case(spoken).result

    assert isinstance(result, TextInsertionProposal)
    assert result.rendered_text == rendered


def test_one_payload_matches_the_same_prose_split_across_utterances() -> None:
    single = render_case("hello period hello").result
    first = render_case("hello period").result
    assert isinstance(first, TextInsertionProposal)
    second = render_case(
        "hello",
        left_text=first.rendered_text,
        left_edge="contiguous",
    ).result

    assert isinstance(single, TextInsertionProposal)
    assert isinstance(second, TextInsertionProposal)
    assert single.rendered_text == "Hello. Hello"
    assert first.rendered_text + second.rendered_text == single.rendered_text


def test_joined_dot_and_recognized_literals_are_not_sentence_boundaries() -> None:
    joined = render_case("hello dot com").result
    literal_text = render_case("Hello.World").result

    assert isinstance(joined, TextInsertionProposal)
    assert isinstance(literal_text, TextInsertionProposal)
    assert joined.rendered_text == "Hello.com"
    assert literal_text.rendered_text == "Hello.World"


def test_literal_escape_only_suppresses_the_next_payload_token() -> None:
    result = render_case(
        "hello period world",
        directive_ids=("literal_next",),
    ).result

    assert isinstance(result, TextInsertionProposal)
    assert result.rendered_text == "Hello. World"


@pytest.mark.parametrize(
    ("kwargs", "rendered"),
    [
        (
            {"app": "code", "insertion_policy_default": "exact"},
            "hello. world",
        ),
        ({"directive_ids": ("all_caps_on",)}, "HELLO. WORLD"),
    ],
)
def test_exact_policy_and_persistent_caps_own_their_payload_casing(
    kwargs: dict[str, object],
    rendered: str,
) -> None:
    result = render_case("hello period world", **kwargs).result  # type: ignore[arg-type]

    assert isinstance(result, TextInsertionProposal)
    assert result.rendered_text == rendered


def test_intra_payload_sentence_start_reports_its_own_rule_provenance() -> None:
    result = render_case("hello period world").result

    assert isinstance(result, TextInsertionProposal)
    assert [
        (change.kind, change.rule_id) for change in result.implicit_changes
    ] == [
        ("sentence_capitalization", "capitalization.sentence_initial_caps"),
        ("sentence_capitalization", "capitalization.after_terminal_punctuation"),
    ]
    assert [
        (transform.transform, transform.character_index)
        for transform in result.applied_transforms
        if transform.transform == "capitalize_initial"
    ] == [("capitalize_initial", 0), ("capitalize_initial", 7)]


def test_disabled_terminal_punctuation_guideline_keeps_the_payload_lowercase() -> None:
    case = render_case("hello period world")
    disabled = replace(
        case.guidelines,
        values=replace(
            case.guidelines.values,
            capitalization=CapitalizationGuidelines(
                sentence_initial_caps=True,
                after_terminal_punctuation=False,
            ),
        ),
    )

    result = TextRenderer().render(
        TextRenderRequest(
            identity=case.identity,
            plan=case.plan,
            directive_transition=case.transition,
            insertion_policy=case.policy,
            guidelines=disabled,
            insertion_context=case.insertion_context,
            configuration_generation=GENERATION,
        )
    )

    assert isinstance(result, TextInsertionProposal)
    assert result.rendered_text == "Hello. world"


def test_embedded_line_break_is_not_a_sentence_terminal() -> None:
    """`new line` matches Dragon's: it breaks without capitalizing what follows.

    Sentence-initial caps still apply to the payload's own first word, so the
    distinguishing assertion is that `world` stays lowercase where `period`
    would have raised it.
    """

    broken = render_case("hello new line world").result
    terminated = render_case("hello period world").result

    assert isinstance(broken, TextInsertionProposal)
    assert isinstance(terminated, TextInsertionProposal)
    assert broken.rendered_text == "Hello\nworld"
    assert terminated.rendered_text == "Hello. World"
    assert not [
        change
        for change in broken.implicit_changes
        if change.rule_id == "capitalization.after_terminal_punctuation"
    ]


def test_line_break_reports_punctuation_provenance_with_join_metadata() -> None:
    result = render_case("hello new line world", app="code", insertion_policy_default="exact").result

    assert isinstance(result, TextInsertionProposal)
    transform = next(
        value
        for value in result.applied_transforms
        if value.transform == "spoken_punctuation"
    )
    assert transform.origin_id == "spoken_punctuation:new_line"
    assert transform.target_kind == "punctuation"
    assert (transform.join_left, transform.join_right) == ("join", "join")


def test_collapsed_line_break_alias_resolves_to_the_same_entry() -> None:
    """Quality recognition rewrites `new line` to `newline`; both must break.

    The regression this pins: the collapsed single-token form used to miss the
    catalog entirely, so the utterance fell through to plain dictation and typed
    the word instead of realizing an Enter tap.
    """

    catalog = load_default_spoken_punctuation_catalog()

    collapsed = find_spoken_punctuation("hello newline world", catalog)
    spaced = find_spoken_punctuation("hello new line world", catalog)

    assert [value.entry.id for value in collapsed] == ["new_line"]
    assert [value.entry.id for value in spaced] == ["new_line"]
    assert (collapsed[0].token_start, collapsed[0].token_end) == (1, 2)
    assert (spaced[0].token_start, spaced[0].token_end) == (1, 3)


def test_spaced_line_break_phrase_wins_over_the_collapsed_alias() -> None:
    """Longest-match ordering must not let `newline` shadow a `new line` span."""

    catalog = load_default_spoken_punctuation_catalog()

    matches = find_spoken_punctuation("new line newline new line", catalog)

    assert [value.entry.id for value in matches] == ["new_line"] * 3
    assert [(value.token_start, value.token_end) for value in matches] == [
        (0, 2),
        (2, 3),
        (3, 5),
    ]


def test_literal_still_dictates_the_line_break_phrase() -> None:
    result = render_case(
        "new line",
        app="code", insertion_policy_default="exact",
        directive_ids=("literal_next",),
    ).result

    assert isinstance(result, TextInsertionProposal)
    assert result.rendered_text == "new line"


@pytest.mark.parametrize("output", ["\t", "\r", "a b"])
def test_catalog_rejects_every_whitespace_output_except_space_and_line_feed(
    output: str,
) -> None:
    raw: dict[str, object] = {
        "schema_version": 1,
        "locale": "en-US",
        "category": {"id": "test", "label": "Test"},
        "spoken_punctuation": {
            "candidate": {
                "spoken": ["some phrase"],
                "output": output,
                "join_left": "join",
                "join_right": "join",
            },
        },
    }

    with pytest.raises(ValueError, match="output is invalid or oversized"):
        spoken_punctuation_catalog_from_data(deepcopy(raw))


def test_catalog_accepts_a_line_feed_output() -> None:
    catalog = load_default_spoken_punctuation_catalog()

    assert catalog.entry_for("new_line").output == "\n"


def test_catalog_accepts_the_spoken_space_alias() -> None:
    catalog = load_default_spoken_punctuation_catalog()

    assert catalog.entry_for("space").output == " "
    matches = find_spoken_punctuation("space bar", catalog)
    assert [value.entry.id for value in matches] == ["space"]
    matches = find_spoken_punctuation("spacebar", catalog)
    assert [value.entry.id for value in matches] == ["space"]


def test_catalog_rejects_more_than_the_reviewed_entry_bound() -> None:
    raw: dict[str, object] = {
        "schema_version": 1,
        "locale": "en-US",
        "category": {"id": "test", "label": "Test"},
        "spoken_punctuation": {
            f"mark_{index}": {
                "spoken": [f"mark {index}"],
                "output": ".",
                "join_left": "join",
                "join_right": "join",
            }
            for index in range(SPOKEN_PUNCTUATION_MAX_ENTRIES + 1)
        },
    }

    with pytest.raises(ValueError, match="exceeds its bound"):
        spoken_punctuation_catalog_from_data(raw)


def test_catalog_rejects_more_than_the_reviewed_pattern_bound() -> None:
    raw: dict[str, object] = {
        "schema_version": 1,
        "locale": "en-US",
        "category": {"id": "test", "label": "Test"},
        "spoken_punctuation": {
            "mark": {
                "spoken": [
                    f"mark {index}"
                    for index in range(SPOKEN_PUNCTUATION_MAX_PATTERNS + 1)
                ],
                "output": ".",
                "join_left": "join",
                "join_right": "join",
            },
        },
    }

    with pytest.raises(ValueError, match="exceeds the spoken form bound"):
        spoken_punctuation_catalog_from_data(raw)


def test_catalog_rejects_non_equivalent_phrase_ambiguity() -> None:
    raw: dict[str, object] = {
        "schema_version": 1,
        "locale": "en-US",
        "category": {"id": "test", "label": "Test"},
        "spoken_punctuation": {
            "one": {
                "spoken": ["same phrase"],
                "output": ",",
                "join_left": "join",
                "join_right": "policy",
            },
            "two": {
                "spoken": ["same phrase"],
                "output": ".",
                "join_left": "join",
                "join_right": "join",
            },
        },
    }

    with pytest.raises(ValueError, match="ambiguous"):
        spoken_punctuation_catalog_from_data(deepcopy(raw))
