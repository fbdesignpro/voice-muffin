# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from typing import Any

from voice_muffin.commands.matcher import CommandMatcher, normalize_utterance
from voice_muffin.commands.model import CommandSpec, SlotSpec, SlotType, TokenSpan


def slot(name: str, slot_type: SlotType, **kwargs: Any) -> SlotSpec:
    return SlotSpec(name=name, type=slot_type, **kwargs)


def spec(
    command_id: str,
    spoken: list[str],
    slots: dict[str, SlotSpec] | None = None,
    priority: int = 0,
    active: bool = True,
) -> CommandSpec:
    return CommandSpec(
        id=command_id,
        spoken_patterns=tuple(spoken),
        slots=slots or {},
        steps=(),
        priority=priority,
        active=active,
    )


def test_normalize_utterance_casefolds_and_splits_text() -> None:
    assert normalize_utterance("  UP   Five ") == ("up", "five")


def test_up_uses_default_count_when_optional_integer_is_absent() -> None:
    matcher = CommandMatcher(
        [
            spec(
                "cursor.up",
                ["up [<n>]"],
                {"n": slot("n", "integer", min=1, max=99, default=1)},
            )
        ]
    )

    matches = matcher.match("up")

    assert len(matches) == 1
    assert matches[0].command_id == "cursor.up"
    assert matches[0].slot_values == {"n": 1}


def test_up_captures_optional_integer() -> None:
    matcher = CommandMatcher(
        [
            spec(
                "cursor.up",
                ["up [<n>]"],
                {"n": slot("n", "integer", min=1, max=99, default=1)},
            )
        ]
    )

    matches = matcher.match("up five")

    assert len(matches) == 1
    assert matches[0].command_id == "cursor.up"
    assert matches[0].slot_values == {"n": 5}


def test_integer_slot_range_failure_leaves_utterance_unmatched() -> None:
    matcher = CommandMatcher(
        [
            spec(
                "cursor.up",
                ["up [<n>]"],
                {"n": slot("n", "integer", min=1, max=10, default=1)},
            )
        ]
    )

    assert matcher.match("up twenty five") == []


def test_delete_this_line_and_delete_three_lines_match_nested_optional_alternatives() -> None:
    matcher = CommandMatcher(
        [
            spec(
                "edit.delete_lines",
                ["delete [<n> | this] (line | lines)"],
                {"n": slot("n", "integer", min=1, max=99)},
            )
        ]
    )

    this_line = matcher.match("delete this line")
    three_lines = matcher.match("delete three lines")

    assert len(this_line) == 1
    assert this_line[0].command_id == "edit.delete_lines"
    assert this_line[0].slot_values == {}
    assert len(three_lines) == 1
    assert three_lines[0].command_id == "edit.delete_lines"
    assert three_lines[0].slot_values == {"n": 3}


def test_optional_trailing_dictation_can_be_absent_or_present() -> None:
    matcher = CommandMatcher(
        [
            spec(
                "edit.semi_continue",
                ["semi [<text>]"],
                {"text": slot("text", "dictation")},
            )
        ]
    )

    semi = matcher.match("semi")
    semi_text = matcher.match("semi continue processing")

    assert len(semi) == 1
    assert semi[0].slot_values == {}
    assert len(semi_text) == 1
    assert semi_text[0].slot_values == {"text": ("continue", "processing")}


def test_unmatched_utterance_returns_no_matches() -> None:
    matcher = CommandMatcher([spec("cursor.up", ["up"], {})])

    assert matcher.match("down") == []


def test_top_level_alternatives_match_expected_utterances() -> None:
    matcher = CommandMatcher(
        [
            spec("operator.not_equal", ["(not equals) | (not equal) [to]"]),
            spec("alias.commie", ["come e | commie"]),
        ]
    )

    assert matcher.match("not equals")[0].command_id == "operator.not_equal"
    assert matcher.match("not equal to")[0].command_id == "operator.not_equal"
    assert matcher.match("commie")[0].command_id == "alias.commie"


def test_more_literal_tokens_rank_before_higher_priority_slot_match() -> None:
    matcher = CommandMatcher(
        [
            spec(
                "open.any",
                ["open <target>"],
                {"target": slot("target", "choice", choices={"settings": "settings"})},
                priority=100,
            ),
            spec("open.settings", ["open settings"], priority=0),
        ]
    )

    matches = matcher.match("open settings")

    assert [match.command_id for match in matches] == ["open.settings", "open.any"]
    assert [match.literal_tokens_matched for match in matches] == [2, 1]


def test_priority_breaks_literal_count_ties() -> None:
    matcher = CommandMatcher(
        [
            spec("snap.low", ["snap"], priority=1),
            spec("snap.high", ["snap"], priority=5),
        ]
    )

    assert [match.command_id for match in matcher.match("snap")] == ["snap.high", "snap.low"]


def test_key_chord_slot_captures_spoken_chords() -> None:
    matcher = CommandMatcher(
        [
            spec(
                "key.press",
                ["press <keys>"],
                {"keys": slot("keys", "key_chord")},
            )
        ]
    )

    enter = matcher.match("press enter")[0].slot_values["keys"]
    control_shift_end = matcher.match("press control shift end")[0].slot_values["keys"]
    control_zed = matcher.match("press control zed")[0].slot_values["keys"]

    assert enter.key == "enter"
    assert enter.mods == frozenset()
    assert control_shift_end.key == "end"
    assert control_shift_end.mods == frozenset({"ctrl", "shift"})
    assert control_zed.key == "z"
    assert control_zed.mods == frozenset({"ctrl"})


def restricted_navigation_matcher() -> CommandMatcher:
    return CommandMatcher(
        [
            spec(
                "nav.modified",
                ["<chord> [<n>]"],
                {
                    "chord": slot(
                        "chord",
                        "key_chord",
                        allowed_keys=frozenset({"up", "down", "home", "pgdown"}),
                        allowed_modifiers=frozenset({"ctrl", "shift"}),
                        require_modifier=True,
                    ),
                    "n": slot("n", "integer", min=1, max=99, default=1),
                },
            )
        ]
    )


def test_key_chord_slot_requires_a_modifier_when_declared() -> None:
    matcher = restricted_navigation_matcher()

    assert matcher.match("down") == []
    assert matcher.match("down three") == []
    assert matcher.match("shift down")[0].slot_values["chord"].mods == frozenset({"shift"})


def test_key_chord_slot_rejects_keys_outside_its_allowed_set() -> None:
    matcher = restricted_navigation_matcher()

    assert matcher.match("shift a") == []
    assert matcher.match("shift alpha") == []
    assert matcher.match("control x ray") == []
    assert matcher.match("shift enter") == []
    assert matcher.match("shift for") == []
    assert matcher.match("shift 4") == []
    assert matcher.match("shift page down")[0].slot_values["chord"].key == "pgdown"


def test_key_chord_slot_rejects_modifiers_outside_its_allowed_set() -> None:
    matcher = restricted_navigation_matcher()

    assert matcher.match("alt home") == []
    assert matcher.match("windows home") == []
    assert matcher.match("control shift home")[0].slot_values["chord"].mods == frozenset(
        {"ctrl", "shift"}
    )


def test_restricted_key_chord_slot_still_captures_a_trailing_count() -> None:
    matcher = restricted_navigation_matcher()

    match = matcher.match("control shift up seven")[0]

    assert match.slot_values["chord"].key == "up"
    assert match.slot_values["chord"].mods == frozenset({"ctrl", "shift"})
    assert match.slot_values["n"] == 7


def test_unrestricted_key_chord_slot_keeps_matching_every_chord() -> None:
    matcher = CommandMatcher(
        [spec("key.press", ["press <keys>"], {"keys": slot("keys", "key_chord")})]
    )

    assert matcher.match("press a")[0].slot_values["keys"].key == "a"
    assert matcher.match("press alt home")[0].slot_values["keys"].mods == frozenset({"alt"})


def test_key_chord_number_repair_is_typed_and_does_not_outrank_exact_matches() -> None:
    matcher = CommandMatcher(
        [
            spec("key.press", ["press <keys>"], {"keys": slot("keys", "key_chord")}, priority=5),
            spec(
                "literal.for",
                ["press <word>"],
                {"word": slot("word", "choice", choices={"for": "literal"})},
            ),
        ]
    )

    exact, repaired = matcher.match("press for")
    assert exact.command_id == "literal.for"
    assert repaired.command_id == "key.press"
    assert repaired.slot_values["keys"].key == "4"
    (repair,) = repaired.repairs
    assert repair.kind == "integer_homophone"
    assert repair.slot_name == "keys"
    assert repair.token_span == TokenSpan(1, 2)
    assert repair.observed_tokens == ("for",)
    assert repair.canonical_tokens == ("four",)
    assert repaired.apply_repairs("press for") == "press four"

    modified = matcher.match("press control f for")[0]
    assert modified.slot_values["keys"].key == "f4"
    assert modified.repairs[0].token_span == TokenSpan(1, 4)
    assert modified.apply_repairs("press control f for") == "press control f four"
    assert matcher.match("press 4")[0].repairs == ()
    assert matcher.match("press o")[0].repairs == ()


def test_choice_slot_prefers_longest_spoken_phrase() -> None:
    matcher = CommandMatcher(
        [
            spec(
                "file.open",
                ["open <target> now"],
                {
                    "target": slot(
                        "target",
                        "choice",
                        choices={"new": "short", "new file": "long"},
                    )
                },
            )
        ]
    )

    matches = matcher.match("open new file now")

    assert len(matches) == 1
    assert matches[0].slot_values == {"target": "long"}


def test_inactive_commands_are_still_matched() -> None:
    matcher = CommandMatcher([spec("future.command", ["future thing"], active=False)])

    matches = matcher.match("future thing")

    assert len(matches) == 1
    assert matches[0].command_id == "future.command"


def test_range_matching_reuses_optional_slots_at_exact_token_boundaries() -> None:
    matcher = CommandMatcher(
        [
            spec(
                "cursor.up",
                ["up [<n>]"],
                {"n": slot("n", "integer", min=1, max=99, default=1)},
            ),
            spec(
                "cursor.down",
                ["down [<n>]"],
                {"n": slot("n", "integer", min=1, max=99, default=1)},
            ),
        ]
    )
    tokens = ("up", "two", "down", "three")

    first = matcher.match_from(tokens, 0, closed_only=True)
    second = matcher.match_from(tokens, 2, closed_only=True)

    assert [value.token_span.end for value in first] == [1, 2]
    assert [value.match.slot_values for value in first] == [{"n": 1}, {"n": 2}]
    assert [value.token_span.end for value in second] == [3, 4]
    assert [value.match.slot_values for value in second] == [{"n": 1}, {"n": 3}]


def test_closed_range_matching_excludes_patterns_containing_open_tail_slots() -> None:
    matcher = CommandMatcher(
        [
            spec(
                "say",
                ["say <text>"],
                {"text": slot("text", "dictation")},
            )
        ]
    )

    assert matcher.match("say hello")
    assert matcher.match_from("say hello", 0, closed_only=True) == []


def test_integer_homophone_repair_is_typed_and_preserves_candidate_coordinates() -> None:
    matcher = CommandMatcher(
        [
            spec(
                "cursor.up",
                ["up <n>"],
                {"n": slot("n", "integer", min=1, max=99)},
            ),
            spec("literal.gap_two", ["gap two"]),
        ]
    )

    repaired = matcher.match("up twenty for")

    assert len(repaired) == 1
    assert repaired[0].slot_values == {"n": 24}
    assert repaired[0].repair_cost == 1
    assert len(repaired[0].repairs) == 1
    repair = repaired[0].repairs[0]
    assert repair.slot_name == "n"
    assert repair.token_span == TokenSpan(1, 3)
    assert repair.observed_tokens == ("twenty", "for")
    assert repair.canonical_tokens == ("twenty", "four")
    assert matcher.match("gap to") == []


def test_integer_homophone_policy_and_range_apply_to_repaired_values() -> None:
    enabled = CommandMatcher(
        [spec("enabled", ["pick <n>"], {"n": slot("n", "integer", min=3, max=4)})]
    )
    disabled = CommandMatcher(
        [
            spec(
                "disabled",
                ["pick <n>"],
                {
                    "n": slot(
                        "n",
                        "integer",
                        min=3,
                        max=4,
                        homophone_repair=False,
                    )
                },
            )
        ]
    )

    assert enabled.match("pick tree")[0].slot_values == {"n": 3}
    assert enabled.match("pick for")[0].slot_values == {"n": 4}
    assert enabled.match("pick ate") == []
    assert disabled.match("pick for") == []
    assert disabled.match("pick four")[0].repair_cost == 0


def test_unrepaired_full_literal_match_ranks_before_repaired_integer_match() -> None:
    matcher = CommandMatcher(
        [
            spec(
                "numeric",
                ["switch <n>"],
                {"n": slot("n", "integer", min=1, max=99)},
                priority=100,
            ),
            spec("literal", ["switch to"], priority=0),
        ]
    )

    matches = matcher.match("switch to")

    assert [match.command_id for match in matches] == ["literal", "numeric"]
    assert [match.repair_cost for match in matches] == [0, 1]


def test_repeated_integer_slot_keeps_each_truthful_repair_range() -> None:
    matcher = CommandMatcher(
        [
            spec(
                "same",
                ["same <n> then <n>"],
                {"n": slot("n", "integer", min=1, max=99)},
            )
        ]
    )

    match = matcher.match("same to then too")[0]

    assert match.slot_values == {"n": 2}
    assert match.repair_cost == 2
    assert [repair.token_span for repair in match.repairs] == [
        TokenSpan(1, 2),
        TokenSpan(3, 4),
    ]
    assert match.apply_repairs("Same to then too") == "Same two then two"


def test_unknown_token_is_never_repaired_as_an_integer() -> None:
    matcher = CommandMatcher(
        [spec("numeric", ["pick <n>"], {"n": slot("n", "integer")})]
    )

    assert matcher.match(("pick", "[unk]")) == []
