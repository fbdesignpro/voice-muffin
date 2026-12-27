# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The pointer-verb prefix shared by the Grid and Show overlay lanes."""

from __future__ import annotations

import pytest

from voice_muffin.recognition.overlay_actions import (
    DEFAULT_POINTER_ACTION,
    OVERLAY_ACTION_VOCABULARY,
    PointerAction,
    parse_pointer_prefix,
)


def _parse(phrase: str):
    return parse_pointer_prefix(phrase.split())


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("target", PointerAction()),
        ("click target", PointerAction()),
        ("left target", PointerAction()),
        ("left click target", PointerAction()),
        ("double target", PointerAction(click_count=2)),
        ("right target", PointerAction(button="right")),
        ("write target", PointerAction(button="right")),
        ("middle target", PointerAction(button="middle")),
        ("move target", PointerAction(kind="move")),
        ("control click target", PointerAction(modifiers=("ctrl",))),
        ("ctrl click target", PointerAction(modifiers=("ctrl",))),
        ("shift alt click target", PointerAction(modifiers=("alt", "shift"))),
        ("alt shift click target", PointerAction(modifiers=("alt", "shift"))),
        ("control shift double target", PointerAction(click_count=2, modifiers=("ctrl", "shift"))),
        ("control right click target", PointerAction(button="right", modifiers=("ctrl",))),
    ],
)
def test_prefix_resolves_every_supported_verb(phrase, expected):
    prefix = _parse(phrase)
    assert prefix.action == expected
    assert prefix.body == ("target",)
    assert prefix.reason is None


@pytest.mark.parametrize("verb", ["double", "left", "right", "write", "middle"])
def test_redundant_click_never_changes_the_action(verb):
    """Being more specific than necessary must resolve identically."""
    bare = _parse(f"{verb} target")
    spelled = _parse(f"{verb} click target")
    assert spelled.action == bare.action
    assert spelled.body == bare.body == ("target",)


def test_bare_prefix_leaves_an_empty_body():
    prefix = _parse("double click")
    assert prefix.action == PointerAction(click_count=2)
    assert prefix.body == ()


def test_default_action_is_a_plain_single_left_click():
    assert DEFAULT_POINTER_ACTION == PointerAction()
    assert DEFAULT_POINTER_ACTION == PointerAction("click", "left", 1, ())


@pytest.mark.parametrize(
    ("phrase", "reason"),
    [
        ("control control click target", "repeated_modifier"),
        ("ctrl control click target", "repeated_modifier"),
        ("control target", "modifier_requires_click"),
        ("control move target", "modifier_requires_click"),
        ("shift target", "modifier_requires_click"),
    ],
)
def test_malformed_prefixes_refuse_with_a_reason(phrase, reason):
    prefix = _parse(phrase)
    assert prefix.action is None
    assert prefix.reason == reason
    # A refusal returns the whole utterance so callers can still report it.
    assert prefix.body == tuple(phrase.split())


def test_move_does_not_consume_a_click_suffix():
    prefix = _parse("move click target")
    assert prefix.action == PointerAction(kind="move")
    assert prefix.body == ("click", "target")


def test_explicit_flag_tracks_whether_a_verb_was_spoken():
    assert not _parse("target").explicit
    assert _parse("click target").explicit
    assert _parse("write target").explicit


def test_vocabulary_covers_every_spoken_verb_and_modifier():
    assert {
        "click", "double", "left", "right", "write", "middle", "move",
        "control", "ctrl", "shift", "alt",
    } == set(OVERLAY_ACTION_VOCABULARY)


@pytest.mark.parametrize(
    "fields",
    [
        ("move", "right", 1, ()),
        ("move", "left", 2, ()),
        ("move", "left", 1, ("ctrl",)),
        ("click", "left", 3, ()),
        ("click", "left", 1, ("ctrl", "ctrl")),
        ("click", "left", 1, ("win",)),
        ("click", "back", 1, ()),
        ("drag", "left", 1, ()),
    ],
)
def test_invalid_actions_are_rejected(fields):
    with pytest.raises(ValueError):
        PointerAction(*fields)
