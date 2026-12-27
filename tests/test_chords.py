# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

import pytest

from voice_muffin.commands.chords import (
    canonical_key_name,
    format_chord,
    parse_chord,
    parse_key_sequence,
    resolve_spoken_chord,
    spoken_key_chord_vocabulary,
)


def assert_chord(text: str, key: str, mods: set[str] | None = None) -> None:
    segment = parse_chord(text)

    assert segment.chord.key == key
    assert segment.chord.mods == frozenset(mods or set())
    assert segment.direction == "tap"


@pytest.mark.parametrize(
    ("text", "key", "mods"),
    [
        ("c-z", "z", {"ctrl"}),
        ("cs-end", "end", {"ctrl", "shift"}),
        ("delete", "del", set()),
        ("pagedown", "pgdown", set()),
        ("pageup", "pgup", set()),
        ("f12", "f12", set()),
        ("np1", "np1", set()),
        ("quote", "quote", set()),
        ("lbracket", "lbracket", set()),
        ("period", "period", set()),
    ],
)
def test_parse_chord_accepts_canonical_keys_and_aliases(
    text: str,
    key: str,
    mods: set[str],
) -> None:
    assert_chord(text, key, mods)


def test_parse_chord_preserves_repeat_expr() -> None:
    segment = parse_chord("s-down:{n}")

    assert segment.chord.key == "down"
    assert segment.chord.mods == frozenset({"shift"})
    assert segment.repeat == "{n}"
    assert segment.interval_ms is None


def test_parse_chord_parses_interval_ms() -> None:
    segment = parse_chord("tab/50ms")

    assert segment.chord.key == "tab"
    assert segment.interval_ms == 50


def test_parse_key_sequence_parses_segments() -> None:
    segments = parse_key_sequence("alt:down/50ms, tab:{n}/50ms, alt:up")

    assert len(segments) == 3
    assert segments[0].chord.key == "alt"
    assert segments[0].direction == "down"
    assert segments[0].interval_ms == 50
    assert segments[1].chord.key == "tab"
    assert segments[1].repeat == "{n}"
    assert segments[1].interval_ms == 50
    assert segments[2].chord.key == "alt"
    assert segments[2].direction == "up"


def test_parse_chord_rejects_bare_centisecond_timing() -> None:
    with pytest.raises(ValueError, match="ms suffix"):
        parse_chord("tab/5")


def test_parse_chord_rejects_non_modifier_hold_release() -> None:
    with pytest.raises(ValueError, match="Modifier hold/release"):
        parse_chord("a:down")


@pytest.mark.parametrize(
    ("phrase", "formatted"),
    [
        ("control zed", "c-z"),
        ("control shift end", "cs-end"),
        ("page up", "pgup"),
        ("space bar", "space"),
        ("spacebar", "space"),
        ("back", "backspace"),
        ("f one", "f1"),
        ("f for", "f4"),
        ("f 4", "f4"),
        ("F13", "f13"),
        ("f thirteen", "f13"),
        ("f twenty one", "f21"),
        ("f 24", "f24"),
        ("control shift f twenty for", "cs-f24"),
        ("control f fore", "c-f4"),
        ("control for", "c-4"),
        ("alt 4", "a-4"),
        ("o", "o"),
        ("control o", "c-o"),
        ("alpha", "a"),
        ("control shift bravo", "cs-b"),
        ("alt x ray", "a-x"),
        ("windows foxtrot", "w-f"),
    ],
)
def test_resolve_spoken_chord(phrase: str, formatted: str) -> None:
    assert format_chord(resolve_spoken_chord(phrase)) == formatted


@pytest.mark.parametrize(
    "digit, word",
    tuple(enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"])),
)
def test_spoken_number_keys_accept_words_and_literal_digits(digit: int, word: str) -> None:
    assert resolve_spoken_chord(word).key == str(digit)
    assert resolve_spoken_chord(str(digit)).key == str(digit)


@pytest.mark.parametrize(
    "word, digit",
    [
        ("won", "1"),
        ("on", "1"),
        ("to", "2"),
        ("too", "2"),
        ("tree", "3"),
        ("for", "4"),
        ("fore", "4"),
        ("ate", "8"),
    ],
)
def test_spoken_number_keys_repair_reviewed_homophones(word: str, digit: str) -> None:
    assert resolve_spoken_chord(word).key == digit


@pytest.mark.parametrize(
    "phrase",
    [
        "control shift", "control frobnicate", "control zed extra", "10", "04",
        "f 0", "f 25", "f twenty five", "F25", "for details",
    ],
)
def test_resolve_spoken_chord_rejects_invalid_phrases(phrase: str) -> None:
    with pytest.raises(ValueError):
        resolve_spoken_chord(phrase)


def test_spoken_chord_vocabulary_uses_vosk_lexical_forms() -> None:
    words = set(spoken_key_chord_vocabulary())

    assert {"back", "one", "twelve", "thirteen", "twenty"} <= words
    assert "f24" not in words
    assert "backspace" not in words
    assert not any(word.isdecimal() for word in words)
    assert {"for", "fore", "won", "on", "to", "too", "tree", "ate"}.isdisjoint(words)


def test_spoken_chord_vocabulary_restricts_nato_words_with_their_keys() -> None:
    assert spoken_key_chord_vocabulary(
        allowed_keys={"a", "x"},
        allowed_modifiers={"ctrl"},
    ) == ("a", "alpha", "control", "ctrl", "ray", "x")
    assert spoken_key_chord_vocabulary(
        allowed_keys={"up"},
        allowed_modifiers=(),
    ) == ("arrow", "up")


def test_canonical_key_name_rejects_unknown_key() -> None:
    with pytest.raises(ValueError, match="Unknown key"):
        canonical_key_name("frobnicate")
