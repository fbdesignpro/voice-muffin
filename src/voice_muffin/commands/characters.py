# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

from voice_muffin.commands.model import CharacterSequence, CharacterSequenceItem
from voice_muffin.context.directive_state import CapsMode
from voice_muffin.spoken_letters import SPOKEN_LETTER_ALIASES
from voice_muffin.spoken_normalization import normalize_utterance

CharacterSequenceFailureCode: TypeAlias = Literal[
    "missing_characters",
    "unknown_item",
    "unknown_token",
    "dangling_modifier",
    "repeated_modifier",
    "ambiguous_item",
    "item_bound",
    "token_bound",
    "output_bound",
]
CHARACTER_VOCABULARY_LOCALE = "en-US"

CHARACTER_SEQUENCE_DEFAULT_MAX_ITEMS = 64
CHARACTER_SEQUENCE_MAX_TOKENS = 128
CHARACTER_SEQUENCE_MAX_OUTPUT_CHARS = 64


@dataclass(frozen=True)
class CharacterVocabularyItem:
    stable_id: str
    kind: Literal["character", "local_modifier"]
    spoken_patterns: tuple[str, ...]
    output: str

    def __post_init__(self) -> None:
        if not isinstance(self.stable_id, str) or not self.stable_id:
            raise ValueError("character vocabulary id must not be empty")
        if self.kind not in {"character", "local_modifier"}:
            raise ValueError("character vocabulary kind is invalid")
        if not isinstance(self.spoken_patterns, tuple) or not self.spoken_patterns:
            raise ValueError("character vocabulary spoken patterns are required")
        normalized = tuple(normalize_utterance(pattern) for pattern in self.spoken_patterns)
        if any(not value for value in normalized):
            raise ValueError("character vocabulary patterns must not be empty")
        if len(normalized) != len(set(normalized)):
            raise ValueError("character vocabulary contains a duplicate pattern")
        if self.kind == "character" and len(self.output) != 1:
            raise ValueError("character vocabulary output must be one character")
        if self.kind == "local_modifier" and self.output:
            raise ValueError("local character modifiers cannot output text")


@dataclass(frozen=True)
class CharacterSequenceParseFailure:
    code: CharacterSequenceFailureCode
    token_count: int
    item_count: int
    output_count: int

    def __post_init__(self) -> None:
        if self.code not in {
            "missing_characters",
            "unknown_item",
            "unknown_token",
            "dangling_modifier",
            "repeated_modifier",
            "ambiguous_item",
            "item_bound",
            "token_bound",
            "output_bound",
        }:
            raise ValueError(f"unsupported character-sequence failure code: {self.code!r}")
        for name in ("token_count", "item_count", "output_count"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"character-sequence failure {name} must be non-negative")


_DIGITS = (
    ("zero", "0"),
    ("one", "1"),
    ("two", "2"),
    ("three", "3"),
    ("four", "4"),
    ("five", "5"),
    ("six", "6"),
    ("seven", "7"),
    ("eight", "8"),
    ("nine", "9"),
)
_SYMBOLS = (
    ("underscore", ("underscore",), "_"),
    ("dash", ("dash", "hyphen"), "-"),
    ("dot", ("dot", "period"), "."),
    ("slash", ("slash",), "/"),
    ("backslash", ("backslash", "back slash"), "\\"),
    ("at", ("at",), "@"),
    ("hash", ("hash", "pound"), "#"),
    ("plus", ("plus",), "+"),
    ("star", ("star", "asterisk"), "*"),
    ("colon", ("colon",), ":"),
    ("semicolon", ("semicolon",), ";"),
    ("equals", ("equals",), "="),
)


def default_character_vocabulary() -> tuple[CharacterVocabularyItem, ...]:
    letters = tuple(
        CharacterVocabularyItem(
            stable_id=f"letter_{letter}",
            kind="character",
            spoken_patterns=patterns,
            output=letter,
        )
        for letter, patterns in SPOKEN_LETTER_ALIASES.items()
    )
    digits = tuple(
        CharacterVocabularyItem(
            stable_id=f"digit_{word}",
            kind="character",
            spoken_patterns=(word,),
            output=output,
        )
        for word, output in _DIGITS
    )
    symbols = tuple(
        CharacterVocabularyItem(
            stable_id=f"symbol_{stable_id}",
            kind="character",
            spoken_patterns=patterns,
            output=output,
        )
        for stable_id, patterns, output in _SYMBOLS
    )
    return (
        *letters,
        *digits,
        *symbols,
        CharacterVocabularyItem(
            stable_id="local_cap",
            kind="local_modifier",
            spoken_patterns=("cap",),
            output="",
        ),
    )


DEFAULT_CHARACTER_VOCABULARY = default_character_vocabulary()


def parse_character_sequence(
    value: str | tuple[str, ...],
    *,
    max_items: int = CHARACTER_SEQUENCE_DEFAULT_MAX_ITEMS,
    max_tokens: int = CHARACTER_SEQUENCE_MAX_TOKENS,
    max_output_chars: int = CHARACTER_SEQUENCE_MAX_OUTPUT_CHARS,
    vocabulary: tuple[CharacterVocabularyItem, ...] = DEFAULT_CHARACTER_VOCABULARY,
) -> CharacterSequence | CharacterSequenceParseFailure:
    tokens = normalize_utterance(value)
    if not tokens:
        return CharacterSequenceParseFailure("missing_characters", 0, 0, 0)
    if len(tokens) > max_tokens:
        return CharacterSequenceParseFailure(
            "token_bound",
            len(tokens),
            0,
            0,
        )
    if "[unk]" in tokens:
        return CharacterSequenceParseFailure(
            "unknown_token",
            len(tokens),
            0,
            0,
        )
    patterns = _validated_patterns(vocabulary)
    parsed_items: list[CharacterSequenceItem] = []
    characters: list[str] = []
    pending_cap = False
    index = 0
    while index < len(tokens):
        matches = [
            (pattern, item)
            for pattern, item in patterns
            if tokens[index : index + len(pattern)] == pattern
        ]
        if not matches:
            return CharacterSequenceParseFailure(
                "unknown_item",
                len(tokens),
                len(parsed_items),
                len(characters),
            )
        longest = max(len(pattern) for pattern, _ in matches)
        selected = [(pattern, item) for pattern, item in matches if len(pattern) == longest]
        semantic = {(item.kind, item.output) for _, item in selected}
        if len(semantic) != 1:
            return CharacterSequenceParseFailure(
                "ambiguous_item",
                len(tokens),
                len(parsed_items),
                len(characters),
            )
        pattern, item = min(
            selected,
            key=lambda value: (value[1].stable_id, value[0]),
        )
        if len(parsed_items) >= max_items:
            return CharacterSequenceParseFailure(
                "item_bound",
                len(tokens),
                len(parsed_items) + 1,
                len(characters),
            )
        if item.kind == "local_modifier":
            if pending_cap:
                return CharacterSequenceParseFailure(
                    "repeated_modifier",
                    len(tokens),
                    len(parsed_items) + 1,
                    len(characters),
                )
            pending_cap = True
            parsed_items.append(
                CharacterSequenceItem(
                    stable_id=item.stable_id,
                    kind="local_modifier",
                    output="",
                    spoken_token_count=len(pattern),
                )
            )
        else:
            if len(characters) >= max_output_chars:
                return CharacterSequenceParseFailure(
                    "output_bound",
                    len(tokens),
                    len(parsed_items) + 1,
                    len(characters) + 1,
                )
            characters.append(item.output)
            parsed_items.append(
                CharacterSequenceItem(
                    stable_id=item.stable_id,
                    kind="character",
                    output=item.output,
                    spoken_token_count=len(pattern),
                    local_cap_applied=pending_cap,
                )
            )
            pending_cap = False
        index += len(pattern)
    if pending_cap:
        return CharacterSequenceParseFailure(
            "dangling_modifier",
            len(tokens),
            len(parsed_items),
            len(characters),
        )
    if not characters:
        return CharacterSequenceParseFailure(
            "missing_characters",
            len(tokens),
            len(parsed_items),
            0,
        )
    return CharacterSequence(tuple(characters), tuple(parsed_items))


def render_character_sequence(
    sequence: CharacterSequence,
    *,
    persistent_caps: CapsMode = "normal",
) -> str:
    if not isinstance(sequence, CharacterSequence):
        raise TypeError("character rendering requires CharacterSequence")
    if persistent_caps not in {"normal", "initial", "upper", "lower"}:
        raise ValueError("character rendering persistent caps is invalid")
    rendered: list[str] = []
    for item in sequence.items:
        if item.kind != "character":
            continue
        value = item.output
        if persistent_caps == "upper":
            value = value.upper()
        elif persistent_caps == "lower":
            value = value.lower()
        if item.local_cap_applied:
            value = value.upper()
        rendered.append(value)
    output = "".join(rendered)
    if persistent_caps == "initial":
        first_cased = next(
            (
                index
                for index, character in enumerate(output)
                if character.lower() != character.upper()
            ),
            None,
        )
        if first_cased is not None:
            # A spelled sequence is one token, so persistent initial caps
            # changes only its first cased character.
            output = (
                output[:first_cased]
                + output[first_cased].upper()
                + output[first_cased + 1 :]
            )
    return output


def character_sequence_vocabulary_words(
    vocabulary: tuple[CharacterVocabularyItem, ...] = DEFAULT_CHARACTER_VOCABULARY,
) -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                token
                for item in vocabulary
                for pattern in item.spoken_patterns
                for token in normalize_utterance(pattern)
            }
        )
    )


def _validated_patterns(
    vocabulary: tuple[CharacterVocabularyItem, ...],
) -> tuple[tuple[tuple[str, ...], CharacterVocabularyItem], ...]:
    if not isinstance(vocabulary, tuple) or not vocabulary:
        raise ValueError("character vocabulary must be an immutable nonempty tuple")
    patterns: dict[
        tuple[str, ...],
        CharacterVocabularyItem,
    ] = {}
    for item in vocabulary:
        if not isinstance(item, CharacterVocabularyItem):
            raise TypeError("character vocabulary contains an invalid item")
        for spoken in item.spoken_patterns:
            pattern = normalize_utterance(spoken)
            previous = patterns.get(pattern)
            if previous is not None and (
                previous.kind != item.kind or previous.output != item.output
            ):
                raise ValueError("character vocabulary contains a non-equivalent ambiguity")
            if previous is None or item.stable_id < previous.stable_id:
                patterns[pattern] = item
    return tuple(
        sorted(
            patterns.items(),
            key=lambda value: (-len(value[0]), value[1].stable_id, value[0]),
        )
    )


__all__ = [
    "CHARACTER_SEQUENCE_DEFAULT_MAX_ITEMS",
    "CHARACTER_SEQUENCE_MAX_OUTPUT_CHARS",
    "CHARACTER_SEQUENCE_MAX_TOKENS",
    "CHARACTER_VOCABULARY_LOCALE",
    "DEFAULT_CHARACTER_VOCABULARY",
    "CharacterSequenceFailureCode",
    "CharacterSequenceParseFailure",
    "CharacterVocabularyItem",
    "character_sequence_vocabulary_words",
    "default_character_vocabulary",
    "parse_character_sequence",
    "render_character_sequence",
]
