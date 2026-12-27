# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import NoReturn, TypeAlias, cast

from voice_muffin.commands.model import SlotSpec

_SYNTAX_CHARS = frozenset("()[]<>|")
_FREE_TEXT_SLOT_TYPES = frozenset({"dictation", "open_window", "document_text"})


class PatternValidationError(ValueError):
    def __init__(self, pattern: str, position: int, message: str) -> None:
        self.pattern = pattern
        self.position = position
        self.message = message
        super().__init__(f"{message} at position {position} in pattern {pattern!r}")


@dataclass(frozen=True)
class Lit:
    value: str
    position: int


@dataclass(frozen=True)
class SlotRef:
    name: str
    position: int


@dataclass(frozen=True)
class Seq:
    terms: tuple[PatternNode, ...]
    position: int


@dataclass(frozen=True)
class Alt:
    options: tuple[PatternNode, ...]
    position: int


@dataclass(frozen=True)
class Opt:
    node: PatternNode
    position: int


PatternNode: TypeAlias = Lit | SlotRef | Seq | Alt | Opt


@dataclass(frozen=True)
class CompiledPattern:
    pattern: str
    ast: PatternNode
    slot_names: tuple[str, ...]


@dataclass(frozen=True)
class _Token:
    value: str
    position: int
    is_word: bool


def compile_pattern(pattern: str, slots: Mapping[str, SlotSpec]) -> CompiledPattern:
    ast = _Parser(pattern).parse()
    slot_refs = _collect_slot_refs(ast)
    _validate_slot_refs(pattern, slot_refs, slots)
    _validate_free_text_placement(pattern, ast, slots)
    return CompiledPattern(
        pattern=pattern,
        ast=ast,
        slot_names=_unique_names(slot_refs),
    )


class _Parser:
    def __init__(self, pattern: str) -> None:
        self.pattern = pattern
        self.tokens = _tokenize(pattern)
        self.index = 0

    def parse(self) -> PatternNode:
        if not self.tokens:
            self._raise(0, "Pattern cannot be empty")

        ast = self._parse_alts(stop_values=frozenset())
        token = self._peek()
        if token is not None:
            self._raise(token.position, f"Unexpected token {token.value!r}")
        return ast

    def _parse_alts(self, stop_values: frozenset[str]) -> PatternNode:
        options = [self._parse_seq(stop_values)]
        while self._peek_value("|"):
            pipe = self._advance()
            options.append(self._parse_seq(stop_values, empty_position=pipe.position + 1))

        if len(options) == 1:
            return options[0]
        return Alt(options=tuple(options), position=options[0].position)

    def _parse_seq(
        self,
        stop_values: frozenset[str],
        empty_position: int | None = None,
    ) -> PatternNode:
        terms: list[PatternNode] = []
        while True:
            token = self._peek()
            if token is None or token.value == "|" or token.value in stop_values:
                break
            terms.append(self._parse_term())

        if not terms:
            position = empty_position
            if position is None:
                token = self._peek()
                position = token.position if token is not None else len(self.pattern)
            self._raise(position, "Expected pattern term")
        return Seq(terms=tuple(terms), position=terms[0].position)

    def _parse_term(self) -> PatternNode:
        token = self._peek()
        if token is None:
            self._raise(len(self.pattern), "Expected pattern term")

        if token.is_word:
            self._advance()
            return Lit(value=token.value.casefold(), position=token.position)

        if token.value == "<":
            return self._parse_slot()
        if token.value == "(":
            return self._parse_group(close_value=")", optional=False)
        if token.value == "[":
            return self._parse_group(close_value="]", optional=True)

        self._raise(token.position, f"Unexpected token {token.value!r}")

    def _parse_slot(self) -> SlotRef:
        opener = self._consume_value("<")
        name = self._peek()
        if name is None or not name.is_word:
            self._raise(opener.position + 1, "Expected slot name")
        self._advance()
        self._consume_value(">")
        return SlotRef(name=name.value, position=opener.position)

    def _parse_group(self, close_value: str, optional: bool) -> PatternNode:
        opener = self._advance()
        node = self._parse_alts(stop_values=frozenset({close_value}))
        self._consume_value(close_value)
        if optional:
            return Opt(node=node, position=opener.position)
        return node

    def _peek(self) -> _Token | None:
        if self.index >= len(self.tokens):
            return None
        return self.tokens[self.index]

    def _peek_value(self, value: str) -> bool:
        token = self._peek()
        return token is not None and token.value == value

    def _advance(self) -> _Token:
        token = self._peek()
        if token is None:
            self._raise(len(self.pattern), "Unexpected end of pattern")
        self.index += 1
        return token

    def _consume_value(self, value: str) -> _Token:
        token = self._peek()
        if token is None:
            self._raise(len(self.pattern), f"Expected {value!r}")
        if token.value != value:
            self._raise(token.position, f"Expected {value!r}")
        self.index += 1
        return token

    def _raise(self, position: int, message: str) -> NoReturn:
        raise PatternValidationError(self.pattern, position, message)


def _tokenize(pattern: str) -> tuple[_Token, ...]:
    tokens: list[_Token] = []
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char.isspace():
            index += 1
            continue
        if char in _SYNTAX_CHARS:
            tokens.append(_Token(value=char, position=index, is_word=False))
            index += 1
            continue

        start = index
        while (
            index < len(pattern)
            and not pattern[index].isspace()
            and pattern[index] not in _SYNTAX_CHARS
        ):
            index += 1
        tokens.append(_Token(value=pattern[start:index], position=start, is_word=True))

    return tuple(tokens)


def _collect_slot_refs(node: PatternNode) -> list[SlotRef]:
    if isinstance(node, SlotRef):
        return [node]
    if isinstance(node, Lit):
        return []
    if isinstance(node, Seq):
        refs: list[SlotRef] = []
        for term in node.terms:
            refs.extend(_collect_slot_refs(term))
        return refs
    if isinstance(node, Alt):
        refs = []
        for option in node.options:
            refs.extend(_collect_slot_refs(option))
        return refs
    if isinstance(node, Opt):
        return _collect_slot_refs(node.node)
    raise TypeError(f"Unknown pattern node: {node!r}")


def _validate_slot_refs(
    pattern: str,
    slot_refs: list[SlotRef],
    slots: Mapping[str, SlotSpec],
) -> None:
    for slot_ref in slot_refs:
        if slot_ref.name not in slots:
            raise PatternValidationError(
                pattern,
                slot_ref.position,
                f"Unknown slot reference <{slot_ref.name}>",
            )


def _validate_free_text_placement(
    pattern: str,
    ast: PatternNode,
    slots: Mapping[str, SlotSpec],
) -> None:
    for sequence in _expand_concrete_sequences(ast):
        free_text_slots = [
            node
            for node in sequence
            if isinstance(node, SlotRef) and slots[node.name].type in _FREE_TEXT_SLOT_TYPES
        ]
        if len(free_text_slots) > 1:
            raise PatternValidationError(
                pattern,
                free_text_slots[1].position,
                "At most one free-text slot is allowed per alternative",
            )
        if free_text_slots and sequence[-1] is not free_text_slots[0]:
            raise PatternValidationError(
                pattern,
                free_text_slots[0].position,
                "Free-text slot must be the final term in its alternative",
            )
        character_slots = [
            node
            for node in sequence
            if isinstance(node, SlotRef) and slots[node.name].type == "character_sequence"
        ]
        if len(character_slots) > 1:
            raise PatternValidationError(
                pattern,
                character_slots[1].position,
                "At most one character-sequence slot is allowed per alternative",
            )
        if character_slots and sequence[-1] is not character_slots[0]:
            raise PatternValidationError(
                pattern,
                character_slots[0].position,
                "Character-sequence slot must be the final term in its alternative",
            )


def slot_occurs_in_every_alternative(
    compiled: CompiledPattern,
    slot_name: str,
) -> bool:
    return all(
        any(isinstance(node, SlotRef) and node.name == slot_name for node in sequence)
        for sequence in _expand_concrete_sequences(compiled.ast)
    )


def literal_phrases(pattern: str, slots: Mapping[str, SlotSpec]) -> tuple[str, ...]:
    """Every slot-free reading of a pattern, as normalized phrases in pattern order.

    `[please] (grid | grid on)` gives `grid`, `grid on`, `please grid` and
    `please grid on`. Readings that need a slot value are skipped, and so is the
    empty reading an optional-only pattern allows. Raises PatternValidationError.
    """

    compiled = compile_pattern(pattern, slots)
    phrases: list[str] = []
    for sequence in _expand_concrete_sequences(compiled.ast):
        if not sequence or not all(isinstance(node, Lit) for node in sequence):
            continue
        phrase = " ".join(" ".join(cast(Lit, node).value for node in sequence).split())
        if phrase and phrase not in phrases:
            phrases.append(phrase)
    return tuple(phrases)


def leading_words(pattern: str, slots: Mapping[str, SlotSpec]) -> tuple[tuple[str, ...], ...]:
    """The literal words each reading starts with, up to its first slot.

    Raises PatternValidationError.
    """

    compiled = compile_pattern(pattern, slots)
    readings: list[tuple[str, ...]] = []
    for sequence in _expand_concrete_sequences(compiled.ast):
        words: list[str] = []
        for node in sequence:
            if not isinstance(node, Lit):
                break
            words.extend(node.value.split())
        if tuple(words) not in readings:
            readings.append(tuple(words))
    return tuple(readings)


def trailing_slot_prefixes(
    pattern: str, slots: Mapping[str, SlotSpec], slot_name: str
) -> tuple[str, ...]:
    """The literal words before `<slot_name>` in each reading that ends with it.

    `[please] switch to <target>` gives `switch to` and `please switch to`.
    Raises PatternValidationError.
    """

    compiled = compile_pattern(pattern, slots)
    prefixes: list[str] = []
    for sequence in _expand_concrete_sequences(compiled.ast):
        if not sequence or not isinstance(sequence[-1], SlotRef):
            continue
        head = sequence[:-1]
        if sequence[-1].name != slot_name or not head:
            continue
        if not all(isinstance(node, Lit) for node in head):
            continue
        prefix = " ".join(" ".join(cast(Lit, node).value for node in head).split())
        if prefix not in prefixes:
            prefixes.append(prefix)
    return tuple(prefixes)


def _expand_concrete_sequences(node: PatternNode) -> list[tuple[PatternNode, ...]]:
    if isinstance(node, (Lit, SlotRef)):
        return [(node,)]
    if isinstance(node, Seq):
        sequences: list[tuple[PatternNode, ...]] = [()]
        for term in node.terms:
            term_sequences = _expand_concrete_sequences(term)
            sequences = [prefix + suffix for prefix in sequences for suffix in term_sequences]
        return sequences
    if isinstance(node, Alt):
        sequences = []
        for option in node.options:
            sequences.extend(_expand_concrete_sequences(option))
        return sequences
    if isinstance(node, Opt):
        return [(), *_expand_concrete_sequences(node.node)]
    raise TypeError(f"Unknown pattern node: {node!r}")


def _unique_names(slot_refs: list[SlotRef]) -> tuple[str, ...]:
    names: list[str] = []
    for slot_ref in slot_refs:
        if slot_ref.name not in names:
            names.append(slot_ref.name)
    return tuple(names)
