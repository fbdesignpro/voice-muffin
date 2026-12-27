# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping

from voice_muffin.commands.characters import character_sequence_vocabulary_words
from voice_muffin.commands.chords import spoken_key_chord_vocabulary
from voice_muffin.commands.model import CommandSpec
from voice_muffin.commands.numbers import spoken_integer_vocabulary
from voice_muffin.commands.pattern import (
    Alt,
    Lit,
    Opt,
    PatternNode,
    Seq,
    SlotRef,
    compile_pattern,
)
from voice_muffin.directives.catalog import (
    DirectiveCatalog,
    load_default_directive_catalog,
)
from voice_muffin.directives.model import DirectiveSpec
from voice_muffin.number_parsing import NumberCatalog


def grammar_words_for_specs(
    specs: Iterable[CommandSpec],
    directive_specs: Iterable[DirectiveSpec] | None = None,
    *,
    directive_catalog: DirectiveCatalog | None = None,
    number_catalog: NumberCatalog | None = None,
) -> tuple[str, ...]:
    words = set(_grammar_word_sources(specs, number_catalog))
    for directive in _selected_directive_specs(
        directive_specs,
        directive_catalog,
    ):
        for pattern in directive.spoken_patterns:
            words.update(_split_words(pattern))
    words.add("[unk]")
    return tuple(sorted(words, key=lambda word: (word == "[unk]", word)))


def grammar_word_sources(
    specs: Iterable[CommandSpec],
    directive_specs: Iterable[DirectiveSpec] | None = None,
    *,
    directive_catalog: DirectiveCatalog | None = None,
    number_catalog: NumberCatalog | None = None,
) -> Mapping[str, tuple[str, ...]]:
    sources = _grammar_word_sources(specs, number_catalog)
    for directive in _selected_directive_specs(
        directive_specs,
        directive_catalog,
    ):
        for pattern in directive.spoken_patterns:
            for word in _split_words(pattern):
                sources[word].add(f"directive:{directive.id}")
    return {word: tuple(sorted(source_set)) for word, source_set in sources.items()}


def _selected_directive_specs(
    directive_specs: Iterable[DirectiveSpec] | None,
    directive_catalog: DirectiveCatalog | None,
) -> tuple[DirectiveSpec, ...]:
    if directive_specs is not None and directive_catalog is not None:
        raise ValueError("grammar export accepts either directive_specs or directive_catalog")
    if directive_specs is not None:
        return tuple(directive_specs)
    return (directive_catalog or load_default_directive_catalog()).recognition_specs


def _grammar_word_sources(
    specs: Iterable[CommandSpec],
    number_catalog: NumberCatalog | None,
) -> defaultdict[str, set[str]]:
    sources: defaultdict[str, set[str]] = defaultdict(set)
    for spec in specs:
        for pattern in spec.spoken_patterns:
            compiled = compile_pattern(pattern, spec.slots)
            _collect_pattern_words(compiled.ast, spec, sources)
            for slot_name in compiled.slot_names:
                slot = spec.slots[slot_name]
                if slot.type == "choice":
                    for phrase in slot.choices:
                        for word in _split_words(phrase):
                            sources[word].add(f"{spec.id}:{slot_name}")
                elif slot.type == "integer":
                    for word in spoken_integer_vocabulary(
                        number_catalog,
                        minimum=slot.min,
                        maximum=slot.max,
                    ):
                        sources[word].add(f"{spec.id}:{slot_name}")
                elif slot.type == "key_chord":
                    for word in spoken_key_chord_vocabulary(
                        slot.allowed_keys,
                        slot.allowed_modifiers,
                    ):
                        sources[word].add(f"{spec.id}:{slot_name}")
                elif slot.type == "character_sequence":
                    for word in character_sequence_vocabulary_words():
                        sources[word].add(f"{spec.id}:{slot_name}")
                else:
                    sources["[unk]"].add(f"{spec.id}:{slot_name}")
    return sources


def _collect_pattern_words(
    node: PatternNode,
    spec: CommandSpec,
    sources: defaultdict[str, set[str]],
) -> None:
    if isinstance(node, Lit):
        sources[node.value].add(spec.id)
        return
    if isinstance(node, SlotRef):
        return
    if isinstance(node, Seq):
        for term in node.terms:
            _collect_pattern_words(term, spec, sources)
        return
    if isinstance(node, Alt):
        for option in node.options:
            _collect_pattern_words(option, spec, sources)
        return
    if isinstance(node, Opt):
        _collect_pattern_words(node.node, spec, sources)
        return
    raise TypeError(f"Unknown pattern node: {node!r}")


def _split_words(text: str) -> tuple[str, ...]:
    return tuple(part.casefold() for part in text.split() if part)


__all__ = ["grammar_word_sources", "grammar_words_for_specs"]
