# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M200 step 1: the weighted phone-distance model shared by both sound-alike sources."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from voice_muffin.core.config import load_config
from voice_muffin.phonetics import sound_distance
from voice_muffin.phonetics.sound_distance import (
    InsertionClass,
    PhoneDistances,
    SubstitutionGroup,
    load_default_phone_distances,
    load_phone_distances,
    locate_default_phone_distances,
    phone_distances_from_data,
    weighted_cost,
    weighted_similarity,
)


def table(**changes: object) -> PhoneDistances:
    """An isolated table with explicit values; never the shipped preferences."""

    values: dict[str, object] = {
        "locale": "en-US",
        "groups": (
            SubstitutionGroup(0.3, (("p", "b"), ("t", "d"))),
            SubstitutionGroup(0.4, (("ɪ", "iː"),)),
        ),
        "weak": InsertionClass(0.5, ("ə", "h")),
        "word_final": InsertionClass(0.6, ("s", "z")),
    }
    values.update(changes)
    return PhoneDistances(**values)  # type: ignore[arg-type]


def raw_table(**changes: object) -> dict[str, object]:
    raw: dict[str, object] = {
        "schema_version": 1,
        "locale": "en-US",
        "substitution": {"default": 1.0, "groups": [{"cost": 0.3, "pairs": [["p", "b"]]}]},
        "insertion": {"default": 1.0, "weak": {"cost": 0.5, "phones": ["ə"]}},
    }
    raw.update(changes)
    return raw


def test_identical_sequences_score_one_and_empty_ones_too() -> None:
    distances = table()
    assert weighted_similarity(("b", "iː", "tʃ"), ("b", "iː", "tʃ"), distances) == 1.0
    assert weighted_similarity((), (), distances) == 1.0


def test_similarity_is_symmetric() -> None:
    distances = table()
    pairs = [
        (("b", "iː", "tʃ"), ("p", "iː", "tʃ")),
        (("b", "iː", "t"), ("b", "iː", "t", "s")),
        (("ɡ", "ɛ", "t"), ("ɡ", "ɪ", "t", "h", "ʌ", "b")),
        (("ə", "b", "aʊ", "t"), ("b", "aʊ", "t")),
    ]
    for first, second in pairs:
        assert weighted_cost(first, second, distances) == weighted_cost(second, first, distances)


def test_a_listed_substitution_costs_its_group_and_an_unlisted_one_the_default() -> None:
    distances = table()
    # beach / peach: one voicing pair over three phones.
    assert weighted_similarity(("b", "iː", "tʃ"), ("p", "iː", "tʃ"), distances) == pytest.approx(0.9)
    # An unknown phone takes the default substitution cost.
    assert weighted_cost(("x",), ("y",), distances) == 1.0
    assert weighted_cost(("x",), ("y",), table(substitution_default=0.8)) == pytest.approx(0.8)


def test_weak_insertion_applies_anywhere_and_word_final_only_past_the_end() -> None:
    distances = table()
    # A weak phone at the start: about / bout.
    assert weighted_cost(("ə", "b", "aʊ", "t"), ("b", "aʊ", "t"), distances) == pytest.approx(0.5)
    # A word-final phone past the other sequence's end: beat / beats.
    assert weighted_cost(("b", "iː", "t"), ("b", "iː", "t", "s"), distances) == pytest.approx(0.6)
    # The same phone anywhere else is an ordinary insertion.
    assert weighted_cost(("b", "iː", "t"), ("s", "b", "iː", "t"), distances) == pytest.approx(1.0)
    # A phone in both classes takes the cheaper cost.
    both = table(word_final=InsertionClass(0.6, ("ə",)))
    assert weighted_cost(("t",), ("t", "ə"), both) == pytest.approx(0.5)


def test_the_programme_finds_the_cheapest_alignment() -> None:
    distances = table()
    # except / expect: one inserted phone and one unlisted substitution.
    except_ = ("ɛ", "k", "s", "ɛ", "p", "t")
    expect = ("ɛ", "k", "s", "p", "ɛ", "k", "t")
    assert weighted_cost(except_, expect, distances) == pytest.approx(2.0)
    assert weighted_similarity(except_, expect, distances) == pytest.approx(1 - 2 / 7)
    # Two cheap substitutions beat one deletion plus one insertion.
    assert weighted_cost(("p", "t"), ("b", "d"), distances) == pytest.approx(0.6)
    # Everything unlike: substitute the shorter, insert the rest.
    assert weighted_cost(("x", "y"), ("u", "v", "w"), distances) == pytest.approx(3.0)
    assert weighted_similarity(("x", "y"), ("u", "v", "w"), distances) == 0.0


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"groups": (SubstitutionGroup(0.0, (("p", "b"),)),)}, r"\(0, 1\]"),
        ({"groups": (SubstitutionGroup(1.5, (("p", "b"),)),)}, r"\(0, 1\]"),
        ({"groups": (SubstitutionGroup(0.3, (("p", "p"),)),)}, "two different phones"),
        (
            {"groups": (SubstitutionGroup(0.3, (("p", "b"),)), SubstitutionGroup(0.4, (("b", "p"),)))},
            "duplicate substitution pair",
        ),
        ({"groups": (SubstitutionGroup(0.3, (("p", "b c"),)),)}, "whitespace-free"),
        ({"weak": InsertionClass(0.5, ("ə", "ə"))}, "twice"),
        ({"insertion_default": 0}, r"\(0, 1\]"),
        ({"locale": "english"}, "locale"),
        ({"schema_version": 2}, "schema_version"),
    ],
)
def test_invalid_tables_are_rejected_with_the_reason(changes: dict[str, object], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        table(**changes)


def test_the_loader_refuses_unknown_and_missing_keys() -> None:
    with pytest.raises(ValueError, match="unknown phone distance table key"):
        phone_distances_from_data(raw_table(extra=1))
    with pytest.raises(ValueError, match="unknown phone distance insertion key"):
        phone_distances_from_data(raw_table(insertion={"default": 1.0, "medial": {}}))
    with pytest.raises(ValueError, match="missing phone distance substitution key"):
        phone_distances_from_data(raw_table(substitution={"default": 1.0}))
    loaded = phone_distances_from_data(raw_table())
    assert loaded.substitution_cost("b", "p") == pytest.approx(0.3)
    assert loaded.word_final is None


def test_the_loader_refuses_duplicate_keys_and_a_byte_order_mark(tmp_path: Path) -> None:
    duplicate = tmp_path / "duplicate.yaml"
    duplicate.write_bytes(
        b"schema_version: 1\nlocale: en-US\nlocale: en-GB\n"
        b"substitution: {default: 1.0, groups: []}\ninsertion: {default: 1.0}\n"
    )
    with pytest.raises(ValueError, match="duplicate phone distance key"):
        load_phone_distances(duplicate)
    bom = tmp_path / "bom.yaml"
    bom.write_bytes(
        b"\xef\xbb\xbfschema_version: 1\nlocale: en-US\n"
        b"substitution: {default: 1.0, groups: []}\ninsertion: {default: 1.0}\n"
    )
    with pytest.raises(ValueError, match="byte-order mark"):
        load_phone_distances(bom)


def test_the_digest_ignores_layout_and_follows_values() -> None:
    first = table()
    reordered = table(groups=(
        SubstitutionGroup(0.4, (("iː", "ɪ"),)),
        SubstitutionGroup(0.3, (("d", "t"), ("b", "p"))),
    ))
    assert reordered.semantic_digest == first.semantic_digest
    assert table(substitution_default=0.9).semantic_digest != first.semantic_digest
    assert table(word_final=None).semantic_digest != first.semantic_digest


def test_the_shipped_table_loads_for_its_locale() -> None:
    shipped = load_default_phone_distances("en-US")
    assert shipped is not None
    assert shipped.locale == "en-US"
    assert locate_default_phone_distances("en-US").name == "phone-distances.en-US.yaml"


def test_a_locale_without_a_table_has_none(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(relative: Path) -> Path:
        raise FileNotFoundError(str(relative))

    monkeypatch.setattr(sound_distance, "locate_shipped_word_list", missing)
    assert load_default_phone_distances("en-US") is None


def test_the_table_is_part_of_the_configuration_identity() -> None:
    config = load_config()
    assert config.phone_distances is not None
    assert config.phone_distances.locale == config.directives.locale
    changed = replace(config, phone_distances=table())
    assert changed.configuration_generation != config.configuration_generation
    without = replace(config, phone_distances=None)
    assert without.configuration_generation != config.configuration_generation


def test_a_table_for_another_locale_is_refused() -> None:
    config = load_config()
    with pytest.raises(ValueError, match="phone distance table locale"):
        replace(config, phone_distances=table(locale="en-GB"))
