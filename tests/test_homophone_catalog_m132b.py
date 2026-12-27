# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M132B step 2: the catalog's variants list, pair kinds, folded lookups and per-locale load."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest

from tests.test_correction_candidates_m129 import choices
from voice_muffin.core.config import load_config_text
from voice_muffin.transcription.homophones import (
    HomophoneCatalog,
    homophone_catalog_from_data,
    homophone_catalog_path,
    load_default_homophone_catalog,
    load_homophone_catalog,
    locate_default_homophone_catalog,
)

MIXED = HomophoneCatalog(
    sets=(("knight", "night", "nite"), ("right", "write")),
    variants=(("night", "nite"), ("gray", "grey")),
)


def catalog_text(sets: str, variants: str, *, locale: str = "en-US") -> str:
    return f"schema_version: 1\nlocale: {locale}\nsets: {sets}\nvariants: {variants}\n"


# ---------------------------------------------------------------------------
# Membership: one entry per list, variants contained in one set
# ---------------------------------------------------------------------------


def test_a_word_may_be_in_one_set_and_one_variant_group() -> None:
    assert MIXED.lookup["night"] == ("knight", "night", "nite")
    assert MIXED.variant_lookup["night"] == ("night", "nite")
    # A variant group may also stand alone, outside every set.
    assert "gray" not in MIXED.lookup
    assert MIXED.variant_lookup["grey"] == ("gray", "grey")
    with pytest.raises(TypeError):
        MIXED.variant_lookup["gray"] = ("grey",)  # type: ignore[index]


@pytest.mark.parametrize(
    ("sets", "variants", "message"),
    [
        # A word twice within one list, in either list, exact or case-folded.
        ((("right", "write"), ("write", "rite")), (), "member in sets"),
        ((), (("gray", "grey"), ("grey", "gris")), "member in variants"),
        ((), (("gray", "Gray"),), "member in variants"),
        # Straddling: one member inside a set and one outside it.
        ((("knight", "night"),), (("night", "nite"),), "wholly inside one homophone set"),
        # Spanning: members in two different sets.
        (
            (("knight", "night"), ("nite", "neat")),
            (("night", "nite"),),
            "wholly inside one homophone set",
        ),
    ],
)
def test_duplicates_and_uncontained_variant_groups_are_refused(
    sets: tuple[tuple[str, ...], ...],
    variants: tuple[tuple[str, ...], ...],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        HomophoneCatalog(sets=sets, variants=variants)


def test_a_variant_group_of_three_inside_a_larger_set_loads() -> None:
    catalog = HomophoneCatalog(
        sets=(("chile", "chili", "chilli", "chilly"),),
        variants=(("chile", "chili", "chilli"),),
    )
    assert catalog.pair_kind("chili", "chilli") == "variant"
    assert catalog.pair_kind("chile", "chilli") == "variant"
    assert catalog.pair_kind("chilly", "chilli") == "homophone"


# ---------------------------------------------------------------------------
# Pair kind and target ids
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("heard", "target", "expected"),
    [
        ("night", "nite", "variant"),
        ("nite", "night", "variant"),
        ("knight", "night", "homophone"),
        ("night", "knight", "homophone"),
        ("knight", "nite", "homophone"),
        ("gray", "grey", "variant"),
        ("Night", "NITE", "variant"),
        ("right", "write", "homophone"),
        # The same word, an unlisted word, and words of different groups.
        ("night", "Night", None),
        ("night", "light", None),
        ("light", "night", None),
        ("night", "write", None),
        ("gray", "night", None),
    ],
)
def test_the_kind_belongs_to_the_pair(heard: str, target: str, expected: str | None) -> None:
    assert MIXED.pair_kind(heard, target) == expected


def test_target_ids_are_distinct_per_kind_and_stable_across_other_groups() -> None:
    homophone_id = MIXED.target_id("nite")
    variant_id = MIXED.variant_target_id("nite")
    assert homophone_id.startswith("homophone_")
    assert variant_id.startswith("variant_")
    assert homophone_id.removeprefix("homophone_") != variant_id.removeprefix("variant_")
    assert MIXED.variant_target_id("NITE") == variant_id
    larger = HomophoneCatalog(
        sets=MIXED.sets + (("hear", "here"),),
        variants=MIXED.variants + (("ax", "axe"),),
    )
    assert larger.target_id("nite") == homophone_id
    assert larger.variant_target_id("nite") == variant_id
    with pytest.raises(KeyError):
        MIXED.variant_target_id("knight")


def test_the_digest_covers_both_lists_and_ignores_their_order() -> None:
    reordered = HomophoneCatalog(
        sets=(("write", "right"), ("nite", "knight", "night")),
        variants=(("grey", "gray"), ("nite", "night")),
    )
    assert reordered.semantic_digest == MIXED.semantic_digest
    without_variant = HomophoneCatalog(sets=MIXED.sets, variants=(("gray", "grey"),))
    as_set = HomophoneCatalog(
        sets=MIXED.sets + (("gray", "grey"),), variants=(("night", "nite"),)
    )
    # The same words filed as a set instead of a variant group are a different catalog.
    assert len({
        MIXED.semantic_digest,
        without_variant.semantic_digest,
        as_set.semantic_digest,
    }) == 3
    config = replace(load_config_text(""), homophone_catalog=MIXED)
    assert (
        replace(config, homophone_catalog=reordered).configuration_generation
        == config.configuration_generation
    )
    assert (
        replace(config, homophone_catalog=as_set).configuration_generation
        != config.configuration_generation
    )


# ---------------------------------------------------------------------------
# Folded lookups and authored spelling
# ---------------------------------------------------------------------------


def test_lookups_fold_case_and_typographic_apostrophes() -> None:
    catalog = HomophoneCatalog(
        sets=(("their", "there", "they're"), ("check", "Czech"), ("aisle", "isle", "I'll"))
    )
    assert catalog.lookup["they're"] == ("their", "there", "they're")
    assert catalog.pair_kind("they’re", "their") == "homophone"
    assert catalog.target_id("they’re") == catalog.target_id("they're")
    # Members keep their authored capitals, and are found from any casing.
    assert catalog.lookup["czech"] == ("check", "Czech")
    assert catalog.pair_kind("CZECH", "check") == "homophone"
    assert catalog.target_id("czech") == catalog.target_id("Czech")
    assert "I'll" in catalog.lookup["i'll"]
    # A typographic apostrophe is the same member as the ASCII one.
    with pytest.raises(ValueError, match="member in sets"):
        HomophoneCatalog(sets=(("they're", "they’re"),))


def test_the_engine_finds_a_set_from_a_typographic_apostrophe() -> None:
    catalog = HomophoneCatalog(sets=(("their", "there", "they're"),))
    typographic = choices("they’re here", homophones=catalog)
    assert {value.resulting_text for value in typographic.candidates} == {
        "their here",
        "there here",
    }
    # The exact observed spelling is what learning records.
    assert {value.learning[0].heard for value in typographic.candidates} == {"they’re"}
    ascii_text = choices("they're here", homophones=catalog)
    assert {value.source_id for value in ascii_text.candidates} == {
        value.source_id for value in typographic.candidates
    }


def test_a_capitalised_member_is_written_as_authored() -> None:
    catalog = HomophoneCatalog(sets=(("check", "Czech"),))
    (candidate,) = choices("the check republic", homophones=catalog).candidates
    assert candidate.resulting_text == "the Czech republic"
    (lowered,) = choices("the czech republic", homophones=catalog).candidates
    assert lowered.resulting_text == "the check republic"


# ---------------------------------------------------------------------------
# File schema, locales and discovery
# ---------------------------------------------------------------------------


def test_the_file_schema_requires_variants_and_loads_both_lists(tmp_path: Path) -> None:
    path = tmp_path / "catalog.yaml"
    path.write_text(
        catalog_text("[[knight, night, nite]]", "[[night, nite], [gray, grey]]"),
        encoding="utf-8",
    )
    loaded = load_homophone_catalog(path)
    assert loaded.sets == (("knight", "night", "nite"),)
    assert loaded.variants == (("night", "nite"), ("gray", "grey"))
    # An empty list is the valid way to ship no variants.
    path.write_text(catalog_text("[[right, write]]", "[]"), encoding="utf-8")
    assert load_homophone_catalog(path).variants == ()
    path.write_text("schema_version: 1\nlocale: en-US\nsets: [[right, write]]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="requires exactly schema_version, locale, sets, variants"):
        load_homophone_catalog(path)
    with pytest.raises(ValueError, match="variants must be lists"):
        homophone_catalog_from_data(
            {"schema_version": 1, "locale": "en-US", "sets": [], "variants": [["a", "b"], "c"]}
        )


def test_any_valid_locale_loads_and_an_invalid_one_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "homophones.fr-FR.yaml"
    path.write_text(
        catalog_text('[["c\'est", "s\'est", ces, ses]]', "[]", locale="fr-FR"),
        encoding="utf-8",
    )
    french = load_homophone_catalog(path)
    assert french.locale == "fr-FR"
    assert french.pair_kind("c’est", "ses") == "homophone"
    assert french.target_id("ces") != HomophoneCatalog(
        sets=french.sets, locale="en-US"
    ).target_id("ces")
    for locale in ("french", "fr", "", "fr_FR"):
        with pytest.raises(ValueError, match="unsupported homophone locale"):
            HomophoneCatalog(locale=locale)


def test_the_shipped_catalog_carries_the_variants_key() -> None:
    path = locate_default_homophone_catalog("en-US")
    assert path.name == homophone_catalog_path("en-US").name
    shipped = load_default_homophone_catalog("en-US")
    assert shipped.locale == "en-US"
    assert shipped.sets
    assert isinstance(shipped.variants, tuple)
    assert "\nvariants:" in path.read_text(encoding="utf-8")


def test_the_default_catalog_is_cached_but_an_edited_file_is_picked_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A reviewed catalog is thousands of YAML sets and every configuration load
    # asks for it, so it is cached by file identity.
    path = tmp_path / "homophones.en-US.yaml"
    path.write_text(catalog_text("[[right, write]]", "[]"), encoding="utf-8")
    monkeypatch.setattr(
        "voice_muffin.transcription.homophones.locate_default_homophone_catalog",
        lambda locale="en-US": path,
    )
    first = load_default_homophone_catalog()
    assert load_default_homophone_catalog() is first
    path.write_text(catalog_text("[[right, write]]", "[[gray, grey]]"), encoding="utf-8")
    # Windows timestamps are coarse enough that a rewrite inside one tick can
    # keep the old mtime; forcing it proves the key, not the clock.
    os.utime(path, ns=(0, 0))
    reloaded = load_default_homophone_catalog()
    assert reloaded is not first
    assert reloaded.variants == (("gray", "grey"),)


# ---------------------------------------------------------------------------
# Configuration wiring
# ---------------------------------------------------------------------------


def test_the_configured_locale_selects_the_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    requested: list[str] = []
    shipped = load_default_homophone_catalog("en-US")

    def record(locale: str = "en-US") -> HomophoneCatalog:
        requested.append(locale)
        return shipped

    monkeypatch.setattr(
        "voice_muffin.transcription.homophones.load_default_homophone_catalog", record
    )
    config = load_config_text('[directives]\nlocale = "en-US"\n')
    assert requested == ["en-US"]
    assert config.homophone_catalog is shipped


def test_a_missing_catalog_fails_the_load_naming_the_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(FileNotFoundError, match=r"homophones\.fr-FR\.yaml"):
        locate_default_homophone_catalog("fr-FR")
    # Through a real configuration load: the shipped directive catalog serves
    # en-US only, so the missing file is simulated for that locale.
    monkeypatch.setattr(
        "voice_muffin.transcription.homophones.homophone_catalog_path",
        lambda locale: Path(f"config/transcription/absent-homophones.{locale}.yaml"),
    )
    with pytest.raises(FileNotFoundError, match=r"absent-homophones\.en-US\.yaml"):
        load_config_text("")


def test_a_catalog_for_another_locale_is_refused_by_the_configuration() -> None:
    config = load_config_text("")
    french = HomophoneCatalog(sets=(("ces", "ses"),), locale="fr-FR")
    with pytest.raises(ValueError, match="homophone catalog locale"):
        replace(config, homophone_catalog=french)
