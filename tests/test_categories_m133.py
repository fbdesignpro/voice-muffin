# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Category contracts, category files, and categorized user stores (V133-1, V133-2, V133-3)."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tests.m133_helpers import config_at, homophone, learn, linked, service_at
from tests.test_lexicon_store_m125 import FakePronunciationProvider, service_with
from voice_muffin.authoring.records import learned_category
from voice_muffin.core.categories import (
    GENERAL_CATEGORY_ID,
    Category,
    CategoryLayout,
    generate_stable_id,
    validate_categories,
    with_renamed_category,
    without_category,
)
from voice_muffin.core.config import load_config_text
from voice_muffin.core.json_store import StoreChangedOnDiskError
from voice_muffin.lexicon.model import UserReplacementEntry, VocabularyEntry
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.transcription.punctuation import (
    SPOKEN_PUNCTUATION_MAX_ENTRIES,
    load_default_spoken_punctuation_catalog,
    load_spoken_punctuation_catalog,
    locate_default_spoken_punctuation_catalog,
)
from voice_muffin.transcription.replacements import (
    find_replacement_matches,
    load_default_replacement_catalog,
    load_replacement_catalog,
    locate_default_replacement_catalog,
)

SHIPPED = (Category("programming", "Programming", "shipped"),)


def write_file(directory: Path, name: str, category: str, body: str, *, key: str = "replacements",
               label: str = "", locale: str = "en-US") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(
        f"schema_version: 1\nlocale: {locale}\n"
        f"category: {{ id: {category}, label: {label or category.title()} }}\n{key}:\n{body}",
        encoding="utf-8",
    )
    return path


def replacement(entry_id: str, form: str, written: str = "X") -> str:
    return (
        f'  {entry_id}:\n    forms: ["{form}"]\n    written: "{written}"\n'
        "    capitalization: normal\n"
    )


# -- category rules -----------------------------------------------------------


@pytest.mark.parametrize(
    ("category_id", "label", "match"),
    [
        ("Bad", "Bad", "stable"),
        ("1st", "First", "stable"),
        ("general", "Mine", "reserved"),
        ("ok", "", "nonempty and trimmed"),
        ("ok", " padded", "nonempty and trimmed"),
        ("ok", "two\nlines", "single-line"),
    ],
)
def test_an_invalid_category_is_refused_by_name(category_id: str, label: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Category(category_id, label)


@pytest.mark.parametrize(
    ("category", "match"),
    [
        (Category("programming", "Mine"), "already used by a built-in category"),
        (Category("mine", "programming"), "already used by category 'programming'"),
        (Category("mine", "GENERAL"), "already used by category 'general'"),
    ],
)
def test_user_categories_may_not_reuse_a_shipped_id_or_label(
    category: Category, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        validate_categories((category,), SHIPPED)


def test_renaming_keeps_the_id_and_every_member() -> None:
    layout = CategoryLayout((Category("mine", "Mine"),), {"v_one": "mine"})
    renamed = with_renamed_category(layout, "mine", "Renamed")
    assert renamed.category("mine") == Category("mine", "Renamed")
    assert renamed.category_of("v_one") == "mine"


def test_a_nonempty_category_is_removed_only_after_an_explicit_move() -> None:
    layout = CategoryLayout((Category("mine", "Mine"),), {"v_one": "mine"})
    with pytest.raises(ValueError, match="still has 1 entries"):
        without_category(layout, "mine")
    moved = without_category(layout, "mine", GENERAL_CATEGORY_ID)
    # The entry survives its category.
    assert moved.categories == ()
    assert moved.category_of("v_one") == GENERAL_CATEGORY_ID


@pytest.mark.parametrize("category_id", ["general", "programming"])
def test_built_in_and_shipped_categories_are_read_only(category_id: str) -> None:
    with pytest.raises(ValueError, match="read-only"):
        without_category(CategoryLayout(), category_id, shipped=SHIPPED)


def test_generated_ids_are_stable_readable_and_unique() -> None:
    assert generate_stable_id("Personal Names", ()) == "personal_names"
    assert generate_stable_id("Café", ()) == "cafe"
    assert generate_stable_id("Names", {"names", "names_2"}) == "names_3"
    # Text with no usable letters still yields a valid id.
    assert generate_stable_id("!!!", ()) == "entry"


# -- shipped category files ------------------------------------------------------


def test_the_shipped_files_declare_the_agreed_groups() -> None:
    replacements = load_default_replacement_catalog().layout
    punctuation = load_default_spoken_punctuation_catalog().layout
    # The grouping is the reviewed content of this milestone, not a preference.
    assert set(replacements.entries_in("abbreviations")) == {
        "et_cetera", "exempli_gratia", "id_est",
    }
    assert set(replacements.entries_in("programming")) == {"three_d"}
    assert set(punctuation.entries_in("spacing")) == {"space", "new_line"}
    assert set(punctuation.entries_in("quotes")) == {"open_quote", "close_quote"}
    assert {"comma", "period", "question_mark"} <= set(punctuation.entries_in("sentence"))
    # Dot is a symbol that joins both ways; Period is sentence punctuation.
    assert punctuation.category_of("dot") == "symbols"


def test_regrouping_the_same_declarations_is_not_a_semantic_change(tmp_path: Path) -> None:
    for source, load in (
        (locate_default_replacement_catalog(), load_replacement_catalog),
        (locate_default_spoken_punctuation_catalog(), load_spoken_punctuation_catalog),
    ):
        merged = tmp_path / source.name
        merged.mkdir()
        bodies = [path.read_text(encoding="utf-8") for path in sorted(source.glob("*.yaml"))]
        header, key = bodies[0].split("category:")[0], bodies[0].splitlines()[3]
        declarations = "".join(body.split(f"{key}\n", 1)[1] for body in bodies)
        (merged / "all.en-US.yaml").write_text(
            f"{header}category: {{ id: all, label: All }}\n{key}\n{declarations}",
            encoding="utf-8",
        )
        original, regrouped = load(source), load(merged)
        assert regrouped.identity == original.identity
        assert {value.id for value in regrouped.entries} == {
            value.id for value in original.entries
        }
        assert regrouped.layout != original.layout


def test_a_missing_directory_is_an_error_and_an_empty_one_is_an_empty_catalog(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="replacement category directory"):
        load_replacement_catalog(tmp_path / "absent")
    (tmp_path / "empty").mkdir()
    assert load_replacement_catalog(tmp_path / "empty").entries == ()
    # Punctuation may not be empty: conversion is turned off by a guideline.
    with pytest.raises(ValueError, match="empty or exceeds"):
        load_spoken_punctuation_catalog(tmp_path / "empty")


@pytest.mark.parametrize(
    ("second", "match"),
    [
        ({"category": "one"}, "category id 'one' is declared twice"),
        ({"category": "two", "label": "ONE"}, "category label 'ONE' is declared twice"),
        ({"category": "two", "entry": "a"}, "id 'a' is declared twice"),
        ({"category": "two", "form": "ALPHA"}, "'alpha' is ambiguous between 'a' and 'b'"),
        ({"category": "two", "locale": "fr-FR"}, "locale 'fr-FR' differs"),
    ],
)
def test_collisions_across_category_files_name_both_files(
    tmp_path: Path, second: dict[str, Any], match: str
) -> None:
    write_file(tmp_path, "one.yaml", "one", replacement("a", "alpha"))
    write_file(
        tmp_path, "two.yaml", second["category"],
        replacement(second.get("entry", "b"), second.get("form", "beta")),
        label=second.get("label", ""), locale=second.get("locale", "en-US"),
    )
    with pytest.raises(ValueError, match=match) as failure:
        load_replacement_catalog(tmp_path)
    assert "one.yaml" in str(failure.value)
    assert "two.yaml" in str(failure.value)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("schema_version: 1\nlocale: en-US\nreplacements: {}\n", "missing key"),
        (
            (
                "schema_version: 1\nlocale: en-US\ncategory: { id: general, label: X }\n"
                "replacements: {}\n"
            ),
            "reserved",
        ),
        (
            (
                "schema_version: 1\nlocale: en-US\ncategory: { id: a, label: A, x: 1 }\n"
                "replacements: {}\n"
            ),
            "unknown key",
        ),
        ("{", "invalid replacement YAML"),
    ],
)
def test_a_malformed_category_file_is_reported_with_its_path(
    tmp_path: Path, text: str, match: str
) -> None:
    (tmp_path / "broken.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=match) as failure:
        load_replacement_catalog(tmp_path)
    assert "broken.yaml" in str(failure.value)


def test_undecodable_text_is_reported_as_the_file_it_is_in(tmp_path: Path) -> None:
    # UnicodeDecodeError cannot be rebuilt from a message, so it must be translated.
    (tmp_path / "latin.yaml").write_bytes(b"schema_version: 1\nlabel: \xff\xfe\n")
    with pytest.raises(ValueError, match=r"latin\.yaml"):
        load_replacement_catalog(tmp_path)


def test_resource_bounds_cover_the_catalog_and_never_one_category_file(tmp_path: Path) -> None:
    def entry(index: int) -> str:
        return (
            f'  e{index}:\n    spoken: ["word {index}"]\n    output: "!"\n'
            "    join_left: join\n    join_right: policy\n"
        )

    half = SPOKEN_PUNCTUATION_MAX_ENTRIES // 2
    for part in range(2):
        body = "".join(entry(part * half + offset) for offset in range(half))
        write_file(tmp_path, f"{part}.yaml", f"part{part}", body, key="spoken_punctuation")
    assert len(load_spoken_punctuation_catalog(tmp_path).entries) == SPOKEN_PUNCTUATION_MAX_ENTRIES
    write_file(tmp_path, "extra.yaml", "extra", entry(999), key="spoken_punctuation")
    with pytest.raises(ValueError, match=f"bound of {SPOKEN_PUNCTUATION_MAX_ENTRIES}"):
        load_spoken_punctuation_catalog(tmp_path)


def test_configuration_selects_one_complete_directory_per_catalog(tmp_path: Path) -> None:
    write_file(tmp_path / "r", "one.yaml", "one", replacement("a", "alpha", "A"))
    config = load_config_text(
        f'[transcription]\nreplacements_dir = "{(tmp_path / "r").as_posix()}"\n'
    )
    assert [value.id for value in config.replacement_catalog.entries] == ["a"]
    assert config.replacement_catalog.layout.category_of("a") == "one"


def test_regrouping_leaves_the_configuration_generation_alone(tmp_path: Path) -> None:
    copied = tmp_path / "replacements"
    shutil.copytree(locate_default_replacement_catalog(), copied)
    text = f'[transcription]\nreplacements_dir = "{copied.as_posix()}"\n'
    before = load_config_text(text)
    # Move three_d's declaration into the abbreviations file.
    source = copied / "programming.en-US.yaml"
    moved = source.read_text(encoding="utf-8").split("replacements:\n", 1)[1]
    source.unlink()
    target = copied / "abbreviations.en-US.yaml"
    target.write_text(target.read_text(encoding="utf-8") + moved, encoding="utf-8")
    after = load_config_text(text)
    assert after.replacement_catalog.layout != before.replacement_catalog.layout
    assert after.configuration_generation == before.configuration_generation


# -- user stores --------------------------------------------------------------------


def stored(tmp_path: Path) -> LexiconStore:
    store = LexiconStore.from_app_config(config_at(tmp_path))
    store.create_category("vocabulary", "names", "Names")
    store.save_vocabulary_entry(VocabularyEntry("v_a", "Alpha"), category="names")
    return store


def test_categories_and_membership_round_trip_with_their_entries(tmp_path: Path) -> None:
    store = stored(tmp_path)
    store.create_category("vocabulary", "empty", "Empty")
    document = json.loads(store.vocabulary_path.read_text(encoding="utf-8"))
    assert document["categories"] == {"empty": "Empty", "names": "Names"}
    assert document["entries"]["v_a"]["category"] == "names"

    reopened = LexiconStore.from_app_config(config_at(tmp_path)).authoring()
    assert reopened.vocabulary_layout == store.authoring().vocabulary_layout
    # An empty category is kept: the user made it on purpose.
    assert reopened.vocabulary_layout.category("empty") == Category("empty", "Empty")


def test_a_user_replacement_may_sit_in_a_shipped_category_without_redeclaring_it(
    tmp_path: Path,
) -> None:
    store = LexiconStore.from_app_config(config_at(tmp_path))
    entry = UserReplacementEntry("ur_a", ("a b",), "AB")
    store.save_user_replacement(entry, category="programming")
    document = json.loads(store.replacements_path.read_text(encoding="utf-8"))
    assert document["categories"] == {}
    assert document["replacements"]["ur_a"]["category"] == "programming"
    assert not LexiconStore.from_app_config(config_at(tmp_path)).snapshot().has_errors


@pytest.mark.parametrize(
    ("categories", "category", "match"),
    [
        ({}, "missing", "references unknown category 'missing'"),
        ({"general": "Mine"}, "general", "reserved"),
        ({"programming": "Mine"}, "general", "already used by a built-in category"),
        ({"mine": "Programming"}, "general", "already used by category 'programming'"),
    ],
)
def test_an_invalid_reference_names_the_file_and_is_never_moved_to_general(
    tmp_path: Path, categories: dict[str, str], category: str, match: str
) -> None:
    path = tmp_path / "lexicon" / "replacements.json"
    path.parent.mkdir()
    path.write_text(
        json.dumps({
            "schema_version": 1, "locale": "en-US", "categories": categories,
            "replacements": {"ur_a": {"category": category, "forms": ["a b"], "written": "AB"}},
            "overrides": {}, "disabled": [], "builtin_categories": {},
        }),
        encoding="utf-8",
    )
    original = path.read_bytes()
    snapshot = LexiconStore.from_app_config(config_at(tmp_path)).snapshot()
    error = snapshot.load_error("replacements")
    assert error is not None
    assert error.path == str(path)
    assert match in error.message
    assert snapshot.replacements == ()
    assert path.read_bytes() == original


@pytest.mark.parametrize("missing", ["categories", "category"])
def test_the_previous_document_shape_is_refused(tmp_path: Path, missing: str) -> None:
    entry = {"category": "general", "written": "Alpha"}
    document = {"schema_version": 1, "locale": "en-US", "categories": {}, "entries": {"v_a": entry}}
    document.pop(missing, None)
    entry.pop(missing, None)
    path = tmp_path / "lexicon" / "vocabulary.json"
    path.parent.mkdir()
    path.write_text(json.dumps(document), encoding="utf-8")
    error = LexiconStore.from_app_config(config_at(tmp_path)).snapshot().load_error("vocabulary")
    assert error is not None
    assert missing in error.message


def test_a_category_only_edit_publishes_as_edited_without_moving_any_digest(
    tmp_path: Path,
) -> None:
    store = stored(tmp_path)
    before, revision = store.snapshot(), store.authoring().publication_revision
    seen: list[tuple[str, int]] = []
    store.set_change_callback(
        lambda snapshot, reason: seen.append((reason, snapshot.validity_revision))
    )
    store.move_entry("vocabulary", "v_a", GENERAL_CATEGORY_ID)
    after = store.snapshot()
    assert after.generation == before.generation
    assert after.vocabulary == before.vocabulary
    # Decided 2026-11-29: the ordinary path, which may close an open offer.
    assert seen == [("edited", before.validity_revision + 1)]
    assert store.authoring().publication_revision == revision + 1


def test_moving_an_entry_changes_no_replacement_match(tmp_path: Path) -> None:
    store = LexiconStore.from_app_config(config_at(tmp_path))
    store.save_user_replacement(UserReplacementEntry("ur_a", ("three d",), "3-D"))
    shipped = load_default_replacement_catalog()
    from voice_muffin.transcription.replacements import effective_replacement_catalog

    def matches() -> list[tuple[str, str]]:
        catalog = effective_replacement_catalog(shipped, store.snapshot().replacements)
        return [(v.layer, v.entry.id) for v in find_replacement_matches("a three d b", catalog)]

    before = matches()
    store.move_entry("replacements", "ur_a", "programming")
    assert matches() == before == [("user", "ur_a")]


def test_a_phone_refresh_never_restores_an_older_category(tmp_path: Path) -> None:
    store = stored(tmp_path)

    class MovingProvider(FakePronunciationProvider):
        def pronounce(self, words: Any) -> Any:
            # A move lands while the provider call is outside the store lock. It
            # leaves the vocabulary digest unchanged, so the refresh still writes.
            if store.authoring().vocabulary_layout.category_of("v_a") == "names":
                store.move_entry("vocabulary", "v_a", GENERAL_CATEGORY_ID)
            return super().pronounce(words)

    store.attach_pronunciation_service(service_with(MovingProvider()))
    assert store.refresh_pronunciations().changed
    reopened = LexiconStore.from_app_config(config_at(tmp_path)).authoring()
    entry = reopened.snapshot.vocabulary_entry("v_a")
    assert entry is not None
    assert entry.pronunciations[0].phones
    assert reopened.vocabulary_layout.category_of("v_a") == GENERAL_CATEGORY_ID


def test_an_external_edit_is_never_overwritten_by_a_stale_store(tmp_path: Path) -> None:
    first, second = stored(tmp_path), LexiconStore.from_app_config(config_at(tmp_path))
    second.move_entry("vocabulary", "v_a", GENERAL_CATEGORY_ID)
    written = first.vocabulary_path.read_bytes()
    with pytest.raises(StoreChangedOnDiskError):
        first.save_vocabulary_entry(VocabularyEntry("v_b", "Beta"))
    assert first.vocabulary_path.read_bytes() == written
    # A cache refresh backs off too, and says why.
    first.attach_pronunciation_service(service_with(FakePronunciationProvider()))
    assert "changed on disk" in (first.refresh_pronunciations().failure or "")
    first.reload()
    first.save_vocabulary_entry(VocabularyEntry("v_b", "Beta"))
    assert first.authoring().vocabulary_layout.category_of("v_a") == GENERAL_CATEGORY_ID


def test_learned_corrections_follow_their_vocabulary_category_and_are_never_rewritten(
    tmp_path: Path,
) -> None:
    service = service_at(tmp_path)
    store = service.store
    store.create_category("vocabulary", "names", "Names")
    store.save_vocabulary_entry(VocabularyEntry("v_a", "Alpha"), category="names")
    key = learn(service, linked("al far", "v_a", "Alpha"))
    pair = learn(service, homophone("write", "right"))
    assert store.flush(5)
    learned_file = store.corrections_path.read_bytes()

    def group(entry_key: str) -> str:
        return learned_category(store.correction(entry_key), store.authoring()).label

    assert group(key) == "Vocabulary: Names"
    assert group(pair) == "Homophones"
    store.move_entry("vocabulary", "v_a", GENERAL_CATEGORY_ID)
    assert group(key) == "Vocabulary: General"
    assert store.flush(5)
    assert store.corrections_path.read_bytes() == learned_file


def test_a_vocabulary_category_named_like_a_learned_group_stays_distinguishable(
    tmp_path: Path,
) -> None:
    service = service_at(tmp_path)
    service.store.create_category("vocabulary", "homophones", "Homophones")
    service.store.save_vocabulary_entry(VocabularyEntry("v_a", "Alpha"), category="homophones")
    key = learn(service, linked("al far", "v_a", "Alpha"))
    pair = learn(service, homophone("write", "right"))
    authoring = service.store.authoring()
    linked_group = learned_category(service.store.correction(key), authoring)
    standalone = learned_category(service.store.correction(pair), authoring)
    assert (linked_group.id, linked_group.label) != (standalone.id, standalone.label)


def test_an_entry_removed_by_hand_groups_as_unavailable_not_as_new(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    service.store.save_vocabulary_entry(VocabularyEntry("v_a", "Alpha"))
    key = learn(service, linked("al far", "v_a", "Alpha"))
    correction = service.store.correction(key)
    authoring = service.store.authoring()
    without = replace(
        authoring, snapshot=replace(authoring.snapshot, vocabulary=(), learned=())
    )
    assert learned_category(correction, without).id == "vocabulary:unavailable"
