# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Built-in literals the user customizes, disables, moves, and restores (M133)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tests.m133_helpers import config_at, service_at
from voice_muffin.authoring.records import (
    FieldConflictError,
    ReplacementRecord,
    builtin_replacement_record,
)
from voice_muffin.authoring.service import AuthoringService
from voice_muffin.lexicon.model import UserReplacementEntry
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.transcription.replacements import (
    BuiltinReplacementChanges,
    effective_replacement_catalog,
    find_replacement_matches,
)

THREE_D = UserReplacementEntry("three_d", ("three d",), "3-D", capitalization="literal")


def store_at(tmp_path: Path) -> LexiconStore:
    return LexiconStore.from_app_config(config_at(tmp_path))


def document(tmp_path: Path) -> dict[str, Any]:
    path = tmp_path / "lexicon" / "replacements.json"
    result: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return result


def written(service: AuthoringService, text: str) -> str | None:
    return service.preview_replacement(text).rendered


def record(service: AuthoringService, entry_id: str) -> ReplacementRecord:
    found = builtin_replacement_record(
        service.store.authoring(), service.config.replacement_catalog, entry_id
    )
    assert found is not None
    return found.current


# -- what matching does ---------------------------------------------------------------


def test_an_override_replaces_the_whole_entry_including_its_forms(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    service.store.save_builtin_replacement(THREE_D)
    assert written(service, "a three d model") == "A 3-D model"
    # Unlike a user entry's shadowing, a form left out no longer matches at all.
    assert written(service, "a 3d model") == "A 3d model"
    service.store.restore_builtin_replacement("three_d")
    assert written(service, "a three d model") == "A 3D model"
    assert written(service, "a 3d model") == "A 3D model"


def test_a_disabled_entry_matches_nothing_and_the_others_still_do(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    service.store.set_builtin_replacement_disabled("three_d", True)
    assert written(service, "x three d et cetera") == "X three d etc."
    service.store.set_builtin_replacement_disabled("three_d", False)
    assert written(service, "x three d et cetera") == "X 3D etc."


def test_disabling_every_entry_is_allowed(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    for entry in service.config.replacement_catalog.entries:
        service.store.set_builtin_replacement_disabled(entry.id, True)
    assert written(service, "x three d et cetera") == "X three d et cetera"


def test_an_override_keeps_the_built_in_identity_in_its_evidence(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    store.save_builtin_replacement(THREE_D)
    catalog = store.snapshot().effective_replacements(config_at(tmp_path).replacement_catalog)
    (match,) = find_replacement_matches("a three d b", catalog)
    assert (match.layer, match.entry) == ("shipped", THREE_D)


def test_a_user_entry_with_a_built_in_id_is_a_different_entry(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    store = service.store
    own = UserReplacementEntry("three_d", ("cubic",), "cube")
    store.save_user_replacement(own, category="abbreviations")
    store.save_builtin_replacement(THREE_D, category="general")
    reopened = store_at(tmp_path).authoring()
    assert reopened.snapshot.replacements == (own,)
    assert reopened.snapshot.builtin_changes.overrides == (THREE_D,)
    assert reopened.replacement_layout.category_of("three_d") == "abbreviations"
    assert reopened.builtin_category("three_d") == "general"


def test_every_consumer_composes_the_catalog_from_the_snapshot(tmp_path: Path) -> None:
    store, catalog = store_at(tmp_path), config_at(tmp_path).replacement_catalog
    assert store.snapshot().is_empty
    # Untouched, it is the shipped catalog's own index, not a rebuilt copy.
    assert store.snapshot().effective_replacements(catalog) is catalog.effective
    store.set_builtin_replacement_disabled("three_d", True)
    assert not store.snapshot().is_empty
    effective = store.snapshot().effective_replacements(catalog)
    assert "three_d" not in {value.id for value in effective.shipped}


def test_undo_replays_an_override_and_can_take_it_back(tmp_path: Path) -> None:
    from tests.m18_helpers import render_case
    from voice_muffin.transcription.model import TextInsertionProposal
    from voice_muffin.transcription.renderer import replay_render

    store = store_at(tmp_path)
    store.save_builtin_replacement(THREE_D)
    case = render_case(
        "a three d model",
        app="code",
        insertion_policy_default="exact",
        replacement_catalog=config_at(tmp_path).replacement_catalog,
        lexicon=store.snapshot(),
    )
    assert isinstance(case.result, TextInsertionProposal)
    assert case.renderer is not None and case.request is not None
    basis = case.renderer.render_basis(case.request, case.result)
    # Later changes to the store must not reach an utterance already typed.
    store.set_builtin_replacement_disabled("three_d", True)
    assert case.result.rendered_text == "a 3-D model"
    assert replay_render(basis).result == case.result
    (applied,) = [v for v in case.result.decision_provenance if v.stage == "hard_replacement"]
    undone = replay_render(basis, frozenset({applied.decision_id})).result
    assert isinstance(undone, TextInsertionProposal)
    assert undone.rendered_text == "a three d model"


# -- identity -------------------------------------------------------------------------


def test_every_change_to_what_matches_changes_the_generation(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    seen = [store.snapshot().generation.value]
    for change in (
        lambda: store.save_builtin_replacement(THREE_D),
        lambda: store.set_builtin_replacement_disabled("three_d", True),
        lambda: store.set_builtin_replacement_disabled("et_cetera", True),
    ):
        seen.append(change().generation.value)
    assert len(set(seen)) == len(seen)
    # Reopening computes the same identity from the file.
    assert store_at(tmp_path).snapshot().generation.value == seen[-1]
    store.restore_builtin_replacement("three_d")
    assert store.restore_builtin_replacement("et_cetera").generation.value == seen[0]


def test_a_move_changes_no_matching_identity(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    before = store.snapshot().generation
    before_count = store.authoring().entry_count("replacements", "abbreviations")
    store.move_builtin_replacement("three_d", "abbreviations")
    assert store.snapshot().generation == before
    assert store.snapshot().builtin_changes.is_empty
    authoring = store_at(tmp_path).authoring()
    assert authoring.builtin_category("three_d") == "abbreviations"
    assert authoring.entry_count("replacements", "abbreviations") == before_count + 1
    assert authoring.entry_count("replacements", "programming") == 0
    # Moving it home leaves no trace in the file.
    store.move_builtin_replacement("three_d", "programming")
    assert document(tmp_path)["builtin_categories"] == {}


def test_saving_the_default_back_leaves_no_override_behind(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    before = store.snapshot().generation
    default = next(
        v for v in config_at(tmp_path).replacement_catalog.entries if v.id == "three_d"
    )
    store.save_builtin_replacement(THREE_D)
    store.save_builtin_replacement(default)
    # A stored copy of the default would freeze the entry against a later
    # version of the built-in catalog.
    assert document(tmp_path)["overrides"] == {}
    assert store.snapshot().generation == before


# -- persistence and validation -------------------------------------------------------------


def test_changes_survive_a_reopen_and_an_unrelated_save(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    store.save_builtin_replacement(THREE_D, category="abbreviations")
    store.set_builtin_replacement_disabled("et_cetera", True)
    store.save_user_replacement(UserReplacementEntry("ur_a", ("a b",), "AB"))
    assert document(tmp_path)["disabled"] == ["et_cetera"]
    assert document(tmp_path)["builtin_categories"] == {"three_d": "abbreviations"}
    reopened = store_at(tmp_path).snapshot()
    assert not reopened.has_errors
    assert reopened.builtin_changes == BuiltinReplacementChanges(
        (THREE_D,), frozenset({"et_cetera"})
    )


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"builtin_categories": {"three_d": "nowhere"}}, "unknown category 'nowhere'"),
        ({"disabled": ["three_d", "three_d"]}, "duplicate id"),
        ({"disabled": "three_d"}, "string list"),
        (
            {"overrides": {"three_d": {"forms": ["et cetera"], "written": "3D"}}},
            "ambiguous between",
        ),
        ({"overrides": {"three_d": {"forms": [], "written": "3D"}}}, "nonempty string list"),
        (
            {"overrides": {"three_d": {"forms": ["a"], "written": "b", "category": "general"}}},
            "unknown key",
        ),
    ],
)
def test_an_invalid_change_names_the_file_and_is_never_partly_used(
    tmp_path: Path, changes: dict[str, object], match: str
) -> None:
    path = tmp_path / "lexicon" / "replacements.json"
    path.parent.mkdir()
    path.write_text(
        json.dumps({
            "schema_version": 1, "locale": "en-US", "categories": {}, "replacements": {},
            "overrides": {}, "disabled": [], "builtin_categories": {}, **changes,
        }),
        encoding="utf-8",
    )
    snapshot = store_at(tmp_path).snapshot()
    error = snapshot.load_error("replacements")
    assert error is not None
    assert error.path == str(path) and match in error.message
    assert snapshot.builtin_changes.is_empty


def stale_document(tmp_path: Path) -> Path:
    path = tmp_path / "lexicon" / "replacements.json"
    path.parent.mkdir()
    path.write_text(
        json.dumps({
            "schema_version": 1, "locale": "en-US", "categories": {},
            "replacements": {
                "ur_a": {"category": "general", "forms": ["a b"], "written": "AB"}
            },
            "overrides": {
                "gone": {"forms": ["three d"], "written": "gone"},
                "three_d": {"forms": ["three d"], "written": "3-D"},
            },
            "disabled": ["also_gone", "et_cetera"],
            "builtin_categories": {"gone": "deleted_long_ago"},
        }),
        encoding="utf-8",
    )
    return path


def test_a_change_to_an_entry_an_update_removed_costs_nothing_else(tmp_path: Path) -> None:
    stale_document(tmp_path)
    service = service_at(tmp_path)
    authoring = service.store.authoring()
    assert not authoring.snapshot.has_errors
    assert authoring.stale_builtins.ids == ("also_gone", "gone")
    # It is never used, even where its forms would collide with a real entry's.
    assert written(service, "three d et cetera a b") == "3-D et cetera AB"
    # An unrelated save writes the skipped changes back.
    service.store.save_user_replacement(UserReplacementEntry("ur_c", ("c d",), "CD"))
    assert set(document(tmp_path)["overrides"]) == {"gone", "three_d"}
    assert document(tmp_path)["disabled"] == ["also_gone", "et_cetera"]
    assert service.store.load_findings().stale_builtins == ("also_gone", "gone")
    generation = service.store.snapshot().generation
    service.remove_stale("replacements", "gone")
    service.remove_stale("replacements", "also_gone")
    assert set(document(tmp_path)["overrides"]) == {"three_d"}
    assert document(tmp_path)["disabled"] == ["et_cetera"]
    # Nothing used them, so forgetting them changes nothing that matches.
    assert service.store.snapshot().generation == generation
    with pytest.raises(KeyError, match="unknown unused change"):
        service.remove_stale("replacements", "gone")


def test_a_skipped_change_works_again_when_the_entry_returns(tmp_path: Path) -> None:
    stale_document(tmp_path)
    config = config_at(tmp_path)
    store = LexiconStore.from_app_config(config)
    store.save_user_replacement(UserReplacementEntry("ur_c", ("c d",), "CD"))
    returned = replace(
        config.replacement_catalog.entries[0], id="gone", forms=("gone form",), written="default"
    )
    from voice_muffin.core.categories import Category, CategoryLayout
    from voice_muffin.transcription.replacements import (
        ReplacementCatalog,
        ReplacementCatalogIdentity,
        replacement_semantic_digest,
    )

    entries = (returned,)
    catalog = ReplacementCatalog(
        ReplacementCatalogIdentity(
            1, "en-US",
            replacement_semantic_digest(schema_version=1, locale="en-US", entries=entries),
        ),
        entries,
        CategoryLayout((Category("programming", "Programming", "shipped"),),
                       {"gone": "programming"}),
    )
    later = LexiconStore(
        data_dir=store.data_dir, locale="en-US", shipped_replacements=catalog
    ).authoring()
    override = later.snapshot.builtin_changes.override("gone")
    assert override is not None and override.written == "gone"


def test_the_tools_report_forget_and_start_over(tmp_path: Path) -> None:
    from tests.test_authoring_devtools_m133 import lexicon, punctuation

    path = stale_document(tmp_path)
    assert "also_gone, gone" in lexicon(tmp_path, "validate")
    lexicon(tmp_path, "remove-stale", "gone")
    assert "unused changes" in lexicon(tmp_path, "validate")
    lexicon(tmp_path, "remove-stale", "also_gone")
    assert "unused changes" not in lexicon(tmp_path, "validate")
    path.write_text("{", encoding="utf-8")
    refused = lexicon(
        tmp_path, "add", "--store", "replacements", "--id", "ur_x", "--written", "X",
        "--form", "x y", code=1,
    )
    assert "start over" in refused
    assert "replacements.json.bak" in lexicon(tmp_path, "start-over", "--store", "replacements")
    assert document(tmp_path)["replacements"] == {}
    lexicon(tmp_path, "start-over", "--store", "replacements", code=1)
    punctuation_path = tmp_path / "transcription" / "punctuation.json"
    punctuation_path.parent.mkdir()
    punctuation_path.write_text("{", encoding="utf-8")
    punctuation(tmp_path, "suppress", "comma", code=1)
    punctuation(tmp_path, "start-over")
    punctuation(tmp_path, "suppress", "comma")
    assert punctuation_path.with_name("punctuation.json.bak").read_text("utf-8") == "{"


@pytest.mark.parametrize("missing", ["overrides", "disabled", "builtin_categories"])
def test_the_document_declares_every_section(tmp_path: Path, missing: str) -> None:
    store_at(tmp_path).save_user_replacement(UserReplacementEntry("ur_a", ("a b",), "AB"))
    raw = document(tmp_path)
    del raw[missing]
    path = tmp_path / "lexicon" / "replacements.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    error = store_at(tmp_path).snapshot().load_error("replacements")
    assert error is not None and missing in error.message


def test_a_refused_change_writes_nothing(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    store.save_builtin_replacement(THREE_D)
    before, snapshot = store.replacements_path.read_bytes(), store.snapshot()
    with pytest.raises(ValueError, match="built-in replacement form is ambiguous"):
        store.save_builtin_replacement(replace(THREE_D, forms=("et cetera",)))
    for unknown in (
        lambda: store.save_builtin_replacement(replace(THREE_D, id="nope")),
        lambda: store.set_builtin_replacement_disabled("nope", True),
        lambda: store.restore_builtin_replacement("nope"),
        lambda: store.move_builtin_replacement("nope", "general"),
    ):
        with pytest.raises(KeyError, match="unknown built-in replacement"):
            unknown()
    assert store.replacements_path.read_bytes() == before
    assert store.snapshot() is snapshot


def test_restoring_a_form_another_override_took_is_refused_not_silent(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    store.save_builtin_replacement(THREE_D)
    store.save_builtin_replacement(
        UserReplacementEntry("et_cetera", ("et cetera", "3d"), "etc.")
    )
    with pytest.raises(ValueError, match="ambiguous"):
        store.restore_builtin_replacement("three_d")
    store.restore_builtin_replacement("et_cetera")
    store.restore_builtin_replacement("three_d")
    assert store.snapshot().builtin_changes.is_empty


def test_a_store_without_a_built_in_catalog_refuses_changes(tmp_path: Path) -> None:
    store = LexiconStore(data_dir=tmp_path)
    with pytest.raises(KeyError, match="unknown built-in replacement"):
        store.set_builtin_replacement_disabled("three_d", True)


def test_composition_refuses_ids_the_catalog_does_not_have(tmp_path: Path) -> None:
    catalog = config_at(tmp_path).replacement_catalog
    with pytest.raises(ValueError, match="'nope' names no built-in"):
        effective_replacement_catalog(
            catalog, (), BuiltinReplacementChanges(disabled=frozenset({"nope"}))
        )


# -- merging ----------------------------------------------------------------------------


def test_an_edit_merges_field_by_field_with_one_made_elsewhere(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    base = record(service, "three_d")
    service.store.move_builtin_replacement("three_d", "abbreviations")
    service.save_builtin_replacement(replace(base, entry=replace(base.entry, written="3-D")), base)
    current = record(service, "three_d")
    assert (current.entry.written, current.category) == ("3-D", "abbreviations")


def test_the_same_field_changed_twice_is_a_conflict(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    base = record(service, "three_d")
    service.store.save_builtin_replacement(replace(base.entry, written="3-D"))
    with pytest.raises(FieldConflictError) as raised:
        service.save_builtin_replacement(
            replace(base, entry=replace(base.entry, written="tri-D")), base
        )
    assert raised.value.fields == ("written",)
    assert record(service, "three_d").entry.written == "3-D"


# -- evidence ---------------------------------------------------------------------------


def test_the_change_event_names_what_is_customized_and_disabled(tmp_path: Path) -> None:
    from voice_muffin.runtime.events import LexiconChanged

    fields: dict[str, Any] = {"customized_builtins": ("three_d",), "disabled_builtins": ("x",)}
    event = LexiconChanged(generation="g", reason="edited", **fields)
    assert event.customized_builtins == ("three_d",)
    with pytest.raises(TypeError, match="disabled_builtins"):
        LexiconChanged(generation="g", reason="edited", disabled_builtins=["x"])  # type: ignore[arg-type]


def test_the_developer_tool_lists_the_effective_entries_and_the_changes(tmp_path: Path) -> None:
    from tests.test_authoring_devtools_m133 import lexicon

    store = store_at(tmp_path)
    store.save_builtin_replacement(THREE_D)
    store.set_builtin_replacement_disabled("et_cetera", True)
    effective = lexicon(tmp_path, "list", "--store", "replacements", "--source", "effective")
    assert "3-D" in effective and "customized" in effective
    assert "etc." not in effective.split("Changed Built-in Replacements")[0]
    # The defaults stay inspectable as they were authored.
    shipped = lexicon(tmp_path, "list", "--store", "replacements", "--source", "shipped")
    assert "etc." in shipped and "3D" in shipped
    assert "disabled" in lexicon(tmp_path, "validate")
