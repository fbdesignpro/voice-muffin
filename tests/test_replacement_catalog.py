# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from copy import deepcopy
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

from tests.m18_helpers import render_case
from voice_muffin.core.config import (
    DEFAULT_REPLACEMENTS_DIR as CONFIG_DEFAULT_REPLACEMENTS_DIR,
)
from voice_muffin.core.config import (
    TranscriptionConfig,
    load_config,
)
from voice_muffin.transcription.model import TextInsertionProposal
from voice_muffin.transcription.replacements import (
    DEFAULT_REPLACEMENTS_DIR,
    REPLACEMENT_MAX_ENTRIES,
    REPLACEMENT_MAX_FORM_CHARS,
    REPLACEMENT_MAX_FORM_TOKENS,
    REPLACEMENT_MAX_FORMS,
    REPLACEMENT_MAX_FORMS_PER_ENTRY,
    REPLACEMENT_MAX_WRITTEN_CHARS,
    ReplacementCatalog,
    find_replacement_matches,
    load_default_replacement_catalog,
    load_replacement_catalog,
    locate_default_replacement_catalog,
    replacement_catalog_from_data,
)

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src" / "voice_muffin"


def valid_data() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "locale": "en-US",
        "category": {"id": "test", "label": "Test"},
        "replacements": {
            "et_cetera": {
                "forms": ["et cetera", "etcetera"],
                "written": "etc.",
                "capitalization": "normal",
            },
            "three_d": {
                "forms": ["three d", "3 d", "3d"],
                "written": "3D",
                "capitalization": "literal",
            },
        },
    }


def catalog_from(**replacements: dict[str, Any]) -> ReplacementCatalog:
    return replacement_catalog_from_data(
        {
            "schema_version": 1,
            "locale": "en-US",
            "category": {"id": "test", "label": "Test"},
            "replacements": dict(replacements),
        }
    )


def write_catalog(
    directory: Path, body: str, *, category: str = "test", name: str = "test.en-US.yaml"
) -> Path:
    """Write one category file and return the catalog directory holding it."""

    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(
        "schema_version: 1\nlocale: en-US\n"
        f"category: {{ id: {category}, label: {category.title()} }}\n"
        f"replacements:\n{body}",
        encoding="utf-8",
    )
    return directory


def config_for(tmp_path: Path, catalog_dir: Path) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(
        f'[transcription]\nreplacements_dir = "{catalog_dir.as_posix()}"\n',
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# Shipped catalog
# ---------------------------------------------------------------------------


def test_shipped_catalog_loads_the_agreed_entries_and_metadata() -> None:
    catalog = load_default_replacement_catalog()

    assert locate_default_replacement_catalog().is_dir()
    assert catalog.identity.schema_version == 1
    assert catalog.locale == "en-US"
    # The etc. and 3D entries are the reviewed version-1 acceptance content, so
    # their written targets and capitalization are contract, not preference.
    # Form lists may still grow with new recognizer spellings, so the agreed
    # spellings are required to be present rather than exhaustive.
    et_cetera = catalog.entry_for("et_cetera")
    assert et_cetera.written == "etc."
    assert et_cetera.capitalization == "normal"
    assert {"et cetera", "etcetera"} <= set(et_cetera.forms)
    three_d = catalog.entry_for("three_d")
    assert three_d.written == "3D"
    assert three_d.capitalization == "literal"
    assert {"three d", "3 d", "3d"} <= set(three_d.forms)
    # Amendment A3: the shipped entries omit join metadata, which loads as the
    # default policy on both sides.
    assert all(
        entry.join_left == "policy" and entry.join_right == "policy"
        for entry in catalog.entries
    )


def test_shipped_catalog_yaml_is_bom_free() -> None:
    files = tuple(locate_default_replacement_catalog().glob("*.yaml"))
    assert files
    assert not any(path.read_bytes().startswith(b"\xef\xbb\xbf") for path in files)


def test_config_and_module_agree_on_the_default_catalog_path() -> None:
    # config.py repeats the literal so the transcription package stays lazily
    # imported; drift between the two would silently load the wrong catalog.
    assert CONFIG_DEFAULT_REPLACEMENTS_DIR == DEFAULT_REPLACEMENTS_DIR
    assert (
        TranscriptionConfig().replacements_dir
        == DEFAULT_REPLACEMENTS_DIR.as_posix()
    )


# ---------------------------------------------------------------------------
# Strict parsing
# ---------------------------------------------------------------------------


def _set_root(key: str, value: object):  # type: ignore[no-untyped-def]
    def mutate(data: dict[str, Any]) -> None:
        data[key] = value

    return mutate


def _set_entry(entry_id: str, key: str, value: object):  # type: ignore[no-untyped-def]
    def mutate(data: dict[str, Any]) -> None:
        data["replacements"][entry_id][key] = value

    return mutate


def _drop_entry_key(entry_id: str, key: str):  # type: ignore[no-untyped-def]
    def mutate(data: dict[str, Any]) -> None:
        del data["replacements"][entry_id][key]

    return mutate


def _rename_entry(old: str, new: str):  # type: ignore[no-untyped-def]
    def mutate(data: dict[str, Any]) -> None:
        data["replacements"][new] = data["replacements"].pop(old)

    return mutate


def _bulk_entries(count: int, forms_per_entry: int):  # type: ignore[no-untyped-def]
    def mutate(data: dict[str, Any]) -> None:
        data["replacements"] = {
            f"entry_{index}": {
                "forms": [f"form {index} {offset}" for offset in range(forms_per_entry)],
                "written": "x",
                "capitalization": "normal",
            }
            for index in range(count)
        }

    return mutate


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        (_set_root("extra", 1), "unknown key"),
        (_set_root("schema_version", 2), "schema version must be 1"),
        (_set_root("schema_version", True), "schema version must be 1"),
        (_set_root("locale", ""), "locale is invalid"),
        (_set_root("locale", "english"), "locale is invalid"),
        (_set_root("locale", 1), "locale is invalid"),
        (_set_root("replacements", []), "must be a mapping"),
        (_set_entry("et_cetera", "extra", 1), "unknown key"),
        (_drop_entry_key("et_cetera", "written"), "missing key"),
        (_drop_entry_key("et_cetera", "capitalization"), "missing key"),
        (_drop_entry_key("et_cetera", "forms"), "missing key"),
        (_rename_entry("et_cetera", "Et_Cetera"), "id must be stable"),
        (_rename_entry("et_cetera", "1_cetera"), "id must be stable"),
        (_set_entry("et_cetera", "forms", "et cetera"), "nonempty string list"),
        (_set_entry("et_cetera", "forms", []), "nonempty string list"),
        (_set_entry("et_cetera", "forms", [1]), "nonempty string list"),
        (_set_entry("et_cetera", "forms", [""]), "nonempty and trimmed"),
        (_set_entry("et_cetera", "forms", [" et cetera"]), "nonempty and trimmed"),
        (_set_entry("et_cetera", "forms", ["et cetera "]), "nonempty and trimmed"),
        (_set_entry("et_cetera", "forms", ["et\tcetera"]), "must not contain tabs"),
        (_set_entry("et_cetera", "forms", ["et\ncetera"]), "must not contain tabs"),
        (_set_entry("et_cetera", "forms", ["et\rcetera"]), "must not contain tabs"),
        (_set_entry("et_cetera", "forms", ["et\u2028cetera"]), "must not contain tabs"),
        (_set_entry("et_cetera", "forms", ["et\u2029cetera"]), "must not contain tabs"),
        (_set_entry("et_cetera", "forms", ["et\u0085cetera"]), "must not contain tabs"),
        (
            _set_entry("et_cetera", "forms", ["et cetera", "Et  Cetera"]),
            "duplicate form",
        ),
        (
            _set_entry(
                "et_cetera",
                "forms",
                [f"form {index}" for index in range(REPLACEMENT_MAX_FORMS_PER_ENTRY + 1)],
            ),
            "entry exceeds the form bound",
        ),
        (
            _set_entry(
                "et_cetera",
                "forms",
                [" ".join("t" * (REPLACEMENT_MAX_FORM_TOKENS + 1))],
            ),
            "exceeds the token bound",
        ),
        (
            _set_entry("et_cetera", "forms", ["t" * (REPLACEMENT_MAX_FORM_CHARS + 1)]),
            "exceeds the character bound",
        ),
        (_set_entry("et_cetera", "written", ""), "nonempty string"),
        (_set_entry("et_cetera", "written", 1), "written must be a string"),
        (_set_entry("et_cetera", "written", " etc."), "must not be padded"),
        (_set_entry("et_cetera", "written", "etc.\n"), "must not contain tabs"),
        (_set_entry("et_cetera", "written", "etc.\u2029"), "must not contain tabs"),
        (
            _set_entry("et_cetera", "written", "t" * (REPLACEMENT_MAX_WRITTEN_CHARS + 1)),
            "written target exceeds the character bound",
        ),
        (_set_entry("et_cetera", "capitalization", "Title"), "capitalization is invalid"),
        (_set_entry("et_cetera", "capitalization", 1), "capitalization must be a string"),
        (_set_entry("et_cetera", "join_left", "preserve"), "join_left is invalid"),
        (_set_entry("et_cetera", "join_right", "preserve"), "join_right is invalid"),
        (_set_entry("et_cetera", "join_left", 1), "joins must be strings"),
        (_set_entry("et_cetera", "et_cetera", 1), "unknown key"),
        (_bulk_entries(REPLACEMENT_MAX_ENTRIES + 1, 1), "exceeds the entry bound"),
    ],
)
def test_catalog_rejects_every_specified_validation_failure(
    mutation,  # type: ignore[no-untyped-def]
    error: str,
) -> None:
    data = valid_data()
    mutation(data)

    with pytest.raises((TypeError, ValueError), match=error):
        replacement_catalog_from_data(data)


def test_catalog_rejects_a_non_mapping_root_and_entry() -> None:
    with pytest.raises(TypeError, match="must be a mapping"):
        replacement_catalog_from_data([])
    data = valid_data()
    data["replacements"]["et_cetera"] = ["et cetera"]
    with pytest.raises(TypeError, match="must be a mapping"):
        replacement_catalog_from_data(data)


def test_catalog_rejects_more_forms_than_the_reviewed_bound() -> None:
    data = valid_data()
    entries = REPLACEMENT_MAX_FORMS // REPLACEMENT_MAX_FORMS_PER_ENTRY + 1
    _bulk_entries(entries, REPLACEMENT_MAX_FORMS_PER_ENTRY)(data)

    with pytest.raises(ValueError, match="catalog exceeds the form bound"):
        replacement_catalog_from_data(data)


def test_catalog_rejects_duplicate_yaml_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate"
    write_catalog(
        path,
        "  et_cetera:\n"
        '    forms: ["et cetera"]\n'
        '    written: "etc."\n'
        "    capitalization: normal\n"
        "  et_cetera:\n"
        '    forms: ["etcetera"]\n'
        '    written: "etc."\n'
        "    capitalization: normal\n",
    )

    with pytest.raises(ValueError, match="duplicate key"):
        load_replacement_catalog(path)


def test_catalog_rejects_case_folded_form_collisions_across_entries() -> None:
    data = valid_data()
    # Both entries share one written target; the form must still be refused so
    # it can never silently select between two entry identities.
    data["replacements"]["also_etc"] = {
        "forms": ["Et Cetera"],
        "written": "etc.",
        "capitalization": "normal",
    }

    with pytest.raises(ValueError, match="ambiguous between"):
        replacement_catalog_from_data(data)


def test_catalog_rejects_duplicate_entry_ids_built_directly() -> None:
    catalog = catalog_from(
        jose={"forms": ["jose"], "written": "Jose", "capitalization": "literal"}
    )
    with pytest.raises(ValueError, match="ids must be unique"):
        ReplacementCatalog(catalog.identity, catalog.entries + catalog.entries)


# ---------------------------------------------------------------------------
# Semantic identity
# ---------------------------------------------------------------------------


def test_semantic_digest_ignores_mapping_and_form_order() -> None:
    data = valid_data()
    reordered = {
        "schema_version": 1,
        "locale": "en-US",
        "category": {"id": "test", "label": "Test"},
        "replacements": {
            "three_d": {
                "forms": ["3d", "three d", "3 d"],
                "written": "3D",
                "capitalization": "literal",
            },
            "et_cetera": {
                "forms": ["etcetera", "et cetera"],
                "written": "etc.",
                "capitalization": "normal",
            },
        },
    }

    assert (
        replacement_catalog_from_data(data).identity.semantic_digest
        == replacement_catalog_from_data(reordered).identity.semantic_digest
    )


def test_semantic_digest_changes_with_a_semantic_change() -> None:
    baseline = replacement_catalog_from_data(valid_data()).identity.semantic_digest
    changed = deepcopy(valid_data())
    changed["replacements"]["et_cetera"]["written"] = "etc"

    assert (
        replacement_catalog_from_data(changed).identity.semantic_digest != baseline
    )


def test_omitted_join_metadata_matches_an_explicit_policy_declaration() -> None:
    omitted = replacement_catalog_from_data(valid_data())
    explicit = deepcopy(valid_data())
    for entry in explicit["replacements"].values():
        entry["join_left"] = "policy"
        entry["join_right"] = "policy"
    joined = deepcopy(valid_data())
    joined["replacements"]["et_cetera"]["join_left"] = "join"

    assert omitted.entry_for("et_cetera").join_left == "policy"
    assert omitted.entry_for("et_cetera").join_right == "policy"
    assert (
        replacement_catalog_from_data(explicit).identity.semantic_digest
        == omitted.identity.semantic_digest
    )
    assert (
        replacement_catalog_from_data(joined).identity.semantic_digest
        != omitted.identity.semantic_digest
    )


def test_catalog_rejects_a_digest_that_contradicts_its_entries() -> None:
    catalog = replacement_catalog_from_data(valid_data())
    other = replacement_catalog_from_data(
        {
            "schema_version": 1,
            "locale": "en-US",
            "category": {"id": "test", "label": "Test"},
            "replacements": {
                "jose": {
                    "forms": ["jose"],
                    "written": "Jose",
                    "capitalization": "literal",
                }
            },
        }
    )

    with pytest.raises(ValueError, match="digest differs from its declarations"):
        ReplacementCatalog(other.identity, catalog.entries)


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


@pytest.fixture
def shipped() -> ReplacementCatalog:
    return load_default_replacement_catalog()


@pytest.mark.parametrize("text", ["et cetera", "etcetera", "Et Cetera", "ETCETERA"])
def test_every_et_cetera_form_selects_one_entry(
    text: str,
    shipped: ReplacementCatalog,
) -> None:
    matches = find_replacement_matches(text, shipped)

    assert len(matches) == 1
    assert matches[0].entry.id == "et_cetera"
    assert matches[0].entry.written == "etc."


@pytest.mark.parametrize("text", ["three d", "3 d", "3d", "Three D", "3D"])
def test_every_three_d_form_selects_one_entry(
    text: str,
    shipped: ReplacementCatalog,
) -> None:
    matches = find_replacement_matches(text, shipped)

    assert len(matches) == 1
    assert matches[0].entry.id == "three_d"
    assert matches[0].entry.written == "3D"


def test_casing_folds_but_accents_are_never_inferred() -> None:
    catalog = catalog_from(
        jose={"forms": ["jose"], "written": "José", "capitalization": "literal"}
    )

    assert len(find_replacement_matches("JOSE", catalog)) == 1
    assert find_replacement_matches("José", catalog) == ()


def test_a_form_never_matches_a_prefix_of_a_larger_token() -> None:
    catalog = catalog_from(
        jose={"forms": ["jose"], "written": "José", "capitalization": "literal"}
    )

    assert find_replacement_matches("Joseph", catalog) == ()
    assert find_replacement_matches("josem", catalog) == ()
    assert find_replacement_matches("ajose", catalog) == ()


def test_punctuation_attached_to_a_token_must_be_in_the_configured_form() -> None:
    catalog = catalog_from(
        three_d={"forms": ["3d"], "written": "3D", "capitalization": "literal"},
        et_cetera={"forms": ["etc."], "written": "etc.", "capitalization": "normal"},
    )

    assert find_replacement_matches("3d.", catalog) == ()
    assert find_replacement_matches("(3d)", catalog) == ()
    assert len(find_replacement_matches("etc.", catalog)) == 1
    assert find_replacement_matches("etc", catalog) == ()


def test_the_longer_form_wins_over_its_prefix() -> None:
    catalog = catalog_from(
        three={"forms": ["three"], "written": "3", "capitalization": "literal"},
        three_d={"forms": ["three d"], "written": "3D", "capitalization": "literal"},
    )

    matches = find_replacement_matches("three d", catalog)

    assert len(matches) == 1
    assert matches[0].entry.id == "three_d"
    assert matches[0].token_end == 2


def test_adjacent_independent_matches_are_returned_in_order(
    shipped: ReplacementCatalog,
) -> None:
    matches = find_replacement_matches("three d et cetera 3d", shipped)

    assert [value.entry.id for value in matches] == [
        "three_d",
        "et_cetera",
        "three_d",
    ]
    assert [value.token_start for value in matches] == [0, 2, 4]
    assert all(
        earlier.token_end <= later.token_start
        for earlier, later in pairwise(matches)
    )


def test_the_matcher_never_rescans_a_written_target() -> None:
    # "foo" would become "bar", which is itself another entry's form. One pass
    # means only the original input is ever considered.
    catalog = catalog_from(
        foo={"forms": ["foo"], "written": "bar", "capitalization": "literal"},
        bar={"forms": ["bar"], "written": "baz", "capitalization": "literal"},
    )

    matches = find_replacement_matches("foo", catalog)

    assert len(matches) == 1
    assert matches[0].entry.id == "foo"
    assert matches[0].entry.written == "bar"


def test_an_ordinary_space_between_tokens_still_matches(
    shipped: ReplacementCatalog,
) -> None:
    matches = find_replacement_matches("three  d", shipped)

    assert len(matches) == 1
    assert matches[0].entry.id == "three_d"


@pytest.mark.parametrize(
    "separator",
    ["\n", "\r\n", "\r", "\u0085", "\u2028", "\u2029"],
)
def test_a_dictated_line_break_is_a_hard_matching_barrier(separator: str) -> None:
    catalog = catalog_from(
        three={"forms": ["three"], "written": "3", "capitalization": "literal"},
        three_d={"forms": ["three d"], "written": "3D", "capitalization": "literal"},
    )
    text = f"three{separator}d"

    # The tokens are adjacent in token space; only the original character gap
    # separates them, which is exactly what the barrier inspects.
    assert [value.normalized for value in _tokens(text)] == ["three", "d"]
    matches = find_replacement_matches(text, catalog)

    assert len(matches) == 1
    assert matches[0].entry.id == "three"
    assert matches[0].token_end == 1


@pytest.mark.parametrize(
    "separator",
    ["\n", "\r\n", "\u0085", "\u2028", "\u2029"],
)
def test_the_shipped_three_d_entry_never_crosses_a_line_break(
    separator: str,
    shipped: ReplacementCatalog,
) -> None:
    assert find_replacement_matches(f"three{separator}d", shipped) == ()


def test_a_single_crowded_first_token_still_selects_the_exact_form() -> None:
    # Every form here shares one leading token, which is the case a first-token
    # index alone does not narrow. Selection must stay exact at the catalog's
    # form ceiling, not merely fast.
    catalog = replacement_catalog_from_data(
        {
            "schema_version": 1,
            "locale": "en-US",
            "category": {"id": "test", "label": "Test"},
            "replacements": {
                f"entry_{index}": {
                    "forms": [
                        f"lead {index} {offset}"
                        for offset in range(REPLACEMENT_MAX_FORMS_PER_ENTRY)
                    ],
                    "written": f"W{index}",
                    "capitalization": "literal",
                }
                for index in range(
                    REPLACEMENT_MAX_FORMS // REPLACEMENT_MAX_FORMS_PER_ENTRY
                )
            },
        }
    )

    assert catalog.form_count == REPLACEMENT_MAX_FORMS
    matches = find_replacement_matches("lead 7 3 and lead 7 4", catalog)

    assert [value.form for value in matches] == ["lead 7 3", "lead 7 4"]
    assert {value.entry.id for value in matches} == {"entry_7"}
    assert find_replacement_matches("lead 7", catalog) == ()


def test_returned_spans_select_the_exact_original_input(
    shipped: ReplacementCatalog,
) -> None:
    text = "say et cetera and three d now"
    matches = find_replacement_matches(text, shipped)

    assert [text[value.character_start : value.character_end] for value in matches] == [
        "et cetera",
        "three d",
    ]
    assert [(value.token_start, value.token_end) for value in matches] == [
        (1, 3),
        (4, 6),
    ]
    assert [value.form for value in matches] == ["et cetera", "three d"]


def test_matching_rejects_wrong_argument_types(shipped: ReplacementCatalog) -> None:
    with pytest.raises(TypeError):
        find_replacement_matches(None, shipped)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        find_replacement_matches("three d", object())  # type: ignore[arg-type]


def _tokens(text: str):  # type: ignore[no-untyped-def]
    from voice_muffin.transcription.replacements import _tokenize

    return _tokenize(text)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_startup_loads_the_shipped_replacement_catalog() -> None:
    config = load_config()

    assert config.replacement_catalog == load_default_replacement_catalog()
    assert (
        config.transcription.replacements_dir
        == DEFAULT_REPLACEMENTS_DIR.as_posix()
    )


@pytest.mark.parametrize("value", ["", "   ", 1, None])
def test_configured_replacement_path_must_be_a_nonempty_string(value: object) -> None:
    with pytest.raises(ValueError, match="replacements_dir must not be empty"):
        TranscriptionConfig(replacements_dir=value)  # type: ignore[arg-type]


def test_a_missing_custom_catalog_fails_startup(tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    with pytest.raises(FileNotFoundError):
        load_config(config_for(tmp_path, missing))


def test_an_empty_custom_catalog_loads_and_disables_substitution(
    tmp_path: Path,
) -> None:
    # An existing empty directory is an empty catalog; a missing one is not.
    catalog_path = tmp_path / "empty"
    catalog_path.mkdir()

    config = load_config(config_for(tmp_path, catalog_path))

    assert config.replacement_catalog.entries == ()
    assert config.replacement_catalog.form_count == 0
    assert find_replacement_matches("et cetera", config.replacement_catalog) == ()


def test_a_custom_catalog_replaces_rather_than_merges_the_shipped_entries(
    tmp_path: Path,
) -> None:
    catalog_path = tmp_path / "custom"
    write_catalog(
        catalog_path,
        "  jose:\n"
        '    forms: ["jose"]\n'
        '    written: "José García"\n'
        "    capitalization: literal\n",
    )

    config = load_config(config_for(tmp_path, catalog_path))

    assert tuple(entry.id for entry in config.replacement_catalog.entries) == ("jose",)
    assert config.replacement_catalog.entry_for("jose").written == "José García"
    assert find_replacement_matches("et cetera", config.replacement_catalog) == ()


def test_a_catalog_locale_mismatch_fails_the_directive_locale_agreement(
    tmp_path: Path,
) -> None:
    catalog_path = tmp_path / "fr"
    catalog_path.mkdir()
    (catalog_path / "test.fr-FR.yaml").write_text(
        "schema_version: 1\n"
        "locale: fr-FR\n"
        "category: { id: test, label: Test }\n"
        "replacements:\n"
        "  jose:\n"
        '    forms: ["jose"]\n'
        '    written: "José"\n'
        "    capitalization: literal\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="differs from replacement catalog locale"):
        load_config(config_for(tmp_path, catalog_path))


def test_a_semantic_catalog_change_changes_configuration_generation(
    tmp_path: Path,
) -> None:
    catalog_path = tmp_path / "custom"
    config_path = config_for(tmp_path, catalog_path)
    body = (
        "  jose:\n"
        '    forms: ["jose"]\n'
        '    written: "{written}"\n'
        "    capitalization: literal\n"
    )
    write_catalog(catalog_path, body.format(written="Jose"))
    before = load_config(config_path).configuration_generation
    # Same configured path, different catalog semantics: only the catalog
    # identity can account for the changed generation.
    write_catalog(catalog_path, body.format(written="Jose Garcia"))
    after = load_config(config_path).configuration_generation

    assert before != after
    assert after.startswith("config-generation:")


def test_configuration_generation_is_stable_for_one_catalog(tmp_path: Path) -> None:
    catalog_path = tmp_path / "custom"
    write_catalog(
        catalog_path,
        "  jose:\n"
        '    forms: ["jose"]\n'
        '    written: "Jose"\n'
        "    capitalization: literal\n",
    )
    config_path = config_for(tmp_path, catalog_path)

    assert (
        load_config(config_path).configuration_generation
        == load_config(config_path).configuration_generation
    )


# ---------------------------------------------------------------------------
# M114 boundary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spoken", "rendered"),
    [
        ("et cetera", "etc."),
        ("etcetera", "etc."),
        ("three d", "3D"),
        ("say et cetera now", "say etc. now"),
    ],
)
def test_the_shipped_catalog_reaches_ordinary_dictation(
    spoken: str,
    rendered: str,
) -> None:
    result = render_case(spoken, app="code", insertion_policy_default="exact").result

    assert isinstance(result, TextInsertionProposal)
    assert result.rendered_text == rendered


def test_only_the_renderer_calls_the_matcher() -> None:
    # M114 connects the catalog to rendering and nothing else: command,
    # formatter, recognition, explanation, and GUI paths stay out of scope.
    allowed = {
        SOURCE_ROOT / "transcription" / "replacements.py",
        SOURCE_ROOT / "transcription" / "__init__.py",
        SOURCE_ROOT / "transcription" / "renderer.py",
    }
    callers = sorted(
        path
        for path in SOURCE_ROOT.rglob("*.py")
        if path not in allowed
        and "find_replacement_matches" in path.read_text(encoding="utf-8")
    )

    assert callers == []
