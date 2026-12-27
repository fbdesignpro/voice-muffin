# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The user punctuation layer: resolution, suppression, ceilings, and identity (V133-3, V133-4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.m18_helpers import render_case
from tests.m133_helpers import config_at, service_at
from voice_muffin.authoring.preview import preview_render
from voice_muffin.core.config import AppConfig, TranscriptionConfig, load_config, load_config_text
from voice_muffin.core.json_store import StoreChangedOnDiskError, StoreUnusableError
from voice_muffin.transcription.model import TextInsertionProposal
from voice_muffin.transcription.punctuation import (
    SPOKEN_PUNCTUATION_MAX_ENTRIES,
    SPOKEN_PUNCTUATION_MAX_PATTERNS,
    SpokenPunctuationEntry,
    load_default_spoken_punctuation_catalog,
)
from voice_muffin.transcription.punctuation_store import (
    PUNCTUATION_FILE_NAME,
    PunctuationStore,
    punctuation_data_dir,
)

ARROW = SpokenPunctuationEntry("arrow", ("right arrow",), "->", "policy", "policy")


def store_at(tmp_path: Path) -> PunctuationStore:
    return PunctuationStore(
        load_default_spoken_punctuation_catalog(), data_dir=tmp_path / "transcription"
    )


def override(entry_id: str, **changes: Any) -> SpokenPunctuationEntry:
    base = load_default_spoken_punctuation_catalog().entry_for(entry_id)
    values = {
        "spoken_patterns": base.spoken_patterns, "output": base.output,
        "join_left": base.join_left, "join_right": base.join_right, **changes,
    }
    return SpokenPunctuationEntry(entry_id, **values)


def write_document(tmp_path: Path, **changes: Any) -> Path:
    document = {
        "schema_version": 1, "locale": "en-US", "categories": {}, "entries": {},
        "overrides": {}, "disabled": [], **changes,
    }
    path = tmp_path / "transcription" / PUNCTUATION_FILE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def record(**changes: Any) -> dict[str, Any]:
    return {
        "category": "general", "spoken": ["right arrow"], "output": "->",
        "join_left": "policy", "join_right": "policy", **changes,
    }


def reloaded(tmp_path: Path) -> AppConfig:
    return config_at(tmp_path)


def test_no_user_document_is_exactly_the_base_catalog(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    assert store.authoring().effective is store.authoring().base
    assert not store.path.exists()
    base = load_config_text("").spoken_punctuation_catalog
    assert reloaded(tmp_path).spoken_punctuation_catalog == base


def test_the_default_folder_follows_the_lexicon_convention() -> None:
    assert punctuation_data_dir("").parts[-2:] == ("Voice Muffin", "transcription")
    assert punctuation_data_dir("somewhere") == Path("somewhere")


def test_an_override_replaces_the_whole_entry_and_restoring_returns_the_base(
    tmp_path: Path,
) -> None:
    store = store_at(tmp_path)
    store.save(override("comma", spoken_patterns=("comma", "come mark")))
    effective = store.authoring().effective
    assert effective is not None
    # Whole-entry: aliases the user did not keep are gone, unlike hard replacements.
    assert effective.entry_for("comma").spoken_patterns == ("comma", "come mark")
    record_ = store.authoring().record("comma")
    assert record_ is not None and record_.status == "overridden"
    store.restore("comma")
    assert store.authoring().effective is store.authoring().base
    assert "comma" not in store.authoring().user.layout.membership


def test_an_override_may_be_filed_away_from_its_source(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    store.create_category("mine", "Mine")
    store.save(override("comma"), category="mine")
    current = store.authoring().record("comma")
    assert current is not None and current.category == "mine"
    # A category-only override changes no declaration, so no digest either.
    effective = store.authoring().effective
    assert effective is not None
    assert effective.identity == store.authoring().base.identity


def test_suppression_omits_the_entry_and_restore_removes_both_changes(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    store.save(override("comma", spoken_patterns=("comma",)))
    store.suppress("comma")
    effective = store.authoring().effective
    assert effective is not None
    assert all(value.id != "comma" for value in effective.entries)
    store.restore("comma")
    assert store.authoring().effective is store.authoring().base


def test_removing_every_entry_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    base = store.authoring().base
    for entry in base.entries[:-1]:
        store.suppress(entry.id)
    written = store.path.read_bytes()
    with pytest.raises(ValueError, match="spoken_punctuation_enabled"):
        store.suppress(base.entries[-1].id)
    assert store.path.read_bytes() == written
    assert store.authoring().effective is not None


@pytest.mark.parametrize(
    ("entry", "match"),
    [
        (override("comma", spoken_patterns=("period",)), "ambiguous between"),
        (SpokenPunctuationEntry("mine", ("Comma",), "x", "policy", "policy"), "ambiguous"),
    ],
)
def test_an_alias_may_not_collide_in_the_effective_catalog(
    tmp_path: Path, entry: SpokenPunctuationEntry, match: str
) -> None:
    store = store_at(tmp_path)
    with pytest.raises(ValueError, match=match):
        store.save(entry)
    assert not store.path.exists()


def test_a_suppressed_entry_frees_its_alias(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    store.suppress("ampersand")
    store.save(SpokenPunctuationEntry("and_sign", ("ampersand",), "and", "policy", "policy"))
    effective = store.authoring().effective
    assert effective is not None
    assert effective.entry_for("and_sign").output == "and"
    # Restoring now would collide, and is refused as a whole.
    with pytest.raises(ValueError, match="ambiguous"):
        store.restore("ampersand")


def test_the_version_one_ceilings_still_bound_the_combined_catalog(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    base = store.authoring().base
    for index in range(SPOKEN_PUNCTUATION_MAX_ENTRIES - len(base.entries)):
        store.save(SpokenPunctuationEntry(f"e{index}", (f"word {index}",), "!", "join", "join"))
    with pytest.raises(ValueError, match=f"entry bound of {SPOKEN_PUNCTUATION_MAX_ENTRIES}"):
        store.save(SpokenPunctuationEntry("over", ("one over",), "!", "join", "join"))
    used = sum(
        len(value.spoken_patterns) for value in (*base.entries, *store.authoring().user.entries)
    )
    room = SPOKEN_PUNCTUATION_MAX_PATTERNS - used + 1
    full = SpokenPunctuationEntry(
        "e0", tuple(f"alias {index}" for index in range(room)), "!", "join", "join"
    )
    store.save(full)
    with pytest.raises(ValueError, match=f"spoken form bound of {SPOKEN_PUNCTUATION_MAX_PATTERNS}"):
        store.save(SpokenPunctuationEntry("e1", ("a", "b"), "!", "join", "join"))


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"entries": {"comma": record()}}, "collides with a base entry"),
        ({"disabled": ["comma", "comma"]}, "duplicate"),
        ({"entries": {"arrow": record(category="gone")}}, "unknown category 'gone'"),
        ({"categories": {"general": "X"}}, "reserved"),
        ({"categories": {"sentence": "X"}}, "already used by a built-in category"),
        ({"entries": {"arrow": record(join_left="force")}}, "join_left is invalid"),
        ({"entries": {"arrow": record(capitalization="literal")}}, "unknown key"),
        ({"entries": {"arrow": record(output="too long")}}, "invalid or oversized"),
        ({"locale": "fr-FR"}, "differs from the base catalog locale"),
        ({"extra": 1}, "unknown key"),
    ],
)
def test_an_invalid_user_document_stops_the_load_and_activates_nothing(
    tmp_path: Path, changes: dict[str, Any], match: str
) -> None:
    path = write_document(tmp_path, **changes)
    with pytest.raises((TypeError, ValueError), match=match) as failure:
        reloaded(tmp_path)
    assert str(path) in str(failure.value) or path.name in str(failure.value)
    # The manager can still open, name the file, and start over with a copy kept.
    store = PunctuationStore.from_config(
        TranscriptionConfig(punctuation_user_dir=str(path.parent))
    )
    authoring = store.authoring()
    assert authoring.effective is None
    assert str(path) in authoring.error
    original = path.read_bytes()
    with pytest.raises(StoreUnusableError, match="start over"):
        store.save(ARROW)
    with pytest.raises(StoreUnusableError):
        store.create_category("mine", "Mine")
    assert path.read_bytes() == original
    backup = store.start_over()
    assert backup is not None and backup.read_bytes() == original
    assert store.authoring().cause is None
    with pytest.raises(RuntimeError, match="nothing to start over"):
        store.start_over()
    store.save(ARROW)
    assert reloaded(tmp_path).spoken_punctuation_catalog.entry_for("arrow").output == "->"


@pytest.mark.parametrize(
    ("content", "cause"),
    [
        (b"", "damaged"),
        (b"{not json", "damaged"),
        (b"\xff\xfe\x00bad\x80", "damaged"),
        (b'{"schema_version": 1, "locale": "en-US"}', "format"),
    ],
)
def test_the_authoring_view_says_what_kind_of_failure_it_is(
    tmp_path: Path, content: bytes, cause: str
) -> None:
    write_document(tmp_path).write_bytes(content)
    assert store_at(tmp_path).authoring().cause == cause


def test_locale_and_content_failures_are_told_apart(tmp_path: Path) -> None:
    write_document(tmp_path, locale="fr-FR")
    assert store_at(tmp_path).authoring().cause == "locale"
    write_document(tmp_path, entries={"arrow": record(join_left="force")})
    assert store_at(tmp_path).authoring().cause == "content"


def test_a_change_to_an_entry_an_update_removed_costs_nothing_else(tmp_path: Path) -> None:
    path = write_document(
        tmp_path,
        entries={"arrow": record()},
        overrides={"gone": record(category="sentence", spoken=["gone mark"])},
        disabled=["tilde", "also_gone"],
    )
    # The application loads, with everything the user still can use.
    effective = reloaded(tmp_path).spoken_punctuation_catalog
    ids = {value.id for value in effective.entries}
    assert "arrow" in ids and "tilde" not in ids and "gone" not in ids
    store = store_at(tmp_path)
    assert store.authoring().user.stale_ids == ("also_gone", "gone")
    # An unrelated save writes the skipped changes back as they were.
    store.suppress("comma")
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["overrides"]["gone"]["category"] == "sentence"
    assert written["overrides"]["gone"]["spoken"] == ["gone mark"]
    assert written["disabled"] == ["also_gone", "comma", "tilde"]
    store.remove_stale("gone")
    store.remove_stale("also_gone")
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["overrides"] == {} and written["disabled"] == ["comma", "tilde"]
    with pytest.raises(KeyError, match="unknown unused change"):
        store.remove_stale("gone")


def test_a_skipped_change_keeps_its_id_and_survives_its_category(tmp_path: Path) -> None:
    write_document(
        tmp_path, categories={"mine": "Mine"}, overrides={"gone": record(category="mine")}
    )
    store = store_at(tmp_path)
    # A new entry with that id would collide with the built-in if it returned.
    with pytest.raises(ValueError, match="remove that change first"):
        store.save(SpokenPunctuationEntry("gone", ("x y",), "!", "join", "join"))
    # Nothing shows the entry in the category, so nothing holds the category.
    store.delete_category("mine")
    assert store_at(tmp_path).authoring().user.stale_ids == ("gone",)
    assert store_at(tmp_path).authoring().error == ""


def test_a_broken_document_can_be_bypassed_only_for_authoring(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    path = write_document(tmp_path, disabled=["comma", "comma"])
    config.write_text(
        f'[transcription]\npunctuation_user_dir = "{path.parent.as_posix()}"\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_config(config)
    assert load_config(config, base_punctuation_only=True) is not None


def test_the_developer_override_reads_another_folder_and_keeps_the_configured_value(
    tmp_path: Path,
) -> None:
    store = PunctuationStore(
        load_default_spoken_punctuation_catalog(), data_dir=tmp_path / "other"
    )
    store.save(ARROW)
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        f'[transcription]\npunctuation_user_dir = "{(tmp_path / "t").as_posix()}"\n',
        encoding="utf-8",
    )
    config = load_config(config_path, punctuation_data_dir=tmp_path / "other")
    assert config.spoken_punctuation_catalog.entry_for("arrow").output == "->"
    assert config.transcription.punctuation_user_dir == (tmp_path / "t").as_posix()


def test_compiler_and_renderer_share_the_effective_catalog_and_its_identity(
    tmp_path: Path,
) -> None:
    before = reloaded(tmp_path)
    store_at(tmp_path).save(ARROW)
    after = reloaded(tmp_path)
    assert preview_render("go right arrow stop", before).rendered == "Go right arrow stop"
    assert preview_render("go right arrow stop", after).rendered == "Go -> stop"
    # The effective identity is configuration identity, so replay sees the change.
    assert after.configuration_generation != before.configuration_generation


def test_the_renderer_keeps_every_shipped_behavior_after_regrouping() -> None:
    cases = {
        "hello period world": "hello. world",
        "dot com": ".com",
        "say open quote hi close quote now": 'say "hi" now',
        "hello space bar world": "hello world",
        "hello new line world": "hello\nworld",
        "fifty percent sign done": "fifty% done",
    }
    for spoken, expected in cases.items():
        result = render_case(spoken, app="code", insertion_policy_default="exact").result
        assert isinstance(result, TextInsertionProposal)
        assert result.rendered_text == expected


def test_a_save_is_refused_when_another_program_rewrote_the_file(tmp_path: Path) -> None:
    first, second = store_at(tmp_path), store_at(tmp_path)
    second.save(ARROW)
    with pytest.raises(StoreChangedOnDiskError):
        first.suppress("comma")
    assert first.reload().user.entries == (ARROW,)
    first.suppress("comma")
    assert store_at(tmp_path).authoring().user.disabled == {"comma"}


def test_only_user_records_move_between_categories(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    store.create_category("mine", "Mine")
    with pytest.raises(KeyError, match="until it is customized"):
        store.move_entry("comma", "mine")
    store.save(ARROW)
    store.move_entry("arrow", "mine")
    assert store.authoring().user.layout.category_of("arrow") == "mine"
    with pytest.raises(ValueError, match="still has 1 entries"):
        store.delete_category("mine")
    store.delete_category("mine", move_to="symbols")
    assert store.authoring().user.layout.category_of("arrow") == "symbols"


def test_the_draft_preview_uses_the_draft_without_writing_it(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    from voice_muffin.authoring.records import PunctuationDeclaration

    shown = service.preview_punctuation("go right arrow", PunctuationDeclaration(ARROW))
    assert shown.rendered == "Go ->"
    assert not service.punctuation.path.exists()
    # A draft that would make the catalog invalid is reported, not rendered.
    clash = PunctuationDeclaration(override("comma", spoken_patterns=("period",)))
    with pytest.raises(ValueError, match="ambiguous"):
        service.preview_punctuation("x", clash)
