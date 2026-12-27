# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The optional personal settings overlay: merge, failure policy and evidence (M138 step 2)."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from voice_muffin.core.config import (
    SettingsFallbackError,
    load_candidate_settings,
    load_settings,
    locate_default_config,
    personal_store_failure,
)
from voice_muffin.core.settings_overlay import (
    UNSET,
    dotted_key,
    merge_mappings,
    overlay_overrides,
    read_overlay_bytes,
)
from voice_muffin.core.startup_evidence import settings_records


@pytest.fixture
def base() -> Path:
    return locate_default_config()


@pytest.fixture
def base_raw(base: Path) -> dict[str, Any]:
    return tomllib.loads(base.read_text("utf-8"))


def _overlay(tmp_path: Path, data: bytes) -> Path:
    path = tmp_path / "data" / "settings.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_absent_and_empty_overlays_are_distinct(tmp_path: Path, base: Path) -> None:
    absent = load_settings(base, overlay_path=tmp_path / "absent" / "settings.toml")
    empty = load_settings(base, overlay_path=_overlay(tmp_path, b""))
    alone = load_settings(base)

    assert (absent.state, absent.overlay_bytes, absent.write_allowed) == ("absent", None, True)
    assert (empty.state, empty.overlay_bytes, empty.overrides) == ("applied", b"", ())
    assert empty.write_allowed
    assert (alone.state, alone.write_allowed) == ("disabled", False)
    generations = {
        load.config.configuration_generation for load in (absent, empty, alone)
    }
    assert len(generations) == 1
    # Startup never creates the data folder; only a save does.
    assert not (tmp_path / "absent").exists()


def test_nested_tables_merge_and_keep_their_siblings(
    tmp_path: Path, base: Path, base_raw: dict[str, Any]
) -> None:
    chooser = base_raw["lexicon"]["chooser"]
    key, value = next((k, v) for k, v in chooser.items() if isinstance(v, int) and v > 1)
    overlay = _overlay(tmp_path, f"[lexicon.chooser]\n{key} = {value - 1}\n".encode())

    load = load_settings(base, overlay_path=overlay)

    assert load.state == "applied"
    merged = merge_mappings(base_raw, tomllib.loads(overlay.read_text("utf-8")))
    assert merged["lexicon"]["chooser"][key] == value - 1
    assert {k: v for k, v in merged["lexicon"]["chooser"].items() if k != key} == {
        k: v for k, v in chooser.items() if k != key
    }
    assert merged["lexicon"]["scoring"] == base_raw["lexicon"]["scoring"]
    assert [override.key for override in load.overrides] == [f"lexicon.chooser.{key}"]


@pytest.mark.parametrize("replacement", (["alt"], []))
def test_arrays_replace_whole_or_clear(
    tmp_path: Path, base: Path, base_raw: dict[str, Any], replacement: list[str]
) -> None:
    rendered = "[" + ", ".join(f'"{item}"' for item in replacement) + "]"
    overlay = _overlay(tmp_path, f"[commands]\nauto_release_modifiers = {rendered}\n".encode())

    load = load_settings(base, overlay_path=overlay)

    assert load.state == "applied"
    assert tuple(load.config.commands.auto_release_modifiers) == tuple(replacement)
    (override,) = load.overrides
    assert override.base == base_raw["commands"]["auto_release_modifiers"]
    assert override.value == replacement


def test_equal_leaves_are_still_listed_as_overrides(
    tmp_path: Path, base: Path, base_raw: dict[str, Any]
) -> None:
    beam = base_raw["whisper"]["beam_size"]
    overlay = _overlay(tmp_path, f"[whisper]\nbeam_size = {beam}\n".encode())

    load = load_settings(base, overlay_path=overlay)

    (override,) = load.overrides
    assert (override.key, override.base, override.value) == ("whisper.beam_size", beam, beam)
    assert load.config.configuration_generation == load_settings(base).config.configuration_generation


def test_new_leaves_report_an_unset_base() -> None:
    base = {"a": {"kept": 1}, "list": [1, 2]}
    overlay = {"a": {"new": "x"}, "list": [], "b": {"c": {"d": True}}}

    merged = merge_mappings(base, overlay)
    overrides = overlay_overrides(base, overlay)

    assert merged == {"a": {"kept": 1, "new": "x"}, "list": [], "b": {"c": {"d": True}}}
    assert [(o.key, o.base, o.value) for o in overrides] == [
        ("a.new", UNSET, "x"),
        ("b.c.d", UNSET, True),
        ("list", [1, 2], []),
    ]
    # The merge copies: editing the result never reaches the inputs.
    merged["a"]["kept"] = 2
    assert base["a"]["kept"] == 1


def test_dotted_keys_quote_only_non_bare_parts() -> None:
    assert dotted_key(("lexicon", "chooser", "max_rows")) == "lexicon.chooser.max_rows"
    assert dotted_key(("a b", "é")) == '"a b"."é"'


@pytest.mark.parametrize(
    ("data", "error_type", "message"),
    (
        (b"[nonsense]\na = 1\n", ValueError, "Unknown top-level config key"),
        (b"[whisper]\nnonsense = 1\n", TypeError, "unexpected keyword argument 'nonsense'"),
        (b"whisper = 3\n", TypeError, "must be a table"),
        (b'[whisper]\nbeam_size = "two"\n', TypeError, "beam_size must be an integer"),
        (b"[whisper]\nbeam_size = 0\n", ValueError, "beam_size must be positive"),
        (b'[directives]\nlocale = "fr-FR"\n', ValueError, "directive locale differs"),
        (b"[whisper]\nbeam_size = 2\nbeam_size = 3\n", tomllib.TOMLDecodeError, "overwrite"),
        (b"\xef\xbb\xbf[whisper]\nbeam_size = 2\n", ValueError, "without a byte-order mark"),
        (b"[whisper]\nbeam_size = 2 # \xff\n", UnicodeDecodeError, "utf-8"),
    ),
    ids=(
        "unknown-root",
        "unknown-nested",
        "table-mismatch",
        "wrong-type",
        "invalid-value",
        "cross-field",
        "duplicate-key",
        "bom",
        "bad-encoding",
    ),
)
def test_invalid_overlay_is_rejected_whole_and_the_base_runs(
    tmp_path: Path,
    base: Path,
    data: bytes,
    error_type: type[BaseException],
    message: str,
) -> None:
    overlay = _overlay(tmp_path, data)

    load = load_settings(base, overlay_path=overlay)

    assert load.state == "rejected"
    assert isinstance(load.error, error_type)
    assert message in str(load.error)
    assert load.overlay_bytes == data
    assert not load.write_allowed
    assert load.config.configuration_generation == load_settings(base).config.configuration_generation
    (record,) = settings_records(load)
    assert record.line().startswith("settings_load state=rejected write=blocked ")
    assert f"error_type={type(load.error).__name__}" in record.line()

    with pytest.raises(error_type):
        load_candidate_settings(base, base.read_bytes(), overlay, data)


def test_unreadable_overlay_is_rejected_with_its_os_error(tmp_path: Path, base: Path) -> None:
    folder = tmp_path / "data" / "settings.toml"
    folder.mkdir(parents=True)

    load = load_settings(base, overlay_path=folder)

    assert load.state == "rejected"
    assert isinstance(load.error, OSError)
    assert load.overlay_bytes is None


def test_absent_overlay_is_not_a_read_error(tmp_path: Path) -> None:
    assert read_overlay_bytes(tmp_path / "settings.toml") is None


def test_repaired_overlay_applies_on_the_next_load(tmp_path: Path, base: Path) -> None:
    overlay = _overlay(tmp_path, b"[whisper]\nbeam_size = 0\n")
    assert load_settings(base, overlay_path=overlay).state == "rejected"

    overlay.write_bytes(b"[whisper]\nbeam_size = 2\n")
    repaired = load_settings(base, overlay_path=overlay)

    assert repaired.state == "applied"
    assert repaired.config.whisper.beam_size == 2


def test_bypass_never_reads_the_overlay(
    tmp_path: Path, base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _overlay(tmp_path, b"[whisper]\nbeam_size = 0\n")
    monkeypatch.setattr(
        "voice_muffin.core.config.read_overlay_bytes",
        lambda path: pytest.fail(f"bypassed overlay was read: {path}"),
    )

    load = load_settings(base, overlay_path=None)

    assert load.state == "disabled"
    assert [record.event for record in settings_records(load)] == ["settings_load"]


def test_broken_base_is_never_retried_with_the_overlay(tmp_path: Path) -> None:
    broken_base = tmp_path / "default.toml"
    broken_base.write_bytes(b"[whisper\n")
    overlay = _overlay(tmp_path, b"")

    with pytest.raises(tomllib.TOMLDecodeError):
        load_settings(broken_base, overlay_path=overlay)
    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "missing.toml", overlay_path=overlay)


def test_double_failure_keeps_both_errors(tmp_path: Path) -> None:
    invalid_base = tmp_path / "default.toml"
    invalid_base.write_bytes(b"[whisper]\nbeam_size = 0\n")
    overlay = _overlay(tmp_path, b"[nonsense]\n")

    with pytest.raises(SettingsFallbackError) as exc_info:
        load_settings(invalid_base, overlay_path=overlay)

    assert "Unknown top-level" in str(exc_info.value.overlay_error)
    assert "beam_size must be positive" in str(exc_info.value.base_error)


def test_base_must_also_stand_alone(tmp_path: Path) -> None:
    invalid_base = tmp_path / "default.toml"
    invalid_base.write_bytes(b"[whisper]\nbeam_size = 0\n")
    # The overlay would hide the base's fault, leaving no fallback for later.
    overlay = _overlay(tmp_path, b"[whisper]\nbeam_size = 2\n")

    with pytest.raises(ValueError, match="beam_size must be positive"):
        load_settings(invalid_base, overlay_path=overlay)


def test_path_policy_sees_base_and_merged_mappings(tmp_path: Path, base: Path) -> None:
    seen: list[object] = []

    def policy(raw: Mapping[str, Any]) -> None:
        value = raw.get("lexicon", {}).get("data_dir")
        seen.append(value)
        if value == "inside":
            raise ValueError("lexicon.data_dir resolves inside application root")

    overlay = _overlay(tmp_path, b'[lexicon]\ndata_dir = "inside"\n')

    load = load_settings(base, overlay_path=overlay, path_policy=policy)

    assert load.state == "rejected"
    assert "inside application root" in str(load.error)
    assert seen == ["", "inside"]
    with pytest.raises(ValueError, match="inside application root"):
        load_candidate_settings(
            base, base.read_bytes(), overlay, overlay.read_bytes(), path_policy=policy
        )


def test_unsafe_base_location_is_never_bypassed(tmp_path: Path, base: Path) -> None:
    def policy(raw: Mapping[str, Any]) -> None:
        del raw
        raise ValueError("base store inside application root")

    with pytest.raises(ValueError, match="base store inside"):
        load_settings(base, overlay_path=_overlay(tmp_path, b""), path_policy=policy)


@pytest.mark.parametrize("overlay_data", (b"", b"[nonsense]\n"))
def test_broken_personal_store_is_never_hidden_by_a_fallback(
    tmp_path: Path, base: Path, overlay_data: bytes
) -> None:
    store = tmp_path / "punctuation"
    store.mkdir()
    (store / "punctuation.json").write_bytes(b"{ not json")

    with pytest.raises(ValueError) as exc_info:
        load_settings(
            base,
            overlay_path=_overlay(tmp_path, overlay_data),
            punctuation_data_dir=store,
        )

    assert personal_store_failure(exc_info.value)
    assert not isinstance(exc_info.value, SettingsFallbackError)


def test_overlay_generation_matches_an_equivalent_single_document(
    tmp_path: Path, base: Path, base_raw: dict[str, Any]
) -> None:
    beam = base_raw["whisper"]["beam_size"]
    changed = beam + 1
    text = base.read_text("utf-8")
    single = tmp_path / "single.toml"
    single.write_text(
        text.replace(f"beam_size = {beam}\n", f"beam_size = {changed}\n", 1), "utf-8"
    )
    overlay = _overlay(tmp_path, f"[whisper]\nbeam_size = {changed}\n".encode())

    merged = load_settings(base, overlay_path=overlay)
    whole = load_settings(single)

    assert merged.config.whisper.beam_size == changed
    assert merged.config.configuration_generation == whole.config.configuration_generation
    assert merged.config.configuration_generation != load_settings(base).config.configuration_generation


def test_evidence_lines_show_exact_values(tmp_path: Path, base: Path) -> None:
    overlay = _overlay(
        tmp_path,
        b'[whisper]\nbeam_size = 2\n[commands]\nauto_release_modifiers = ["alt"]\n',
    )

    load = load_settings(base, overlay_path=overlay)
    lines = [record.line() for record in settings_records(load)]

    assert lines[0] == (
        f'settings_load state=applied write=allowed base="{_json_path(base)}" '
        f'overlay="{_json_path(overlay)}"'
    )
    assert lines[1].startswith('settings_override key=commands.auto_release_modifiers base=["')
    assert lines[1].endswith(' override=["alt"]')
    assert lines[2].startswith("settings_override key=whisper.beam_size base=")
    assert lines[2].endswith(" override=2")
    structured = settings_records(load)[2].structured()
    assert structured["key"] == "whisper.beam_size"
    assert structured["override"] == 2


def _json_path(path: Path) -> str:
    return str(path).replace("\\", "\\\\")
