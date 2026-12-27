# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from tests.test_file_replace import held_open, windows_only
from voice_muffin.core.config import SettingsLoad, load_settings
from voice_muffin.gui import model_config
from voice_muffin.gui.model_config import (
    ConfigChangedError,
    PreparedSettingsChange,
    SettingsWriteBlockedError,
    prepare_quality_model_change,
)

_BASE = b'[models]\nquality_model = "whisper-base"\n'


def _snapshot(
    tmp_path: Path,
    overlay: bytes | None = None,
    *,
    base: bytes = _BASE,
) -> tuple[SettingsLoad, Path]:
    base_path = tmp_path / "application" / "config" / "default.toml"
    base_path.parent.mkdir(parents=True, exist_ok=True)
    base_path.write_bytes(base)
    data_root = tmp_path / "data"
    settings_path = data_root / "settings.toml"
    if overlay is not None:
        data_root.mkdir(exist_ok=True)
        settings_path.write_bytes(overlay)
    return load_settings(base_path, overlay_path=settings_path), data_root


def _prepare(
    snapshot: SettingsLoad,
    data_root: Path,
    model_id: str,
    **options: Any,
) -> PreparedSettingsChange:
    return prepare_quality_model_change(snapshot, model_id, data_root=data_root, **options)


def _stages(data_root: Path) -> list[Path]:
    return sorted(data_root.glob(".settings.toml.*.tmp")) if data_root.is_dir() else []


def test_first_save_creates_only_the_personal_setting(tmp_path: Path) -> None:
    snapshot, data_root = _snapshot(tmp_path)
    assert snapshot.state == "absent"
    assert not data_root.exists()

    prepared = _prepare(snapshot, data_root, "vosk-big")

    # The candidate is usable before anything is published.
    assert prepared.candidate_config.models.quality_model == "vosk-big"
    assert prepared.original_config.models.quality_model == "whisper-base"
    assert prepared.staged_path.parent == data_root
    assert not prepared.settings_path.exists()

    prepared.commit()

    assert tomllib.loads(prepared.settings_path.read_text("utf-8")) == {
        "models": {"quality_model": "vosk-big"}
    }
    assert sorted(path.name for path in data_root.iterdir()) == ["settings.toml"]
    assert snapshot.base_path.read_bytes() == _BASE


def test_existing_settings_keep_comments_keys_and_line_endings(tmp_path: Path) -> None:
    original = (
        b"# my settings\r\n"
        b"[models]\r\n"
        b"quality_model = 'whisper-small'  # chosen by hand\r\n"
        b"\r\n"
        b"[whisper]\r\n"
        b"beam_size = 3\r\n"
    )
    snapshot, data_root = _snapshot(tmp_path, original)
    assert snapshot.state == "applied"

    prepared = _prepare(snapshot, data_root, "vosk-big")
    prepared.commit()

    # The literal-string quote style is kept as written.
    assert prepared.settings_path.read_bytes() == original.replace(
        b"'whisper-small'", b"'vosk-big'"
    )
    assert _stages(data_root) == []


@pytest.mark.parametrize("change", ("created", "changed", "deleted"))
def test_concurrent_settings_edit_wins(tmp_path: Path, change: str) -> None:
    overlay = None if change == "created" else b"# mine\n[whisper]\nbeam_size = 2\n"
    snapshot, data_root = _snapshot(tmp_path, overlay)
    prepared = _prepare(snapshot, data_root, "whisper-small")
    settings = prepared.settings_path
    winner = b"# another writer\n"
    if change == "deleted":
        settings.unlink()
    else:
        settings.write_bytes(winner)

    with pytest.raises(ConfigChangedError, match=f"was {change} during model reload"):
        prepared.commit()

    if change == "deleted":
        assert not settings.exists()
    else:
        assert settings.read_bytes() == winner
    prepared.discard()
    assert _stages(data_root) == []


def test_base_change_blocks_the_commit(tmp_path: Path) -> None:
    snapshot, data_root = _snapshot(tmp_path)
    prepared = _prepare(snapshot, data_root, "vosk-big")
    snapshot.base_path.write_bytes(_BASE + b"# upgraded\n")

    with pytest.raises(ConfigChangedError, match="base configuration changed"):
        prepared.commit()

    assert not prepared.settings_path.exists()
    prepared.discard()


def test_drift_since_load_is_refused_before_staging(tmp_path: Path) -> None:
    snapshot, data_root = _snapshot(tmp_path, b"[whisper]\nbeam_size = 2\n")
    settings = snapshot.overlay_path
    assert settings is not None
    settings.write_bytes(b"[whisper]\nbeam_size = 4\n")

    with pytest.raises(ConfigChangedError, match="changed on disk"):
        _prepare(snapshot, data_root, "vosk-big")

    assert _stages(data_root) == []
    assert settings.read_bytes() == b"[whisper]\nbeam_size = 4\n"


def test_rejected_settings_are_never_overwritten(tmp_path: Path) -> None:
    broken = b"[whisper]\nbeam_size = 0\n"
    snapshot, data_root = _snapshot(tmp_path, broken)
    assert snapshot.state == "rejected"

    with pytest.raises(SettingsWriteBlockedError, match="was ignored"):
        _prepare(snapshot, data_root, "vosk-big")

    assert (data_root / "settings.toml").read_bytes() == broken
    assert _stages(data_root) == []


def test_bypassed_settings_cannot_be_saved(tmp_path: Path) -> None:
    base_path = tmp_path / "default.toml"
    base_path.write_bytes(_BASE)
    snapshot = load_settings(base_path, overlay_path=None)
    data_root = tmp_path / "data"

    with pytest.raises(SettingsWriteBlockedError, match="--no-user-settings"):
        _prepare(snapshot, data_root, "vosk-big")
    with pytest.raises(SettingsWriteBlockedError):
        prepare_quality_model_change(None, "vosk-big", data_root=data_root)

    assert not data_root.exists()


def test_selecting_the_active_model_is_refused(tmp_path: Path) -> None:
    snapshot, data_root = _snapshot(tmp_path)

    with pytest.raises(ValueError, match="already whisper-base"):
        _prepare(snapshot, data_root, "whisper-base")

    assert not data_root.exists()


def test_invalid_candidate_fails_strictly_without_a_stage(tmp_path: Path) -> None:
    snapshot, data_root = _snapshot(tmp_path)

    def policy(raw: Mapping[str, Any]) -> None:
        if raw.get("models", {}).get("quality_model") == "vosk-big":
            raise ValueError("candidate rejected by policy")

    with pytest.raises(ValueError, match="candidate rejected by policy"):
        _prepare(snapshot, data_root, "vosk-big", path_policy=policy)

    # A candidate never falls back to the base the way startup does.
    assert not data_root.exists()


def test_target_check_blocks_before_staging(tmp_path: Path) -> None:
    snapshot, data_root = _snapshot(tmp_path)

    def inside_application(target: Path) -> None:
        raise ValueError(f"{target} is inside the application")

    with pytest.raises(SettingsWriteBlockedError, match="inside the application"):
        _prepare(snapshot, data_root, "vosk-big", target_check=inside_application)

    assert not data_root.exists()


def test_settings_outside_the_data_root_are_not_written(tmp_path: Path) -> None:
    snapshot, _data_root = _snapshot(tmp_path)

    with pytest.raises(SettingsWriteBlockedError, match="not the personal settings file"):
        _prepare(snapshot, tmp_path / "elsewhere", "vosk-big")

    assert _stages(tmp_path / "elsewhere") == []


def test_replace_failure_leaves_original_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = b"[whisper]\nbeam_size = 2\n"
    snapshot, data_root = _snapshot(tmp_path, original)
    prepared = _prepare(snapshot, data_root, "vosk-big")

    def denied(source: Path, destination: Path) -> None:
        assert (source, destination) == (prepared.staged_path, prepared.settings_path)
        raise PermissionError("write denied")

    monkeypatch.setattr(model_config, "replace_file", denied)

    with pytest.raises(PermissionError, match="write denied"):
        prepared.commit()

    assert prepared.settings_path.read_bytes() == original
    prepared.discard()
    prepared.discard()
    assert _stages(data_root) == []


def test_first_save_racing_a_creator_keeps_the_creator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot, data_root = _snapshot(tmp_path)
    prepared = _prepare(snapshot, data_root, "vosk-big")

    def created_meanwhile(source: Path, destination: Path) -> None:
        del source
        destination.write_bytes(b"# created between check and publish\n")
        raise FileExistsError(destination)

    monkeypatch.setattr(model_config, "move_if_absent", created_meanwhile)

    with pytest.raises(ConfigChangedError, match="was created"):
        prepared.commit()

    assert prepared.settings_path.read_bytes() == b"# created between check and publish\n"
    prepared.discard()


@windows_only
def test_commit_lands_while_another_process_holds_the_settings_open(tmp_path: Path) -> None:
    snapshot, data_root = _snapshot(tmp_path, b"[whisper]\nbeam_size = 2\n")
    prepared = _prepare(snapshot, data_root, "vosk-big")

    with held_open(prepared.settings_path):
        prepared.commit()

    assert prepared.settings_path.read_bytes() == prepared.candidate_bytes
    assert sorted(data_root.iterdir()) == [prepared.settings_path]
