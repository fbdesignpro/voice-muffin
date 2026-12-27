# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The suite never reads or writes the developer's real per-user data (tests/conftest.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from voice_muffin.core import user_data
from voice_muffin.core.user_data import (
    data_root_for,
    data_root_path,
    user_data_dir,
    user_models_dir,
    user_runtimes_dir,
    user_settings_path,
)


def test_user_data_resolves_to_an_empty_folder_inside_the_session_temp(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    folder = user_data_dir()
    assert folder.is_relative_to(tmp_path_factory.getbasetemp())
    assert not folder.exists()


def test_personal_paths_share_one_root_and_are_never_created() -> None:
    root = data_root_path()

    assert user_settings_path() == root / "settings.toml"
    assert user_models_dir() == root / "models"
    assert user_runtimes_dir() == root / "runtimes"
    assert user_data_dir() == root
    assert not root.exists()


def test_data_root_rule_covers_both_fallbacks(tmp_path: Path) -> None:
    local = tmp_path / "Local App Data é"
    home = tmp_path / "home dir"

    assert data_root_for({"LOCALAPPDATA": str(local)}, home=home) == local / "Voice Muffin"
    # Without LOCALAPPDATA (other platforms, stripped accounts) one dot folder in the home.
    assert data_root_for({}, home=home) == home / ".voice-muffin" / "Voice Muffin"
    assert data_root_for({"LOCALAPPDATA": ""}, home=home) == home / ".voice-muffin" / "Voice Muffin"
    assert not local.exists() and not home.exists()


def test_data_root_ignores_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = data_root_path()
    monkeypatch.chdir(tmp_path)

    assert data_root_path() == before
    assert user_data.data_root_path().is_absolute()
