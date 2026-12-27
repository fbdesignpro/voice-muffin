# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Persistent per-user preferences for the graphical application."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

from voice_muffin.core.file_replace import replace_file
from voice_muffin.core.user_data import user_data_dir

_GEOMETRY_RE = re.compile(r"(?:\d{3,5}x\d{3,5}(?:[+-]-?\d{1,5}){2})?")
WELCOME_LIMIT = 3


@dataclass(frozen=True)
class GuiPreferences:
    auto_start: bool = False
    check_for_updates: bool = True
    selected_input_device: str | None = None
    # Friendly name of the selected endpoint, used only to re-find it when
    # Windows assigns the same microphone a new endpoint ID.
    selected_input_device_name: str | None = None
    input_volume_targets: dict[str, float] = field(default_factory=dict)
    watch_input_volume: bool = False
    show_input_level: bool = False
    # Last useful Vocabulary Manager window geometry; empty lets Tk choose.
    vocabulary_manager_geometry: str = ""
    # Likewise for the Applications and Commands windows.
    applications_manager_geometry: str = ""
    commands_manager_geometry: str = ""
    welcome_shown: int = 0

    def __post_init__(self) -> None:
        if type(self.welcome_shown) is not int or not 0 <= self.welcome_shown <= WELCOME_LIMIT:
            raise ValueError(f"welcome_shown must be an integer from 0 to {WELCOME_LIMIT}")
        for name in (
            "vocabulary_manager_geometry",
            "applications_manager_geometry",
            "commands_manager_geometry",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not _GEOMETRY_RE.fullmatch(value):
                raise ValueError(f"{name} must be a window geometry or empty")
        for name in ("auto_start", "check_for_updates", "watch_input_volume", "show_input_level"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a boolean")
        if self.selected_input_device is not None and (
            not isinstance(self.selected_input_device, str) or not self.selected_input_device
        ):
            raise ValueError("selected_input_device must be a nonempty endpoint ID or None")
        if self.selected_input_device_name is not None and (
            not isinstance(self.selected_input_device_name, str) or not self.selected_input_device_name
        ):
            raise ValueError("selected_input_device_name must be a nonempty name or None")
        if not isinstance(self.input_volume_targets, dict):
            raise TypeError("input_volume_targets must be a dictionary")
        for endpoint_id, target in self.input_volume_targets.items():
            if not isinstance(endpoint_id, str) or not endpoint_id:
                raise ValueError("volume target keys must be endpoint IDs")
            if (type(target) not in (int, float) or not math.isfinite(target)
                    or not 0 <= target <= 1):
                raise ValueError("volume targets must be between 0 and 1")


def default_gui_preferences_path() -> Path:
    """Store preferences beside the GUI's other per-user state across upgrades."""

    return user_data_dir() / "gui-preferences.json"


def load_gui_preferences(path: Path | None = None) -> GuiPreferences:
    """Missing or invalid preferences must never opt the user into recognition."""

    preferences_path = path or default_gui_preferences_path()
    try:
        payload = json.loads(preferences_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return GuiPreferences()
    if not isinstance(payload, dict):
        return GuiPreferences()
    try:
        # Validate the current schema without coercing recognition/watch opt-ins.
        return GuiPreferences(**payload)
    except (TypeError, ValueError):
        return GuiPreferences()


def save_gui_preferences(
    preferences: GuiPreferences,
    path: Path | None = None,
) -> None:
    """Replace settings atomically, surfacing failures to the checkbox handler."""

    preferences_path = path or default_gui_preferences_path()
    preferences_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        # A unique sibling avoids partial files and concurrent-instance temp
        # collisions; close it before replacing the destination on Windows.
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=preferences_path.parent,
            prefix=f".{preferences_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(asdict(preferences), temporary)
            temporary.write("\n")
        # Not `Path.replace`: a scanner holding the previous file open must
        # not fail the save on Windows.
        replace_file(temporary_path, preferences_path)
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                # Cleanup must not hide the original save failure from the UI.
                pass


__all__ = [
    "WELCOME_LIMIT",
    "GuiPreferences",
    "default_gui_preferences_path",
    "load_gui_preferences",
    "save_gui_preferences",
]
