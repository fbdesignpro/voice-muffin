# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Transactional saves of GUI choices to the personal settings (M138 L5).

The choice is staged beside `settings.toml`, the candidate runtime is built
and checked, and only then is the stage published, if nothing changed the
files meanwhile. The shipped configuration is never written.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from voice_muffin.core.config import (
    AppConfig,
    HotkeyBinding,
    PathPolicy,
    SettingsLoad,
    load_candidate_settings,
)
from voice_muffin.core.file_replace import move_if_absent, replace_file
from voice_muffin.core.quality_models import QualityModelId, normalize_quality_model_id
from voice_muffin.core.settings_lock import settings_writer_lock
from voice_muffin.core.settings_overlay import read_overlay_bytes
from voice_muffin.core.settings_writer import set_setting

# Rejects a settings target inside the managed application root.
TargetCheck = Callable[[Path], None]


class ConfigChangedError(RuntimeError):
    """Another writer changed the settings or the base before the commit."""


class SettingsWriteBlockedError(RuntimeError):
    """This run may not save settings: the file was bypassed or rejected."""


@dataclass(frozen=True, eq=False)
class PreparedSettingsChange:
    """A staged, validated candidate; the worker commits or discards it exactly once."""

    settings_path: Path
    staged_path: Path
    original: SettingsLoad
    candidate: SettingsLoad
    candidate_bytes: bytes
    data_root: Path
    target_check: TargetCheck | None = None
    _discarded: list[bool] = field(default_factory=lambda: [False], repr=False)

    @property
    def original_config(self) -> AppConfig:
        return self.original.config

    @property
    def candidate_config(self) -> AppConfig:
        return self.candidate.config

    def commit(self) -> None:
        """Publish the stage if base, overlay and stage are exactly as prepared."""

        model_changed = self.original_config.models.quality_model != self.candidate_config.models.quality_model
        operation = "model reload" if model_changed else "settings update"
        with settings_writer_lock(self.data_root):
            _check_target(self.settings_path, self.original.base_path, self.data_root,
                          self.target_check)
            try:
                base_now = self.original.base_path.read_bytes()
            except OSError as exc:
                raise ConfigChangedError(f"base configuration unreadable: {exc}") from exc
            if base_now != self.original.base_bytes:
                raise ConfigChangedError(
                    f"base configuration changed before {operation} completed: "
                    f"{self.original.base_path}"
                )
            if self.staged_path.read_bytes() != self.candidate_bytes:
                raise ConfigChangedError(f"staged settings changed: {self.staged_path}")
            try:
                overlay_now = read_overlay_bytes(self.settings_path)
            except OSError as exc:
                raise ConfigChangedError(
                    f"settings file became unreadable during {operation}: "
                    f"{self.settings_path}: {exc}"
                ) from exc
            if overlay_now != self.original.overlay_bytes:
                # Compared to the bytes, so even a comment-only edit wins.
                state = "created" if self.original.overlay_bytes is None else (
                    "deleted" if overlay_now is None else "changed"
                )
                raise ConfigChangedError(
                    f"settings file was {state} during {operation}: {self.settings_path}"
                )
            if self.original.overlay_bytes is None:
                try:
                    move_if_absent(self.staged_path, self.settings_path)
                except FileExistsError as exc:
                    raise ConfigChangedError(
                        f"settings file was created during {operation}: {self.settings_path}"
                    ) from exc
            else:
                replace_file(self.staged_path, self.settings_path)

    def discard(self) -> None:
        """Remove the stage if it is still there; idempotent and never raising."""

        if self._discarded[0]:
            return
        self._discarded[0] = True
        try:
            self.staged_path.unlink(missing_ok=True)
        except OSError:
            # A failed best-effort cleanup must not hide the reload result.
            pass


def prepare_quality_model_change(
    snapshot: SettingsLoad | None,
    model_id: QualityModelId | str,
    *,
    data_root: Path,
    path_policy: PathPolicy | None = None,
    target_check: TargetCheck | None = None,
    punctuation_data_dir: Path | None = None,
    command_packs_dir: Path | None = None,
    command_data_dir: Path | None = None,
) -> PreparedSettingsChange:
    """Stage `[models] quality_model` in the personal settings against the active snapshot.

    Refuses a bypassed or rejected settings file, and any drift of the base or
    the overlay since `snapshot` was loaded, before anything is written.
    """

    selected = normalize_quality_model_id(model_id)
    return _stage(snapshot, selected=selected, data_root=data_root, path_policy=path_policy,
                  target_check=target_check, punctuation_data_dir=punctuation_data_dir,
                  command_packs_dir=command_packs_dir, command_data_dir=command_data_dir)


def save_acceleration(snapshot: SettingsLoad, enabled: bool, digest: str | None,
                      **options: Any) -> SettingsLoad:
    """Commit the preference and accepted terms without reloading or changing recognition settings.

    A None digest keeps the stored acceptance: turning off must not accept newer terms.
    """
    change = _stage(snapshot, preference=(enabled, digest), **options)
    try:
        if change.candidate.config != snapshot.config:
            raise ConfigChangedError("unrelated configuration changed during acceleration save")
        change.commit()
        return change.candidate
    finally:
        change.discard()


@dataclass(frozen=True)
class MoreSettings:
    grid_style: str
    show_style: str
    shortcut: HotkeyBinding | None

    @classmethod
    def from_config(cls, config: AppConfig) -> MoreSettings:
        return cls(config.grid.label_style, config.show.label_style, config.hotkeys.mic_toggle)


def prepare_more_settings(
    snapshot: SettingsLoad, choices: MoreSettings, **options: Any
) -> PreparedSettingsChange:
    """Write only changed fields so other settings keep following the base file."""

    old = MoreSettings.from_config(snapshot.config)
    edits = {}
    if choices.grid_style != old.grid_style:
        edits["grid", "label_style"] = choices.grid_style
    if choices.show_style != old.show_style:
        edits["show", "label_style"] = choices.show_style
    if choices.shortcut != old.shortcut:
        edits["hotkeys", "mic_toggle"] = str(choices.shortcut or "")
    if not edits:
        raise ValueError("No settings changed.")
    return _stage(snapshot, edits=edits, **options)


def _stage(snapshot: SettingsLoad | None, *, data_root: Path,
           selected: str | None = None, preference: tuple[bool, str | None] | None = None,
           edits: dict[tuple[str, str], str] | None = None,
           path_policy: PathPolicy | None = None, target_check: TargetCheck | None = None,
           punctuation_data_dir: Path | None = None, command_packs_dir: Path | None = None,
           command_data_dir: Path | None = None) -> PreparedSettingsChange:
    if snapshot is None or snapshot.overlay_path is None:
        raise SettingsWriteBlockedError(
            "personal settings are disabled for this run (--no-user-settings); "
            "restart without it to save settings"
        )
    if not snapshot.write_allowed:
        raise SettingsWriteBlockedError(
            f"the settings file {snapshot.overlay_path} was ignored "
            f"({type(snapshot.error).__name__}: {snapshot.error}); fix or remove it and restart"
        )
    target = snapshot.overlay_path
    if snapshot.config.models.quality_model == selected:
        raise ValueError(f"quality model is already {selected}")
    _require_unchanged(snapshot)
    if edits:
        candidate_bytes = snapshot.overlay_bytes or b""
        for path, value in edits.items():
            candidate_bytes = set_setting(candidate_bytes, path, value)
    elif preference is not None:
        enabled, digest = preference
        candidate_bytes = set_setting(snapshot.overlay_bytes, ("acceleration", "enabled"), enabled)
        if digest is not None:
            candidate_bytes = set_setting(candidate_bytes, ("acceleration", "accepted_offer"), digest)
    else:
        assert selected is not None
        candidate_bytes = set_setting(snapshot.overlay_bytes, ("models", "quality_model"), selected)
    candidate = load_candidate_settings(
        snapshot.base_path,
        snapshot.base_bytes,
        target,
        candidate_bytes,
        path_policy=path_policy,
        punctuation_data_dir=punctuation_data_dir,
        command_packs_dir=command_packs_dir,
        command_data_dir=command_data_dir,
    )
    if selected is not None and candidate.config.models.quality_model != selected:
        raise AssertionError("candidate settings did not retain the selected quality model")

    _check_target(target, snapshot.base_path, data_root, target_check)
    # The first authorized write creates the data folder, never startup.
    target.parent.mkdir(parents=True, exist_ok=True)
    staged_path: Path | None = None
    try:
        # A unique sibling keeps the final publish atomic on the same volume.
        with NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            staged_path = Path(temporary.name)
            temporary.write(candidate_bytes)
            temporary.flush()
        return PreparedSettingsChange(
            settings_path=target,
            staged_path=staged_path,
            original=snapshot,
            candidate=candidate,
            candidate_bytes=candidate_bytes,
            data_root=data_root,
            target_check=target_check,
        )
    except Exception:
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)
        raise


def _require_unchanged(snapshot: SettingsLoad) -> None:
    """A disk edit since the load must never become the rollback configuration."""

    try:
        base_now = snapshot.base_path.read_bytes()
        assert snapshot.overlay_path is not None
        overlay_now = read_overlay_bytes(snapshot.overlay_path)
    except OSError as exc:
        raise ConfigChangedError(f"settings could not be re-read: {exc}") from exc
    if base_now != snapshot.base_bytes or overlay_now != snapshot.overlay_bytes:
        raise ConfigChangedError(
            "the configuration or personal settings changed on disk since Voice Muffin "
            "loaded them; restart Voice Muffin to load them before saving settings"
        )


def _check_target(
    target: Path, base_path: Path, data_root: Path, target_check: TargetCheck | None
) -> None:
    """Only the fixed personal file, never a redirect, the base, or the application."""

    def canonical(path: Path) -> str:
        return os.path.normcase(str(path.resolve()))

    expected = data_root / target.name
    if target.name != "settings.toml" or canonical(target) != canonical(expected):
        raise SettingsWriteBlockedError(f"not the personal settings file: {target}")
    for part in (target, target.parent):
        if part.is_symlink() or part.is_junction():
            raise SettingsWriteBlockedError(f"redirected settings location: {part}")
    if canonical(target) == canonical(base_path):
        raise SettingsWriteBlockedError(f"settings file is the base configuration: {target}")
    if target_check is not None:
        try:
            target_check(target)
        except ValueError as exc:
            raise SettingsWriteBlockedError(str(exc)) from exc


__all__ = [
    "ConfigChangedError",
    "MoreSettings",
    "PreparedSettingsChange",
    "SettingsWriteBlockedError",
    "prepare_more_settings",
    "prepare_quality_model_change",
]
