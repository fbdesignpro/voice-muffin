# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""How developer tools select the effective commands: packs plus the user's layer.

Every tool that reads commands takes `--packs` and `--command-data-dir` and
loads them through the configuration, so it sees exactly what the runtime
would: the same catalog, the same digest and the same configuration generation.
"""

from __future__ import annotations

from pathlib import Path

from voice_muffin.commands.loader import PackLoadResult
from voice_muffin.core.config import AppConfig, load_config

PACKS_HELP = "Command packs directory (overrides [commands] packs_dir)."
COMMAND_DATA_DIR_HELP = "Folder of the user's commands.json (overrides [commands] data_dir)."


def given(value: object) -> Path | None:
    """A path option's value; a tool called as a function sees Typer's default object."""

    return value if isinstance(value, Path) else None


def load_commands_config(
    config_path: Path,
    *,
    packs_dir: object = None,
    command_data_dir: object = None,
) -> AppConfig:
    """The configuration with its command overrides folded in, as the runtime does."""

    return load_config(
        config_path,
        command_packs_dir=given(packs_dir),
        command_data_dir=given(command_data_dir),
    )


def effective_commands(config: AppConfig) -> PackLoadResult:
    """The effective commands as the runtime would load them: all or nothing."""

    catalog = config.command_catalog
    if catalog is None:
        raise RuntimeError("the configuration has no command catalog")
    return catalog.load_result()


__all__ = [
    "COMMAND_DATA_DIR_HELP",
    "PACKS_HELP",
    "effective_commands",
    "given",
    "load_commands_config",
]
