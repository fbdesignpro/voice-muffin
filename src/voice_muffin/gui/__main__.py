# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from functools import partial
from pathlib import Path

from voice_muffin.core.config import DEFAULT_CONFIG_PATH


def main(
    argv: Sequence[str] | None = None,
    *,
    default_config_path: Path = DEFAULT_CONFIG_PATH,
    application_root: Path | None = None,
) -> None:
    parser = argparse.ArgumentParser(description="Launch the Voice Muffin GUI.")
    parser.add_argument(
        "--config",
        type=Path,
        default=default_config_path,
        help=f"TOML configuration path (default: {default_config_path}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use the simulated backend instead of controlling applications.",
    )
    parser.add_argument(
        "--show-home-diagnostics",
        action="store_true",
        help="Show the HOME engine status card and running note, hidden by default.",
    )
    parser.add_argument(
        "--no-user-settings",
        action="store_true",
        help=(
            "Ignore the personal settings.toml for this run, even a malformed one, "
            "and never save to it. Exit a running copy first."
        ),
    )
    parser.add_argument("--update-source", type=Path, help=argparse.SUPPRESS)
    launch_args = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(launch_args)

    from voice_muffin.core.model_paths import ModelSearchRoots
    from voice_muffin.core.updates import application_updates
    from voice_muffin.core.user_data import user_data_dir, user_settings_path

    # A custom --config selects only the base file; models still come from the
    # application folder (and the personal data folder before it).
    app_root = (application_root or _source_application_root()).absolute()
    path_policy = None
    if sys.platform == "win32" and getattr(sys, "frozen", False):
        from voice_muffin.platform.windows.install_layout import (
            active_layout,
            validate_effective_mapping,
            validate_fixed_paths,
        )

        if active_layout is not None:
            # Before any personal writer, the diagnostics log included.
            validate_fixed_paths(active_layout.root)
            path_policy = partial(validate_effective_mapping, root=active_layout.root)

    # Keep importing the package and argument parser safe on headless systems.
    from .shell import launch

    launch(
        config_path=args.config,
        live=not args.dry_run,
        show_home_diagnostics=args.show_home_diagnostics,
        settings_path=None if args.no_user_settings else user_settings_path(),
        model_roots=ModelSearchRoots(application=app_root, user=user_data_dir()),
        path_policy=path_policy,
        updates=application_updates(args.update_source, launch_args),
        # Packaged and source-checkout GUIs alike; the decoder program is Windows-only.
        acceleration=sys.platform == "win32",
    )


def _source_application_root() -> Path:
    """The folder holding the shipped config: the checkout or the wheel's data root."""

    from voice_muffin.core.config import locate_default_config

    return locate_default_config().resolve().parent.parent


if __name__ == "__main__":
    main()
