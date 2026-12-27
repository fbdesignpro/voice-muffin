# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from pathlib import Path

import typer

from voice_muffin.core.config import DEFAULT_CONFIG_PATH, load_config
from voice_muffin.core.model_paths import resolve_model


def main(
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="TOML config path."),
) -> None:
    try:
        from vosk import Model
    except ImportError as exc:
        typer.echo(f"Vosk package import failed: {exc}", err=True)
        raise typer.Exit(1) from exc

    config = load_config(config_path)
    # Developer tools look in the invocation's working directory only (M138
    # P7); the completeness rule is the same one the GUI applies.
    resolution = resolve_model(config.models.vosk_small_path, "vosk")

    print("Vosk package: OK")
    print(f"Model path: {config.models.vosk_small_path}")

    model_path = resolution.path
    if model_path is None:
        typer.echo(f"Model folder missing or incomplete: {resolution.failure_detail()}", err=True)
        raise typer.Exit(1)

    print(f"Required files: OK ({model_path})")
    _ = Model(str(model_path))
    print("Model load: OK")


if __name__ == "__main__":
    typer.run(main)
