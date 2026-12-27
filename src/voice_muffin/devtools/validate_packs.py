# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from voice_muffin.core.config import DEFAULT_CONFIG_PATH
from voice_muffin.devtools.command_options import (
    COMMAND_DATA_DIR_HELP,
    PACKS_HELP,
    load_commands_config,
)


def main(
    packs_dir: Path | None = typer.Option(None, "--packs", help=PACKS_HELP),
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="TOML config path."),
    command_data_dir: Path | None = typer.Option(
        None, "--command-data-dir", help=COMMAND_DATA_DIR_HELP
    ),
    show_slots: bool = typer.Option(
        False,
        "--show-slots",
        help="Print effective slot policies for detailed authoring diagnostics.",
    ),
) -> None:
    console = Console()
    # The effective commands, exactly as the runtime would load them.
    config = load_commands_config(
        config_path, packs_dir=packs_dir, command_data_dir=command_data_dir
    )
    catalog = config.command_catalog
    assert catalog is not None
    all_diagnostics = catalog.diagnostics
    has_errors = catalog.has_errors
    specs = catalog.specs
    tree = catalog.base
    user = catalog.user

    # Count authored declarations by their real kind: an id prefix says nothing
    # (`format.bullet` is a command), and variants are one declaration.
    declarations = tree.declarations
    commands = [value for value in declarations if value.kind == "command"]
    formatters = [value for value in declarations if value.kind == "formatter"]
    inactive = [spec for spec in specs if not spec.active]

    summary = Table(title="Command Pack Validation")
    summary.add_column("Metric")
    summary.add_column("Value", justify="right")
    summary.add_row("Packs directory", str(catalog.root))
    summary.add_row("User commands document", str(catalog.user_path))
    summary.add_row("Categories", str(len(tree.categories)))
    summary.add_row("Built-in commands declared", str(len(commands)))
    summary.add_row("Built-in formatters declared", str(len(formatters)))
    if user is not None:
        summary.add_row("Your commands and formatters", str(len(user.entries)))
        summary.add_row("Built-ins customized", str(len(user.overrides)))
        summary.add_row("Built-ins disabled", str(len(user.disabled)))
    summary.add_row("Compiled specs", str(len(specs)))
    summary.add_row("Inactive commands", str(len(inactive)))
    summary.add_row("Diagnostics", str(len(all_diagnostics)))
    summary.add_row(
        "Configuration generation",
        config.configuration_generation,
    )
    summary.add_row("Command-pack digest", config.command_pack_digest)
    summary.add_row(
        "Directive catalog",
        (
            f"v{config.directive_catalog.identity.schema_version} "
            f"{config.directive_catalog.identity.locale} "
            f"{config.directive_catalog.identity.semantic_digest}"
        ),
    )
    console.print(summary)

    if show_slots is True:
        slots = Table(title="Effective Slot Policies")
        slots.add_column("Command")
        slots.add_column("Slot")
        slots.add_column("Type")
        slots.add_column("Integer Homophone Repair")
        for spec in sorted(specs, key=lambda item: item.id):
            for name, slot in sorted(spec.slots.items()):
                slots.add_row(
                    spec.id,
                    name,
                    slot.type,
                    str(slot.homophone_repair).lower()
                    if slot.type == "integer"
                    else "-",
                )
        console.print(slots)

    if inactive:
        inactive_table = Table(title="Inactive Commands")
        inactive_table.add_column("Command")
        inactive_table.add_column("Reason")
        for spec in inactive:
            inactive_table.add_row(spec.id, spec.inactive_reason or "")
        console.print(inactive_table)

    if all_diagnostics:
        diagnostics = Table(title="Diagnostics")
        diagnostics.add_column("Severity")
        diagnostics.add_column("File")
        diagnostics.add_column("Command")
        diagnostics.add_column("Message")
        for diagnostic in all_diagnostics:
            diagnostics.add_row(
                diagnostic.severity,
                str(diagnostic.file),
                diagnostic.command_id or "",
                diagnostic.message,
            )
        console.print(diagnostics)

    if has_errors:
        raise typer.Exit(1)


if __name__ == "__main__":
    typer.run(main)
