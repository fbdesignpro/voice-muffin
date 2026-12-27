# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Inspect and edit the user's commands (commands.json) from the command line.

Writes go through the same authoring service as the Commands window. A saved
change reaches a running Voice Muffin when its Commands window applies changes
or it restarts; nothing watches the file.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import cast

import typer
from rich.console import Console
from rich.table import Table

from voice_muffin.authoring.commands import CommandAuthoringService, CommandRecord
from voice_muffin.commands.forms import definition_to_draft, summarize_actions
from voice_muffin.commands.loader import DeclarationKind
from voice_muffin.commands.store import CommandStore
from voice_muffin.core.categories import load_strict_yaml
from voice_muffin.core.config import DEFAULT_CONFIG_PATH
from voice_muffin.devtools.command_options import COMMAND_DATA_DIR_HELP, load_commands_config
from voice_muffin.devtools.lexicon import _console, _rejected

app = typer.Typer(
    help=(
        "Validate, list, show, and edit commands and formatters. A saved change reaches a "
        "running application when it applies changes or restarts; nothing watches the file."
    ),
    no_args_is_help=True,
)
categories_app = typer.Typer(
    help="List, create, rename, remove, and fill categories (organization only).",
    no_args_is_help=True,
)
app.add_typer(categories_app, name="categories")

_CONFIG_OPTION = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="TOML config path.")
_DATA_DIR_OPTION = typer.Option(None, "--data-dir", help=COMMAND_DATA_DIR_HELP)
_SOURCES = ("all", "builtin", "user", "customized", "disabled", "stale")


def _service(config_path: Path, data_dir: Path | None) -> CommandAuthoringService:
    config = load_commands_config(config_path, command_data_dir=data_dir)
    # No recognizer is loaded here, so words are not checked.
    return CommandAuthoringService(config, CommandStore.from_config(config))


def _state(record: CommandRecord) -> str:
    if record.layer == "user":
        return "custom"
    if record.disabled:
        return "built-in (disabled)"
    return "built-in (customized)" if record.customized else "built-in"


def _summary(record: CommandRecord) -> str:
    if record.kind == "formatter":
        style = cast(dict[str, object], record.definition.get("style") or {})
        return f"formatter: {style.get('case', '')}"
    return summarize_actions(definition_to_draft(record.kind, record.definition))


def _edit(
    config_path: Path,
    data_dir: Path | None,
    change: Callable[[CommandAuthoringService], object],
    done: Callable[[object], str] | str,
) -> None:
    console = _console()
    service = _service(config_path, data_dir)
    before = service.saved_digest()
    try:
        value = change(service)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise _rejected(console, exc) from exc
    after = service.saved_digest()
    message = done(value) if callable(done) else done
    console.print(
        f"{message}; {service.store.path}; digest {after} "
        f"({'unchanged' if before == after else 'changed: apply or restart to use it'})",
        markup=False, highlight=False, soft_wrap=True,
    )


def _print_problems(console: Console, service: CommandAuthoringService) -> bool:
    snapshot = service.snapshot()
    failed = not snapshot.usable
    if snapshot.error:
        console.print("[red]invalid:[/red]", end=" ")
        console.print(snapshot.error, markup=False, highlight=False, soft_wrap=True)
    for diagnostic in snapshot.diagnostics:
        if diagnostic.code == "user_document":
            continue
        failed = failed or diagnostic.severity == "error"
        console.print(
            f"{diagnostic.severity}: {diagnostic.file}: {diagnostic.command_id or '-'}: "
            f"{diagnostic.message}",
            markup=False, highlight=False, soft_wrap=True,
        )
    for warning in snapshot.voice_warnings():
        console.print(f"warning: {warning}", markup=False, highlight=False)
    return failed


@app.command()
def validate(
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Resolve commands.json over the built-in packs; exit 1 on any error."""

    console = _console()
    service = _service(config_path, data_dir)
    snapshot = service.snapshot()
    records = snapshot.records
    summary = Table(title="Commands Validation")
    summary.add_column("Metric")
    summary.add_column("Value")
    summary.add_row("Built-in packs", str(snapshot.authoring.base.root))
    summary.add_row("User document", str(snapshot.path))
    summary.add_row("Categories", str(len(snapshot.categories)))
    summary.add_row("Built-in", str(sum(value.layer == "builtin" for value in records)))
    summary.add_row("Customized", str(sum(value.customized for value in records)))
    summary.add_row("Disabled", str(sum(value.disabled for value in records)))
    summary.add_row("Your own", str(sum(value.layer == "user" for value in records)))
    summary.add_row("Unused changes", ", ".join(snapshot.stale_ids) or "-")
    summary.add_row("Compiled specs", str(len(snapshot.authoring.catalog.specs)))
    summary.add_row("Digest", snapshot.digest)
    console.print(summary)
    if _print_problems(console, service):
        raise typer.Exit(1)


@app.command("list")
def list_commands(
    category: str | None = typer.Option(None, "--category", help="Only this category id."),
    source: str = typer.Option("all", "--source", help=f"One of: {', '.join(_SOURCES)}."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Every command and formatter with its category, state and what it does."""

    console = _console()
    if source not in _SOURCES:
        raise _rejected(console, ValueError(f"--source must be one of: {', '.join(_SOURCES)}"))
    snapshot = _service(config_path, data_dir).snapshot()
    if source == "stale":
        for entry_id in snapshot.stale_ids:
            console.print(entry_id, markup=False)
        return
    table = Table("id", "phrase", "category", "state", "does")
    for record in snapshot.records:
        if category is not None and record.category != category:
            continue
        if source == "builtin" and record.layer != "builtin":
            continue
        if source == "user" and record.layer != "user":
            continue
        if source == "customized" and not record.customized:
            continue
        if source == "disabled" and not record.disabled:
            continue
        table.add_row(record.id, record.label, record.category, _state(record), _summary(record))
    console.print(table)


@app.command()
def show(
    entry_id: str = typer.Argument(..., help="A command or formatter id."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """One entry's state, source, notes and definition (as commands.json stores it)."""

    console = _console()
    service = _service(config_path, data_dir)
    record = service.snapshot().record(entry_id)
    if record is None:
        raise _rejected(console, KeyError(f"unknown command: {entry_id!r}"))
    console.print(
        f"{record.id}: {_state(record)} {record.kind} in {record.category} ({record.source})",
        markup=False, highlight=False,
    )
    for note in service.notes(entry_id):
        console.print(f"note: {note}", markup=False, highlight=False, soft_wrap=True)
    for problem in record.problems:
        console.print(
            f"{problem.severity}: {problem.message}", markup=False, highlight=False, soft_wrap=True
        )
    console.print(
        json.dumps(record.definition, indent=2, ensure_ascii=False),
        markup=False, highlight=False, soft_wrap=True,
    )


@app.command()
def save(
    file: Path = typer.Option(..., "--file", help="A YAML or JSON definition of one entry."),
    entry_id: str | None = typer.Option(
        None, "--id", help="A built-in id to change, or a user.* id; omitted: a new entry."
    ),
    category: str | None = typer.Option(
        None, "--category", help="Category id; a new entry defaults to general."
    ),
    kind: str = typer.Option("command", "--kind", help="command or formatter (new entries)."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Save one definition: a built-in id customizes it, any other id is your own."""

    console = _console()
    try:
        raw = load_strict_yaml(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _rejected(console, exc) from exc
    if not isinstance(raw, dict):
        raise _rejected(console, TypeError(f"{file} must hold one mapping"))
    if kind not in {"command", "formatter"}:
        raise _rejected(console, ValueError("--kind must be command or formatter"))
    definition = cast(dict[str, object], json.loads(json.dumps(raw)))

    def change(service: CommandAuthoringService) -> object:
        snapshot = service.snapshot()
        base = None if entry_id is None else snapshot.record(entry_id)
        if entry_id is not None and base is None:
            if not entry_id.startswith("user."):
                raise ValueError(f"{entry_id!r} is not a built-in; your own ids start with user.")
            service.store.save_user(
                entry_id, cast(DeclarationKind, kind), definition, category=category
            )
            return entry_id
        return service.save_command(
            cast(DeclarationKind, kind if base is None else base.kind),
            definition,
            category or (base.category if base is not None else "general"),
            base=base,
        )

    _edit(config_path, data_dir, change, lambda value: f"saved {value!r}")


def _simple(
    name: str, help_text: str, change: Callable[[CommandAuthoringService, str], object]
) -> None:
    def command(
        entry_id: str = typer.Argument(..., help="A command or formatter id."),
        config_path: Path = _CONFIG_OPTION,
        data_dir: Path | None = _DATA_DIR_OPTION,
    ) -> None:
        _edit(
            config_path, data_dir,
            lambda service: change(service, entry_id),
            f"{name} {entry_id!r}",
        )

    command.__doc__ = help_text
    app.command(name)(command)


def _delete(service: CommandAuthoringService, entry_id: str) -> object:
    record = service.snapshot().record(entry_id)
    if record is None or record.layer != "user":
        raise KeyError(f"{entry_id!r} is not one of your commands; disable a built-in instead")
    service.delete_command(entry_id, base=record)
    return None


_simple("delete", "Delete one of your own commands.", _delete)
_simple("disable", "Disable a built-in command.",
        lambda service, entry_id: service.set_builtin_disabled(entry_id, True))
_simple("enable", "Enable a disabled built-in command again.",
        lambda service, entry_id: service.set_builtin_disabled(entry_id, False))
_simple("restore", "Return a built-in to its default, enabled, in its own category.",
        lambda service, entry_id: service.restore_builtin(entry_id))
_simple("remove-stale", "Forget a change to a built-in this version does not have.",
        lambda service, entry_id: service.remove_stale(entry_id))


@app.command("start-over")
def start_over(
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Set a commands.json that does not load aside (as a backup) and start empty."""

    _edit(
        config_path, data_dir, lambda service: service.start_over(),
        lambda backup: f"started over; backup {backup}",
    )


@app.command()
def preview(
    utterance: str = typer.Option(..., "--utterance", "-u", help="Text as recognized."),
    app_name: str | None = typer.Option(None, "--app", help="Pretend this program is active."),
    window_title: str | None = typer.Option(
        None, "--window-title", help="Pretend the active window has this title."
    ),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Resolve typed text against the saved commands; nothing is sent to the desktop."""

    from voice_muffin.devtools import command_repl

    command_repl.main(
        packs_dir=None,
        utterance=utterance,
        live=False,
        config_path=config_path,
        app=app_name,
        window_title=window_title,
        command_data_dir=data_dir,
    )


# ---------------------------------------------------------------------------
# Categories

_CATEGORY_ID_OPTION = typer.Option(..., "--id", help="Stable category id.")


@categories_app.command("list")
def categories_list(
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Every category a command may use, and how many entries each holds."""

    console = _console()
    snapshot = _service(config_path, data_dir).snapshot()
    table = Table("id", "label", "source", "entries")
    for value in snapshot.categories:
        count = sum(1 for record in snapshot.records if record.category == value.id)
        table.add_row(value.id, value.label, value.layer, str(count))
    console.print(table)


@categories_app.command("create")
def categories_create(
    category_id: str = _CATEGORY_ID_OPTION,
    label: str = typer.Option(..., "--label", help="User-facing name."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Create an empty category."""

    _edit(
        config_path, data_dir,
        lambda service: service.create_category(category_id, label),
        f"created category {category_id!r}",
    )


@categories_app.command("rename")
def categories_rename(
    category_id: str = _CATEGORY_ID_OPTION,
    label: str = typer.Option(..., "--label", help="New user-facing name."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Change one of your categories' label; its id and entries stay."""

    _edit(
        config_path, data_dir,
        lambda service: service.rename_category(category_id, label),
        f"renamed category {category_id!r}",
    )


@categories_app.command("remove")
def categories_remove(
    category_id: str = _CATEGORY_ID_OPTION,
    move_to: str | None = typer.Option(
        None, "--move-to", help="Category that receives its entries; required unless empty."
    ),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Remove one of your categories. Its entries are never deleted with it."""

    _edit(
        config_path, data_dir,
        lambda service: service.delete_category(category_id, move_to=move_to),
        f"removed category {category_id!r}",
    )


@categories_app.command("move")
def categories_move(
    entry_id: str = typer.Option(..., "--entry", help="A command or formatter id."),
    category_id: str = typer.Option(..., "--to", help="Category id to list it in."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """List one entry in another category; what it does never changes."""

    _edit(
        config_path, data_dir,
        lambda service: service.move_entry(entry_id, category_id),
        f"moved {entry_id!r} to {category_id!r}",
    )


if __name__ == "__main__":
    app()
