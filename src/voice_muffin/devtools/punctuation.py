# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Inspect and edit the per-user spoken-punctuation layer from the command line."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import cast

import typer
from rich.console import Console
from rich.table import Table

from voice_muffin.authoring.preview import preview_render
from voice_muffin.authoring.records import PunctuationDeclaration, merge_punctuation
from voice_muffin.authoring.service import punctuation_declaration
from voice_muffin.core.config import DEFAULT_CONFIG_PATH, AppConfig, load_config
from voice_muffin.devtools.lexicon import _console, _rejected, print_render_preview
from voice_muffin.transcription.punctuation import (
    PunctuationJoin,
    SpokenPunctuationEntry,
)
from voice_muffin.transcription.punctuation_store import (
    PunctuationAuthoring,
    PunctuationRecord,
    PunctuationStore,
)

app = typer.Typer(
    help=(
        "Validate, list, and edit spoken punctuation. A saved change reaches a running "
        "application only when it applies changes or restarts; nothing watches the file."
    ),
    no_args_is_help=True,
)

_CONFIG_OPTION = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="TOML config path.")
_DATA_DIR_OPTION = typer.Option(
    None,
    "--data-dir",
    help="Folder holding punctuation.json (overrides [transcription] punctuation_user_dir).",
)


def _open(config_path: Path, data_dir: Path | None) -> tuple[AppConfig, PunctuationStore]:
    # Base punctuation only: a broken user document must still be inspectable,
    # and the store below reads that document itself.
    config = load_config(config_path, base_punctuation_only=True)
    return config, PunctuationStore.from_config(config.transcription, data_dir=data_dir)


def _report_error(console: Console, authoring: PunctuationAuthoring) -> None:
    if authoring.error:
        console.print("[red]invalid:[/red]", end=" ")
        console.print(authoring.error, markup=False, highlight=False, soft_wrap=True)


def _edit(
    config_path: Path,
    data_dir: Path | None,
    change: Callable[[PunctuationStore], PunctuationAuthoring],
    done: str,
) -> None:
    console = _console()
    _, store = _open(config_path, data_dir)
    before = store.authoring()
    try:
        after = change(store)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise _rejected(console, exc) from exc
    old, new = _digest(before), _digest(after)
    console.print(
        f"{done}; {after.path}; effective digest {new} "
        f"({'unchanged' if old == new else 'changed: apply or restart to use it'})",
        markup=False, highlight=False, soft_wrap=True,
    )


def _digest(authoring: PunctuationAuthoring) -> str:
    effective = authoring.effective
    return "(invalid)" if effective is None else effective.identity.semantic_digest


@app.command()
def validate(
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Resolve the user document over the base catalog and print both identities."""

    console = _console()
    config, store = _open(config_path, data_dir)
    authoring = store.authoring()
    effective = authoring.effective
    summary = Table(title="Punctuation Validation")
    summary.add_column("Metric")
    summary.add_column("Value")
    summary.add_row("Base directory", config.transcription.punctuation_dir)
    summary.add_row("User document", str(authoring.path))
    summary.add_row("Locale", authoring.base.locale)
    summary.add_row("Base entries", str(len(authoring.base.entries)))
    summary.add_row("User entries", str(len(authoring.user.entries)))
    summary.add_row("Overrides", str(len(authoring.user.overrides)))
    summary.add_row("Suppressed", str(len(authoring.user.disabled)))
    summary.add_row("Unused changes", ", ".join(authoring.user.stale_ids) or "-")
    summary.add_row("Base digest", authoring.base.identity.semantic_digest)
    summary.add_row("Effective digest", _digest(authoring))
    if effective is not None:
        summary.add_row("Effective entries", str(len(effective.entries)))
        summary.add_row(
            "Effective patterns",
            str(sum(len(value.spoken_patterns) for value in effective.entries)),
        )
    console.print(summary)
    _print_categories(console, authoring)
    _report_error(console, authoring)
    if authoring.error:
        raise typer.Exit(1)


@app.command("list")
def list_entries(
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
    category: str | None = typer.Option(None, "--category", help="Only this category id."),
    source: str = typer.Option(
        "all", "--source", help="all, base, user, overridden, suppressed, or effective."
    ),
) -> None:
    """Print one line per entry with its exact aliases, output, and joins."""

    console = _console()
    if source not in {"all", "base", "user", "overridden", "suppressed", "effective"}:
        raise typer.BadParameter(
            "--source must be all, base, user, overridden, suppressed, or effective"
        )
    _, store = _open(config_path, data_dir)
    authoring = store.authoring()
    _report_error(console, authoring)
    if category is not None and all(value.id != category for value in authoring.categories):
        raise _rejected(console, KeyError(f"unknown category: {category!r}"))
    for record in authoring.records:
        shown = source in {"all", record.status} or (
            source == "effective" and record.status != "suppressed"
        )
        if shown and category in {None, record.category}:
            # Lines rather than a table: aliases are exact evidence and are
            # never truncated to the terminal width.
            console.print(_line(record), markup=False, highlight=False, soft_wrap=True)
    if authoring.error:
        raise typer.Exit(1)


def _line(record: PunctuationRecord) -> str:
    entry = record.entry
    return (
        f"{record.id} status={record.status} category={record.category} "
        f"output={entry.output!r} joins={entry.join_left}/{entry.join_right} "
        f"spoken={list(entry.spoken_patterns)!r}"
    )


@app.command()
def show(
    entry_id: str = typer.Argument(..., help="Stable entry id."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Print one entry, and its shipped default when the user changed it."""

    console = _console()
    _, store = _open(config_path, data_dir)
    authoring = store.authoring()
    _report_error(console, authoring)
    record = authoring.record(entry_id)
    if record is None:
        raise _rejected(console, KeyError(f"unknown punctuation entry: {entry_id!r}"))
    console.print(_line(record), markup=False, highlight=False, soft_wrap=True)
    if record.override is not None and record.base is not None:
        base = record.base
        console.print(
            f"  shipped default: output={base.output!r} "
            f"joins={base.join_left}/{base.join_right} spoken={list(base.spoken_patterns)!r}",
            markup=False, highlight=False, soft_wrap=True,
        )


@app.command()
def save(
    entry_id: str = typer.Option(
        ..., "--id", help="Stable id. A base id saves a whole-entry override of it."
    ),
    spoken: list[str] = typer.Option(
        [], "--spoken", help="Spoken phrase; replaces the whole list. Repeatable."
    ),
    output: str | None = typer.Option(
        None, "--output", help=r"Exact output; write \n for a line break and \s for a space."
    ),
    join_left: str | None = typer.Option(
        None, "--join-left", help="policy, preserve, or join."
    ),
    join_right: str | None = typer.Option(
        None, "--join-right", help="policy, preserve, or join."
    ),
    category: str | None = typer.Option(None, "--category", help="Category id."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Create or edit a user entry, or customize a base entry. Omitted fields stay."""

    def change(store: PunctuationStore) -> PunctuationAuthoring:
        current = store.authoring().record(entry_id)
        base = None if current is None else punctuation_declaration(current)
        if base is None and (not spoken or output is None):
            raise ValueError("a new entry needs --spoken and --output")
        entry = None if base is None else base.entry
        draft = PunctuationDeclaration(
            SpokenPunctuationEntry(
                id=entry_id,
                spoken_patterns=tuple(spoken)
                or (() if entry is None else entry.spoken_patterns),
                output=(
                    _output(output) if output is not None else "" if entry is None else entry.output
                ),
                join_left=cast(
                    PunctuationJoin,
                    join_left or ("policy" if entry is None else entry.join_left),
                ),
                join_right=cast(
                    PunctuationJoin,
                    join_right or ("policy" if entry is None else entry.join_right),
                ),
            ),
            category or ("general" if base is None else base.category),
        )
        merged = merge_punctuation(base, draft, base)
        return store.save(merged.entry, category=merged.category)

    _edit(config_path, data_dir, change, f"saved {entry_id!r}")


def _output(value: str) -> str:
    """Shells cannot pass a bare space or line break reliably, so both have escapes."""

    return {r"\n": "\n", r"\s": " "}.get(value, value)


@app.command()
def remove(
    entry_id: str = typer.Argument(..., help="A user entry's id; base entries are suppressed."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Delete one user entry."""

    _edit(config_path, data_dir, lambda store: store.remove(entry_id), f"removed {entry_id!r}")


@app.command()
def suppress(
    entry_id: str = typer.Argument(..., help="A base entry's id."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Leave one base entry out of the effective catalog."""

    _edit(
        config_path, data_dir, lambda store: store.suppress(entry_id), f"suppressed {entry_id!r}"
    )


@app.command()
def restore(
    entry_id: str = typer.Argument(..., help="A base entry's id."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Return one base entry to its shipped form: no suppression, no override."""

    _edit(config_path, data_dir, lambda store: store.restore(entry_id), f"restored {entry_id!r}")


@app.command("remove-stale")
def remove_stale(
    entry_id: str = typer.Argument(..., help="A changed base entry this version does not have."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Forget an unused change to a base entry."""

    _edit(
        config_path, data_dir, lambda store: store.remove_stale(entry_id),
        f"removed the unused change to {entry_id!r}",
    )


@app.command("start-over")
def start_over(
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Set a document that fails to load aside as a backup, and begin with an empty one."""

    def change(store: PunctuationStore) -> PunctuationAuthoring:
        store.start_over()
        return store.authoring()

    _edit(config_path, data_dir, change, "started over; the old document is beside it")


@app.command()
def preview(
    text: str = typer.Argument(..., help="Text as the recognizer would hear it."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Render typed text with the effective punctuation; nothing is typed or saved."""

    console = _console()
    config, store = _open(config_path, data_dir)
    authoring = store.authoring()
    _report_error(console, authoring)
    if authoring.effective is None:
        raise typer.Exit(1)
    print_render_preview(console, preview_render(text, config, punctuation=authoring.effective))


# ---------------------------------------------------------------------------
# Categories

categories_app = typer.Typer(
    help="List, create, rename, remove, and fill categories (organization only).",
    no_args_is_help=True,
)
app.add_typer(categories_app, name="categories")

_CATEGORY_ID_OPTION = typer.Option(..., "--id", help="Stable category id.")


def _print_categories(console: Console, authoring: PunctuationAuthoring) -> None:
    table = Table(title="Punctuation Categories")
    for column in ("Id", "Label", "Source"):
        table.add_column(column)
    table.add_column("Entries", justify="right")
    for category in authoring.categories:
        count = sum(1 for value in authoring.records if value.category == category.id)
        table.add_row(category.id, category.label, category.layer, str(count))
    console.print(table)


@categories_app.command("list")
def categories_list(
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Print every category a punctuation entry may use."""

    console = _console()
    _, store = _open(config_path, data_dir)
    _report_error(console, store.authoring())
    _print_categories(console, store.authoring())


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
        lambda store: store.create_category(category_id, label),
        f"created category {category_id!r}",
    )


@categories_app.command("rename")
def categories_rename(
    category_id: str = _CATEGORY_ID_OPTION,
    label: str = typer.Option(..., "--label", help="New user-facing name."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Change a category's label; its id and its entries stay."""

    _edit(
        config_path, data_dir,
        lambda store: store.rename_category(category_id, label),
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
    """Remove a category. Its entries are never deleted with it."""

    _edit(
        config_path, data_dir,
        lambda store: store.delete_category(category_id, move_to=move_to),
        f"removed category {category_id!r}",
    )


@categories_app.command("move")
def categories_move(
    entry_id: str = typer.Option(..., "--entry", help="A user entry's or override's id."),
    category_id: str = typer.Option(..., "--to", help="Category id to move it to."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Move one user entry or override; every other field stays as it was."""

    _edit(
        config_path, data_dir,
        lambda store: store.move_entry(entry_id, category_id),
        f"moved {entry_id!r} to {category_id!r}",
    )


if __name__ == "__main__":
    app()
