# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Inspect and edit the user's application entries and switch names from the command line.

Writes go through the same authoring service as the Applications window. A
running Voice Muffin notices them only after "Reload files" in that window or
a restart, and refuses its own next save until then.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import cast

import typer
from rich.console import Console
from rich.table import Table

from voice_muffin.applications.effective import ApplicationCatalog, EffectiveApplication
from voice_muffin.applications.store import (
    APPLICATION_FILES,
    ApplicationFile,
    ApplicationStore,
)
from voice_muffin.authoring.applications import ApplicationAuthoringService
from voice_muffin.commands.application_preferences import (
    ApplicationPreference,
    application_phrase,
)
from voice_muffin.context.model import WindowInfo, WindowRef
from voice_muffin.core.config import DEFAULT_CONFIG_PATH, load_config
from voice_muffin.devtools.lexicon import _console, _rejected

app = typer.Typer(
    help=(
        "Validate, list, and match application entries, and edit switch names. A "
        "running Voice Muffin reads a change made here after Reload files or a restart."
    ),
    no_args_is_help=True,
)
names_app = typer.Typer(help="List, rename, and delete remembered switch names.")
app.add_typer(names_app, name="names")

_CONFIG_OPTION = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="TOML config path.")
_DATA_DIR_OPTION = typer.Option(
    None,
    "--data-dir",
    help="Folder of the application files (overrides [applications] data_dir).",
)


def _service(config_path: Path, data_dir: Path | None) -> ApplicationAuthoringService:
    config = load_config(config_path)
    # No recognizer is loaded here, so typed names are saved unchecked.
    return ApplicationAuthoringService(
        config, ApplicationStore.from_app_config(config, data_dir=data_dir)
    )


def describe_entry(entry: EffectiveApplication) -> str:
    """One entry's identity and behaviors on one line."""

    behaviors = entry.definition.behaviors
    parts = [f"typing={behaviors.typing}"]
    if behaviors.cell_entry:
        parts.append("cell_entry")
    if behaviors.docs_accessibility:
        parts.append("docs_accessibility")
    return f"{entry.id}[{' '.join(parts)}]"


def format_application_matches(catalog: ApplicationCatalog, window: WindowInfo | None) -> str:
    """The entries about a window, most specific first, and where typing comes from."""

    if window is None:
        return "applications: - (no active window)"
    matched = catalog.matching(window)
    typing = catalog.typing_for(window)
    rendered = ", ".join(describe_entry(entry) for entry in matched) or "-"
    decided = "-" if typing is None else f"{typing.typing}@{typing.application_id}"
    return f"applications: {rendered}; typing_from={decided}"


@app.command()
def validate(
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Report whether both files load; exit 1 when one does not."""

    console = _console()
    snapshot = _service(config_path, data_dir).snapshot()
    failed = False
    for which in APPLICATION_FILES:
        state = snapshot.file(which)
        if state.usable:
            console.print(f"ok: {state.path}", markup=False, highlight=False)
        else:
            failed = True
            console.print(f"invalid ({state.cause}): {state.path}", markup=False)
            console.print(state.error, markup=False, highlight=False, soft_wrap=True)
    for entry_id in snapshot.stale_ids:
        console.print(
            f"stale: your change to the built-in {entry_id!r} is kept but not used",
            markup=False,
        )
    console.print(
        f"{len(snapshot.catalog.entries)} applications in force, "
        f"{len(snapshot.switch_names.entries)} switch names",
        markup=False,
    )
    if failed:
        raise typer.Exit(1)


@app.command("list")
def list_entries(
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Every application entry in force, with its state, match, and note."""

    console = _console()
    snapshot = _service(config_path, data_dir).snapshot()
    settings = snapshot.settings
    table = Table("id", "name", "state", "programs", "title contains", "behaviors", "note")
    for entry in snapshot.builtin.entries:
        current = snapshot.catalog.entry(entry.id)
        state = (
            "built-in (disabled)" if entry.id in settings.disabled
            else "built-in (customized)" if entry.id in settings.overrides
            else "built-in"
        )
        shown = current.definition if current is not None else entry
        table.add_row(
            entry.id, shown.label, state, ", ".join(shown.match.programs),
            " | ".join(repr(text) for text in shown.match.title_contains),
            describe_entry(EffectiveApplication(shown, True)).partition("[")[2].rstrip("]"),
            shown.note,
        )
    for entry in settings.entries:
        table.add_row(
            entry.id, entry.label, "yours", ", ".join(entry.match.programs),
            " | ".join(repr(text) for text in entry.match.title_contains),
            describe_entry(EffectiveApplication(entry, False)).partition("[")[2].rstrip("]"),
            entry.note,
        )
    console.print(table)


@app.command()
def match(
    app_name: str = typer.Option("", "--app", help="Program name, as chrome or code."),
    title: str = typer.Option("", "--title", help="Window title."),
    foreground: bool = typer.Option(
        False, "--foreground", help="Use the window in front now (Windows only)."
    ),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Which entries a window matches, in precedence order, and its typing."""

    console = _console()
    snapshot = _service(config_path, data_dir).snapshot()
    if foreground:
        window = _foreground_window(console)
    else:
        window = WindowInfo(WindowRef("devtool", "window"), title, app_name.casefold())
    if window is not None:
        console.print(
            f"window: app={window.app_name or '-'} title={window.title!r}", markup=False
        )
    console.print(format_application_matches(snapshot.catalog, window), markup=False)


def _foreground_window(console: Console) -> WindowInfo | None:
    if sys.platform != "win32":
        raise _rejected(console, RuntimeError("--foreground works on Windows only"))
    from voice_muffin.platform.windows.window_catalog import WindowCatalogReader

    return WindowCatalogReader().capture(None).catalog.active_info()


@app.command("remove-stale")
def remove_stale(
    entry_id: str = typer.Argument(..., help="The built-in id the kept change is for."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Drop a kept change to a built-in entry this version no longer has."""

    _edit(config_path, data_dir, lambda s: s.remove_stale(entry_id), f"removed {entry_id!r}")


@app.command("start-over")
def start_over(
    which: str = typer.Argument(..., help="settings or switch_names"),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    """Replace a file that does not load with an empty one, keeping a backup."""

    if which not in APPLICATION_FILES:
        raise _rejected(_console(), ValueError("expected settings or switch_names"))

    def run(service: ApplicationAuthoringService) -> None:
        backup = service.start_over(cast(ApplicationFile, which))
        _console().print(f"backup: {backup or '-'}", markup=False)

    _edit(config_path, data_dir, run, f"started {which} over")


@names_app.command("list")
def list_names(
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    console = _console()
    table = Table("switch to", "program", "executable", "saved title")
    for entry in _service(config_path, data_dir).snapshot().switch_names.entries:
        table.add_row(entry.phrase, entry.app_name, entry.executable, entry.title)
    console.print(table)


@names_app.command("rename")
def rename_name(
    old: str = typer.Argument(..., help="The name now, without 'switch to'."),
    new: str = typer.Argument(..., help="The new name."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    def run(service: ApplicationAuthoringService) -> None:
        base = service.snapshot().switch_names.find(old)
        if base is None:
            raise KeyError(f"no switch name {application_phrase(old)!r}")
        phrase = application_phrase(new)
        check = service.save_switch_name(
            ApplicationPreference(phrase, base.executable, base.title, base.app_name),
            base=base,
        )
        if check.message:
            _console().print(check.message, markup=False)

    _edit(config_path, data_dir, run, f"renamed {old!r} to {new!r}")


@names_app.command("delete")
def delete_name(
    phrase: str = typer.Argument(..., help="The name, without 'switch to'."),
    config_path: Path = _CONFIG_OPTION,
    data_dir: Path | None = _DATA_DIR_OPTION,
) -> None:
    def run(service: ApplicationAuthoringService) -> None:
        base = service.snapshot().switch_names.find(phrase)
        if base is None:
            raise KeyError(f"no switch name {application_phrase(phrase)!r}")
        service.delete_switch_name(base.phrase, base=base)

    _edit(config_path, data_dir, run, f"deleted {phrase!r}")


def _edit(
    config_path: Path,
    data_dir: Path | None,
    change: Callable[[ApplicationAuthoringService], object],
    done: str,
) -> None:
    console = _console()
    service = _service(config_path, data_dir)
    try:
        change(service)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise _rejected(console, exc) from exc
    console.print(f"{done}; {service.store.data_dir}", markup=False, highlight=False)


if __name__ == "__main__":
    app()
