# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from voice_muffin.core.config import DEFAULT_CONFIG_PATH, load_config
from voice_muffin.devtools.command_options import (
    COMMAND_DATA_DIR_HELP,
    PACKS_HELP,
    effective_commands,
    load_commands_config,
)
from voice_muffin.devtools.vosk_eval import load_model
from voice_muffin.recognition.grammar import (
    grammar_word_sources,
    grammar_words_for_specs,
)
from voice_muffin.recognition.vosk import VoskModelLexicon


def audit_vosk_grammar(
    config_path: Path,
    words: Sequence[str],
) -> tuple[str, ...]:
    config = load_config(config_path)
    model = load_model(config)
    lexicon = VoskModelLexicon(model)
    # Vosk emits recognizer warnings from native code, bypassing Python's stderr.
    # Querying the same model lexicon makes the audit complete and deterministic.
    return tuple(
        word
        for word in words
        if not lexicon.contains(word)
    )


def main(
    packs_dir: Path | None = typer.Option(None, "--packs", help=PACKS_HELP),
    output: Path | None = typer.Option(None, "--output", "-o", help="Write JSON grammar here."),
    audit: bool = typer.Option(
        False, "--audit", help="Report grammar words missing from the configured model."
    ),
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="TOML config path."),
    command_data_dir: Path | None = typer.Option(
        None, "--command-data-dir", help=COMMAND_DATA_DIR_HELP
    ),
) -> None:
    console = Console()
    config = load_commands_config(
        config_path, packs_dir=packs_dir, command_data_dir=command_data_dir
    )
    result = effective_commands(config)
    if result.has_errors:
        for diagnostic in result.diagnostics:
            console.print(f"{diagnostic.severity}: {diagnostic.file}: {diagnostic.message}")
        raise typer.Exit(1)

    words = grammar_words_for_specs(
        result.specs,
        directive_catalog=config.directive_catalog,
        number_catalog=config.number_catalog,
    )
    payload = json.dumps(list(words), indent=2)
    if output is None:
        console.print(payload)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")

    if not audit:
        return

    missing_words = audit_vosk_grammar(config_path, words)
    if not missing_words:
        console.print("No Vosk grammar warnings.")
        return

    sources = grammar_word_sources(
        result.specs,
        directive_catalog=config.directive_catalog,
        number_catalog=config.number_catalog,
    )
    table = Table(title="Vosk Grammar Audit Warnings")
    table.add_column("Missing Word")
    table.add_column("Known Sources")
    for word in missing_words:
        table.add_row(word, ", ".join(sources.get(word, ())))
    console.print(table)
    raise typer.Exit(1)


if __name__ == "__main__":
    typer.run(main)
