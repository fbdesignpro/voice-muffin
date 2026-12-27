# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Voice acceptance evidence only: this probe has no renderer or input backend."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import typer

from voice_muffin.audio.capture import AudioCaptureService
from voice_muffin.commands.loader import load_command_packs
from voice_muffin.core.config import DEFAULT_CONFIG_PATH, load_config
from voice_muffin.core.grid import GRID_ALPHABET, GridDirection
from voice_muffin.devtools.probe_show_recognition import _capture_take, _discard_pending_audio
from voice_muffin.recognition.grid import (
    GridCodeParser,
    resolve_grid_utterance,
)
from voice_muffin.recognition.overlay_controls import mode_control_phrases, overlay_grammar_words
from voice_muffin.recognition.overlay_navigation import overlay_navigation_grammar
from voice_muffin.recognition.vosk import load_vosk_model

PHRASES = (
    "see see see", "tee tee tee", "ex ex ex", "one one one",
    "see eff jay", "kay ell tee", "you ex why", "why one two", "three four five", "seven eight nine",
    "see twelve", "see one two", "kay see nine", "kay see two", "twelve see", "one two see",
    "one two three", "twelve three", "one twenty three", "one hundred and twenty three",
    "click see twelve", "double see twelve", "double click see twelve",
    "right click see twelve", "middle click see twelve", "move see twelve",
    "control shift click see twelve", "alt click see twelve",
    "up", "down", "left", "right", "left up", "left right",
    "right see twelve", "right click see twelve", "left up right click see twelve",
    "click", "double click", "right click", "middle click",
    "grid", "grid on", "grid off", "show on", "box", "job", "for example",
    "bee one two", "em one two", "cue one two", "queue one two", "are one two", "ar one two",
    "see six two", "see zero two", "zee one two", "double you one two",
    "see one", "see one two three", "see twelve please", "ordinary dictation",
    "up two", "up down", "left please", "please move right",
)


def evaluate_take(parser: GridCodeParser, expected: str, general: str | None,
                  constrained: str | None, *, sticky: bool = False,
                  controls: frozenset[str] = frozenset(),
                  ) -> tuple[bool, str, str | None, tuple[GridDirection, ...]]:
    """Score the complete interaction so false shifts or clicks cannot pass."""
    resolution = resolve_grid_utterance(parser, sticky=sticky, general_text=general,
                                        constrained_text=constrained, controls=controls)
    expected_interaction = parser.parse_interaction(expected)
    expected_directions = (
        expected_interaction.directions
        if (
            expected_interaction.action is not None
            or expected_interaction.pointer_action is not None
            or expected_interaction.reason == "complete_directions"
        )
        else ()
    )
    if expected_interaction.action is not None:
        passed = (
            resolution.action == expected_interaction.action
            and resolution.directions == expected_directions
        )
    elif expected_interaction.pointer_action is not None:
        passed = (
            resolution.pointer_action == expected_interaction.pointer_action
            and resolution.directions == expected_directions
        )
    elif expected_interaction.reason == "complete_directions":
        passed = resolution.directions == expected_directions
    elif expected in controls:
        passed = resolution.control == expected
    else:
        passed = (
            resolution.action is None
            and resolution.pointer_action is None
            and resolution.control is None
            and not resolution.directions
        )
    return (passed, resolution.reason, None if resolution.action is None else resolution.action.label,
            resolution.directions)


def main(
    takes: int = typer.Option(3, "--takes", min=1, help="Takes per phrase; never sends clicks."),
    sticky: bool = typer.Option(False, "--sticky", help="Evaluate persistent Grid lifetime policy."),
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="TOML configuration."),
) -> None:
    """Say the prompted phrases to measure code recognition and false-click proposals."""
    config = load_config(config_path)
    parser = GridCodeParser(config.number_catalog)
    packs = load_command_packs(config.commands.packs_dir, directive_catalog=config.directive_catalog)
    if packs.has_errors:
        raise typer.BadParameter("Fix command-pack errors before probing the runtime grammar.")
    grammar = overlay_grammar_words(parser.grammar(), packs.specs)
    if sticky and config.commands.overlay_navigation_enabled:
        grammar = overlay_navigation_grammar(grammar, packs.specs, "grid_sticky", config.number_catalog)
    topology = "constrained_only"
    typer.echo(f"grid-probe-grammar alphabet={GRID_ALPHABET} model={config.models.vosk_small_path!r} "
               f"digest={sha256(' '.join(grammar).encode()).hexdigest()} topology={topology} "
               "input_backend=none")
    model = load_vosk_model(config)
    capture = AudioCaptureService(sample_rate=config.audio.sample_rate, block_ms=config.audio.block_ms,
                                  channels=config.audio.channels, queue_max_chunks=config.audio.queue_max_chunks)
    failures = false_actions = 0
    try:
        capture.start()
        for phrase in PHRASES:
            for take in range(1, takes + 1):
                typer.prompt(f"grid-probe-prompt expected={phrase!r} take={take}; press Enter, then speak",
                             default="", show_default=False)
                _discard_pending_audio(capture)
                result = _capture_take(capture, config, model, grammar, with_general_veto=False,
                                       constrained_source="grid_label")
                general = (None if result.general is None or result.general.status != "success"
                           else result.general.text)
                constrained = result.constrained.text if result.constrained.status == "success" else None
                passed, reason, label, directions = evaluate_take(
                    parser, phrase, general, constrained, sticky=sticky,
                    controls=mode_control_phrases(packs.specs),
                )
                expected_interaction = parser.parse_interaction(phrase)
                expected_directions = (
                    expected_interaction.directions
                    if (
                        expected_interaction.action is not None
                        or expected_interaction.pointer_action is not None
                        or expected_interaction.reason == "complete_directions"
                    )
                    else ()
                )
                false_actions += int(
                    (label is not None and expected_interaction.action is None)
                    or (
                        bool(directions)
                        and directions != expected_directions
                    )
                )
                failures += int(not passed)
                typer.echo(f"grid-probe-take expected={phrase!r} take={take} general={general!r} "
                           f"constrained={constrained!r} label={label or '-'} "
                           f"directions={','.join(directions) or '-'} reason={reason} "
                           f"passed={str(passed).lower()} clicked=false shifted=false")
    except KeyboardInterrupt as exc:
        raise typer.Exit(130) from exc
    finally:
        capture.stop()
    typer.echo(f"grid-probe-summary passed={str(failures == 0).lower()} failures={failures} "
               f"false_actions={false_actions} takes={takes} clicked=false shifted=false")
    if failures:
        raise typer.Exit(1)


if __name__ == "__main__":
    typer.run(main)
