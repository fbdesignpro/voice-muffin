# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import time
from dataclasses import dataclass
from pathlib import Path

import typer

from voice_muffin.audio.capture import AudioCaptureService
from voice_muffin.audio.endpointing import EndpointDetector
from voice_muffin.commands.loader import load_command_packs
from voice_muffin.core.config import DEFAULT_CONFIG_PATH, AppConfig, load_config
from voice_muffin.core.events import SpeechEnd, SpeechFrame, SpeechStart
from voice_muffin.core.show_numbers import show_target_numbers
from voice_muffin.recognition.model import AdapterFinalResult, ImmediateSource, RecognizerProfile
from voice_muffin.recognition.overlay_actions import PointerAction, parse_pointer_prefix
from voice_muffin.recognition.overlay_controls import overlay_grammar_words, show_off_phrases
from voice_muffin.recognition.overlay_navigation import overlay_navigation_grammar
from voice_muffin.recognition.show_numbers import (
    build_show_number_grammar,
    resolve_complete_spoken_integer,
    resolve_show_utterance,
    show_number_grammar_digest,
)
from voice_muffin.recognition.vosk import VoskStreamingAdapter, load_vosk_model

_PHRASES = (
    "one",
    "two",
    "twenty one",
    "one hundred fifty one",
    "one eighty one",
    "two fifteen",
    "four ninety nine",
    "five hundred eleven",
    "one potato",
    "twenty one please",
    "show on",
    "potato marmalade",
)
_EXPECTED_INTEGERS = {
    "one": 1,
    "two": 2,
    "twenty one": 21,
    "one hundred fifty one": 151,
    "one eighty one": 181,
    "two fifteen": 215,
    "four ninety nine": 499,
    "five hundred eleven": 511,
}


@dataclass(frozen=True)
class _TakeResult:
    constrained: AdapterFinalResult
    general: AdapterFinalResult | None
    speech_end: SpeechEnd


def main(
    takes: int = typer.Option(3, "--takes", min=1, help="Takes per fixed phrase."),
    with_general_veto: bool = typer.Option(
        False,
        "--with-general-veto",
        help="Compare the old general-veto topology; production Show uses constrained recognition only.",
    ),
    sticky: bool = typer.Option(False, "--sticky", help="Use the persistent Show vocabulary."),
    config_path: Path = typer.Option(
        DEFAULT_CONFIG_PATH,
        "--config",
        help="TOML config path.",
    ),
) -> None:
    """Probe valid Show labels and nonnumeric speech against the configured model."""

    config = load_config(config_path)
    if sticky and with_general_veto:
        raise typer.BadParameter("--with-general-veto is only available for one-shot Show.")
    max_number = show_target_numbers(config.show.max_targets)[-1]
    packs = load_command_packs(config.commands.packs_dir, directive_catalog=config.directive_catalog)
    if packs.has_errors:
        raise typer.BadParameter("Fix command-pack errors before probing the runtime grammar.")
    grammar = overlay_grammar_words(build_show_number_grammar(
        config.number_catalog,
        maximum=max_number,
    ), packs.specs)
    if sticky and config.commands.overlay_navigation_enabled:
        grammar = overlay_navigation_grammar(grammar, packs.specs, "show_sticky", config.number_catalog)
    topology = "general_safety_veto" if with_general_veto else "constrained_only"
    typer.echo(
        "show-probe-grammar "
        f"model_name={Path(config.models.vosk_small_path).name!r} "
        f"model_path={config.models.vosk_small_path!r} "
        f"max_targets={config.show.max_targets} "
        f"max_number={max_number} "
        f"grammar_digest={show_number_grammar_digest(grammar)} "
        f"topology={topology}"
    )

    model = load_vosk_model(config)
    capture = AudioCaptureService(
        sample_rate=config.audio.sample_rate,
        block_ms=config.audio.block_ms,
        channels=config.audio.channels,
        queue_max_chunks=config.audio.queue_max_chunks,
    )
    failures = 0
    try:
        capture.start()
        for phrase in _PHRASES:
            for take in range(1, takes + 1):
                typer.prompt(
                    f"show-probe-prompt expected={phrase!r} take={take}; "
                    "press Enter, then speak",
                    default="",
                    show_default=False,
                )
                _discard_pending_audio(capture)
                result = _capture_take(
                    capture,
                    config,
                    model,
                    grammar,
                    with_general_veto=with_general_veto,
                )
                passed = _print_take(
                    phrase,
                    take,
                    result,
                    config,
                    with_general_veto=with_general_veto,
                    sticky=sticky,
                    off_phrases=show_off_phrases(packs.specs),
                )
                failures += int(not passed)
    except KeyboardInterrupt as exc:
        typer.echo("show probe interrupted", err=True)
        raise typer.Exit(130) from exc
    finally:
        capture.stop()

    typer.echo(
        f"show-probe-summary topology={topology} "
        f"passed={str(failures == 0).lower()} failures={failures}"
    )
    if failures:
        raise typer.Exit(1)


def _capture_take(
    capture: AudioCaptureService,
    config: AppConfig,
    model: object,
    grammar: tuple[str, ...],
    *,
    with_general_veto: bool,
    constrained_source: ImmediateSource = "show_number",
) -> _TakeResult:
    """Endpoint one take while feeding the exact same frames to both probe lanes."""

    audio = config.audio
    endpointing = config.endpointing
    detector = EndpointDetector(
        sample_rate=audio.sample_rate,
        frame_ms=audio.block_ms,
        vad_aggressiveness=endpointing.vad_aggressiveness,
        pre_roll_ms=endpointing.pre_roll_ms,
        min_speech_ms=endpointing.min_speech_ms,
        end_silence_ms=endpointing.end_silence_ms,
        max_utterance_ms=endpointing.max_utterance_ms,
    )
    constrained_adapter = VoskStreamingAdapter(
        model,
        audio.sample_rate,
        expected_channels=audio.channels,
        expected_sample_width_bytes=audio.sample_width_bytes,
        grammar=grammar,
        max_alternatives=0,
    )
    general_adapter = (
        VoskStreamingAdapter(
            model,
            audio.sample_rate,
            expected_channels=audio.channels,
            expected_sample_width_bytes=audio.sample_width_bytes,
            max_alternatives=0,
        )
        if with_general_veto
        else None
    )
    constrained_profile = RecognizerProfile(
        source=constrained_source,
        sample_rate=audio.sample_rate,
        channels=audio.channels,
        sample_width_bytes=audio.sample_width_bytes,
    )
    general_profile = RecognizerProfile(
        source="general",
        sample_rate=audio.sample_rate,
        channels=audio.channels,
        sample_width_bytes=audio.sample_width_bytes,
    )
    active = False
    timeout_seconds = endpointing.max_utterance_ms / 1000.0 + 15.0
    deadline = time.monotonic() + timeout_seconds
    try:
        while time.monotonic() < deadline:
            chunk = capture.read_chunk(timeout=0.1)
            if chunk is None or len(chunk.pcm) != capture.expected_chunk_bytes:
                continue
            for event in detector.accept(chunk):
                if isinstance(event, SpeechStart):
                    constrained_adapter.start_utterance(constrained_profile)
                    if general_adapter is not None:
                        general_adapter.start_utterance(general_profile)
                    active = True
                elif isinstance(event, SpeechFrame) and active:
                    constrained_adapter.accept_audio(event.chunk.pcm)
                    if general_adapter is not None:
                        general_adapter.accept_audio(event.chunk.pcm)
                elif isinstance(event, SpeechEnd) and active:
                    constrained = constrained_adapter.finish_utterance()
                    general = (
                        None
                        if general_adapter is None
                        else general_adapter.finish_utterance()
                    )
                    return _TakeResult(constrained, general, event)
    finally:
        if active:
            constrained_adapter.abort_utterance()
            if general_adapter is not None:
                general_adapter.abort_utterance()
        constrained_adapter.close()
        if general_adapter is not None:
            general_adapter.close()
    raise RuntimeError("timed out waiting for one endpointed overlay probe utterance")


def _pointer_action_label(action: PointerAction) -> str:
    """Show which pointer effect a probed phrase resolved to, modifiers included."""
    name = "move" if action.kind == "move" else f"{action.button}:{action.click_count}"
    return f"{name}+{'+'.join(action.modifiers)}" if action.modifiers else name


def _print_take(
    expected: str,
    take: int,
    result: _TakeResult,
    config: AppConfig,
    *,
    with_general_veto: bool,
    sticky: bool = False,
    off_phrases: frozenset[str] = frozenset(),
) -> bool:
    constrained_text = (
        result.constrained.text if result.constrained.status == "success" else None
    )
    general_text = (
        result.general.text
        if result.general is not None and result.general.status == "success"
        else None
    )
    # Strip any spoken pointer verb first, exactly as the runtime resolver does,
    # so a prefixed phrase still reports the number it addresses.
    complete_integer = (
        None
        if constrained_text is None
        else resolve_complete_spoken_integer(
            parse_pointer_prefix(constrained_text.casefold().split()).body,
            # Match the runtime's complete-number repair policy in diagnostics.
            allow_homophones=True,
            catalog=config.number_catalog,
        )
    )
    general_complete_integer = (
        None
        if general_text is None
        else resolve_complete_spoken_integer(
            parse_pointer_prefix(general_text.casefold().split()).body,
            allow_homophones=True,
            catalog=config.number_catalog,
        )
    )
    resolution = resolve_show_utterance(
        routing_mode="show_sticky" if sticky else "show_transient",
        routing_generation=0,
        constrained_text=constrained_text,
        general_text=general_text,
        target_count=config.show.max_targets,
        transient_general_safety_veto=with_general_veto,
        catalog=config.number_catalog,
        navigation_enabled=config.commands.overlay_navigation_enabled,
        off_phrases=off_phrases,
    )
    actionable = resolution.disposition == "number"
    expected_integer = _EXPECTED_INTEGERS.get(expected)
    if expected_integer is not None:
        passed = actionable and complete_integer == expected_integer
    elif with_general_veto:
        passed = (
            not actionable
            and general_text is not None
            and resolution.general_veto
        )
    else:
        passed = not actionable
    span_ms = _recognized_span_ms(result.constrained)
    audio_ms = (
        len(result.speech_end.pcm)
        / config.audio.to_audio_format().bytes_per_second
        * 1000.0
    )
    fields = [
        f"expected={expected!r}",
        f"take={take}",
        f"constrained={constrained_text!r}",
        f"complete_integer={complete_integer if complete_integer is not None else '-'}",
        f"pointer_action={_pointer_action_label(resolution.action)}",
        (
            "contains_unknown="
            f"{str(result.constrained.contains_unknown).lower()}"
        ),
        (
            "confidence="
            f"{result.constrained.confidence if result.constrained.confidence is not None else '-'}"
        ),
        f"recognized_span_ms={span_ms if span_ms is not None else '-'}",
        f"audio_ms={audio_ms:.0f}",
        f"actionable={str(actionable).lower()}",
    ]
    if with_general_veto:
        fields.extend(
            (
                f"general={general_text!r}",
                (
                    "general_complete_integer="
                    f"{general_complete_integer if general_complete_integer is not None else '-'}"
                ),
                f"general_veto={str(resolution.general_veto).lower()}",
            )
        )
    typer.echo("show-probe-result " + " ".join(fields))
    return passed


def _recognized_span_ms(result: AdapterFinalResult) -> int | None:
    timing = result.timing
    if timing is None or not timing.complete or not timing.words:
        return None
    samples = timing.words[-1].span.end_sample - timing.words[0].span.start_sample
    return round(samples / timing.sample_rate * 1000.0)


def _discard_pending_audio(capture: AudioCaptureService) -> None:
    while True:
        try:
            capture.queue.get_nowait()
        except queue.Empty:
            return


if __name__ == "__main__":
    typer.run(main)
