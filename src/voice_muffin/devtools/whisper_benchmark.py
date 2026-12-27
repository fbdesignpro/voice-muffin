# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
import wave
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Literal, TypeVar

from voice_muffin.core.config import WHISPER_CUDA_ONLY_COMPUTE_TYPES
from voice_muffin.recognition.cuda_runtime import prepare_cuda_runtime
from voice_muffin.recognition.whisper_tokens import (
    COMMAND_BANNED_CHARACTERS,
    QUALITY_BANNED_CHARACTERS,
    build_suppress_token_ids,
    guard_banned_characters,
    load_faster_whisper,
    preflight_whisper_model,
    production_decode_options,
    tokenizer_id_to_text,
)

Cohort = Literal["command", "dictation_short", "dictation_long"]
SuppressionMode = Literal["none", "punctuation", "punctuation-digits"]

_COHORTS: tuple[Cohort, ...] = ("command", "dictation_short", "dictation_long")
_SUPPRESSION_MODES: tuple[SuppressionMode, ...] = (
    "none",
    "punctuation",
    "punctuation-digits",
)
_LIVE_BUDGET_MS = 500.0
_QUALITY_BUDGET_MS = 1000.0
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class BenchmarkVariant:
    model_dir: Path
    compute_type: str
    beam_size: int
    suppression: SuppressionMode

    def as_record(self) -> dict[str, Any]:
        return {
            "model_dir": str(self.model_dir),
            "compute_type": self.compute_type,
            "beam_size": self.beam_size,
            "suppression": self.suppression,
        }


@dataclass(frozen=True, slots=True)
class DecodeMeasurement:
    audio_file: Path
    cohort: Cohort | None
    repeat_index: int | None
    decode_ms: float
    raw_transcript: str
    transcript: str
    removed_characters: tuple[str, ...]

    def as_record(self) -> dict[str, Any]:
        return {
            "audio_file": str(self.audio_file),
            "cohort": self.cohort,
            "repeat_index": self.repeat_index,
            "decode_ms": self.decode_ms,
            "raw_transcript": self.raw_transcript,
            "transcript": self.transcript,
            "removed_characters": list(self.removed_characters),
        }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark local faster-whisper models over recorded 16 kHz mono WAV files."
        )
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        required=True,
        help="One WAV file or a directory recursively containing WAV files.",
    )
    parser.add_argument(
        "--model-dir",
        action="append",
        type=Path,
        required=True,
        help="Complete local faster-whisper model directory; repeat for a matrix.",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="CTranslate2 device for every model (default: cpu).",
    )
    parser.add_argument(
        "--compute-type",
        action="append",
        default=None,
        help=(
            "CTranslate2 compute type; repeat for a matrix (default: int8). "
            "float16 and int8_float16 require --device cuda."
        ),
    )
    parser.add_argument(
        "--beam-size",
        action="append",
        type=int,
        default=None,
        help="Beam size; repeat for a matrix (default: 5).",
    )
    parser.add_argument(
        "--suppress",
        action="append",
        choices=_SUPPRESSION_MODES,
        default=None,
        help="Suppression variant; repeat for a matrix (default: punctuation).",
    )
    parser.add_argument(
        "--hotwords-file",
        type=Path,
        help="Optional newline-delimited hotwords file.",
    )
    parser.add_argument(
        "--initial-prompt",
        help="Optional literal style exemplar passed to every decode.",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=0,
        help="CTranslate2 CPU thread count (default: 0, library default).",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=3,
        help="Timed decodes per file and variant (default: 3).",
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        type=Path,
        help="Optional path for the complete machine-readable result.",
    )
    return parser.parse_args(argv)


def build_variants(
    model_dirs: Sequence[Path],
    compute_types: Sequence[str],
    beam_sizes: Sequence[int],
    suppressions: Sequence[SuppressionMode],
) -> tuple[BenchmarkVariant, ...]:
    return tuple(
        BenchmarkVariant(model_dir, compute_type, beam_size, suppression)
        for model_dir in _unique(model_dirs)
        for compute_type in _unique(compute_types)
        for beam_size in _unique(beam_sizes)
        for suppression in _unique(suppressions)
    )


def cohort_for_path(path: Path) -> Cohort | None:
    name = path.name.casefold()
    for cohort in _COHORTS:
        if name.startswith(f"{cohort}_"):
            return cohort
    return None


def percentile(values: Sequence[float], requested_percentile: float) -> float:
    if not values:
        raise ValueError("cannot calculate a percentile of an empty sequence")
    if not 0 < requested_percentile <= 100:
        raise ValueError("percentile must be in (0, 100]")
    ordered = sorted(values)
    rank = max(1, math.ceil(requested_percentile / 100 * len(ordered)))
    return ordered[rank - 1]


def summarize_latencies(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        raise ValueError("cannot summarize an empty sequence")
    return {
        "samples": len(values),
        "p50": _annotated_latency(percentile(values, 50)),
        "p90": _annotated_latency(percentile(values, 90)),
        "max": _annotated_latency(max(values)),
    }


def shape_variant_report(
    variant: BenchmarkVariant,
    measurements: Sequence[DecodeMeasurement],
) -> dict[str, Any]:
    if not measurements:
        raise ValueError("a benchmark variant requires timed measurements")
    cohorts: dict[str, dict[str, Any] | None] = {}
    for cohort in _COHORTS:
        cohort_values = [
            measurement.decode_ms
            for measurement in measurements
            if measurement.cohort == cohort
        ]
        cohorts[cohort] = summarize_latencies(cohort_values) if cohort_values else None
    return {
        "variant": variant.as_record(),
        "latency": {
            "overall": summarize_latencies(
                [measurement.decode_ms for measurement in measurements]
            ),
            "cohorts": cohorts,
        },
        "measurements": [measurement.as_record() for measurement in measurements],
    }


def shape_model_report(
    model_dir: Path,
    compute_type: str,
    warmup_variant: BenchmarkVariant,
    warmup: DecodeMeasurement,
    variants: Sequence[tuple[BenchmarkVariant, Sequence[DecodeMeasurement]]],
) -> dict[str, Any]:
    """Shape one loaded model's cold decode and steady-state variant results."""

    return {
        "model_dir": str(model_dir),
        "compute_type": compute_type,
        "warmup_variant": warmup_variant.as_record(),
        "warmup": warmup.as_record(),
        # Warm-up is intentionally not passed to variant shaping, keeping its
        # first-decode cost out of every steady-state percentile.
        "variants": [
            shape_variant_report(variant, measurements)
            for variant, measurements in variants
        ],
    }


def _annotated_latency(value_ms: float) -> dict[str, float | bool]:
    return {
        "ms": value_ms,
        "within_live_500_ms": value_ms <= _LIVE_BUDGET_MS,
        "within_quality_1000_ms": value_ms <= _QUALITY_BUDGET_MS,
    }


def _unique(values: Iterable[_T]) -> tuple[_T, ...]:
    result: list[_T] = []
    for value in values:
        if value not in result:
            result.append(value)
    return tuple(result)


def _discover_audio_files(audio_source: Path) -> tuple[Path, ...]:
    source = audio_source.expanduser().resolve()
    candidates: tuple[Path, ...]
    if source.is_file():
        candidates = (source,)
    elif source.is_dir():
        candidates = tuple(
            sorted(
                path.resolve()
                for path in source.rglob("*")
                if path.is_file() and path.suffix.casefold() == ".wav"
            )
        )
    else:
        raise FileNotFoundError(f"audio input is missing: {source}")
    if not candidates:
        raise ValueError(f"no WAV files found under {source}")
    for path in candidates:
        _validate_wav(path)
    return candidates


def _validate_wav(path: Path) -> None:
    with wave.open(str(path), "rb") as source:
        supported = (
            source.getframerate() == 16000
            and source.getnchannels() == 1
            and source.getsampwidth() == 2
            and source.getcomptype() == "NONE"
        )
        actual = (
            f"{source.getframerate()} Hz, {source.getnchannels()} channel(s), "
            f"{source.getsampwidth() * 8}-bit, compression={source.getcomptype()}"
        )
    if not supported:
        raise ValueError(
            f"benchmark WAV must be 16 kHz mono s16le PCM: {path} is {actual}"
        )


def _suppression_characters(mode: SuppressionMode) -> Collection[str]:
    if mode == "punctuation":
        return QUALITY_BANNED_CHARACTERS
    if mode == "punctuation-digits":
        return COMMAND_BANNED_CHARACTERS
    return ()


def _decode(
    model: Any,
    audio_file: Path,
    *,
    options: dict[str, Any],
) -> tuple[float, str]:
    started = time.perf_counter_ns()
    segments, _info = model.transcribe(str(audio_file), **options)
    text_parts: list[str] = []
    # faster-whisper returns a lazy segment generator, so iteration belongs in
    # the timed region or the reported latency would exclude inference.
    for segment in segments:
        text = getattr(segment, "text", None)
        if not isinstance(text, str):
            raise TypeError("faster-whisper returned a segment without text")
        text_parts.append(text)
    decode_ms = (time.perf_counter_ns() - started) / 1_000_000
    return decode_ms, "".join(text_parts)


def _measure(
    model: Any,
    audio_file: Path,
    variant: BenchmarkVariant,
    *,
    suppress_token_ids: Collection[int],
    hotwords: str | None,
    initial_prompt: str | None,
    repeat_index: int | None,
) -> DecodeMeasurement:
    options = production_decode_options(
        beam_size=variant.beam_size,
        suppress_token_ids=suppress_token_ids,
        hotwords=hotwords,
        initial_prompt=initial_prompt,
    )
    decode_ms, raw_transcript = _decode(model, audio_file, options=options)
    guarded = guard_banned_characters(
        raw_transcript,
        _suppression_characters(variant.suppression),
    )
    return DecodeMeasurement(
        audio_file=audio_file,
        cohort=cohort_for_path(audio_file),
        repeat_index=repeat_index,
        decode_ms=decode_ms,
        raw_transcript=raw_transcript,
        transcript=guarded.text,
        removed_characters=guarded.removed_characters,
    )


def _load_hotwords(path: Path | None) -> str | None:
    if path is None:
        return None
    source = path.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"hotwords file is missing: {source}")
    words = " ".join(
        line.strip() for line in source.read_text(encoding="utf-8").splitlines() if line.strip()
    )
    return words or None


def _run_model_matrix(
    faster_whisper: Any,
    model_dir: Path,
    compute_type: str,
    variants: Sequence[BenchmarkVariant],
    audio_files: Sequence[Path],
    *,
    device: str = "cpu",
    cpu_threads: int,
    repeat: int,
    hotwords: str | None,
    initial_prompt: str | None,
) -> dict[str, Any]:
    """Load one model once, then separate its cold decode from steady variants."""

    model = faster_whisper.WhisperModel(
        str(model_dir),
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads,
        local_files_only=True,
    )
    tokenizer = getattr(model, "hf_tokenizer", None)
    if tokenizer is None:
        raise RuntimeError("loaded Whisper model does not expose its local tokenizer")
    id_to_text, first_control_token_id = tokenizer_id_to_text(tokenizer)
    suppress_ids: dict[SuppressionMode, tuple[int, ...]] = {
        "none": (),
        "punctuation": build_suppress_token_ids(
            id_to_text,
            first_control_token_id,
            QUALITY_BANNED_CHARACTERS,
        ),
        "punctuation-digits": build_suppress_token_ids(
            id_to_text,
            first_control_token_id,
            COMMAND_BANNED_CHARACTERS,
        ),
    }

    warmup_variant = variants[0]
    warmup = _measure(
        model,
        audio_files[0],
        warmup_variant,
        suppress_token_ids=suppress_ids[warmup_variant.suppression],
        hotwords=hotwords,
        initial_prompt=initial_prompt,
        repeat_index=None,
    )
    _print_measurement("warmup", warmup_variant, warmup)

    variant_measurements: list[
        tuple[BenchmarkVariant, Sequence[DecodeMeasurement]]
    ] = []
    for variant in variants:
        measurements: list[DecodeMeasurement] = []
        for audio_file in audio_files:
            for repeat_index in range(1, repeat + 1):
                measurement = _measure(
                    model,
                    audio_file,
                    variant,
                    suppress_token_ids=suppress_ids[variant.suppression],
                    hotwords=hotwords,
                    initial_prompt=initial_prompt,
                    repeat_index=repeat_index,
                )
                measurements.append(measurement)
                _print_measurement("decode", variant, measurement)
        report = shape_variant_report(variant, measurements)
        variant_measurements.append((variant, measurements))
        _print_latency_report(report)

    return shape_model_report(
        model_dir,
        compute_type,
        warmup_variant,
        warmup,
        variant_measurements,
    )


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Validate all local inputs before loading and executing the variant matrix."""

    if args.cpu_threads < 0:
        raise ValueError("cpu-threads must not be negative")
    if args.repeat <= 0:
        raise ValueError("repeat must be positive")
    beam_sizes = tuple(args.beam_size or (5,))
    if any(beam_size <= 0 for beam_size in beam_sizes):
        raise ValueError("beam-size values must be positive")
    compute_types = tuple(args.compute_type or ("int8",))
    if any(not value.strip() for value in compute_types):
        raise ValueError("compute-type values must not be blank")
    device = getattr(args, "device", "cpu")
    if device == "cpu":
        cuda_only = sorted(set(compute_types) & WHISPER_CUDA_ONLY_COMPUTE_TYPES)
        if cuda_only:
            raise ValueError(f"compute-type {', '.join(cuda_only)} requires --device cuda")
    suppressions: tuple[SuppressionMode, ...] = (
        tuple(args.suppress) if args.suppress else ("punctuation",)
    )

    audio_files = _discover_audio_files(args.audio_dir)
    model_dirs = tuple(
        preflight_whisper_model(path) for path in _unique(tuple(args.model_dir))
    )
    hotwords = _load_hotwords(args.hotwords_file)
    if device == "cuda":
        prepare_cuda_runtime()
    faster_whisper = load_faster_whisper()
    variants = build_variants(
        model_dirs,
        compute_types,
        beam_sizes,
        suppressions,
    )

    model_results: list[dict[str, Any]] = []
    for model_dir in model_dirs:
        for compute_type in _unique(compute_types):
            matching = tuple(
                variant
                for variant in variants
                if variant.model_dir == model_dir and variant.compute_type == compute_type
            )
            model_results.append(
                _run_model_matrix(
                    faster_whisper,
                    model_dir,
                    compute_type,
                    matching,
                    audio_files,
                    device=device,
                    cpu_threads=args.cpu_threads,
                    repeat=args.repeat,
                    hotwords=hotwords,
                    initial_prompt=args.initial_prompt,
                )
            )

    return {
        "schema": "voice-muffin.m115-whisper-benchmark.v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python": sys.version,
            "faster_whisper": _package_version("faster-whisper"),
            "ctranslate2": _package_version("ctranslate2"),
        },
        "run": {
            "device": device,
            "audio_source": str(args.audio_dir.expanduser().resolve()),
            "audio_files": [str(path) for path in audio_files],
            "repeat": args.repeat,
            "cpu_threads": args.cpu_threads,
            "hotwords_file": (
                str(args.hotwords_file.expanduser().resolve())
                if args.hotwords_file is not None
                else None
            ),
            "hotwords": hotwords,
            "initial_prompt": args.initial_prompt,
            "live_budget_ms": _LIVE_BUDGET_MS,
            "quality_budget_ms": _QUALITY_BUDGET_MS,
        },
        "models": model_results,
    }


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


def _print_measurement(
    label: str,
    variant: BenchmarkVariant,
    measurement: DecodeMeasurement,
) -> None:
    cohort = measurement.cohort or "untagged"
    repeat = "excluded" if measurement.repeat_index is None else str(measurement.repeat_index)
    print(
        f"{label} model={variant.model_dir.name} compute={variant.compute_type} "
        f"beam={variant.beam_size} suppress={variant.suppression} "
        f"file={measurement.audio_file.name} cohort={cohort} repeat={repeat} "
        f"decode_ms={measurement.decode_ms:.3f} "
        f"raw_transcript={json.dumps(measurement.raw_transcript, ensure_ascii=False)} "
        f"transcript={json.dumps(measurement.transcript, ensure_ascii=False)} "
        f"removed={json.dumps(measurement.removed_characters, ensure_ascii=False)}"
    )


def _print_latency_report(report: dict[str, Any]) -> None:
    variant = report["variant"]
    scopes = {"overall": report["latency"]["overall"]}
    scopes.update(report["latency"]["cohorts"])
    for scope, summary in scopes.items():
        prefix = (
            f"summary model={Path(variant['model_dir']).name} "
            f"compute={variant['compute_type']} beam={variant['beam_size']} "
            f"suppress={variant['suppression']} scope={scope}"
        )
        if summary is None:
            print(f"{prefix} samples=0 unavailable=true")
            continue
        metrics = " ".join(
            f"{name}_ms={metric['ms']:.3f} "
            f"{name}_live_500_ms={'pass' if metric['within_live_500_ms'] else 'over'} "
            f"{name}_quality_1000_ms="
            f"{'pass' if metric['within_quality_1000_ms'] else 'over'}"
            for name, metric in (
                ("p50", summary["p50"]),
                ("p90", summary["p90"]),
                ("max", summary["max"]),
            )
        )
        print(f"{prefix} samples={summary['samples']} {metrics}")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        result = run_benchmark(args)
        if args.json_path is not None:
            output = args.json_path.expanduser().resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"Wrote benchmark JSON: {output}")
    except (OSError, RuntimeError, TypeError, ValueError, wave.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
