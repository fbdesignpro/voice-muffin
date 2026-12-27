# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Report whether Whisper GPU decoding can work in this environment, then prove it.

Runs the same runtime registration the quality provider performs, lists what
CTranslate2 can see, and optionally loads a local model on CUDA and decodes a
fixed English recording so the missing-DLL failure (which only appears at the first decode)
is surfaced here rather than at Voice Muffin start-up.
"""

from __future__ import annotations

import argparse
import importlib
import platform
import sys
import time
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

from muffin_whisper import engine
from muffin_whisper.probe import EXPECTED, words
from voice_muffin.core.config import WHISPER_COMPUTE_TYPES
from voice_muffin.recognition.cuda_runtime import (
    CudaRuntimeStatus,
    cuda_setup_hint,
    prepare_cuda_runtime,
)
from voice_muffin.recognition.whisper_tokens import (
    load_faster_whisper,
    preflight_whisper_model,
)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check the CUDA runtime for faster-whisper and optionally decode on GPU."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        help="Complete local Whisper model directory to load on CUDA (e.g. models/whisper/base.en).",
    )
    parser.add_argument(
        "--compute-type",
        default="float16",
        help="CTranslate2 compute type for the decode probe (default: float16).",
    )
    return parser.parse_args(argv)


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def collect_report(status: CudaRuntimeStatus) -> dict[str, Any]:
    """Shape the environment facts that decide whether GPU decoding can work."""

    report: dict[str, Any] = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "packages": {
            name: _package_version(name)
            for name in (
                "faster-whisper",
                "ctranslate2",
                "nvidia-cublas-cu12",
                "nvidia-cudnn-cu12",
                "nvidia-cuda-nvrtc-cu12",
            )
        },
        "runtime_dirs": {name: str(path) for name, path in status.component_dirs},
        "missing_components": list(status.missing_components),
        "registered_on_path": status.registered_on_path,
        "cuda_device_count": None,
        "cuda_compute_types": [],
        "error": None,
    }
    try:
        ctranslate2 = importlib.import_module("ctranslate2")
    except ImportError as exc:
        report["error"] = f"ctranslate2 import failed: {exc}"
        return report
    try:
        count = int(ctranslate2.get_cuda_device_count())
        report["cuda_device_count"] = count
        if count > 0:
            report["cuda_compute_types"] = sorted(
                str(name) for name in ctranslate2.get_supported_compute_types("cuda")
            )
    except Exception as exc:  # noqa: BLE001 - any CTranslate2 failure is the diagnosis.
        report["error"] = f"CTranslate2 CUDA query failed: {exc}"
    return report


def probe_decode(model_dir: Path, compute_type: str) -> dict[str, Any]:
    """Load one model on CUDA and decode fixed speech; the first decode triggers DLL loading."""

    if compute_type not in WHISPER_COMPUTE_TYPES:
        accepted = ", ".join(sorted(WHISPER_COMPUTE_TYPES))
        raise ValueError(f"compute-type must be one of: {accepted}")
    faster_whisper = load_faster_whisper()
    model_path = preflight_whisper_model(model_dir)
    started = time.perf_counter()
    model = faster_whisper.WhisperModel(
        str(model_path),
        device="cuda",
        compute_type=compute_type,
        local_files_only=True,
    )
    loaded = time.perf_counter()
    pcm = (Path(__file__).parents[1] / "probe.pcm").read_bytes()
    options = engine.production_decode_options(
        beam_size=5, initial_prompt=engine.WHISPER_QUALITY_INITIAL_PROMPT,
        suppress_token_ids=engine.suppression(model))
    text = engine.transcribe_text(model, engine.waveform(pcm), options)
    if words(text) != words(EXPECTED) or model.model.device != "cuda":
        raise ValueError(f"CUDA speech probe failed: {model.model.device} {text!r}")
    decoded = time.perf_counter()
    return {
        "model_dir": str(model_path),
        "compute_type": model.model.compute_type,
        "load_ms": round((loaded - started) * 1000.0, 1),
        "first_decode_ms": round((decoded - loaded) * 1000.0, 1),
        "text": text,
    }


def _print_report(report: dict[str, Any]) -> None:
    print(f"platform: {report['platform']}")
    print(f"python: {report['python']}")
    for name, version in report["packages"].items():
        print(f"package {name}: {version or 'not installed'}")
    for name, directory in report["runtime_dirs"].items():
        print(f"runtime {name}: {directory}")
    if report["missing_components"]:
        print(f"missing runtime components: {', '.join(report['missing_components'])}")
    print(f"registered_on_path: {report['registered_on_path']}")
    print(f"cuda_device_count: {report['cuda_device_count']}")
    if report["cuda_compute_types"]:
        print(f"cuda_compute_types: {', '.join(report['cuda_compute_types'])}")
    if report["error"]:
        print(f"error: {report['error']}")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    status = prepare_cuda_runtime()
    report = collect_report(status)
    _print_report(report)
    if report["error"] or not report["cuda_device_count"]:
        print("result: CUDA unavailable to CTranslate2 (driver, GPU, or wheel build).")
        return 2
    if not status.complete:
        print(f"result: runtime incomplete. {cuda_setup_hint()}")
        return 2
    if args.model_dir is None:
        print("result: runtime present; add --model-dir to prove a GPU decode.")
        return 0
    try:
        probe = probe_decode(args.model_dir, args.compute_type)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"decode probe failed: {exc}")
        print(f"result: FAIL. {cuda_setup_hint()}")
        return 1
    print(
        f"decode probe: model={probe['model_dir']} compute_type={probe['compute_type']} "
        f"load_ms={probe['load_ms']} first_decode_ms={probe['first_decode_ms']} "
        f"text={probe['text']!r}"
    )
    print("result: OK, GPU decoding works.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
