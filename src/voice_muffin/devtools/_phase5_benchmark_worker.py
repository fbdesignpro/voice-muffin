# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

FixtureName = Literal["closed_command", "immediate_recognition", "quality_recognition"]
_FIXTURES: tuple[FixtureName, ...] = (
    "closed_command",
    "immediate_recognition",
    "quality_recognition",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one isolated deterministic Phase 5 acceptance benchmark batch."
    )
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--fixture", choices=_FIXTURES, required=True)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--batch-index", type=int, required=True)
    return parser.parse_args()


def _prepare_source_root(source_root: Path) -> Path:
    root = source_root.resolve()
    if not (root / "src" / "voice_muffin").is_dir() or not (
        root / "tests"
    ).is_dir():
        raise ValueError(f"source root is not a Voice Muffin checkout: {root}")
    os.chdir(root)
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(root))
    return root


def _validate_counts(samples: int, warmup: int) -> int:
    if samples <= 0:
        raise ValueError("samples must be positive")
    if warmup < 0:
        raise ValueError("warmup must not be negative")
    return samples + warmup


def _text_digest(values: list[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _run_closed_command(
    *,
    samples: int,
    warmup: int,
    batch_index: int,
) -> dict[str, Any]:
    total = _validate_counts(samples, warmup)
    helpers = importlib.import_module("tests.test_command_session_m14f")
    from voice_muffin.platform.dryrun import DryRunBackend
    from voice_muffin.runtime.session import CommandSession

    backend = DryRunBackend()
    session = CommandSession(
        helpers.config(),
        helpers.command_specs("up"),
        backend,
    )
    measured: list[float] = []
    statuses: list[str] = []
    for index in range(total):
        event = replace(
            helpers.speech_end(),
            utterance_id=f"m25-closed-b{batch_index:02d}-u{index:05d}",
        )
        ticket = helpers.dual_ticket(event, general_text="up", bias_text="up")
        started_ns = time.perf_counter_ns()
        outcome = session.process_speech_end(event, ticket)
        elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
        helpers.drain(session)
        status = getattr(outcome, "status", "")
        if status != "success":
            raise RuntimeError(f"closed-command fixture returned {status!r}")
        statuses.append(status)
        if index >= warmup:
            measured.append(elapsed_ms)
    if len(backend.plans) != total:
        raise RuntimeError(
            f"closed-command fixture executed {len(backend.plans)} plans; expected {total}"
        )
    session.stop()
    return {
        "fixture": "closed_command",
        "batch_index": batch_index,
        "warmup": warmup,
        "samples": samples,
        "completed": len(measured),
        "samples_ms": measured,
        "result_digest": _text_digest(statuses),
        "trace_supported": False,
        "trace_present": 0,
    }


def _run_immediate_recognition(
    *,
    samples: int,
    warmup: int,
    batch_index: int,
) -> dict[str, Any]:
    total = _validate_counts(samples, warmup)
    helpers = importlib.import_module("tests.test_recognition_streaming")
    adapter = helpers.RecordingAdapter(
        helpers.AdapterFinalResult("success", text="ordinary recognition words")
    )
    manager = helpers.make_manager(adapter)
    measured: list[float] = []
    published: list[str] = []
    trace_supported = False
    trace_present = 0
    pcm = b"\0\0" * 80
    for index in range(total):
        utterance_id = f"m25-immediate-b{batch_index:02d}-u{index:05d}"
        started_ns = time.perf_counter_ns()
        ticket = helpers.stream_utterance(manager, utterance_id, (pcm,))
        outcome = helpers.require_outcome(ticket)
        elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
        if len(outcome.candidates) != 1 or len(outcome.sources) != 1:
            raise RuntimeError("immediate-recognition fixture did not publish one result")
        candidate = outcome.candidates[0]
        source = outcome.sources[0]
        if candidate.text != "ordinary recognition words" or source.status != "success":
            raise RuntimeError("immediate-recognition fixture changed its result")
        published.append(candidate.text)
        if hasattr(source, "text_trace"):
            trace_supported = True
            trace = source.text_trace
            if trace is None or trace.published_text != candidate.text:
                raise RuntimeError("immediate-recognition trace is missing or inconsistent")
            trace_present += 1
        if index >= warmup:
            measured.append(elapsed_ms)
    if not manager.stop(time.monotonic() + 2):
        raise RuntimeError("immediate-recognition manager did not stop cleanly")
    return {
        "fixture": "immediate_recognition",
        "batch_index": batch_index,
        "warmup": warmup,
        "samples": samples,
        "completed": len(measured),
        "samples_ms": measured,
        "result_digest": _text_digest(published),
        "trace_supported": trace_supported,
        "trace_present": trace_present,
    }


def _run_quality_recognition(
    *,
    samples: int,
    warmup: int,
    batch_index: int,
) -> dict[str, Any]:
    total = _validate_counts(samples, warmup)
    helpers = importlib.import_module("tests.test_quality_manager")
    results = [
        helpers.QualityAdapterResult("success", "i won on monday")
        for _ in range(total)
    ]
    provider = helpers.FakeProvider(results=results)
    manager = helpers.quality_manager(
        provider,
        casing_repair=helpers._casing_repair(),
    )
    manager.start()
    measured: list[float] = []
    published: list[str] = []
    trace_supported = False
    trace_present = 0
    pcm = b"\x01\x00" * 80
    for index in range(total):
        utterance_id = f"m25-quality-b{batch_index:02d}-u{index:05d}"
        event, frames = helpers.utterance(utterance_id, (pcm,))
        started_ns = time.perf_counter_ns()
        manager.begin_utterance(
            helpers.SpeechStart(
                utterance_id,
                event.started_at_monotonic,
                0,
            )
        )
        for frame in frames:
            if not manager.accept_frame(frame):
                raise RuntimeError("quality-recognition fixture rejected an audio frame")
        manager.finalize_utterance(event)
        outcome = manager.select_plain_payload(utterance_id, "general fallback")
        elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
        if outcome is None or outcome.status != "success":
            raise RuntimeError("quality-recognition fixture did not finish successfully")
        if outcome.text != "I won on Monday":
            raise RuntimeError("quality-recognition fixture changed its published text")
        published.append(outcome.text)
        if hasattr(outcome, "provider_text_trace"):
            trace_supported = True
            trace = outcome.provider_text_trace
            if trace is None or trace.published_text != outcome.text:
                raise RuntimeError("quality-recognition trace is missing or inconsistent")
            trace_present += 1
        manager.release_ticket(utterance_id)
        if index >= warmup:
            measured.append(elapsed_ms)
    if not manager.stop(time.monotonic() + 2):
        raise RuntimeError("quality-recognition manager did not stop cleanly")
    return {
        "fixture": "quality_recognition",
        "batch_index": batch_index,
        "warmup": warmup,
        "samples": samples,
        "completed": len(measured),
        "samples_ms": measured,
        "result_digest": _text_digest(published),
        "trace_supported": trace_supported,
        "trace_present": trace_present,
    }


def _run(
    source_root: Path,
    fixture: FixtureName,
    *,
    samples: int,
    warmup: int,
    batch_index: int,
) -> dict[str, Any]:
    original_cwd = Path.cwd()
    original_sys_path = sys.path.copy()
    try:
        _prepare_source_root(source_root)
        if fixture == "closed_command":
            return _run_closed_command(
                samples=samples,
                warmup=warmup,
                batch_index=batch_index,
            )
        if fixture == "immediate_recognition":
            return _run_immediate_recognition(
                samples=samples,
                warmup=warmup,
                batch_index=batch_index,
            )
        return _run_quality_recognition(
            samples=samples,
            warmup=warmup,
            batch_index=batch_index,
        )
    finally:
        # Tests call this worker in-process, so its CLI-oriented path setup must
        # not leak into later package and resource discovery.
        os.chdir(original_cwd)
        sys.path[:] = original_sys_path


def main() -> None:
    args = _parse_args()
    result = _run(
        args.source_root,
        args.fixture,
        samples=args.samples,
        warmup=args.warmup,
        batch_index=args.batch_index,
    )
    json.dump(result, sys.stdout, separators=(",", ":"))


if __name__ == "__main__":
    main()
