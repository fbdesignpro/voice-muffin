# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_DEFAULT_BASELINE_REVISION = "290b3f4"
_DEFAULT_SAMPLE_COUNT = 1_000
_DEFAULT_BATCH_COUNT = 5
_DEFAULT_WARMUP_PER_BATCH = 20


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare the deterministic M14F closed-command path with the current "
            "Phase 4 working tree in interleaved isolated batches."
        )
    )
    parser.add_argument(
        "--baseline-revision",
        default=_DEFAULT_BASELINE_REVISION,
        help="Git revision to extract as the baseline (default: M14F 290b3f4).",
    )
    parser.add_argument(
        "--candidate-root",
        type=Path,
        default=Path.cwd(),
        help="Candidate Voice Muffin checkout (default: current directory).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=_DEFAULT_SAMPLE_COUNT,
        help="Post-warmup samples for each revision.",
    )
    parser.add_argument(
        "--batches",
        type=int,
        default=_DEFAULT_BATCH_COUNT,
        help="Interleaved batches for each revision.",
    )
    parser.add_argument(
        "--warmup-per-batch",
        type=int,
        default=_DEFAULT_WARMUP_PER_BATCH,
    )
    parser.add_argument(
        "--power-profile",
        default="",
        help="Optional controlled machine/power-profile note.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("debug_runs/phase4-m21-performance.json"),
    )
    return parser.parse_args(argv)


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        raise ValueError("cannot calculate a percentile of an empty sequence")
    if not 0 < percentile <= 100:
        raise ValueError("percentile must be in (0, 100]")
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile / 100 * len(ordered)))
    return ordered[rank - 1]


def _summarize(values: Sequence[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("cannot summarize an empty sequence")
    return {
        "samples": len(values),
        "median_ms": statistics.median(values),
        "p95_ms": _percentile(values, 95),
        "p99_ms": _percentile(values, 99),
        "minimum_ms": min(values),
        "maximum_ms": max(values),
    }


def _metric_gate(
    baseline_ms: float,
    candidate_ms: float,
    *,
    percentage: float,
    absolute_ms: float,
) -> dict[str, float | bool]:
    allowance_ms = max(baseline_ms * percentage, absolute_ms)
    return {
        "baseline_ms": baseline_ms,
        "candidate_ms": candidate_ms,
        "regression_ms": candidate_ms - baseline_ms,
        "allowance_ms": allowance_ms,
        "maximum_candidate_ms": baseline_ms + allowance_ms,
        "passed": candidate_ms <= baseline_ms + allowance_ms,
    }


def _evaluate(
    baseline: dict[str, float | int],
    candidate: dict[str, float | int],
    *,
    sample_count: int,
    batch_count: int,
) -> dict[str, Any]:
    eligible = sample_count >= 1_000 and batch_count >= 5
    gates = {
        "median": _metric_gate(
            float(baseline["median_ms"]),
            float(candidate["median_ms"]),
            percentage=0.10,
            absolute_ms=10.0,
        ),
        "p95": _metric_gate(
            float(baseline["p95_ms"]),
            float(candidate["p95_ms"]),
            percentage=0.10,
            absolute_ms=10.0,
        ),
    }
    p99 = _metric_gate(
        float(baseline["p99_ms"]),
        float(candidate["p99_ms"]),
        percentage=0.15,
        absolute_ms=20.0,
    )
    return {
        "acceptance_eligible": eligible,
        "p99_gated": sample_count >= 1_000,
        "gates": gates,
        "p99": p99,
        "passed": eligible
        and all(bool(gate["passed"]) for gate in gates.values())
        and bool(p99["passed"]),
    }


def _run_worker(
    source_root: Path,
    *,
    samples: int,
    warmup: int,
    batch_index: int,
) -> dict[str, Any]:
    worker = Path(__file__).with_name("_phase4_benchmark_worker.py")
    completed = subprocess.run(
        [
            sys.executable,
            str(worker),
            "--source-root",
            str(source_root),
            "--samples",
            str(samples),
            "--warmup",
            str(warmup),
            "--batch-index",
            str(batch_index),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result: dict[str, Any] = json.loads(completed.stdout)
    return result


def _git_text(root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _candidate_revision(root: Path) -> str:
    revision = _git_text(root, "rev-parse", "HEAD")
    if _git_text(root, "status", "--porcelain", "--untracked-files=normal"):
        return f"{revision}+working-tree"
    return revision


def _candidate_tree_digest(root: Path) -> str:
    completed = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
        ],
        check=True,
        capture_output=True,
    )
    paths = tuple(
        value.decode("utf-8", errors="surrogateescape")
        for value in completed.stdout.split(b"\0")
        if value
    )
    digest = hashlib.sha256()
    for relative in sorted(paths):
        digest.update(relative.encode("utf-8", errors="surrogateescape"))
        digest.update(b"\0")
        path = root / relative
        digest.update(path.read_bytes() if path.is_file() else b"<missing>")
        digest.update(b"\0")
    return digest.hexdigest()


def _power_profile(explicit: str) -> str:
    if explicit.strip():
        return explicit.strip()
    if os.name != "nt":
        return "not-reported"
    completed = subprocess.run(
        ["powercfg", "/getactivescheme"],
        check=False,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    return completed.stdout.strip() or "not-reported"


def _extract_revision(repo: Path, revision: str, destination: Path) -> None:
    archive = destination.parent / "baseline.tar"
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "archive",
            "--format=tar",
            f"--output={archive}",
            revision,
        ],
        check=True,
        capture_output=True,
    )
    destination.mkdir()
    with tarfile.open(archive) as source:
        source.extractall(destination, filter="data")


def _batch_sizes(sample_count: int, batch_count: int) -> tuple[int, ...]:
    if sample_count <= 0:
        raise ValueError("samples must be positive")
    if batch_count <= 0:
        raise ValueError("batches must be positive")
    if batch_count > sample_count:
        raise ValueError("batches cannot exceed samples")
    quotient, remainder = divmod(sample_count, batch_count)
    return tuple(
        quotient + (1 if index < remainder else 0)
        for index in range(batch_count)
    )


def _compare(args: argparse.Namespace) -> dict[str, Any]:
    candidate_root = args.candidate_root.resolve()
    batch_sizes = _batch_sizes(args.samples, args.batches)
    if args.warmup_per_batch < 0:
        raise ValueError("warmup-per-batch must not be negative")

    baseline_samples: list[float] = []
    candidate_samples: list[float] = []
    batches: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="voice-muffin-m21-benchmark-") as temp:
        baseline_root = Path(temp) / "baseline"
        _extract_revision(candidate_root, args.baseline_revision, baseline_root)

        for batch_index, batch_size in enumerate(batch_sizes):
            roots = (
                (("baseline", baseline_root), ("candidate", candidate_root))
                if batch_index % 2 == 0
                else (("candidate", candidate_root), ("baseline", baseline_root))
            )
            batch_results: dict[str, Any] = {"batch_index": batch_index}
            for label, root in roots:
                result = _run_worker(
                    root,
                    samples=batch_size,
                    warmup=args.warmup_per_batch,
                    batch_index=batch_index,
                )
                values = [float(value) for value in result["samples_ms"]]
                if label == "baseline":
                    baseline_samples.extend(values)
                else:
                    candidate_samples.extend(values)
                batch_results[label] = {
                    "summary": _summarize(values),
                    "samples_ms": values,
                }
            batches.append(batch_results)

    baseline_summary = _summarize(baseline_samples)
    candidate_summary = _summarize(candidate_samples)
    evaluation = _evaluate(
        baseline_summary,
        candidate_summary,
        sample_count=args.samples,
        batch_count=args.batches,
    )
    return {
        "schema": "voice-muffin.phase4-m21-performance.v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "baseline_revision": args.baseline_revision,
        "candidate_revision": _candidate_revision(candidate_root),
        "candidate_tree_sha256": _candidate_tree_digest(candidate_root),
        "machine_profile": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python": sys.version,
            "power_profile": _power_profile(args.power_profile),
        },
        "fixture": {
            "id": "m14f_closed_command_up",
            "measurement": "process_speech_end admission to terminal return",
            "recognition": "precompleted general and command-bias candidates: up",
            "backend": "DryRunBackend",
            "session": "one retained session per isolated batch",
            "audio_producer": "not present; nonblocking producer behavior is suite-owned",
        },
        "predeclared_budget": {
            "samples_per_revision_minimum": 1_000,
            "interleaved_batches_minimum": 5,
            "median_and_p95": "no more than max(10 percent, 10 ms) regression",
            "p99": "no more than max(15 percent, 20 ms) regression",
        },
        "run": {
            "samples_per_revision": args.samples,
            "batches_per_revision": args.batches,
            "warmup_per_batch": args.warmup_per_batch,
            "baseline": baseline_summary,
            "candidate": candidate_summary,
            "batches": batches,
        },
        "evaluation": evaluation,
        "live_maximum_text_calibration_required": True,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = _compare(args)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {output}; acceptance_eligible="
        f"{result['evaluation']['acceptance_eligible']} "
        f"passed={result['evaluation']['passed']}"
    )
    return 0 if result["evaluation"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
