# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from voice_muffin.devtools.phase4_benchmark import (
    _batch_sizes,
    _candidate_revision,
    _candidate_tree_digest,
    _evaluate,
    _extract_revision,
    _power_profile,
    _summarize,
)

_DEFAULT_BASELINE_REVISION = "c6a5861"
_DEFAULT_SAMPLE_COUNT = 1_000
_DEFAULT_BATCH_COUNT = 5
_DEFAULT_WARMUP_PER_BATCH = 20
_FIXTURES = (
    "closed_command",
    "immediate_recognition",
    "quality_recognition",
)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare Phase 5 closed-command, immediate-recognition, and "
            "quality-recognition paths with the last Phase 4 revision."
        )
    )
    parser.add_argument(
        "--baseline-revision",
        default=_DEFAULT_BASELINE_REVISION,
        help="Git revision to extract as the Phase 4 baseline.",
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
        help="Post-warmup samples per fixture and revision.",
    )
    parser.add_argument(
        "--batches",
        type=int,
        default=_DEFAULT_BATCH_COUNT,
        help="Interleaved batches per fixture and revision.",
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
        default=Path("debug_runs/phase5-m25-performance.json"),
    )
    return parser.parse_args(argv)


def _run_worker(
    source_root: Path,
    fixture: str,
    *,
    samples: int,
    warmup: int,
    batch_index: int,
) -> dict[str, Any]:
    worker = Path(__file__).with_name("_phase5_benchmark_worker.py")
    completed = subprocess.run(
        [
            sys.executable,
            str(worker),
            "--source-root",
            str(source_root),
            "--fixture",
            fixture,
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


def _validate_fixture_pair(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    expected_total: int,
) -> dict[str, Any]:
    fixture = baseline.get("fixture")
    if fixture != candidate.get("fixture") or fixture not in _FIXTURES:
        raise RuntimeError("benchmark workers reported different fixtures")
    if baseline.get("result_digest") != candidate.get("result_digest"):
        raise RuntimeError(f"{fixture} changed its published result")
    candidate_trace_supported = bool(candidate.get("trace_supported"))
    candidate_trace_present = int(candidate.get("trace_present", 0))
    if fixture != "closed_command" and (
        not candidate_trace_supported
        or candidate_trace_present != expected_total
    ):
        raise RuntimeError(f"{fixture} did not retain every Phase 5 text trace")
    return {
        "published_result_equal": True,
        "baseline_trace_supported": bool(baseline.get("trace_supported")),
        "candidate_trace_supported": candidate_trace_supported,
        "candidate_trace_present": candidate_trace_present,
        "expected_trace_present": (
            0 if fixture == "closed_command" else expected_total
        ),
    }


def _compare(args: argparse.Namespace) -> dict[str, Any]:
    candidate_root = args.candidate_root.resolve()
    batch_sizes = _batch_sizes(args.samples, args.batches)
    if args.warmup_per_batch < 0:
        raise ValueError("warmup-per-batch must not be negative")

    samples_by_fixture: dict[str, dict[str, list[float]]] = {
        fixture: {"baseline": [], "candidate": []}
        for fixture in _FIXTURES
    }
    parity_by_fixture: dict[str, list[dict[str, Any]]] = {
        fixture: [] for fixture in _FIXTURES
    }
    batches: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="voice-muffin-m25-benchmark-") as temp:
        baseline_root = Path(temp) / "baseline"
        _extract_revision(
            candidate_root,
            args.baseline_revision,
            baseline_root,
        )
        for batch_index, batch_size in enumerate(batch_sizes):
            roots = (
                (("baseline", baseline_root), ("candidate", candidate_root))
                if batch_index % 2 == 0
                else (("candidate", candidate_root), ("baseline", baseline_root))
            )
            batch_results: dict[str, Any] = {"batch_index": batch_index}
            for fixture in _FIXTURES:
                fixture_results: dict[str, Any] = {}
                for label, root in roots:
                    result = _run_worker(
                        root,
                        fixture,
                        samples=batch_size,
                        warmup=args.warmup_per_batch,
                        batch_index=batch_index,
                    )
                    values = [float(value) for value in result["samples_ms"]]
                    samples_by_fixture[fixture][label].extend(values)
                    fixture_results[label] = {
                        "fixture": result["fixture"],
                        "summary": _summarize(values),
                        "samples_ms": values,
                        "result_digest": result["result_digest"],
                        "trace_supported": result["trace_supported"],
                        "trace_present": result["trace_present"],
                    }
                parity = _validate_fixture_pair(
                    fixture_results["baseline"],
                    fixture_results["candidate"],
                    expected_total=batch_size + args.warmup_per_batch,
                )
                parity_by_fixture[fixture].append(parity)
                fixture_results["parity"] = parity
                batch_results[fixture] = fixture_results
            batches.append(batch_results)

    fixture_summaries: dict[str, Any] = {}
    for fixture in _FIXTURES:
        baseline_summary = _summarize(
            samples_by_fixture[fixture]["baseline"]
        )
        candidate_summary = _summarize(
            samples_by_fixture[fixture]["candidate"]
        )
        fixture_summaries[fixture] = {
            "baseline": baseline_summary,
            "candidate": candidate_summary,
            "evaluation": _evaluate(
                baseline_summary,
                candidate_summary,
                sample_count=args.samples,
                batch_count=args.batches,
            ),
            "parity": parity_by_fixture[fixture],
        }
    passed = all(
        bool(value["evaluation"]["passed"])
        for value in fixture_summaries.values()
    )
    acceptance_eligible = all(
        bool(value["evaluation"]["acceptance_eligible"])
        for value in fixture_summaries.values()
    )
    return {
        "schema": "voice-muffin.phase5-m25-performance.v1",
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
        "fixtures": {
            "closed_command": (
                "process_speech_end admission to terminal return for exact 'up'"
            ),
            "immediate_recognition": (
                "one immutable frame through immediate worker finalization"
            ),
            "quality_recognition": (
                "one immutable frame through retained Q0 provider finalization "
                "and casing publication"
            ),
        },
        "predeclared_budget": {
            "samples_per_fixture_and_revision_minimum": 1_000,
            "interleaved_batches_minimum": 5,
            "median_and_p95": "no more than max(10 percent, 10 ms) regression",
            "p99": "no more than max(15 percent, 20 ms) regression",
            "published_results": "exactly equal across revisions",
            "candidate_text_traces": "present for every recognition result",
        },
        "run": {
            "samples_per_fixture_and_revision": args.samples,
            "batches_per_fixture_and_revision": args.batches,
            "warmup_per_batch": args.warmup_per_batch,
            "fixtures": fixture_summaries,
            "batches": batches,
        },
        "evaluation": {
            "acceptance_eligible": acceptance_eligible,
            "passed": passed,
        },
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
