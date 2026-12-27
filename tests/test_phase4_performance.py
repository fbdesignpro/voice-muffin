# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from pathlib import Path

from voice_muffin.devtools.phase4_benchmark import (
    _batch_sizes,
    _candidate_tree_digest,
    _evaluate,
    _percentile,
    _run_worker,
    _summarize,
)


def test_phase4_benchmark_statistics_and_predeclared_gates() -> None:
    assert _batch_sizes(1_003, 5) == (201, 201, 201, 200, 200)
    assert _percentile([1.0, 2.0, 3.0, 4.0], 95) == 4.0
    summary = _summarize([1.0, 2.0, 3.0])
    assert summary["median_ms"] == 2.0

    baseline = {
        "median_ms": 5.0,
        "p95_ms": 10.0,
        "p99_ms": 20.0,
    }
    within = {
        "median_ms": 15.0,
        "p95_ms": 20.0,
        "p99_ms": 40.0,
    }
    accepted = _evaluate(
        baseline,
        within,
        sample_count=1_000,
        batch_count=5,
    )
    assert accepted["acceptance_eligible"]
    assert accepted["passed"]

    informational = _evaluate(
        baseline,
        within,
        sample_count=200,
        batch_count=5,
    )
    assert not informational["acceptance_eligible"]
    assert not informational["p99_gated"]
    assert not informational["passed"]


def test_phase4_benchmark_worker_runs_current_closed_command_path() -> None:
    root = Path(__file__).resolve().parents[1]
    tree_digest = _candidate_tree_digest(root)
    result = _run_worker(
        root,
        samples=3,
        warmup=1,
        batch_index=0,
    )

    assert result["fixture"] == "m14f_closed_command_up"
    assert len(tree_digest) == 64
    assert tree_digest == _candidate_tree_digest(root)
    assert result["completed"] == 3
    assert len(result["samples_ms"]) == 3
    assert all(value >= 0 for value in result["samples_ms"])
