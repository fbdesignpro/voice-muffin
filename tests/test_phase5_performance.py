# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from voice_muffin.devtools import phase5_benchmark
from voice_muffin.devtools._phase5_benchmark_worker import _run
from voice_muffin.devtools.phase5_benchmark import (
    _parse_args,
    _validate_fixture_pair,
)


@pytest.mark.parametrize(
    "fixture",
    (
        "closed_command",
        "immediate_recognition",
        "quality_recognition",
    ),
)
def test_phase5_benchmark_worker_runs_each_current_path(
    fixture: str,
) -> None:
    root = Path(__file__).resolve().parents[1]
    original_cwd = Path.cwd()
    original_sys_path = sys.path.copy()

    result = _run(
        root,
        fixture,  # type: ignore[arg-type]
        samples=2,
        warmup=1,
        batch_index=0,
    )

    assert result["fixture"] == fixture
    assert result["completed"] == 2
    assert len(result["samples_ms"]) == 2
    assert all(value >= 0 for value in result["samples_ms"])
    assert Path.cwd() == original_cwd
    assert sys.path == original_sys_path
    if fixture == "closed_command":
        assert not result["trace_supported"]
        assert result["trace_present"] == 0
    else:
        assert result["trace_supported"]
        assert result["trace_present"] == 3


def test_phase5_benchmark_defaults_to_the_last_phase4_revision() -> None:
    args = _parse_args([])

    assert args.baseline_revision == "c6a5861"
    assert args.samples == 1_000
    assert args.batches == 5
    assert args.output == Path("debug_runs/phase5-m25-performance.json")


def test_phase5_benchmark_requires_result_parity_and_candidate_traces() -> None:
    baseline = {
        "fixture": "immediate_recognition",
        "result_digest": "same",
        "trace_supported": False,
        "trace_present": 0,
    }
    candidate = {
        "fixture": "immediate_recognition",
        "result_digest": "same",
        "trace_supported": True,
        "trace_present": 3,
    }

    parity = _validate_fixture_pair(
        baseline,
        candidate,
        expected_total=3,
    )

    assert parity["published_result_equal"]
    assert parity["candidate_trace_present"] == 3
    with pytest.raises(RuntimeError, match="published result"):
        _validate_fixture_pair(
            baseline,
            {**candidate, "result_digest": "changed"},
            expected_total=3,
        )
    with pytest.raises(RuntimeError, match="retain every"):
        _validate_fixture_pair(
            baseline,
            {**candidate, "trace_present": 2},
            expected_total=3,
        )


def test_phase5_benchmark_compare_retains_fixture_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    candidate_root = tmp_path / "candidate"
    candidate_root.mkdir()

    def extract_revision(
        _repository: Path,
        _revision: str,
        destination: Path,
    ) -> None:
        destination.mkdir()

    def run_worker(
        source_root: Path,
        fixture: str,
        *,
        samples: int,
        warmup: int,
        batch_index: int,
    ) -> dict[str, object]:
        is_candidate = source_root == candidate_root
        trace_supported = fixture != "closed_command" and is_candidate
        return {
            "fixture": fixture,
            "samples_ms": [1.0] * samples,
            "result_digest": f"{fixture}-unchanged",
            "trace_supported": trace_supported,
            "trace_present": samples + warmup if trace_supported else 0,
        }

    monkeypatch.setattr(
        phase5_benchmark,
        "_extract_revision",
        extract_revision,
    )
    monkeypatch.setattr(phase5_benchmark, "_run_worker", run_worker)
    monkeypatch.setattr(
        phase5_benchmark,
        "_candidate_revision",
        lambda _root: "candidate",
    )
    monkeypatch.setattr(
        phase5_benchmark,
        "_candidate_tree_digest",
        lambda _root: "digest",
    )
    args = _parse_args(
        [
            "--candidate-root",
            str(candidate_root),
            "--samples",
            "2",
            "--batches",
            "1",
            "--warmup-per-batch",
            "1",
        ]
    )

    result = phase5_benchmark._compare(args)

    fixtures = result["run"]["fixtures"]
    assert set(fixtures) == {
        "closed_command",
        "immediate_recognition",
        "quality_recognition",
    }
    for fixture in fixtures.values():
        assert fixture["parity"][0]["published_result_equal"]
