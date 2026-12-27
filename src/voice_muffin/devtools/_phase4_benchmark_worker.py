# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one isolated M21 deterministic closed-command benchmark batch."
    )
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--batch-index", type=int, required=True)
    return parser.parse_args()


def _run(
    source_root: Path,
    *,
    samples: int,
    warmup: int,
    batch_index: int,
) -> dict[str, Any]:
    if samples <= 0:
        raise ValueError("samples must be positive")
    if warmup < 0:
        raise ValueError("warmup must not be negative")

    root = source_root.resolve()
    if not (root / "src" / "voice_muffin").is_dir() or not (root / "tests").is_dir():
        raise ValueError(f"source root is not a Voice Muffin checkout: {root}")

    os.chdir(root)
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(root))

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
    total = warmup + samples

    for index in range(total):
        event = replace(
            helpers.speech_end(),
            utterance_id=f"m21-b{batch_index:02d}-u{index:05d}",
        )
        ticket = helpers.dual_ticket(event, general_text="up", bias_text="up")
        started_ns = time.perf_counter_ns()
        outcome = session.process_speech_end(event, ticket)
        elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
        helpers.drain(session)

        if getattr(outcome, "status", None) != "success":
            raise RuntimeError(
                f"closed-command fixture did not succeed: {getattr(outcome, 'status', None)!r}"
            )
        if index >= warmup:
            measured.append(elapsed_ms)

    if len(backend.plans) != total:
        raise RuntimeError(
            f"closed-command fixture executed {len(backend.plans)} plans; expected {total}"
        )
    session.stop()
    return {
        "fixture": "m14f_closed_command_up",
        "batch_index": batch_index,
        "warmup": warmup,
        "samples": samples,
        "completed": len(measured),
        "samples_ms": measured,
    }


def main() -> None:
    args = _parse_args()
    result = _run(
        args.source_root,
        samples=args.samples,
        warmup=args.warmup,
        batch_index=args.batch_index,
    )
    json.dump(result, sys.stdout, separators=(",", ":"))


if __name__ == "__main__":
    main()
