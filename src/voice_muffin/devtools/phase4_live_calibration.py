# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import argparse
import json
import queue
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from voice_muffin.applications.effective import ApplicationCatalog
from voice_muffin.commands.loader import load_command_packs
from voice_muffin.core.config import DEFAULT_CONFIG_PATH, load_config
from voice_muffin.core.events import AudioFormat, SpeechEnd
from voice_muffin.devtools.phase4_benchmark import _percentile
from voice_muffin.platform.base import CaptureRequest
from voice_muffin.platform.factory import create_platform_backend
from voice_muffin.recognition.model import completed_recognition_ticket
from voice_muffin.runtime.events import MixedTextConsumed
from voice_muffin.runtime.live_mixed_text import LiveMixedTextConsumer
from voice_muffin.runtime.session import CommandSession

_DEFAULT_WARMUPS = 5
_DEFAULT_SAMPLES = 30


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate maximum-bound generic text through one retained real "
            "Windows backend and CommandSession."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--warmups", type=int, default=_DEFAULT_WARMUPS)
    parser.add_argument("--samples", type=int, default=_DEFAULT_SAMPLES)
    parser.add_argument("--countdown-seconds", type=int, default=8)
    parser.add_argument("--interval-ms", type=int, default=100)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("debug_runs/phase4-m21-live-calibration.json"),
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Required acknowledgement that this tool sends real keyboard input.",
    )
    parser.add_argument(
        "--confirm-harmless-scratch",
        action="store_true",
        help="Required acknowledgement that an unsaved harmless exact-policy target is ready.",
    )
    return parser.parse_args(argv)


def _drain_mixed(session: CommandSession) -> MixedTextConsumed:
    matches: list[MixedTextConsumed] = []
    while True:
        try:
            event = session.events.get_nowait()
        except queue.Empty:
            break
        if isinstance(event, MixedTextConsumed):
            matches.append(event)
    if len(matches) != 1:
        raise RuntimeError(f"expected one mixed-text terminal event, got {len(matches)}")
    return matches[0]


def _capture_exact_target(
    session: CommandSession,
    *,
    deadline_seconds: float,
) -> str:
    backend = session.backend
    snapshot = backend.capture_context(
        CaptureRequest(
            "diagnostic",
            time.monotonic() + deadline_seconds,
            backend.supported_capture_groups(),
        )
    )
    active = snapshot.windows.active_info()
    if active is None:
        raise RuntimeError("active target could not be identified")
    app = active.app_name.strip().casefold()
    # The built-in application entries decide which programs type exactly.
    applications = ApplicationCatalog.from_builtin(session.config.application_catalog)
    typing = applications.typing_for(active)
    if typing is None or typing.typing != "exact":
        expected = ", ".join(
            entry.definition.label
            for entry in applications.entries
            if entry.definition.behaviors.typing == "exact"
        )
        raise RuntimeError(
            "calibration requires a default exact-policy scratch application; "
            f"got {app or 'unknown'}, expected one of: {expected}"
        )
    # Observe-only: password state never refuses calibration
    # (see AGENTS.md core design decision).
    if snapshot.focus is not None and snapshot.focus.is_editable is False:
        raise RuntimeError("calibration refuses a known noneditable target")
    return app


def _run(args: argparse.Namespace) -> dict[str, Any]:
    if sys.platform != "win32":
        raise RuntimeError("live text calibration is Windows-only")
    if not args.live or not args.confirm_harmless_scratch:
        raise RuntimeError(
            "--live and --confirm-harmless-scratch are both required"
        )
    if args.warmups < 5:
        raise ValueError("M21 acceptance requires at least 5 warmups")
    if args.samples < 30:
        raise ValueError("M21 acceptance requires at least 30 measured samples")
    if args.countdown_seconds < 1:
        raise ValueError("countdown-seconds must be positive")
    if args.interval_ms < 0:
        raise ValueError("interval-ms must not be negative")

    config = load_config(args.config)
    packs = load_command_packs(
        Path(config.commands.packs_dir),
        directive_catalog=config.directive_catalog,
    )
    if packs.has_errors:
        diagnostics = "; ".join(item.message for item in packs.diagnostics)
        raise RuntimeError(f"command-pack validation failed: {diagnostics}")

    backend = create_platform_backend(
        live=True,
        context_config=config.context,
        actions_config=config.actions,
    )
    consumer = LiveMixedTextConsumer(config, backend.info())
    session = CommandSession(
        config,
        packs.specs,
        backend,
        mixed_text_consumer=consumer,
    )
    payload = "a" * config.actions.max_live_text_utf16_units
    all_latencies: list[float] = []
    measured_latencies: list[float] = []
    total_runs = args.warmups + args.samples

    print(
        f"Calibration will type {len(payload)} ASCII characters {total_runs} times. "
        "Focus an empty unsaved VS Code or Visual Studio scratch editor now."
    )
    for remaining in range(args.countdown_seconds, 0, -1):
        print(f"Starting in {remaining}...")
        time.sleep(1)

    try:
        app = _capture_exact_target(
            session,
            deadline_seconds=config.context.capture_timeout_ms / 1_000,
        )
        print(f"Captured exact-policy target app={app}; keep focus unchanged.")
        for index in range(total_runs):
            now = time.monotonic()
            utterance_id = f"m21-live-calibration-{index:03d}"
            event = SpeechEnd(
                utterance_id,
                now - 0.01,
                now,
                b"\0\0" * 160,
                AudioFormat(
                    config.audio.sample_rate,
                    config.audio.channels,
                    config.audio.sample_width_bytes,
                ),
                "end_silence",
            )
            started = time.perf_counter()
            outcome = session.process_speech_end(
                event,
                completed_recognition_ticket(utterance_id, payload),
            )
            elapsed_ms = (time.perf_counter() - started) * 1_000
            mixed = _drain_mixed(session)
            all_latencies.append(elapsed_ms)

            if (
                outcome.status != "success"
                or outcome.terminal_stage != "complete"
                or mixed.insertion_policy != "exact"
                or mixed.text_utf16_units_total
                != config.actions.max_live_text_utf16_units
                or mixed.text_utf16_units_confirmed
                != config.actions.max_live_text_utf16_units
                or mixed.platform_text_effects_executed != 1
                or not mixed.committed
            ):
                raise RuntimeError(
                    "live calibration did not produce one exact complete committed "
                    f"maximum-bound effect at run {index}: "
                    f"status={outcome.status} stage={outcome.terminal_stage} "
                    f"policy={mixed.insertion_policy} "
                    f"units={mixed.text_utf16_units_confirmed}/"
                    f"{mixed.text_utf16_units_total}"
                )
            if index >= args.warmups:
                measured_latencies.append(elapsed_ms)
            if args.interval_ms:
                time.sleep(args.interval_ms / 1_000)
    finally:
        session.stop()

    deadline_ms = config.actions.text_effect_timeout_ms
    p95_ms = _percentile(measured_latencies, 95)
    every_before_deadline = all(value < deadline_ms for value in measured_latencies)
    p95_within_headroom = p95_ms <= deadline_ms * 0.8
    return {
        "schema": "voice-muffin.phase4-m21-live-calibration.v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "application": app,
        "configuration_generation": config.configuration_generation,
        "max_live_text_utf16_units": config.actions.max_live_text_utf16_units,
        "text_effect_timeout_ms": deadline_ms,
        "warmups": args.warmups,
        "samples": args.samples,
        "latencies_ms": measured_latencies,
        "median_ms": _percentile(measured_latencies, 50),
        "p95_ms": p95_ms,
        "maximum_ms": max(measured_latencies),
        "every_before_deadline": every_before_deadline,
        "p95_within_80_percent": p95_within_headroom,
        "passed": every_before_deadline and p95_within_headroom,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        result = _run(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"calibration failed: {exc}", file=sys.stderr)
        return 1

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {output}; p95_ms={result['p95_ms']:.1f} "
        f"passed={result['passed']}"
    )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
