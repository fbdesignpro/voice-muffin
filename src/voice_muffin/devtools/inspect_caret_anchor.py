# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Inspect the fresh caret-anchor fallback chain without starting recognition."""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import typer

from voice_muffin.context.model import Rect
from voice_muffin.core.config import DEFAULT_CONFIG_PATH, load_config
from voice_muffin.platform.caret_geometry import (
    AnchorAttempt,
    CaretAnchorObservation,
    create_caret_anchor_provider,
)


def main(
    config_path: Path = typer.Option(
        DEFAULT_CONFIG_PATH,
        "--config",
        help="TOML config path.",
    ),
    focus_delay: float = typer.Option(
        5.0,
        "--focus-delay",
        help="Seconds allowed for focusing the target before observation.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Print machine-readable JSON.",
    ),
) -> None:
    _configure_stdout()
    _positive_finite(focus_delay, "--focus-delay", allow_zero=True)
    config = load_config(config_path)
    provider = create_caret_anchor_provider(
        config.context,
        live=sys.platform == "win32",
    )
    try:
        if focus_delay:
            time.sleep(focus_delay)
        observation = provider.observe()
        if json_output:
            typer.echo(
                json.dumps(
                    {
                        "effective_uia_call_timeout_ms": config.context.uia_call_timeout_ms,
                        "observation": asdict(observation),
                        "diagnostics": asdict(provider.diagnostics()),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        else:
            render_caret_observation(observation)
        if observation.status != "available":
            raise typer.Exit(1)
    finally:
        provider.stop(time.monotonic() + 1.0)


def render_caret_observation(
    observation: CaretAnchorObservation,
    *,
    focus_delay_skipped: bool | None = None,
) -> None:
    for attempt in observation.attempts:
        typer.echo(format_anchor_attempt(attempt))
    anchor = observation.anchor
    fields = [
        f"caret_anchor status={observation.status}",
        f"source={'none' if anchor is None else anchor.source}",
        f"rect={_rect_text(None if anchor is None else anchor.rect)}",
        f"window_ref={_identity_text(observation.window_ref)}",
        f"element_ref={_identity_text(observation.element_ref)}",
        f"elapsed_ms={observation.elapsed_ms:.3f}",
    ]
    if focus_delay_skipped is not None:
        fields.append(f"focus_delay_skipped={focus_delay_skipped}")
    typer.echo(" ".join(fields))


def format_anchor_attempt(attempt: AnchorAttempt) -> str:
    return (
        "caret_anchor_attempt "
        f"source={attempt.source} status={attempt.status} reason={attempt.reason} "
        f"budget_ms={attempt.budget_ms} elapsed_ms={attempt.elapsed_ms:.3f} "
        f"completed_calls={attempt.completed_calls} "
        f"last_operation={attempt.last_operation or '-'} "
        f"worker_generation={attempt.worker_generation or 0} "
        f"detail={attempt.detail!r}"
    )


def _rect_text(rect: Rect | None) -> str:
    if rect is None:
        return "none"
    return f"({rect.x},{rect.y},{rect.width},{rect.height})"


def _identity_text(value: object | None) -> str:
    if value is None:
        return "none"
    backend = getattr(value, "backend", "unknown")
    opaque_id = getattr(value, "opaque_id", "")
    return f"{backend}:{opaque_id}"


def _positive_finite(value: float, option: str, *, allow_zero: bool = False) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < 0
        or value == 0
        and not allow_zero
    ):
        qualifier = "non-negative" if allow_zero else "positive"
        raise typer.BadParameter(f"{option} must be finite and {qualifier}")


def _configure_stdout() -> None:
    """Keep exact target identities printable in the Windows terminal."""

    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")


if __name__ == "__main__":
    typer.run(main)
