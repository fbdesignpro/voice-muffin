# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import argparse
import sys
from typing import Literal, TypeAlias, cast

from rich.console import Console

from voice_muffin.runtime.events import (
    PreviousDictationCommandResolved,
    UtteranceOutcome,
)
from voice_muffin.runtime.explanation import (
    ExplanationCollector,
    ExplanationEntry,
    ExplanationLayer,
    ExplanationLevel,
    UtteranceExplanation,
)

ExplanationView: TypeAlias = Literal["concise", "detailed", "json", "gui"]


def configure_gui_stdout() -> None:
    """Keep the GUI view's semantic symbols intact when Windows redirects stdout."""

    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")


def normalize_explanation_view(value: str) -> ExplanationView:
    normalized = value.strip().casefold()
    if normalized not in {"concise", "detailed", "json", "gui"}:
        raise ValueError(
            "explanation view must be concise, detailed, json, or gui"
        )
    return cast(ExplanationView, normalized)


def render_explanation(
    explanation: UtteranceExplanation,
    *,
    view: ExplanationView = "concise",
    layers: frozenset[ExplanationLayer] | None = None,
    levels: frozenset[ExplanationLevel] | None = None,
) -> str:
    if view == "concise":
        return explanation.render_concise(layers=layers)
    if view == "detailed":
        return explanation.render_detailed(
            layers=layers,
            levels=levels,
        )
    if view == "gui":
        return explanation.render_gui()
    return explanation.to_json(layers=layers, levels=levels)


def render_last_explanations(
    collector: ExplanationCollector,
    *,
    last: int = 1,
    view: ExplanationView = "concise",
    layers: frozenset[ExplanationLayer] | None = None,
    levels: frozenset[ExplanationLevel] | None = None,
) -> str:
    """Render the last N records retained by one running session."""

    return "\n\n".join(
        render_explanation(
            explanation,
            view=view,
            layers=layers,
            levels=levels,
        )
        for explanation in collector.last(last)
    )


def print_explanation(
    console: Console,
    explanation: UtteranceExplanation,
    *,
    view: ExplanationView = "concise",
    layers: frozenset[ExplanationLayer] | None = None,
    levels: frozenset[ExplanationLevel] | None = None,
) -> None:
    console.print(
        render_explanation(
            explanation,
            view=view,
            layers=layers,
            levels=levels,
        ),
        markup=False,
    )


def render_late_entry(
    entry: ExplanationEntry,
    *,
    view: Literal["concise", "detailed"] = "concise",
) -> str:
    fields = " ".join(f"{name}={value}" for name, value in entry.fields)
    base = (
        f"late: {entry.layer}/{entry.level} {entry.code} "
        f"outcome={entry.outcome}"
    )
    if entry.reason:
        base += f" reason={entry.reason}"
    if view == "detailed" and fields:
        base += f" {fields}"
    return base


def render_post_effect_dry_runs(
    *,
    view: ExplanationView = "concise",
) -> str:
    """Render harmless synthetic failures that are unsafe to provoke live."""

    collector = ExplanationCollector(retention_count=2)
    collector.start()
    for reason, stage in (
        ("effect_failed", "effect"),
        ("state_publication_failed", "publish"),
    ):
        utterance_id = f"dry-run-{reason}"
        collector.submit(
            PreviousDictationCommandResolved(
                utterance_id=utterance_id,
                program_id=f"program-{reason}",
                verb="quote",
                target_source="record",
                stage=stage,  # type: ignore[arg-type]
                reason_code=reason,  # type: ignore[arg-type]
                reason_classification="post_effect",
                resolved=False,
                diagnostic_expected_text="harmless sample",
            )
        )
        collector.submit(
            UtteranceOutcome(
                utterance_id=utterance_id,
                text="quote that",
                status="partial_failure",
                snapshot_id="dry-run-context",
                total_ops=1,
                executed_ops=1,
                terminal_stage=stage,  # type: ignore[arg-type]
                primary_failure_reason=reason,
            )
        )
    if not collector.flush(timeout=1):
        collector.shutdown(timeout=1)
        raise RuntimeError("post-effect dry-run explanations did not finish")
    rendered = render_last_explanations(
        collector,
        last=2,
        view=view,
    )
    collector.shutdown(timeout=1)
    return rendered


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render Voice Muffin utterance explanations.",
    )
    parser.add_argument(
        "--post-effect-dry-runs",
        action="store_true",
        help=(
            "render synthetic effect_failed and state_publication_failed "
            "explanations without touching an application"
        ),
    )
    parser.add_argument(
        "--view",
        choices=("concise", "detailed", "json", "gui"),
        default="concise",
    )
    args = parser.parse_args()
    if not args.post_effect_dry_runs:
        parser.error(
            "a running collector is process-local; use --post-effect-dry-runs "
            "or run_commands --explain"
        )
    view = normalize_explanation_view(args.view)
    if view == "gui":
        configure_gui_stdout()
    print(render_post_effect_dry_runs(view=view))


__all__ = [
    "ExplanationView",
    "configure_gui_stdout",
    "main",
    "normalize_explanation_view",
    "print_explanation",
    "render_explanation",
    "render_last_explanations",
    "render_late_entry",
    "render_post_effect_dry_runs",
]


if __name__ == "__main__":
    main()
