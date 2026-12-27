# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Display clickable correction fixtures without applying an edit."""

from __future__ import annotations

import ctypes
import math
import statistics
import sys
import time
from ctypes import wintypes
from dataclasses import replace
from pathlib import Path
from typing import Literal, cast

import typer

from voice_muffin.context.model import Rect
from voice_muffin.core.config import (
    DEFAULT_CONFIG_PATH,
    LEXICON_MAX_CHOICES_LIMIT,
    LexiconChooserConfig,
    load_config,
)
from voice_muffin.core.grid import GRID_ALPHABET
from voice_muffin.devtools.inspect_caret_anchor import render_caret_observation
from voice_muffin.platform.caret_geometry import (
    CaretAnchorObservation,
    create_caret_anchor_provider,
    explicit_caret_observation,
)
from voice_muffin.platform.correction_chooser import (
    CorrectionChooserAck,
    CorrectionChooserChoice,
    CorrectionChooserColumn,
    CorrectionChooserColumnView,
    CorrectionChooserDiagnostics,
    CorrectionChooserPicks,
    CorrectionChooserRenderer,
    CorrectionChooserRow,
    CorrectionChooserSnapshot,
    CorrectionSource,
    create_correction_chooser_renderer,
    numbered_labels,
)

FixtureName = Literal["basic", "wrapped", "overflow", "columns", "deep-column", "adjacent"]
FixtureSpec = tuple[str, tuple[int, int], CorrectionSource]


def main(
    config_path: Path = typer.Option(
        DEFAULT_CONFIG_PATH,
        "--config",
        help="TOML config path.",
    ),
    focus_delay: float = typer.Option(
        5.0,
        "--focus-delay",
        help="Seconds allowed for focusing the target before anchor capture.",
    ),
    fixture: str = typer.Option(
        "basic",
        "--fixture",
        help=(
            "Fixture name: basic, wrapped, overflow, columns (the M132D column view), "
            "deep-column (one word with eight stacked alternatives, M200), "
            "or adjacent (three contested words in a row)."
        ),
    ),
    timeout: float | None = typer.Option(
        None,
        "--timeout",
        help="Owner display lifetime in seconds.",
    ),
    max_choices: int | None = typer.Option(
        None,
        "--max-choices",
        help="In-memory chooser row limit (maximum 99).",
    ),
    anchor: str | None = typer.Option(
        None,
        "--anchor",
        help="Explicit physical x,y,width,height; bypasses focus delay and UIA.",
    ),
    benchmark: bool = typer.Option(
        False,
        "--benchmark",
        help="Run repeated real-renderer show and scroll samples.",
    ),
    iterations: int = typer.Option(
        100,
        "--iterations",
        help="Benchmark sample count.",
    ),
) -> None:
    _configure_stdout()
    selected_fixture = _fixture_name(fixture)
    _finite_delay(focus_delay, "--focus-delay", allow_zero=True)
    if timeout is not None:
        _finite_delay(timeout, "--timeout")
    if type(iterations) is not int or iterations <= 0:
        raise typer.BadParameter("--iterations must be a positive integer")
    if max_choices is not None and (
        type(max_choices) is not int
        or not 0 < max_choices <= LEXICON_MAX_CHOICES_LIMIT
    ):
        raise typer.BadParameter(
            f"--max-choices must be between 1 and {LEXICON_MAX_CHOICES_LIMIT}"
        )
    # Parse explicit geometry before starting any COM or native window resource.
    explicit = None if anchor is None else parse_explicit_anchor(anchor)
    config = load_config(config_path)
    # The list fixtures show the numbered list, whose limit is 99, whatever
    # view the configuration ships; only the column fixtures are the column view.
    column_view = COLUMN_FIXTURE_VIEWS.get(selected_fixture)
    chooser_config = replace(
        config.lexicon.chooser, column_view=column_view is not None,
    )
    if max_choices is not None:
        try:
            chooser_config = replace(chooser_config, max_choices=max_choices)
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
    owner_timeout = chooser_config.timeout_s if timeout is None else timeout
    assert owner_timeout is not None
    rows = fixture_rows(selected_fixture)
    if len(rows) > chooser_config.max_choices:
        raise typer.BadParameter(
            f"fixture {selected_fixture!r} has {len(rows)} rows but the effective "
            f"chooser limit is {chooser_config.max_choices}; use --max-choices"
        )

    provider = None
    renderer: CorrectionChooserRenderer | None = None
    observation: CaretAnchorObservation
    try:
        if explicit is not None:
            observation = explicit_caret_observation(explicit)
            render_caret_observation(observation, focus_delay_skipped=True)
        else:
            provider = create_caret_anchor_provider(
                config.context,
                live=sys.platform == "win32",
            )
            if focus_delay:
                time.sleep(focus_delay)
            observation = provider.observe()
            render_caret_observation(observation, focus_delay_skipped=False)
        if observation.status != "available" or observation.anchor is None:
            reason = (
                "target_changed"
                if observation.status == "target_changed"
                else "anchor_unavailable"
            )
            typer.echo(f"chooser_closed epoch=None reason={reason}")
            raise typer.Exit(1)

        snapshot = CorrectionChooserSnapshot(
            1, observation.anchor, rows,
            column_view=column_view,
        )
        _print_rows(snapshot)
        renderer = create_correction_chooser_renderer(
            chooser_config,
            live=sys.platform == "win32",
        )
        startup_started = time.monotonic()
        diagnostics = renderer.start()
        startup_ms = max(0.0, (time.monotonic() - startup_started) * 1000.0)
        if not diagnostics.available or not diagnostics.running:
            typer.echo(
                "chooser_closed epoch=None reason=renderer_unavailable "
                f"detail={diagnostics.last_error!r}"
            )
            raise typer.Exit(1)
        foreground_before = _foreground_window()
        if benchmark:
            _run_benchmark(
                renderer,
                snapshot,
                fixture=selected_fixture,
                iterations=iterations,
                startup_ms=startup_ms,
                anchor_ms=observation.elapsed_ms,
            )
            return
        ack = renderer.show(snapshot)
        if ack.status != "shown":
            typer.echo(
                f"chooser_closed epoch={snapshot.epoch} reason=show_{ack.status} "
                f"detail={ack.detail!r}"
            )
            raise typer.Exit(1)
        shown_diagnostics = renderer.diagnostics()
        _print_layouts(shown_diagnostics)
        _print_column_layout(shown_diagnostics)
        _print_shown(ack, chooser_config, shown_diagnostics)
        if snapshot.column_view is not None:
            _run_column_picks(renderer, snapshot, owner_timeout)
            return
        choice = _wait_for_choice(renderer, owner_timeout)
        if choice is None:
            renderer.hide()
            typer.echo(f"chooser_closed epoch={snapshot.epoch} reason=timeout")
            return
        foreground_after = _foreground_window()
        row = snapshot.rows[choice.choice_index]
        typer.echo(
            "chooser_choice "
            f"epoch={choice.epoch} label={choice.label} "
            f"choice_index={choice.choice_index} text={row.text!r} "
            f"foreground_unchanged={_same_optional_handle(foreground_before, foreground_after)}"
        )
        renderer.hide()
        typer.echo(f"chooser_closed epoch={snapshot.epoch} reason=chosen")
    except KeyboardInterrupt as error:
        if renderer is not None:
            renderer.hide()
        typer.echo("chooser_closed epoch=None reason=interrupted")
        raise typer.Exit(130) from error
    finally:
        if renderer is not None:
            renderer.stop(time.monotonic() + 1.0)
        if provider is not None:
            provider.stop(time.monotonic() + 1.0)


def parse_explicit_anchor(value: str) -> Rect:
    if not isinstance(value, str):
        raise typer.BadParameter("--anchor must be x,y,width,height")
    parts = value.split(",")
    if len(parts) != 4:
        raise typer.BadParameter("--anchor must contain exactly four comma-separated integers")
    try:
        x, y, width, height = (int(part, 10) for part in parts)
    except ValueError as error:
        raise typer.BadParameter("--anchor values must be base-10 integers") from error
    if width <= 0 or height <= 0:
        raise typer.BadParameter("--anchor width and height must be positive")
    native_min, native_max = -(2**31), 2**31 - 1
    if any(not native_min <= item <= native_max for item in (x, y, width, height)):
        raise typer.BadParameter("--anchor values must fit signed native coordinates")
    if x + width > native_max or y + height > native_max:
        raise typer.BadParameter("--anchor right/bottom edge exceeds native coordinates")
    return Rect(x, y, width, height)


# Two plain columns and a merged one ("their too", bridged by a phrase row);
# each row's text is its whole column after that one edit.
COLUMN_FIXTURE_TEXT = "I want to right a letter to the principle about their too"
COLUMN_FIXTURE_VIEW = CorrectionChooserColumnView(COLUMN_FIXTURE_TEXT, (
    CorrectionChooserColumn((10, 15), (0, 1)),
    CorrectionChooserColumn((32, 41), (2,)),
    CorrectionChooserColumn((48, 57), (3, 4, 5)),
))
_COLUMN_FIXTURE_SPECS: tuple[FixtureSpec, ...] = (
    ("write", (0, 5), "homophone"),
    ("rite", (0, 4), "homophone"),
    ("principal", (0, 9), "homophone"),
    ("thereto", (0, 7), "vocabulary"),
    ("there too", (0, 5), "homophone"),
    ("their to", (6, 8), "homophone"),
)
# A narrow target (M200): one selected word and the deepest stack the shipped
# narrow_column_max_choices allows, a homophone first and sound-alikes after it.
DEEP_COLUMN_FIXTURE_TEXT = "beach"
DEEP_COLUMN_FIXTURE_VIEW = CorrectionChooserColumnView(DEEP_COLUMN_FIXTURE_TEXT, (
    CorrectionChooserColumn((0, 5), tuple(range(8))),
))
_DEEP_COLUMN_FIXTURE_SPECS: tuple[FixtureSpec, ...] = (
    ("beech", (0, 5), "homophone"),
    ("peach", (0, 5), "sound-alike"),
    ("pitch", (0, 5), "sound-alike"),
    ("beaches", (0, 7), "sound-alike"),
    ("breach", (0, 6), "sound-alike"),
    ("bleach", (0, 6), "sound-alike"),
    ("speech", (0, 6), "sound-alike"),
    ("preach", (0, 6), "sound-alike"),
)
# Three contested words in a row, whose neighbouring columns share their rules.
ADJACENT_FIXTURE_TEXT = "Please right hear by the door"
ADJACENT_FIXTURE_VIEW = CorrectionChooserColumnView(ADJACENT_FIXTURE_TEXT, (
    CorrectionChooserColumn((7, 12), (0, 1)),
    CorrectionChooserColumn((13, 17), (2,)),
    CorrectionChooserColumn((18, 20), (3, 4)),
))
_ADJACENT_FIXTURE_SPECS: tuple[FixtureSpec, ...] = (
    ("write", (0, 5), "homophone"),
    ("rite", (0, 4), "homophone"),
    ("here", (0, 4), "homophone"),
    ("buy", (0, 3), "homophone"),
    ("bye", (0, 3), "homophone"),
)
COLUMN_FIXTURE_VIEWS: dict[str, CorrectionChooserColumnView] = {
    "columns": COLUMN_FIXTURE_VIEW, "deep-column": DEEP_COLUMN_FIXTURE_VIEW,
    "adjacent": ADJACENT_FIXTURE_VIEW,
}
_COLUMN_FIXTURE_ROWS: dict[str, tuple[FixtureSpec, ...]] = {
    "columns": _COLUMN_FIXTURE_SPECS, "deep-column": _DEEP_COLUMN_FIXTURE_SPECS,
    "adjacent": _ADJACENT_FIXTURE_SPECS,
}


def fixture_rows(name: FixtureName) -> tuple[CorrectionChooserRow, ...]:
    specs: tuple[FixtureSpec, ...]
    if name in COLUMN_FIXTURE_VIEWS:
        column_specs = _COLUMN_FIXTURE_ROWS[name]
        return tuple(
            CorrectionChooserRow(index, GRID_ALPHABET[index], text, span, source)
            for index, (text, span, source) in enumerate(column_specs)
        )
    if name == "basic":
        specs = (
            ("Right to the principle.", (0, 5), "homophone"),
            ("Write to the principal.", (13, 22), "homophone"),
            ("Write to the principle.", (0, 5), "undo"),
        )
    elif name == "wrapped":
        specs = tuple(
            (
                (
                    f"Wrapped correction {index + 1} keeps the full resulting sentence visible "
                    "while exercising grapheme-safe line measurement near the active caret."
                ),
                (8, 18),
                cast(
                    CorrectionSource,
                    ("vocabulary", "learned", "homophone", "spelling", "sound-alike")[index % 5],
                ),
            )
            for index in range(9)
        )
    else:
        special: tuple[FixtureSpec, ...] = (
            ("café remains readable in this deterministic correction row.", (0, 4), "vocabulary"),
            ("cafe\u0301 remains decomposed and whole while wrapping.", (0, 5), "learned"),
            ("The monochrome fallback face should render 😀 without changing text.", (43, 44), "homophone"),
            ("A deletion marker is visible at this boundary.", (2, 2), "undo"),
            ("The emoji modifier cluster 👍🏽 remains one grapheme.", (27, 29), "vocabulary"),
            ("The regional-indicator flag 🇨🇦 remains one grapheme.", (28, 30), "learned"),
            ("The ZWJ sequence 👩‍💻 remains one grapheme while wrapping.", (17, 20), "homophone"),
        )
        generated: tuple[FixtureSpec, ...] = tuple(
            (
                (
                    f"Deterministic overflow correction row {index + 8:02d} retains its complete "
                    "sentence through scrolling and repeated native presentations."
                ),
                (35, 45),
                cast(
                    CorrectionSource,
                    ("undo", "vocabulary", "learned", "homophone", "spelling", "sound-alike")[index % 6],
                ),
            )
            for index in range(92)
        )
        specs = (*special, *generated)
    labels = numbered_labels(len(specs))
    return tuple(
        CorrectionChooserRow(index, labels[index], text, span, source)
        for index, (text, span, source) in enumerate(specs)
    )


def _run_benchmark(
    renderer: CorrectionChooserRenderer,
    snapshot: CorrectionChooserSnapshot,
    *,
    fixture: FixtureName,
    iterations: int,
    startup_ms: float,
    anchor_ms: float,
) -> None:
    scroll = getattr(renderer, "scroll", None)
    if not callable(scroll):
        typer.echo("chooser_closed epoch=None reason=benchmark_scroll_unavailable")
        raise typer.Exit(1)
    show_samples: list[float] = []
    scroll_samples: list[float] = []
    layout_samples: list[float] = []
    paint_samples: list[float] = []
    present_samples: list[float] = []
    latest = snapshot
    for index in range(iterations):
        suffix = f" [benchmark sample {index + 1}]"
        fresh_rows = tuple(replace(row, text=row.text + suffix) for row in snapshot.rows)
        latest = CorrectionChooserSnapshot(index + 1, snapshot.anchor, fresh_rows)
        ack = renderer.show(latest)
        if ack.status != "shown":
            typer.echo(
                f"chooser_closed epoch={latest.epoch} reason=benchmark_show_{ack.status}"
            )
            raise typer.Exit(1)
        show_samples.append(ack.elapsed_ms)
        layout_samples.append(ack.layout_ms)
        paint_samples.append(ack.paint_ms)
        present_samples.append(ack.present_ms)
    direction = 1
    attempts_without_motion = 0
    while len(scroll_samples) < iterations:
        diagnostics = renderer.diagnostics()
        popup = diagnostics.popup_rect
        step = max(1, (1 if popup is None else popup.height) // 2)
        scroll_ack = scroll(direction * step)
        if scroll_ack.status == "shown":
            scroll_samples.append(scroll_ack.elapsed_ms)
            attempts_without_motion = 0
            time.sleep(1 / 60)
            continue
        direction *= -1
        attempts_without_motion += 1
        if attempts_without_motion >= 2:
            renderer.hide()
            typer.echo(
                f"chooser_closed epoch={latest.epoch} "
                "reason=benchmark_insufficient_overflow"
            )
            raise typer.Exit(1)
    diagnostics = renderer.diagnostics()
    renderer.hide()
    typer.echo(f"chooser_closed epoch={latest.epoch} reason=benchmark_complete")
    show_p50, show_p95, show_max = _percentiles(show_samples)
    scroll_p50, scroll_p95, scroll_max = _percentiles(scroll_samples)
    layout_p50, layout_p95, layout_max = _percentiles(layout_samples)
    paint_p50, paint_p95, paint_max = _percentiles(paint_samples)
    present_p50, present_p95, present_max = _percentiles(present_samples)
    budget_passed = show_p95 <= 50.0 and scroll_p95 <= 16.7 and scroll_max <= 50.0
    popup = diagnostics.popup_rect
    typer.echo(
        "chooser_performance "
        f"fixture={fixture} show_samples={len(show_samples)} "
        f"scroll_samples={len(scroll_samples)} start_ms={startup_ms:.3f} "
        f"anchor_ms={anchor_ms:.3f} "
        f"show_p50_ms={show_p50:.3f} show_p95_ms={show_p95:.3f} "
        f"show_max_ms={show_max:.3f} scroll_p50_ms={scroll_p50:.3f} "
        f"scroll_p95_ms={scroll_p95:.3f} scroll_max_ms={scroll_max:.3f} "
        f"layout_p50_ms={layout_p50:.3f} layout_p95_ms={layout_p95:.3f} "
        f"layout_max_ms={layout_max:.3f} paint_p50_ms={paint_p50:.3f} "
        f"paint_p95_ms={paint_p95:.3f} paint_max_ms={paint_max:.3f} "
        f"present_p50_ms={present_p50:.3f} present_p95_ms={present_p95:.3f} "
        f"present_max_ms={present_max:.3f} "
        f"coalesced_scrolls={diagnostics.coalesced_scrolls} "
        f"viewport={_size_text(popup)} dpi={diagnostics.dpi or 0} "
        f"budget_passed={budget_passed}"
    )
    if not budget_passed:
        raise typer.Exit(1)


def _print_rows(snapshot: CorrectionChooserSnapshot) -> None:
    for row in snapshot.rows:
        typer.echo(
            "chooser_row "
            f"epoch={snapshot.epoch} choice_index={row.choice_index} label={row.label} "
            f"text={row.text!r} changed_span={row.changed_span} source={row.source}"
        )


def _print_layouts(diagnostics: CorrectionChooserDiagnostics) -> None:
    for layout in diagnostics.layouts:
        typer.echo(
            "chooser_text_layout "
            f"epoch={layout.epoch} choice_index={layout.choice_index} "
            f"text_stack={layout.text_stack} text={layout.text!r} "
            f"changed_span={layout.changed_span} display_span={layout.display_span} "
            f"line_spans={layout.line_spans} "
            f"grapheme_boundaries={layout.grapheme_boundaries} "
            f"deletion_marker_adjusted={layout.deletion_marker_adjusted} "
            f"native_errors={layout.native_errors}"
        )


def _print_shown(
    ack: CorrectionChooserAck,
    chooser_config: LexiconChooserConfig,
    diagnostics: CorrectionChooserDiagnostics,
) -> None:
    diagnostics_source = "lexicon.chooser"
    typer.echo(
        "chooser_shown "
        f"epoch={ack.rendered_epoch} popup_rect={_rect_text(ack.popup_rect)} "
        f"work_area={_rect_text(ack.work_area)} dpi={ack.dpi or 0} "
        f"placement={ack.placement or 'unknown'} "
        f"font_size_px={chooser_config.font_size_px} "
        f"font_scale_multipliers={chooser_config.font_scale_multipliers} "
        f"selected_multiplier={diagnostics.selected_multiplier} "
        f"effective_font_px={diagnostics.effective_font_px} "
        f"font_settings_source={diagnostics_source} "
        f"requested_prose_face={diagnostics.requested_prose_face!r} "
        f"resolved_prose_face={diagnostics.resolved_prose_face!r} "
        f"prose_font_fallback={diagnostics.prose_font_fallback} "
        f"prose_font_detail={diagnostics.prose_font_detail!r} "
        f"layout_ms={ack.layout_ms:.3f} paint_ms={ack.paint_ms:.3f} "
        f"present_ms={ack.present_ms:.3f}"
    )


def _wait_for_choice(
    renderer: CorrectionChooserRenderer,
    timeout_s: float,
) -> CorrectionChooserChoice | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        choices = renderer.drain_choices()
        if choices:
            return choices[0]
        time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))
    return None


def _run_column_picks(
    renderer: CorrectionChooserRenderer,
    snapshot: CorrectionChooserSnapshot,
    timeout_s: float,
) -> None:
    """Toggle picks locally on each click, as the session will, until Done or the timeout."""
    view = snapshot.column_view
    assert view is not None
    column_of = {index: number for number, column in enumerate(view.columns) for index in column.rows}
    picks: dict[int, int] = {}
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for choice in renderer.drain_choices():
            if choice.target == "done":
                renderer.hide()
                labels = ",".join(snapshot.rows[index].label for index in sorted(picks.values()))
                typer.echo(f"chooser_closed epoch={snapshot.epoch} reason=done picks={labels or '-'}")
                return
            column = column_of[choice.choice_index]
            # A repeated pick clears its column; another row replaces it (C99).
            if picks.get(column) == choice.choice_index:
                del picks[column]
            else:
                picks[column] = choice.choice_index
            ack = renderer.update(CorrectionChooserPicks(snapshot.epoch, tuple(sorted(picks.values()))))
            typer.echo(
                f"chooser_pick epoch={choice.epoch} label={choice.label} "
                f"choice_index={choice.choice_index} picks="
                f"{','.join(snapshot.rows[index].label for index in sorted(picks.values())) or '-'} "
                f"update={ack.status}"
            )
            _print_column_layout(renderer.diagnostics())
        time.sleep(0.01)
    renderer.hide()
    typer.echo(f"chooser_closed epoch={snapshot.epoch} reason=timeout")


def _print_column_layout(diagnostics: CorrectionChooserDiagnostics) -> None:
    evidence = diagnostics.column_layout
    if evidence is None:
        return
    layout = evidence.layout
    typer.echo(
        f"chooser_column_layout epoch={evidence.epoch} origin={evidence.origin} "
        f"scroll={evidence.scroll_position} content={layout.content_width}x{layout.content_height} "
        f"line_height={layout.line_height} picks={evidence.picks} done={_rect_text(evidence.done_rect)}"
    )
    for number, line in enumerate(layout.lines):
        typer.echo(
            f"chooser_column_line index={number} top={line.top} band_height={line.band_height} "
            f"text_top={line.text_top} text_height={line.text_height}"
        )
    for piece in layout.pieces:
        start, end = piece.span
        typer.echo(
            f"chooser_column_piece kind={piece.kind} span={piece.span} column={piece.column} "
            f"rect={_rect_text(piece.rect)} text={evidence.text[start:end]!r}"
        )
    for alternative in layout.alternatives:
        typer.echo(
            f"chooser_column_alternative choice_index={alternative.choice_index} "
            f"column={alternative.column} rect={_rect_text(alternative.rect)} "
            f"lines={alternative.lines} picked={alternative.choice_index in evidence.picks}"
        )


def _fixture_name(value: str) -> FixtureName:
    normalized = value.strip().casefold()
    if normalized not in {"basic", "wrapped", "overflow", "columns", "deep-column", "adjacent"}:
        raise typer.BadParameter(
            "--fixture must be basic, wrapped, overflow, columns, deep-column, or adjacent"
        )
    return cast(FixtureName, normalized)


def _finite_delay(value: float, option: str, *, allow_zero: bool = False) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < 0
        or value == 0
        and not allow_zero
    ):
        requirement = "non-negative" if allow_zero else "positive"
        raise typer.BadParameter(f"{option} must be finite and {requirement}")


def _foreground_window() -> int | None:
    if sys.platform != "win32":
        return None
    win_dll = getattr(ctypes, "WinDLL", None)
    if win_dll is None:
        return None
    try:
        user32 = win_dll("user32", use_last_error=True)
        user32.GetForegroundWindow.argtypes = ()
        user32.GetForegroundWindow.restype = wintypes.HWND
        value = user32.GetForegroundWindow()
        return int(getattr(value, "value", value) or 0) or None
    except (AttributeError, OSError, TypeError):
        return None


def _same_optional_handle(before: int | None, after: int | None) -> bool | None:
    return None if before is None or after is None else before == after


def _percentiles(values: list[float]) -> tuple[float, float, float]:
    ordered = sorted(values)
    p50 = statistics.median(ordered)
    p95 = ordered[max(0, math.ceil(len(ordered) * 0.95) - 1)]
    return p50, p95, ordered[-1]


def _rect_text(rect: Rect | None) -> str:
    if rect is None:
        return "none"
    return f"({rect.x},{rect.y},{rect.width},{rect.height})"


def _size_text(rect: Rect | None) -> str:
    if rect is None:
        return "none"
    return f"({rect.width},{rect.height})"


def _configure_stdout() -> None:
    """Keep exact Unicode fixture text printable in the Windows terminal."""

    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")


if __name__ == "__main__":
    typer.run(main)
