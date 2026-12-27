# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Literal

import typer
from rich.console import Console
from rich.markup import escape as escape_markup
from rich.table import Table

from voice_muffin.core.config import DEFAULT_CONFIG_PATH, ContextConfig, load_config
from voice_muffin.devtools._ia2 import (
    Ia2SelectionTest,
    Ia2Snapshot,
    capture_ia2_snapshot,
    preload_ia2,
    run_ia2_selection_test,
)
from voice_muffin.devtools.inspect_uia import (
    UiaNodeDiagnostic,
    UiaTreeDiagnostic,
    capture_uia_tree,
)
from voice_muffin.platform.windows.uia import ComtypesLoader

CheckStatus = Literal["pass", "fail", "unknown"]


@dataclass(frozen=True)
class ProviderObservation:
    provider: str
    sample: int
    captured_at: str
    duration_ms: float
    window_id: str | None = None
    focus_id: str | None = None
    role: str | None = None
    name: str | None = None
    text: str | None = None
    text_length: int | None = None
    text_truncated: bool = False
    text_sha256: str | None = None
    caret_offset: int | None = None
    caret_context_before: str | None = None
    caret_context_after: str | None = None
    selection_count: int | None = None
    selection_ranges: tuple[tuple[int, int], ...] = ()
    selection_texts: tuple[str, ...] = ()
    query_found: bool | None = None
    text_capable: bool = False
    selection_observable: bool = False
    selection_control_hint: bool = False
    transient: bool | None = None
    stale: bool | None = None
    timed_out: bool = False
    source_index: int | None = None
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class SuitabilityCheck:
    name: str
    status: CheckStatus
    weight: int
    detail: str


@dataclass(frozen=True)
class ProviderRating:
    provider: str
    score: int
    grade: str
    direct_selection: str
    checks: tuple[SuitabilityCheck, ...]


@dataclass(frozen=True)
class AccessibilityComparisonReport:
    captured_at: str
    query: str | None
    sample_count: int
    interval_seconds: float
    uia: tuple[ProviderObservation, ...]
    ia2: tuple[ProviderObservation, ...]
    ratings: tuple[ProviderRating, ...]
    recommendation: str
    uia_snapshots: tuple[UiaTreeDiagnostic, ...] = ()
    ia2_snapshots: tuple[Ia2Snapshot, ...] = ()
    selection_test: Ia2SelectionTest | None = None
    errors: tuple[str, ...] = ()


UiaCapture = Callable[..., UiaTreeDiagnostic]
Ia2Capture = Callable[..., Ia2Snapshot]
SelectionTester = Callable[..., Ia2SelectionTest]


def main(
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="TOML config path."),
    delay: float = typer.Option(
        0.0,
        "--delay",
        min=0.0,
        help="Seconds to wait before sampling so the target app can be focused.",
    ),
    samples: int = typer.Option(
        4,
        "--samples",
        min=1,
        max=30,
        help="Number of read-only UIA/IA2 observation pairs.",
    ),
    interval: float = typer.Option(
        0.25,
        "--interval",
        min=0.0,
        max=30.0,
        help="Seconds between observation pairs.",
    ),
    find: str | None = typer.Option(
        None,
        "--find",
        help="Phrase whose visibility and IA2 offsets should be rated.",
    ),
    text_chars: int = typer.Option(
        10000,
        "--text-chars",
        min=1,
        max=200000,
        help="Maximum text units requested from either provider per node.",
    ),
    ia2_max_nodes: int = typer.Option(
        600,
        "--ia2-max-nodes",
        min=1,
        max=5000,
        help="Maximum IA2 nodes visited across the foreground window tree.",
    ),
    timeout: float = typer.Option(
        4.0,
        "--timeout",
        min=0.1,
        max=30.0,
        help="Deadline for each provider observation.",
    ),
    test_selection: bool = typer.Option(
        False,
        "--test-selection",
        help="Opt in to reversible IA2 selection round-trips for --find.",
    ),
    selection_occurrences: int = typer.Option(
        3,
        "--selection-occurrences",
        min=1,
        max=10,
        help="Maximum phrase occurrences tested sequentially.",
    ),
    selection_settle: float = typer.Option(
        0.15,
        "--selection-settle",
        min=0.0,
        max=2.0,
        help="Seconds allowed for provider state to settle after each selection.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON."),
    html_output: Path | None = typer.Option(
        None,
        "--html",
        help="Write a self-contained comparison and timeline visualization.",
    ),
) -> None:
    if test_selection and not find:
        raise typer.BadParameter("--test-selection requires a non-empty --find phrase")

    config = load_config(config_path).context
    preload_ia2()
    ComtypesLoader().preload()
    if delay:
        time.sleep(delay)
    report = capture_accessibility_comparison(
        config,
        query=find,
        samples=samples,
        interval_seconds=interval,
        text_chars=text_chars,
        ia2_max_nodes=ia2_max_nodes,
        timeout_seconds=timeout,
        test_selection=test_selection,
        selection_occurrences=selection_occurrences,
        selection_settle_seconds=selection_settle,
    )
    if html_output is not None:
        html_output.parent.mkdir(parents=True, exist_ok=True)
        html_output.write_text(_render_html(report), encoding="utf-8", newline="\n")
    if json_output:
        typer.echo(json.dumps(asdict(report), indent=2, ensure_ascii=True))
    else:
        _render_console(Console(), report, html_output=html_output)


def capture_accessibility_comparison(
    config: ContextConfig,
    *,
    query: str | None = None,
    samples: int = 4,
    interval_seconds: float = 0.25,
    text_chars: int = 10000,
    ia2_max_nodes: int = 600,
    timeout_seconds: float = 4.0,
    test_selection: bool = False,
    selection_occurrences: int = 3,
    selection_settle_seconds: float = 0.15,
    ia2_capture: Ia2Capture = capture_ia2_snapshot,
    uia_capture: UiaCapture = capture_uia_tree,
    selection_tester: SelectionTester = run_ia2_selection_test,
    sleep: Callable[[float], None] = time.sleep,
) -> AccessibilityComparisonReport:
    if samples < 1:
        raise ValueError("samples must be positive")
    if interval_seconds < 0:
        raise ValueError("interval_seconds must be non-negative")
    if ia2_max_nodes < 1:
        raise ValueError("ia2_max_nodes must be positive")
    if test_selection and not query:
        raise ValueError("test_selection requires a query")

    captured_at = datetime.now(UTC).isoformat()
    ia2_snapshots: list[Ia2Snapshot] = []
    uia_snapshots: list[UiaTreeDiagnostic] = []
    for sample in range(samples):
        ia2_snapshots.append(
            ia2_capture(
                query=query,
                text_chars=text_chars,
                max_scan_nodes=ia2_max_nodes,
                timeout_seconds=timeout_seconds,
            )
        )
        uia_snapshots.append(
            uia_capture(
                config,
                query=query,
                root_ancestor=0,
                max_ancestors=12,
                max_depth=0,
                max_nodes=1,
                text_chars=text_chars,
                timeout_seconds=timeout_seconds,
            )
        )
        if sample + 1 < samples and interval_seconds:
            sleep(interval_seconds)

    selection_test = (
        selection_tester(
            query or "",
            text_chars=text_chars,
            max_occurrences=selection_occurrences,
            settle_seconds=selection_settle_seconds,
            timeout_seconds=max(10.0, timeout_seconds * 2),
        )
        if test_selection
        else None
    )
    ia2_observations = tuple(
        _observe_ia2(snapshot, index + 1)
        for index, snapshot in enumerate(ia2_snapshots)
    )
    uia_observations = tuple(
        _observe_uia(snapshot, index + 1)
        for index, snapshot in enumerate(uia_snapshots)
    )
    ratings = (
        rate_provider("UIA", uia_observations, query=query),
        rate_provider(
            "IA2",
            ia2_observations,
            query=query,
            selection_test=selection_test,
        ),
    )
    errors: list[str] = []
    if selection_test is not None and not selection_test.restored:
        errors.append("selection_test_restore_not_verified")
    return AccessibilityComparisonReport(
        captured_at=captured_at,
        query=query,
        sample_count=samples,
        interval_seconds=interval_seconds,
        uia=uia_observations,
        ia2=ia2_observations,
        ratings=ratings,
        recommendation=_recommend(ratings, query=query),
        uia_snapshots=tuple(uia_snapshots),
        ia2_snapshots=tuple(ia2_snapshots),
        selection_test=selection_test,
        errors=tuple(errors),
    )


def _observe_ia2(snapshot: Ia2Snapshot, sample: int) -> ProviderObservation:
    node = snapshot.best_node
    if node is None:
        errors = list(snapshot.errors)
        for path_node in snapshot.focus_path:
            errors.extend(path_node.errors)
        return ProviderObservation(
            provider="IA2",
            sample=sample,
            captured_at=snapshot.captured_at,
            duration_ms=snapshot.capture_duration_ms,
            window_id=_window_id(snapshot.hwnd, snapshot.process_id),
            timed_out=snapshot.timed_out,
            errors=tuple(dict.fromkeys(errors)),
        )

    text = node.text
    errors = [*snapshot.errors, *node.errors]
    if text is not None:
        errors.extend(text.errors)
    role_parts: list[str] = []
    if node.ia2_role is not None:
        role_parts.append(f"IA2 {node.ia2_role}")
    if node.msaa_role_name or node.msaa_role is not None:
        role_parts.append(
            f"MSAA {node.msaa_role_name or node.msaa_role} ({node.msaa_role})"
        )
    caret_offset = node.caret_via_container
    if (
        caret_offset is None
        and text is not None
        and text.caret_offset is not None
        and "focused" in node.msaa_states
    ):
        caret_offset = text.caret_offset
    context_before, context_after = _caret_context(
        text.text if text is not None else None,
        caret_offset,
    )
    return ProviderObservation(
        provider="IA2",
        sample=sample,
        captured_at=snapshot.captured_at,
        duration_ms=snapshot.capture_duration_ms,
        window_id=_window_id(snapshot.hwnd, snapshot.process_id),
        focus_id=node.stable_id,
        role="; ".join(role_parts) or None,
        name=node.name,
        text=text.text if text is not None else None,
        text_length=text.n_characters if text is not None else None,
        text_truncated=text.text_truncated if text is not None else False,
        text_sha256=text.text_sha256 if text is not None else None,
        caret_offset=caret_offset,
        caret_context_before=context_before,
        caret_context_after=context_after,
        selection_count=text.n_selections if text is not None else None,
        selection_ranges=(
            tuple((selection.start, selection.end) for selection in text.selections)
            if text is not None
            else ()
        ),
        selection_texts=(
            tuple(
                selection.text
                for selection in text.selections
                if selection.text is not None
            )
            if text is not None
            else ()
        ),
        query_found=(bool(text.query_ranges) if text is not None and snapshot.query else None),
        text_capable=text is not None,
        selection_observable=(
            text is not None
            and text.n_selections is not None
            and (caret_offset is not None or bool(text.selections))
        ),
        selection_control_hint=(
            text is not None
            and (
                "selectable_text" in node.ia2_states
                or "editable" in node.ia2_states
            )
        ),
        transient="transient" in node.ia2_states,
        stale=("stale" in node.ia2_states or "defunct" in node.ia2_states),
        timed_out=snapshot.timed_out,
        source_index=snapshot.best_text_node,
        errors=tuple(dict.fromkeys(errors)),
    )


def _observe_uia(snapshot: UiaTreeDiagnostic, sample: int) -> ProviderObservation:
    candidate = _best_uia_node(snapshot)
    if candidate is None:
        return ProviderObservation(
            provider="UIA",
            sample=sample,
            captured_at=snapshot.captured_at,
            duration_ms=snapshot.capture_duration_ms,
            timed_out=any("timeout" in error.casefold() for error in snapshot.errors),
            errors=snapshot.errors,
        )

    text = _uia_node_text(candidate)
    text_digest = (
        hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()
        if text is not None
        else None
    )
    has_text_pattern = "Text" in candidate.patterns or "Text2" in candidate.patterns
    runtime_id = (
        ".".join(str(value) for value in candidate.runtime_id)
        if candidate.runtime_id is not None
        else None
    )
    selection_texts = (
        (candidate.selection_text,) if candidate.selection_text is not None else ()
    )
    errors = tuple(dict.fromkeys((*snapshot.errors, *candidate.errors)))
    return ProviderObservation(
        provider="UIA",
        sample=sample,
        captured_at=snapshot.captured_at,
        duration_ms=snapshot.capture_duration_ms,
        window_id=_window_id(candidate.native_window_handle, candidate.process_id),
        focus_id=f"uia:{runtime_id}" if runtime_id else None,
        role=candidate.role,
        name=candidate.name,
        text=text,
        text_length=len(text) if text is not None else None,
        text_truncated=candidate.document_text_truncated,
        text_sha256=text_digest,
        caret_offset=None,
        selection_count=1 if candidate.selection_text is not None else None,
        selection_texts=selection_texts,
        query_found=(bool(snapshot.matches) if snapshot.query else None),
        text_capable=bool(
            has_text_pattern
            or "Value" in candidate.patterns
            or candidate.legacy_value is not None
        ),
        selection_observable=has_text_pattern and candidate.selection_text is not None,
        selection_control_hint=has_text_pattern,
        transient=None,
        stale=None,
        timed_out=any("timeout" in error.casefold() for error in errors),
        source_index=candidate.index,
        errors=errors,
    )


def _best_uia_node(snapshot: UiaTreeDiagnostic) -> UiaNodeDiagnostic | None:
    candidates: list[UiaNodeDiagnostic] = []
    seen: set[tuple[int, ...] | tuple[str, int]] = set()
    for fallback, node in enumerate((*snapshot.focus_path, *snapshot.subtree)):
        key: tuple[int, ...] | tuple[str, int]
        key = node.runtime_id if node.runtime_id is not None else ("fallback", fallback)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(node)
    if not candidates:
        return None

    def rank(node: UiaNodeDiagnostic) -> tuple[int, int, int, int, int]:
        text = _uia_node_text(node)
        return (
            int(node.matches_query),
            int("Text" in node.patterns or "Text2" in node.patterns),
            int(node.selection_text is not None),
            len(text or ""),
            int(node.is_focused),
        )

    return max(candidates, key=rank)


def _uia_node_text(node: UiaNodeDiagnostic) -> str | None:
    if node.document_text is not None:
        return node.document_text
    if node.value is not None:
        return node.value
    return node.legacy_value


def rate_provider(
    provider: str,
    observations: tuple[ProviderObservation, ...],
    *,
    query: str | None,
    selection_test: Ia2SelectionTest | None = None,
) -> ProviderRating:
    checks: list[SuitabilityCheck] = []
    acquired = bool(observations) and any(
        observation.window_id is not None
        and (observation.focus_id is not None or observation.name is not None)
        for observation in observations
    )
    checks.append(
        _check(
            "focus acquisition",
            acquired,
            15,
            "foreground and accessible focus were acquired"
            if acquired
            else "no usable accessible focus was acquired",
        )
    )

    text_capable = any(observation.text_capable for observation in observations)
    checks.append(
        _check(
            "text interface",
            text_capable,
            20,
            "a text-capable provider surface was exposed"
            if text_capable
            else "no text-capable provider surface was exposed",
        )
    )
    useful_text = any(
        observation.text is not None and (observation.text_length or 0) > 0
        for observation in observations
    )
    maximum_text = max(
        (observation.text_length or 0 for observation in observations),
        default=0,
    )
    checks.append(
        _check(
            "readable text",
            useful_text,
            20,
            f"maximum reported text length was {maximum_text}",
        )
    )

    if query:
        query_visible = any(observation.query_found is True for observation in observations)
        checks.append(
            _check(
                "target visibility",
                query_visible,
                25,
                f"{query!r} was found in provider text"
                if query_visible
                else f"{query!r} was not found in bounded provider text",
            )
        )
    else:
        query_visible = False
        checks.append(
            SuitabilityCheck(
                name="target visibility",
                status="unknown",
                weight=25,
                detail="not tested; supply --find",
            )
        )

    selection_readable = any(
        observation.selection_observable for observation in observations
    )
    checks.append(
        _check(
            "selection observation",
            selection_readable,
            10,
            "caret/selection state was readable"
            if selection_readable
            else "caret/selection state was not readable",
        )
    )

    if len(observations) >= 2:
        focus_ids = [
            observation.focus_id
            for observation in observations
            if observation.focus_id is not None
        ]
        window_ids = [
            observation.window_id
            for observation in observations
            if observation.window_id is not None
        ]
        stable_identity = (
            len(focus_ids) == len(observations)
            and len(window_ids) == len(observations)
            and len(set(focus_ids)) == 1
            and len(set(window_ids)) == 1
        )
        checks.append(
            _check(
                "identity stability",
                stable_identity,
                10,
                f"{len(set(focus_ids))} focus IDs and {len(set(window_ids))} windows "
                f"across {len(observations)} samples",
            )
        )
        hashes = [
            observation.text_sha256
            for observation in observations
            if observation.text_sha256 is not None
        ]
        if len(hashes) == len(observations):
            checks.append(
                _check(
                    "text stability",
                    len(set(hashes)) == 1,
                    5,
                    f"{len(set(hashes))} text hashes across {len(hashes)} samples",
                )
            )
        else:
            checks.append(
                SuitabilityCheck(
                    name="text stability",
                    status="unknown",
                    weight=5,
                    detail="not every sample yielded text",
                )
            )
    else:
        checks.extend(
            (
                SuitabilityCheck(
                    "identity stability",
                    "unknown",
                    10,
                    "requires at least two samples",
                ),
                SuitabilityCheck(
                    "text stability",
                    "unknown",
                    5,
                    "requires at least two samples",
                ),
            )
        )

    if provider.casefold() == "ia2":
        no_stale = bool(observations) and not any(
            observation.stale is True for observation in observations
        )
        checks.append(
            _check(
                "live object state",
                no_stale,
                5,
                "no stale/defunct IA2 state was observed"
                if no_stale
                else "stale or defunct IA2 state was observed",
            )
        )
    else:
        checks.append(
            SuitabilityCheck(
                "live object state",
                "unknown",
                5,
                "UIA has no directly equivalent state in this probe",
            )
        )

    within_deadline = bool(observations) and not any(
        observation.timed_out for observation in observations
    )
    checks.append(
        _check(
            "bounded response",
            within_deadline,
            5,
            "all samples completed within their deadline"
            if within_deadline
            else "one or more samples timed out",
        )
    )

    direct_selection = "unavailable"
    if selection_test is not None:
        attempts_verified = bool(selection_test.attempts) and all(
            attempt.set_succeeded
            and attempt.observed_start == attempt.requested_start
            and attempt.observed_end == attempt.requested_end
            and attempt.same_accessible is not False
            for attempt in selection_test.attempts
        )
        selection_verified = attempts_verified and selection_test.restored
        checks.append(
            _check(
                "selection round-trip",
                selection_verified,
                20,
                f"{len(selection_test.attempts)} attempts; "
                f"restore_verified={selection_test.restored}",
            )
        )
        direct_selection = "verified" if selection_verified else "failed"
    else:
        hinted = any(
            observation.selection_control_hint for observation in observations
        )
        checks.append(
            SuitabilityCheck(
                "selection round-trip",
                "unknown",
                20,
                "provider advertises a plausible selection surface; mutation not tested"
                if hinted
                else "mutation not tested and no selection-control hint was observed",
            )
        )
        direct_selection = "untested" if hinted else "unavailable"

    applicable = [check for check in checks if check.status != "unknown"]
    denominator = sum(check.weight for check in applicable)
    numerator = sum(check.weight for check in applicable if check.status == "pass")
    score = round(100 * numerator / denominator) if denominator else 0
    if not text_capable:
        score = min(score, 35)
    if query and not query_visible:
        score = min(score, 54)
    if selection_test is not None and direct_selection == "failed":
        score = min(score, 49)
    grade = (
        "strong"
        if score >= 85
        else "promising"
        if score >= 65
        else "limited"
        if score >= 40
        else "unsuitable"
    )
    return ProviderRating(
        provider=provider,
        score=score,
        grade=grade,
        direct_selection=direct_selection,
        checks=tuple(checks),
    )


def _check(
    name: str,
    passed: bool,
    weight: int,
    detail: str,
) -> SuitabilityCheck:
    return SuitabilityCheck(
        name=name,
        status="pass" if passed else "fail",
        weight=weight,
        detail=detail,
    )


def _recommend(
    ratings: tuple[ProviderRating, ...],
    *,
    query: str | None,
) -> str:
    ordered = sorted(ratings, key=lambda rating: rating.score, reverse=True)
    if not ordered or ordered[0].score < 40:
        return "Neither provider currently exposes enough evidence for semantic context."
    if len(ordered) > 1 and ordered[0].score - ordered[1].score < 7:
        suffix = f" for {query!r}" if query else ""
        return f"UIA and IA2 are effectively tied{suffix}; retain both as candidates."
    winner = ordered[0]
    suffix = f" for {query!r}" if query else ""
    return (
        f"Prefer {winner.provider}{suffix} based on the observed text, selection, "
        f"stability, and deadline evidence ({winner.score}/100, {winner.grade})."
    )


def _window_id(hwnd: int | None, process_id: int | None) -> str | None:
    if hwnd is None and process_id is None:
        return None
    return f"hwnd={hwnd or '?'};pid={process_id or '?'}"


def _render_console(
    console: Console,
    report: AccessibilityComparisonReport,
    *,
    html_output: Path | None,
) -> None:
    console.print("[bold]Accessibility provider diagnostic[/bold]")
    console.print(_console_safe(console, report.recommendation))
    if report.query:
        console.print(f"Query: [cyan]{escape_markup(_console_safe(console, report.query))}[/cyan]")

    ratings = Table(title="Suitability ratings")
    ratings.add_column("Provider")
    ratings.add_column("Score", justify="right")
    ratings.add_column("Grade")
    ratings.add_column("Direct selection")
    for rating in report.ratings:
        ratings.add_row(
            rating.provider,
            str(rating.score),
            rating.grade,
            rating.direct_selection,
        )
    console.print(ratings)

    timeline = Table(title="Observation timeline", show_lines=True)
    timeline.add_column("Sample", justify="right", no_wrap=True)
    timeline.add_column("Provider", no_wrap=True)
    timeline.add_column("Focus / identity")
    timeline.add_column("Text")
    timeline.add_column("Caret / selection")
    timeline.add_column("ms", justify="right")
    for sample in range(1, report.sample_count + 1):
        for observations in (report.uia, report.ia2):
            if sample > len(observations):
                continue
            observation = observations[sample - 1]
            identity = "\n".join(
                part
                for part in (
                    observation.role,
                    observation.name,
                    observation.focus_id,
                )
                if part
            ) or "(unavailable)"
            text_summary = _preview(observation.text)
            if observation.query_found is not None:
                text_summary += f"\nquery_found={observation.query_found}"
            selection = (
                f"caret={observation.caret_offset}; "
                f"ranges={observation.selection_ranges or observation.selection_count}"
            )
            if observation.caret_context_before is not None:
                selection += (
                    "\ncontext="
                    f"{_preview(observation.caret_context_before, 45)}|"
                    f"{_preview(observation.caret_context_after, 45)}"
                )
            if observation.selection_texts:
                selection += f"\n{_preview(' | '.join(observation.selection_texts), 90)}"
            if observation.errors:
                selection += f"\nerrors={len(observation.errors)}"
            timeline.add_row(
                str(sample),
                observation.provider,
                _console_safe(console, identity),
                _console_safe(console, text_summary),
                _console_safe(console, selection),
                f"{observation.duration_ms:.1f}",
            )
    console.print(timeline)

    for rating in report.ratings:
        checks = Table(title=f"{rating.provider} evidence")
        checks.add_column("Check")
        checks.add_column("Status")
        checks.add_column("Evidence")
        for check in rating.checks:
            checks.add_row(
                check.name,
                check.status,
                _console_safe(console, check.detail),
            )
        console.print(checks)

    if report.selection_test is not None:
        selection_test = report.selection_test
        table = Table(title="Opt-in IA2 selection round-trip", show_lines=True)
        table.add_column("Occurrence")
        table.add_column("Requested")
        table.add_column("Observed")
        table.add_column("Same object")
        table.add_column("Result")
        for attempt in selection_test.attempts:
            table.add_row(
                str(attempt.occurrence),
                f"{attempt.requested_start}:{attempt.requested_end}",
                f"{attempt.observed_start}:{attempt.observed_end}",
                str(attempt.same_accessible),
                "pass" if attempt.set_succeeded and not attempt.errors else "fail",
            )
        console.print(table)
        console.print(
            f"Restore verified: [bold]{selection_test.restored}[/bold]; "
            f"errors={len(selection_test.errors)}"
        )
    if report.errors:
        console.print(
            "[red]Report errors:[/red] "
            + _console_safe(console, "; ".join(report.errors))
        )
    if html_output is not None:
        console.print(f"HTML report: {html_output}")
    console.print(
        "[dim]Diagnostic output may contain on-screen text. "
        "The selection test is never run unless --test-selection is supplied.[/dim]"
    )


def _render_html(report: AccessibilityComparisonReport) -> str:
    rating_cards = "".join(
        f"""
        <section class="rating {escape(rating.grade)}">
          <h2>{escape(rating.provider)}</h2>
          <div class="score">{rating.score}<small>/100</small></div>
          <p>{escape(rating.grade)} · direct selection: {escape(rating.direct_selection)}</p>
        </section>
        """
        for rating in report.ratings
    )
    check_rows = "".join(
        f"<tr><td>{escape(rating.provider)}</td><td>{escape(check.name)}</td>"
        f"<td><span class=\"status {escape(check.status)}\">{escape(check.status)}</span></td>"
        f"<td>{escape(check.detail)}</td></tr>"
        for rating in report.ratings
        for check in rating.checks
    )
    timeline_rows: list[str] = []
    for sample in range(1, report.sample_count + 1):
        uia = report.uia[sample - 1]
        ia2 = report.ia2[sample - 1]
        timeline_rows.append(
            f"<tr><th>{sample}</th>{_observation_html(uia)}{_observation_html(ia2)}</tr>"
        )

    ia2_paths = "".join(
        _ia2_path_html(index + 1, snapshot)
        for index, snapshot in enumerate(report.ia2_snapshots)
    )
    selection = _selection_test_html(report.selection_test)
    report_errors = "".join(f"<li>{escape(error)}</li>" for error in report.errors)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Voice Muffin accessibility provider diagnostic</title>
<style>
:root {{ color-scheme: light dark; font-family: system-ui, sans-serif; }}
body {{ max-width: 1380px; margin: 2rem auto; padding: 0 1rem 5rem; }}
.ratings {{ display: grid; grid-template-columns: repeat(auto-fit,minmax(230px,1fr)); gap: 1rem; }}
.rating {{ border: 1px solid #8886; border-radius: .8rem; padding: 1rem; }}
.score {{ font-size: 3rem; font-weight: 750; line-height: 1; }} .score small {{ font-size: 1rem; }}
.strong {{ border-color: #269267; }} .promising {{ border-color: #5587df; }}
.limited {{ border-color: #c28a23; }} .unsuitable {{ border-color: #c94d4d; }}
table {{ border-collapse: collapse; margin: .8rem 0 1.5rem; width: 100%; }}
th,td {{ border: 1px solid #8885; padding: .45rem; text-align: left; vertical-align: top; }}
.timeline td {{ width: 46%; }} .provider {{ font-weight: 700; margin-bottom: .35rem; }}
.status {{ border-radius: 999px; color: white; padding: .1rem .45rem; }}
.pass {{ background: #23784f; }} .fail {{ background: #a73838; }} .unknown {{ background: #666; }}
pre {{ margin: .25rem 0; max-height: 18rem; overflow: auto; white-space: pre-wrap; word-break: break-word; }}
code {{ white-space: pre-wrap; }} details {{ border: 1px solid #8885; border-radius: .5rem; margin: .5rem 0; padding: .5rem; }}
.match {{ background: #ffca2830; }} .warning {{ border-left: .35rem solid #c28a23; padding-left: .8rem; }}
</style>
</head>
<body>
<h1>Accessibility provider diagnostic</h1>
<p>{escape(report.recommendation)}</p>
<p>Captured {escape(report.captured_at)} · samples {report.sample_count} · interval {report.interval_seconds:.3f}s · query <code>{escape(report.query or '(none)')}</code></p>
<div class="ratings">{rating_cards}</div>
<h2>Scoring evidence</h2>
<table><thead><tr><th>Provider</th><th>Check</th><th>Status</th><th>Evidence</th></tr></thead><tbody>{check_rows}</tbody></table>
<h2>Observation timeline</h2>
<table class="timeline"><thead><tr><th>Sample</th><th>UIA</th><th>IA2</th></tr></thead><tbody>{''.join(timeline_rows)}</tbody></table>
{selection}
<h2>IA2 focus paths</h2>{ia2_paths or '<p>No IA2 paths captured.</p>'}
<h2>Report errors</h2><ul>{report_errors or '<li>None</li>'}</ul>
<p class="warning">This self-contained file can contain on-screen text and accessibility metadata. Treat it as sensitive diagnostic data.</p>
</body>
</html>
"""


def _observation_html(observation: ProviderObservation) -> str:
    selected = " | ".join(observation.selection_texts)
    errors = "".join(f"<li>{escape(error)}</li>" for error in observation.errors)
    return f"""<td>
<div class="provider">{escape(observation.provider)} · {observation.duration_ms:.1f} ms</div>
<div><b>window</b> <code>{escape(observation.window_id or '(none)')}</code></div>
<div><b>focus</b> <code>{escape(observation.focus_id or '(none)')}</code></div>
<div><b>role/name</b> {escape(observation.role or '(none)')} · {escape(observation.name or '(none)')}</div>
<div><b>text length</b> {observation.text_length} · truncated={observation.text_truncated} · query_found={observation.query_found}</div>
<pre>{escape(_preview(observation.text, 1200))}</pre>
<div><b>caret/selections</b> {observation.caret_offset} · {escape(str(observation.selection_ranges or observation.selection_count))}</div>
<div><b>caret context</b> <code>{escape(_preview(observation.caret_context_before, 500))}</code><mark>|</mark><code>{escape(_preview(observation.caret_context_after, 500))}</code></div>
<pre>{escape(_preview(selected, 500))}</pre>
<ul>{errors or '<li>No errors</li>'}</ul>
</td>"""


def _ia2_path_html(sample: int, snapshot: Ia2Snapshot) -> str:
    nodes = "".join(
        f"""<tr class="{'match' if node.text and node.text.query_ranges else ''}">
<td>{node.depth}</td><td><code>{escape(node.stable_id)}</code></td>
<td>{escape(node.msaa_role_name or str(node.msaa_role))}</td><td>{escape(node.name or '')}</td>
<td>{escape(', '.join(node.ia2_states))}</td>
<td>{node.text.n_characters if node.text else ''}</td>
<td>{node.caret_via_container if node.caret_via_container is not None else (node.text.caret_offset if node.text else '')}</td>
<td>{escape(str(tuple((item.start, item.end) for item in node.text.selections))) if node.text else ''}</td>
<td><pre>{escape(_preview(node.text.text if node.text else None, 500))}</pre></td>
</tr>"""
        for node in snapshot.focus_path
    )
    return f"""<details><summary>Sample {sample}: {escape(snapshot.window_title or '(untitled)')} · nodes={len(snapshot.focus_path)} · best={snapshot.best_text_node}</summary>
<table><thead><tr><th>Depth</th><th>Stable ID</th><th>Role</th><th>Name</th><th>IA2 states</th><th>Chars</th><th>Caret</th><th>Selections</th><th>Text</th></tr></thead><tbody>{nodes}</tbody></table>
</details>"""


def _selection_test_html(test: Ia2SelectionTest | None) -> str:
    if test is None:
        return "<h2>Selection round-trip</h2><p>Not run (read-only default).</p>"
    attempts = "".join(
        f"<tr><td>{attempt.occurrence}</td><td>{attempt.requested_start}:{attempt.requested_end}</td>"
        f"<td>{attempt.observed_start}:{attempt.observed_end}</td>"
        f"<td>{escape(attempt.observed_text or '')}</td><td>{attempt.same_accessible}</td>"
        f"<td>{attempt.set_succeeded and not attempt.errors}</td></tr>"
        for attempt in test.attempts
    )
    errors = "".join(f"<li>{escape(error)}</li>" for error in test.errors)
    return f"""<h2>Opt-in IA2 selection round-trip</h2>
<p>Original caret={test.original_caret}; original ranges={escape(str(tuple((item.start, item.end) for item in test.original_selections)))}; restore verified=<b>{test.restored}</b>.</p>
<table><thead><tr><th>#</th><th>Requested</th><th>Observed</th><th>Text</th><th>Same object</th><th>Set succeeded</th></tr></thead><tbody>{attempts}</tbody></table>
<ul>{errors or '<li>No errors</li>'}</ul>"""


def _preview(value: str | None, maximum: int = 180) -> str:
    if value is None:
        return "(unavailable)"
    normalized = value.replace("\r", "\\r").replace("\n", "\\n")
    if len(normalized) <= maximum:
        return normalized
    return normalized[:maximum] + "…"


def _caret_context(
    value: str | None,
    utf16_offset: int | None,
    maximum_each_side: int = 80,
) -> tuple[str | None, str | None]:
    if value is None or utf16_offset is None or utf16_offset < 0:
        return None, None
    python_offset = _python_index_for_utf16_offset(value, utf16_offset)
    if python_offset is None:
        return None, None
    return (
        value[max(0, python_offset - maximum_each_side) : python_offset],
        value[python_offset : python_offset + maximum_each_side],
    )


def _python_index_for_utf16_offset(value: str, utf16_offset: int) -> int | None:
    units = 0
    if utf16_offset == 0:
        return 0
    for index, character in enumerate(value, start=1):
        units += len(character.encode("utf-16-le", errors="surrogatepass")) // 2
        if units == utf16_offset:
            return index
        if units > utf16_offset:
            return None
    return len(value) if units == utf16_offset else None


def _console_safe(console: Console, value: str) -> str:
    encoding = getattr(console.file, "encoding", None)
    if not encoding:
        return value
    return value.encode(encoding, errors="backslashreplace").decode(encoding)


if __name__ == "__main__":
    typer.run(main)


__all__ = [
    "AccessibilityComparisonReport",
    "ProviderObservation",
    "ProviderRating",
    "SuitabilityCheck",
    "capture_accessibility_comparison",
    "main",
    "rate_provider",
]
