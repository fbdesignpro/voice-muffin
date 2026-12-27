# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import uuid4

import typer
from rich.console import Console
from rich.pretty import Pretty
from rich.table import Table

from voice_muffin.applications.catalog import load_default_application_catalog
from voice_muffin.applications.effective import ApplicationCatalog
from voice_muffin.applications.store import ApplicationStore
from voice_muffin.context.app_rules import AppContextRule, adjudicate_snapshot
from voice_muffin.context.builder import ContextBuilder
from voice_muffin.context.capture_service import CaptureService, MonotonicClock
from voice_muffin.context.generation import EnvironmentGenerationCounter
from voice_muffin.context.model import (
    ContextCaptureReceipt,
    ContextConsistency,
    ContextQuality,
    ContextSnapshot,
)
from voice_muffin.context.state_store import StateSnapshot, StateStore
from voice_muffin.core.config import (
    DEFAULT_CONFIG_PATH,
    ActionsConfig,
    ContextConfig,
    ContextStatusConfig,
    SensitiveDebugPolicy,
    load_config,
)
from voice_muffin.devtools.applications import format_application_matches
from voice_muffin.platform.base import (
    CaptureGroup,
    CaptureRequest,
    InvalidationSource,
    PlatformBackend,
    PlatformContextSnapshot,
)
from voice_muffin.platform.factory import create_platform_backend
from voice_muffin.runtime.context_status import (
    NO_CHAIN,
    ContextStatus,
    classify_context_status,
    what_works,
)
from voice_muffin.runtime.context_status_sampler import (
    CallableSamplerHost,
    ContextStatusSampler,
)
from voice_muffin.runtime.events import ContextStatusChanged


@dataclass(frozen=True)
class DiagnosticCapture:
    snapshot: ContextSnapshot
    source: str
    requested_groups: frozenset[CaptureGroup]
    obtained_groups: frozenset[CaptureGroup]
    foreground_consistent: bool
    barrier_wait_ms: float
    invalidation_status: str = "not_started"
    invalidation_running: bool = False
    invalidation_counts: tuple[tuple[str, int], ...] = ()
    raw_platform: PlatformContextSnapshot | None = None


class ContextInspector:
    """Bounded one-shot and repeated capture helper used by the CLI and tests."""

    def __init__(
        self,
        backend: PlatformBackend,
        config: ContextConfig,
        *,
        monotonic: MonotonicClock = time.monotonic,
        applications: ApplicationCatalog | None = None,
    ) -> None:
        self._backend = backend
        # Without a catalog of the caller's, the shipped entries as they are.
        self._applications = applications or ApplicationCatalog.from_builtin(
            load_default_application_catalog()
        )
        self._config = config
        self._monotonic = monotonic
        self._groups = _supported_groups(backend)
        self._backend_info = backend.info()
        self._generation = EnvironmentGenerationCounter()
        self._invalidation_source: InvalidationSource | None = None
        self._invalidation_status = "not_started"
        self._start_invalidation_source()
        self._state_store = StateStore(recent_actions_history=config.recent_actions_history)
        self._capture_service = CaptureService(
            backend,
            self._generation,
            max_capture_threads=config.max_capture_threads,
            monotonic=monotonic,
        )
        self._builder = ContextBuilder(
            self._capture_service,
            self._generation,
            self._state_store,
            self._groups,
            enabled=config.enabled,
            capture_timeout_ms=config.capture_timeout_ms,
            monotonic=monotonic,
            app_rules=self._app_rules,
        )

    def _app_rules(self) -> tuple[AppContextRule, ...]:
        return self._applications.rules

    @property
    def requested_groups(self) -> frozenset[CaptureGroup]:
        return self._groups

    def capture(self, *, raw: bool = False) -> DiagnosticCapture:
        if raw:
            return self._capture_raw()

        outcome = self._builder.capture_for_utterance(f"diagnostic-{uuid4().hex}")
        hook_status, hook_running, hook_counts = self._hook_snapshot()
        return DiagnosticCapture(
            snapshot=outcome.snapshot,
            source=outcome.source,
            requested_groups=outcome.requested_groups,
            obtained_groups=outcome.obtained_groups,
            foreground_consistent=outcome.foreground_consistent,
            barrier_wait_ms=outcome.wait_ms,
            invalidation_status=hook_status,
            invalidation_running=hook_running,
            invalidation_counts=hook_counts,
        )

    def close(self) -> None:
        self._capture_service.close()
        source = self._invalidation_source
        if source is not None:
            source.stop(self._monotonic() + 1.0)

    @property
    def invalidation_status(self) -> str:
        return self._invalidation_status

    def run_status_sampler(
        self,
        config: ContextStatusConfig,
        *,
        seconds: float,
        emit: Callable[[ContextStatusChanged], None],
        allow_unknown_editability: bool = True,
    ) -> ContextStatusSampler | None:
        """Run the real M123 sampler against this inspector for ``seconds``.

        Returns None (and emits nothing) when no invalidation source is
        running, because the sampler's settle cadence needs the native counts.
        """

        source = self._invalidation_source
        if source is None:
            return None
        sampler = ContextStatusSampler(
            self._capture_service,
            self._backend,
            self._generation,
            self._groups,
            config,
            host=CallableSamplerHost(emit),
            app_rules=self._app_rules,
            allow_unknown_editability=allow_unknown_editability,
            monotonic=self._monotonic,
        )
        sampler.start(source)
        try:
            deadline = self._monotonic() + seconds
            while self._monotonic() < deadline:
                time.sleep(min(0.1, max(0.0, deadline - self._monotonic())))
        finally:
            sampler.stop(self._monotonic() + 2.0)
        return sampler

    def _start_invalidation_source(self) -> None:
        if not self._config.enabled or not self._config.speculative:
            self._invalidation_status = "disabled_by_config"
            return
        try:
            if not self._backend_info.supports_invalidation_hooks:
                self._invalidation_status = "unsupported"
                return
            source = self._backend.start_invalidation_source()
        except Exception as error:
            self._invalidation_status = f"start_exception:{type(error).__name__}"
            return
        if source is None:
            self._invalidation_status = _backend_hook_status(self._backend)
            return
        try:
            if not source.is_running():
                self._invalidation_status = "source_not_running"
                source.stop(self._monotonic() + 1.0)
                return
            self._generation.attach(source)
        except Exception as error:
            self._invalidation_status = f"attach_failed:{type(error).__name__}"
            source.stop(self._monotonic() + 1.0)
            return
        self._invalidation_source = source
        self._invalidation_status = str(getattr(source, "startup_status", "ready"))

    def _hook_snapshot(self) -> tuple[str, bool, tuple[tuple[str, int], ...]]:
        source = self._invalidation_source
        try:
            counts = tuple(sorted(self._generation.counts().items()))
        except Exception:
            counts = ()
        try:
            running = source is not None and source.is_running()
        except Exception:
            running = False
        return self._invalidation_status, running, counts

    def _capture_raw(self) -> DiagnosticCapture:
        started = self._monotonic()
        deadline = started + self._config.capture_timeout_ms / 1000
        request = CaptureRequest(
            reason="diagnostic",
            deadline_monotonic=deadline,
            groups=self._groups,
        )
        pending = self._capture_service.begin(request)
        outcome = pending.wait_until(deadline)
        finished = self._monotonic()

        if outcome is not None and outcome.platform_result is not None:
            platform = outcome.platform_result
            generation = outcome.gen_end
            captured_at = outcome.completed_monotonic
        else:
            failure = pending.failure_code or "capture_backend_error"
            details = self._capture_service.failure_details_for(pending)
            message = f"{failure}: {details}" if details else failure
            platform = PlatformContextSnapshot(
                quality=ContextQuality(
                    unavailable_fields=tuple(group.value for group in sorted(self._groups)),
                    errors=(message,),
                )
            )
            generation = self._generation.generation()
            captured_at = finished

        consistency = _raw_consistency(request, platform)
        snapshot = _merge_raw_snapshot(
            adjudicate_snapshot(platform, self._app_rules()),
            self._state_store.snapshot(),
            captured_at=captured_at,
            environment_generation=generation,
            consistency=consistency,
        )
        hook_status, hook_running, hook_counts = self._hook_snapshot()
        return DiagnosticCapture(
            snapshot=snapshot,
            source="diagnostic_raw",
            requested_groups=self._groups,
            obtained_groups=platform.obtained_groups,
            foreground_consistent=platform.foreground_consistent,
            barrier_wait_ms=max(0.0, (finished - started) * 1000),
            invalidation_status=hook_status,
            invalidation_running=hook_running,
            invalidation_counts=hook_counts,
            raw_platform=platform,
        )


def main(
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="TOML config path."),
    json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON."),
    raw: bool = typer.Option(False, "--raw", help="Show one raw platform capture."),
    watch: bool = typer.Option(False, "--watch", help="Repeat bounded captures."),
    interval: float = typer.Option(1.0, "--interval", min=0.05, help="Watch interval in seconds."),
    status: bool = typer.Option(
        False,
        "--status",
        help="Also print the advisory context-status classification of each capture.",
    ),
    sample: bool = typer.Option(
        False,
        "--sample",
        help=(
            "Run the M123 status sampler for --seconds and print each emitted "
            "status line (needs context.speculative hooks)."
        ),
    ),
    seconds: float = typer.Option(
        30.0,
        "--seconds",
        min=0.5,
        help="How long --sample runs before stopping.",
    ),
) -> None:
    config = load_config(config_path)
    # The user's own entries as saved, read only: hints and matches as dictation sees them.
    applications = ApplicationStore.from_app_config(config).snapshot().catalog
    inspector = _make_inspector(config.context, config.actions, applications=applications)
    console = Console()
    allow_unknown_editability = config.insertion.allow_unknown_editability
    # Direct callers may omit the flag and leave Typer's OptionInfo default.
    status_enabled = status if isinstance(status, bool) else False
    sample_enabled = sample if isinstance(sample, bool) else False
    sample_seconds = seconds if isinstance(seconds, int | float) else 30.0
    if sample_enabled:
        try:
            _run_sample(
                console,
                inspector,
                config.context_status,
                seconds=sample_seconds,
                allow_unknown_editability=allow_unknown_editability,
            )
        except KeyboardInterrupt:
            pass
        finally:
            inspector.close()
        return
    try:
        while True:
            capture = inspector.capture(raw=raw)
            context_status = (
                capture_context_status(
                    capture,
                    allow_unknown_editability=allow_unknown_editability,
                )
                if status_enabled
                else None
            )
            if json_output:
                _print_json(
                    capture,
                    policy=config.debug.sensitive_policy,
                    context_status=context_status,
                )
            else:
                _render_capture(
                    console,
                    capture,
                    raw=raw,
                    policy=config.debug.sensitive_policy,
                    applications=applications,
                )
                if context_status is not None:
                    for line in format_context_status_block(context_status):
                        # Keep each logical line intact for copy/paste and grep.
                        console.print(line, markup=False, soft_wrap=True)
            if not watch:
                return
            time.sleep(interval)
    except KeyboardInterrupt:
        return
    finally:
        inspector.close()


def _run_sample(
    console: Console,
    inspector: ContextInspector,
    config: ContextStatusConfig,
    *,
    seconds: float,
    allow_unknown_editability: bool,
) -> None:
    """Print each sampler status through the run_commands verbose formatter."""

    from voice_muffin.devtools.run_commands import format_context_status_event

    def emit(event: ContextStatusChanged) -> None:
        console.print(format_context_status_event(event), markup=False, soft_wrap=True)

    console.print(
        f"sampling for {seconds:g}s: settle_ms={config.settle_ms} "
        f"heartbeat_s={config.heartbeat_s:g} capture_timeout_ms={config.capture_timeout_ms} "
        f"poll_interval_ms={config.poll_interval_ms}",
        markup=False,
    )
    sampler = inspector.run_status_sampler(
        config,
        seconds=seconds,
        emit=emit,
        allow_unknown_editability=allow_unknown_editability,
    )
    if sampler is None:
        console.print(
            f"sampling unavailable: {inspector.invalidation_status} "
            "(set [context] speculative = true so the invalidation hooks start)",
            markup=False,
        )
        return
    report = sampler.diagnostics()
    console.print(
        f"sampler samples={report.samples} timeouts={report.timeouts} "
        f"rejections={report.rejections} own_window_skips={report.own_window_skips} "
        f"notices={report.notices} slow_window={report.slow_window} "
        f"errors={','.join(report.errors) or '-'}",
        markup=False,
    )


def capture_context_status(
    capture: DiagnosticCapture,
    *,
    allow_unknown_editability: bool = True,
) -> ContextStatus:
    """Classify one diagnostic capture; no session means no dictation chain."""

    snapshot = capture.snapshot
    receipt = ContextCaptureReceipt(
        snapshot_id=snapshot.snapshot_id or "diagnostic",
        environment_generation=snapshot.environment_generation,
        requested_groups=capture.requested_groups | capture.obtained_groups,
        obtained_groups=capture.obtained_groups,
        foreground_consistent=capture.foreground_consistent,
        active_window=snapshot.windows.active_window,
    )
    return classify_context_status(
        snapshot,
        chain=NO_CHAIN,
        source="endpoint",
        receipt=receipt,
        allow_unknown_editability=allow_unknown_editability,
    )


def format_context_status_block(status: ContextStatus) -> tuple[str, ...]:
    insertion_mode, selection = what_works(status)
    header = (
        "status: "
        f"target={status.target}/{status.target_reason} "
        f"text={status.text}/{status.text_reason} "
        f"continuity={status.continuity}/{status.continuity_reason} "
        f"generation={status.environment_generation} "
        # Observe-only password evidence (AGENTS.md core design decision).
        f"is_password={'-' if status.is_password is None else status.is_password}"
    )
    return header, f"  insertion mode: {insertion_mode}", f"  selection: {selection}"


def _merge_raw_snapshot(
    platform: PlatformContextSnapshot,
    state: StateSnapshot,
    *,
    captured_at: float,
    environment_generation: int,
    consistency: ContextConsistency,
) -> ContextSnapshot:
    return ContextSnapshot(
        snapshot_id=uuid4().hex,
        utterance_id=f"diagnostic-{uuid4().hex}",
        captured_at=captured_at,
        capture_duration_ms=platform.capture_duration_ms,
        voice_muffin_state_epoch=state.voice_muffin_state_epoch,
        environment_generation=environment_generation,
        platform=platform.platform,
        windows=platform.windows,
        focus=platform.focus,
        selection=platform.selection,
        document=platform.document,
        surrounding_text=platform.surrounding_text,
        syntax=platform.syntax,
        voice_muffin=state.voice_muffin,
        capabilities=platform.capabilities,
        quality=platform.quality,
        consistency=consistency,
    )


def _raw_consistency(
    request: CaptureRequest,
    platform: PlatformContextSnapshot,
) -> ContextConsistency:
    if CaptureGroup.WINDOWS not in request.groups:
        return ContextConsistency(status="partially_consistent", details=("windows_not_requested",))
    if CaptureGroup.WINDOWS not in platform.obtained_groups:
        return ContextConsistency(status="partially_consistent", details=("windows_not_obtained",))
    if not platform.foreground_consistent:
        return ContextConsistency(
            status="changed_during_capture",
            details=("foreground_changed_during_capture",),
        )
    return ContextConsistency()


def _capture_payload(
    capture: DiagnosticCapture,
    *,
    policy: SensitiveDebugPolicy = SensitiveDebugPolicy(),
) -> dict[str, Any]:
    capture = _privacy_safe_capture(capture, policy)
    snapshot = capture.snapshot
    active = snapshot.windows.active_info()
    payload: dict[str, Any] = {
        "source": capture.source,
        "snapshot_id": snapshot.snapshot_id,
        "requested_groups": capture.requested_groups,
        "obtained_groups": capture.obtained_groups,
        "foreground_consistent": capture.foreground_consistent,
        "environment_generation": snapshot.environment_generation,
        "voice_muffin_state_epoch": snapshot.voice_muffin_state_epoch,
        "recognition_strategy": snapshot.voice_muffin.recognition_strategy,
        "capture_duration_ms": snapshot.capture_duration_ms,
        "barrier_wait_ms": capture.barrier_wait_ms,
        "invalidation_status": capture.invalidation_status,
        "invalidation_running": capture.invalidation_running,
        "invalidation_counts": dict(capture.invalidation_counts),
        "active_window": active,
        "catalog": snapshot.windows.windows,
        "focus": snapshot.focus,
        "selection": snapshot.selection,
        "document": snapshot.document,
        "surrounding_text": snapshot.surrounding_text,
        "capabilities": snapshot.capabilities,
        "quality": snapshot.quality,
        "consistency": snapshot.consistency,
    }
    if capture.raw_platform is not None:
        payload["raw_platform"] = capture.raw_platform
    return _json_ready(payload)


def _print_json(
    capture: DiagnosticCapture,
    *,
    policy: SensitiveDebugPolicy = SensitiveDebugPolicy(),
    context_status: ContextStatus | None = None,
) -> None:
    payload = _capture_payload(capture, policy=policy)
    if context_status is not None:
        insertion_mode, selection = what_works(context_status)
        payload["context_status"] = {
            **_json_ready(context_status),
            "insertion_mode": insertion_mode,
            "selection": selection,
        }
    # Keep redirected Windows output machine-readable even when UIA returns
    # characters outside the active console code page, such as U+FFFC embedded
    # object markers from browser-based editors.
    typer.echo(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=True,
        )
    )


def _render_capture(
    console: Console,
    capture: DiagnosticCapture,
    *,
    raw: bool,
    policy: SensitiveDebugPolicy = SensitiveDebugPolicy(),
    applications: ApplicationCatalog | None = None,
) -> None:
    capture = _privacy_safe_capture(capture, policy)
    snapshot = capture.snapshot
    console_encoding = getattr(console.file, "encoding", None)
    active = snapshot.windows.active_info()
    requested = ", ".join(sorted(group.value for group in capture.requested_groups)) or "-"
    obtained = ", ".join(sorted(group.value for group in capture.obtained_groups)) or "-"
    console.print(
        f"source={capture.source} requested={requested} obtained={obtained} "
        f"consistent={capture.foreground_consistent}"
    )
    console.print(
        f"generation={snapshot.environment_generation} "
        f"state_epoch={snapshot.voice_muffin_state_epoch} "
        f"recognition_strategy={snapshot.voice_muffin.recognition_strategy} "
        f"capture_ms={snapshot.capture_duration_ms:.1f} "
        f"barrier_wait_ms={capture.barrier_wait_ms:.1f}"
    )
    counts = ", ".join(f"{name}={count}" for name, count in capture.invalidation_counts)
    console.print(
        f"hooks={capture.invalidation_status} pump_running={capture.invalidation_running} "
        f"counts={counts or '-'}"
    )
    if active is None:
        console.print("active: unavailable")
    else:
        console.print(
            f"active: app={active.app_name or '-'} title={active.title or '-'} "
            f"ref={active.ref.opaque_id}"
        )
    if snapshot.focus is None:
        console.print("focus: unavailable")
    else:
        focus = snapshot.focus
        element = focus.element_ref.opaque_id if focus.element_ref is not None else "-"
        console.print(
            f"focus: role={focus.role or '-'} name={focus.name or '-'} "
            f"editable={focus.is_editable} password={focus.is_password} "
            f"element_ref={element} value_preview={focus.value_preview!r}"
        )
    if snapshot.selection is None:
        console.print("selection: unavailable")
    else:
        selection = snapshot.selection
        text_length = len(selection.text) if selection.text is not None else None
        console.print(
            f"selection: collapsed={selection.is_collapsed} "
            f"truncated={selection.text_truncated} chars={text_length} "
            f"hash={selection.text_hash or '-'} "
            f"text={_text_preview(selection.text, encoding=console_encoding)}"
        )
    if snapshot.document is None:
        console.print("document: unavailable")
    else:
        document = snapshot.document
        document_ref = document.ref.opaque_id if document.ref is not None else "-"
        text_units = (
            _utf16_units(document.full_text) if document.full_text is not None else None
        )
        console.print(
            f"document: title={document.title or '-'} ref={document_ref} "
            f"full_text_available={document.full_text_available} "
            f"full_text_truncated={document.full_text_truncated} "
            f"utf16_units={text_units}"
        )
        console.print(
            f"  full_text={_text_preview(document.full_text, encoding=console_encoding)}"
        )
    if snapshot.surrounding_text is None:
        console.print("surrounding: unavailable")
    else:
        surrounding = snapshot.surrounding_text
        console.print(
            "surrounding: "
            f"before_chars={len(surrounding.before)} "
            f"before_truncated={surrounding.before_truncated} "
            f"selected_chars={len(surrounding.selected)} "
            f"after_chars={len(surrounding.after)} "
            f"after_truncated={surrounding.after_truncated}"
        )
        console.print(
            "  before="
            f"{_text_preview(surrounding.before, preserve_end=True, encoding=console_encoding)} "
            f"selected={_text_preview(surrounding.selected, encoding=console_encoding)} "
            f"after={_text_preview(surrounding.after, encoding=console_encoding)}"
        )

    table = Table(title="Top-level windows")
    table.add_column("Z", justify="right")
    table.add_column("Active")
    table.add_column("App")
    table.add_column("Title")
    table.add_column("PID", justify="right")
    table.add_column("Display")
    for window in snapshot.windows.windows:
        table.add_row(
            "-" if window.z_order is None else str(window.z_order),
            "*" if window.is_active else "",
            window.app_name or "-",
            window.title or "-",
            "-" if window.process_id is None else str(window.process_id),
            window.display_id or "-",
        )
    console.print(table)

    enabled_capabilities = [
        field.name for field in fields(snapshot.capabilities) if getattr(snapshot.capabilities, field.name)
    ]
    console.print(f"capabilities: {', '.join(enabled_capabilities) or '-'}")
    console.print(
        "quality: "
        f"unavailable={snapshot.quality.unavailable_fields or '-'} "
        f"approximate={snapshot.quality.approximate_fields or '-'} "
        f"permission_denied={snapshot.quality.permission_denied_fields or '-'} "
        f"errors={snapshot.quality.errors or '-'}"
    )
    caret = snapshot.quality.caret
    console.print(
        "caret: "
        f"source={caret.source} "
        f"active={'-' if caret.active is None else caret.active} "
        f"contained={'-' if caret.contained is None else caret.contained} "
        f"repair={caret.repair} "
        f"retry={caret.retry_disposition} "
        f"retry_skip={caret.retry_skip_reason or '-'} "
        f"retry_yield_ms={caret.retry_yield_applied_ms}"
    )
    rendered_hints = ", ".join(
        f"{hint.id}({hint.severity})@{hint.app_name or '-'}"
        + (f"/{hint.application_id}" if hint.application_id else "")
        for hint in snapshot.quality.hints
    )
    console.print(f"hints: {rendered_hints or '-'}")
    if applications is not None:
        console.print(
            format_application_matches(applications, active), markup=False, soft_wrap=True
        )
    for hint in snapshot.quality.hints:
        if hint.application_note:
            console.print(f"note[{hint.application_id}]: {hint.application_note!r}")
    console.print(
        f"consistency: {snapshot.consistency.status} "
        f"details={snapshot.consistency.details or '-'}"
    )
    if raw and capture.raw_platform is not None:
        console.print(
            Pretty(
                _console_ready(capture.raw_platform, console_encoding),
                expand_all=True,
            )
        )


def _privacy_safe_capture(
    capture: DiagnosticCapture,
    policy: SensitiveDebugPolicy,
) -> DiagnosticCapture:
    snapshot = capture.snapshot
    raw = capture.raw_platform
    # Observe-only: password state never suppresses diagnostic text; the
    # policy flag is the only gate (see AGENTS.md core design decision).
    expose_text = policy.allow_sensitive_transcript_text

    focus = snapshot.focus
    if focus is not None and focus.value_preview is not None and not expose_text:
        focus = replace(focus, value_preview="")
    selection = snapshot.selection
    if selection is not None and not expose_text:
        selection = replace(
            selection,
            text=None if selection.text is None else "",
            text_hash=None,
        )
    document = snapshot.document
    if document is not None and document.full_text is not None and not expose_text:
        document = replace(document, full_text="")
    surrounding = snapshot.surrounding_text
    if surrounding is not None and not expose_text:
        surrounding = replace(
            surrounding,
            before="",
            selected="",
            after="",
        )
    safe_snapshot = replace(
        snapshot,
        focus=focus,
        selection=selection,
        document=document,
        surrounding_text=surrounding,
    )

    safe_raw = raw
    if raw is not None and not expose_text:
        raw_focus = raw.focus
        if raw_focus is not None and raw_focus.value_preview is not None:
            raw_focus = replace(raw_focus, value_preview="")
        raw_selection = raw.selection
        if raw_selection is not None:
            raw_selection = replace(
                raw_selection,
                text=None if raw_selection.text is None else "",
                text_hash=None,
            )
        raw_document = raw.document
        if raw_document is not None and raw_document.full_text is not None:
            raw_document = replace(raw_document, full_text="")
        raw_surrounding = raw.surrounding_text
        if raw_surrounding is not None:
            raw_surrounding = replace(
                raw_surrounding,
                before="",
                selected="",
                after="",
            )
        safe_raw = replace(
            raw,
            focus=raw_focus,
            selection=raw_selection,
            document=raw_document,
            surrounding_text=raw_surrounding,
        )
    return replace(capture, snapshot=safe_snapshot, raw_platform=safe_raw)


def _supported_groups(backend: PlatformBackend) -> frozenset[CaptureGroup]:
    try:
        return frozenset(backend.supported_capture_groups())
    except (AttributeError, NotImplementedError):
        return frozenset()


def _backend_hook_status(backend: PlatformBackend) -> str:
    diagnostics = getattr(backend, "invalidation_diagnostics", None)
    if not callable(diagnostics):
        return "unavailable"
    try:
        return str(diagnostics().status)
    except Exception:
        return "diagnostics_unavailable"


def _make_inspector(
    config: ContextConfig,
    actions_config: ActionsConfig = ActionsConfig(),
    *,
    applications: ApplicationCatalog | None = None,
) -> ContextInspector:
    return ContextInspector(
        create_platform_backend(
            live=True,
            context_config=config,
            actions_config=actions_config,
        ),
        config,
        applications=applications,
    )


def _json_ready(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {key: _json_ready(item) for key, item in asdict(value).items()}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        converted = [_json_ready(item) for item in value]
        if isinstance(value, (set, frozenset)):
            return sorted(converted)
        return converted
    return value


def _console_ready(value: Any, encoding: str | None) -> Any:
    return _map_console_strings(_json_ready(value), encoding)


def _map_console_strings(value: Any, encoding: str | None) -> Any:
    if isinstance(value, str):
        return _console_safe(value, encoding)
    if isinstance(value, dict):
        return {
            _console_safe(str(key), encoding): _map_console_strings(item, encoding)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_map_console_strings(item, encoding) for item in value]
    return value


def _text_preview(
    value: str | None,
    maximum: int = 160,
    *,
    preserve_end: bool = False,
    encoding: str | None = None,
) -> str:
    if value is None:
        return "-"
    value = _console_safe(value, encoding)
    if len(value) <= maximum:
        return repr(value)
    if preserve_end:
        marker = "..."
        if maximum <= len(marker):
            return repr(marker[:maximum])
        return repr(f"{marker}{value[-(maximum - len(marker)) :]}")
    return f"{value[:maximum]!r}..."


def _console_safe(value: str, encoding: str | None) -> str:
    """Keep provider text printable on legacy Windows console code pages."""

    if not encoding:
        return value
    return value.encode(encoding, errors="backslashreplace").decode(encoding)


def _utf16_units(value: str) -> int:
    return len(value.encode("utf-16-le", errors="surrogatepass")) // 2


if __name__ == "__main__":
    typer.run(main)


__all__ = [
    "ContextInspector",
    "DiagnosticCapture",
    "capture_context_status",
    "format_context_status_block",
    "main",
]
