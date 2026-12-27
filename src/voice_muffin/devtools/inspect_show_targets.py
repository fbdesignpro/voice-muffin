# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import TypeAlias

import typer
from rich.console import Console

from voice_muffin.context.generation import EnvironmentGenerationCounter
from voice_muffin.context.model import Rect, WindowRef
from voice_muffin.core.config import (
    DEFAULT_CONFIG_PATH,
    SHOW_MAX_TARGETS_LIMIT,
    AppConfig,
    load_config,
)
from voice_muffin.platform.base import InvalidationSource, PlatformBackend
from voice_muffin.platform.factory import create_platform_backend
from voice_muffin.platform.show_targets import ShowTarget, ShowTargetCapture

WindowLabels: TypeAlias = dict[str, tuple[str, str]]


class ShowTargetInspector:
    """Own the native-input lifecycle around bounded Show-target captures."""

    def __init__(
        self,
        backend: PlatformBackend,
        config: AppConfig,
        *,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._backend = backend
        self._config = config
        self._monotonic = monotonic
        self._generation = EnvironmentGenerationCounter()
        self._input_source: InvalidationSource | None = None
        self.input_start_status = "not_started"
        self._start_input_source()
        self._enumerator = backend.create_show_target_enumerator(
            config.show,
            generation_sampler=self._generation.generation,
            input_source=self._input_source,
        )

    @property
    def available(self) -> bool:
        return self._enumerator.available

    def capture(
        self,
        *,
        max_targets: int,
        timeout_ms: int,
    ) -> ShowTargetCapture:
        if timeout_ms <= 0:
            raise ValueError("timeout_ms must be positive")
        deadline = self._monotonic() + timeout_ms / 1000
        return self._enumerator.enumerate(max_targets, deadline)

    def close(self) -> None:
        source = self._input_source
        if source is not None:
            source.stop(self._monotonic() + 1.0)

    def _start_input_source(self) -> None:
        info = self._backend.info()
        if not info.supports_invalidation_hooks:
            self.input_start_status = "unsupported"
            return
        try:
            source = self._backend.start_invalidation_source()
        except Exception as error:
            self.input_start_status = f"start_failed:{type(error).__name__}"
            return
        if source is None:
            self.input_start_status = _backend_input_status(self._backend)
            return
        try:
            if not source.is_running():
                self.input_start_status = "source_not_running"
                source.stop(self._monotonic() + 1.0)
                return
            self._generation.attach(source)
        except Exception as error:
            self.input_start_status = f"attach_failed:{type(error).__name__}"
            source.stop(self._monotonic() + 1.0)
            return
        self._input_source = source
        self.input_start_status = str(getattr(source, "startup_status", "ready"))


def main(
    config_path: Path = typer.Option(
        DEFAULT_CONFIG_PATH,
        "--config",
        help="TOML config path.",
    ),
    delay: float = typer.Option(
        0.0,
        "--delay",
        min=0.0,
        help="Seconds to wait before capture so windows can be arranged.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Print machine-readable JSON.",
    ),
    max_targets: int | None = typer.Option(
        None,
        "--max-targets",
        min=1,
        help="Maximum returned targets; defaults to show.max_targets.",
    ),
    timeout_ms: int | None = typer.Option(
        None,
        "--timeout-ms",
        min=1,
        help="Absolute capture timeout; defaults to show.capture_timeout_ms.",
    ),
) -> None:
    config = load_config(config_path)
    selected_max = config.show.max_targets if max_targets is None else max_targets
    selected_timeout = (
        config.show.capture_timeout_ms if timeout_ms is None else timeout_ms
    )
    if selected_max > SHOW_MAX_TARGETS_LIMIT:
        raise typer.BadParameter(
            f"--max-targets must not exceed {SHOW_MAX_TARGETS_LIMIT}"
        )
    backend = create_platform_backend(
        live=sys.platform == "win32",
        context_config=config.context,
        actions_config=config.actions,
        show_config=config.show,
    )
    inspector = ShowTargetInspector(backend, config)
    try:
        if delay:
            time.sleep(delay)
        capture = inspector.capture(
            max_targets=selected_max,
            timeout_ms=selected_timeout,
        )
        window_labels = _capture_window_labels(capture)
        if json_output:
            typer.echo(
                json.dumps(
                    {
                        "capture_timeout_ms": selected_timeout,
                        "input_start_status": inspector.input_start_status,
                        "enumerator_available": inspector.available,
                        "window_labels": window_labels,
                        "capture": asdict(capture),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        else:
            _render_capture(
                Console(),
                capture,
                capture_timeout_ms=selected_timeout,
                input_start_status=inspector.input_start_status,
                enumerator_available=inspector.available,
                window_labels=window_labels,
            )
    finally:
        inspector.close()


def _render_capture(
    console: Console,
    capture: ShowTargetCapture,
    *,
    capture_timeout_ms: int,
    input_start_status: str,
    enumerator_available: bool,
    window_labels: WindowLabels | None = None,
) -> None:
    foreground = _window_ref_text(capture.foreground_window)
    foreground_app, foreground_title = _window_label(
        capture.foreground_window,
        window_labels,
    )
    counts = ",".join(f"{name}={count}" for name, count in capture.input_counts) or "-"
    console.print(
        "show-target-capture "
        f"target_count={len(capture.targets)} "
        f"foreground_window={foreground} "
        f"foreground_app={foreground_app or '-'} "
        f"foreground_title={foreground_title!r} "
        f"considered_windows={capture.considered_window_count} "
        f"captured_windows={capture.captured_window_count} "
        f"candidates_seen={capture.candidates_seen} "
        f"omitted_disabled={capture.omitted_disabled} "
        f"omitted_geometry={capture.omitted_geometry} "
        f"omitted_occluded={capture.omitted_occluded} "
        f"omitted_hit_test={capture.omitted_hit_test} "
        f"truncated={str(capture.truncated).lower()} "
        f"capture_ms={capture.capture_ms:.1f} "
        f"capture_timeout_ms={capture_timeout_ms} "
        f"environment_generation={capture.environment_generation} "
        f"input_status={capture.input_observation_status} "
        f"input_counts={counts} "
        f"input_start_status={input_start_status} "
        f"enumerator_available={str(enumerator_available).lower()}",
        markup=False,
        highlight=False,
    )
    for diagnostic in capture.diagnostics:
        label = (
            "input_diagnostic"
            if diagnostic.startswith("input_")
            else "show-target-diagnostic"
        )
        console.print(
            f"{label} detail={diagnostic}",
            markup=False,
            highlight=False,
        )
    for target in capture.targets:
        console.print(
            _target_line(target, window_labels),
            markup=False,
            highlight=False,
        )


def _target_line(
    target: ShowTarget,
    window_labels: WindowLabels | None = None,
) -> str:
    owner_app, owner_title = _window_label(target.window_ref, window_labels)
    return (
        "show-target "
        f"number={target.number} "
        f"window_rank={target.window_rank} "
        f"control={target.control_type_name} "
        f"control_type_id={target.control_type_id} "
        f"rect={_rect_text(target.rect)} "
        f"visible={_rect_text(target.visible_rect)} "
        f"click=({target.click_point.x},{target.click_point.y}) "
        f"owner={_window_ref_text(target.window_ref)} "
        f"owner_app={owner_app or '-'} "
        f"owner_title={owner_title!r} "
        f"element={target.element_ref.backend}:{target.element_ref.opaque_id} "
        f"uia_preorder_index={target.uia_preorder_index}"
    )


def _rect_text(rect: Rect) -> str:
    return f"({rect.x},{rect.y},{rect.width},{rect.height})"


def _window_ref_text(ref: WindowRef | None) -> str:
    return "-" if ref is None else f"{ref.backend}:{ref.opaque_id}"


def _window_label(
    ref: WindowRef | None,
    labels: WindowLabels | None,
) -> tuple[str, str]:
    if ref is None or labels is None:
        return "", ""
    return labels.get(ref.opaque_id, ("", ""))


def _capture_window_labels(capture: ShowTargetCapture) -> WindowLabels:
    """Resolve optional app/title labels without changing target identity evidence."""

    if sys.platform != "win32":
        return {}
    try:
        from voice_muffin.platform.windows.window_catalog import (
            WindowCatalogReader,
            parse_window_ref,
        )

        parsed = (
            parse_window_ref(capture.foreground_window)
            if capture.foreground_window is not None
            else None
        )
        catalog = WindowCatalogReader().capture(parsed[0] if parsed is not None else None)
    except Exception:
        return {}
    return {
        window.ref.opaque_id: (window.app_name, window.title)
        for window in catalog.catalog.windows
    }


def _backend_input_status(backend: PlatformBackend) -> str:
    diagnostics = getattr(backend, "invalidation_diagnostics", None)
    if not callable(diagnostics):
        return "source_unavailable"
    try:
        return str(diagnostics().status)
    except Exception as error:
        return f"diagnostics_failed:{type(error).__name__}"


if __name__ == "__main__":
    typer.run(main)


__all__ = ["ShowTargetInspector", "main"]
