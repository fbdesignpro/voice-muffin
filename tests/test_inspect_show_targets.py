# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace
from io import StringIO
from pathlib import Path

from rich.console import Console

from voice_muffin.context.model import ElementRef, Rect, WindowRef
from voice_muffin.core.config import ShowConfig, load_config
from voice_muffin.devtools.inspect_show_targets import (
    ShowTargetInspector,
    _render_capture,
)
from voice_muffin.platform.base import BackendInfo
from voice_muffin.platform.dryrun import FakeInvalidationSource
from voice_muffin.platform.show_targets import (
    PhysicalPoint,
    ShowTarget,
    ShowTargetCapture,
    UnavailableShowTargetEnumerator,
)


class _Backend:
    def __init__(self) -> None:
        self.source = FakeInvalidationSource()
        self.create_calls = 0

    def info(self) -> BackendInfo:
        return BackendInfo(supports_invalidation_hooks=True)

    def start_invalidation_source(self) -> FakeInvalidationSource:
        return self.source

    def create_show_target_enumerator(
        self,
        show_config: ShowConfig,
        *,
        generation_sampler=None,  # type: ignore[no-untyped-def]
        input_source=None,  # type: ignore[no-untyped-def]
    ) -> UnavailableShowTargetEnumerator:
        assert show_config.enabled
        assert input_source is self.source
        self.create_calls += 1
        return UnavailableShowTargetEnumerator(
            "test_unavailable",
            generation_sampler=generation_sampler,
            input_source=input_source,
        )


def test_inspector_attaches_and_stops_native_input_source() -> None:
    backend = _Backend()
    loaded = load_config(Path("config/default.toml"))
    config = replace(
        loaded,
        show=replace(loaded.show, enabled=True),
    )
    inspector = ShowTargetInspector(backend, config)  # type: ignore[arg-type]
    backend.source.increment("keyboard")

    capture = inspector.capture(max_targets=5, timeout_ms=100)
    assert backend.create_calls == 1
    assert capture.input_observation_status == "ready"
    assert capture.input_counts == (("keyboard", 1),)

    inspector.close()
    assert backend.source.is_running() is False


def test_console_output_names_exact_summary_target_and_input_fields() -> None:
    owner = WindowRef("windows", "10:20:30")
    target = ShowTarget(
        number=1,
        window_ref=owner,
        element_ref=ElementRef("windows", "v1:identity"),
        control_type_id=50000,
        control_type_name="button",
        rect=Rect(-20, 10, 40, 30),
        visible_rect=Rect(0, 10, 20, 30),
        click_point=PhysicalPoint(10, 25),
        window_rank=0,
        uia_preorder_index=4,
    )
    capture = ShowTargetCapture(
        targets=(target,),
        foreground_window=owner,
        considered_window_count=2,
        captured_window_count=2,
        candidates_seen=3,
        omitted_occluded=1,
        capture_ms=12.5,
        captured_at_monotonic=4.0,
        environment_generation=7,
        input_observation_status="failed",
        diagnostics=("input_observation_failed:after:RuntimeError:test",),
    )
    output = StringIO()

    _render_capture(
        Console(file=output, width=500, color_system=None),
        capture,
        capture_timeout_ms=1500,
        input_start_status="ready",
        enumerator_available=True,
        window_labels={owner.opaque_id: ("notepad", "Draft - Notepad")},
    )

    rendered = output.getvalue()
    assert "show-target-capture target_count=1" in rendered
    assert "foreground_window=windows:10:20:30" in rendered
    assert "foreground_app=notepad foreground_title='Draft - Notepad'" in rendered
    assert "omitted_occluded=1" in rendered
    assert "input_status=failed input_counts=-" in rendered
    assert "input_diagnostic detail=input_observation_failed" in rendered
    assert "show-target number=1 window_rank=0 control=button" in rendered
    assert "rect=(-20,10,40,30) visible=(0,10,20,30) click=(10,25)" in rendered
    assert "owner_app=notepad owner_title='Draft - Notepad'" in rendered
