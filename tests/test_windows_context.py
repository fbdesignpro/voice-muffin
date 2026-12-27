# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import io
import json
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest

from tests.m136_helpers import shipped_app_rules
from voice_muffin.commands.model import (
    ActionPlan,
    ActionPreconditions,
    Chord,
    OpKeyTap,
    OpSleep,
)
from voice_muffin.context.app_rules import (
    DOCS_DEGRADED_HINT_ID,
    GRIDCELL_FRESH_ENTRY_HINT_ID,
    GRIDCELL_KEYBOARD_EDITABLE_HINT_ID,
)
from voice_muffin.context.builder import ContextBuilder
from voice_muffin.context.capture_service import CaptureService
from voice_muffin.context.generation import EnvironmentGenerationCounter
from voice_muffin.context.model import (
    ContextHint,
    ContextQuality,
    ContextSnapshot,
    DocumentContext,
    FocusContext,
    PlatformContext,
    Rect,
    SelectionContext,
    SurroundingTextContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.context.prefetch import ContextPrefetcher
from voice_muffin.context.state_store import StateStore
from voice_muffin.core.config import ContextConfig, SensitiveDebugPolicy
from voice_muffin.devtools import show_context
from voice_muffin.devtools.show_context import ContextInspector
from voice_muffin.platform.base import CaptureGroup, CaptureRequest, PlatformContextSnapshot
from voice_muffin.platform.dryrun import DryRunBackend, FakeInvalidationSource
from voice_muffin.platform.windows.context_capture import WindowCatalogProvider
from voice_muffin.platform.windows.executor import WindowsBackend
from voice_muffin.platform.windows.keyboard import INPUT, KeyboardController
from voice_muffin.platform.windows.uia import UiaFocusCaptureResult
from voice_muffin.platform.windows.window_catalog import (
    CtypesWindowApi,
    ProcessMetadata,
    WindowCatalogCapture,
    WindowCatalogReader,
    make_window_ref,
    parse_window_ref,
)

WINDOWS = frozenset({CaptureGroup.WINDOWS})


class FixedClock:
    def __init__(self, now: float = 10.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@dataclass(frozen=True)
class FakeWindow:
    pid: int
    title: str
    visible: bool = True
    cloaked: bool = False
    tool: bool = False
    minimized: bool = False
    bounds: Rect | None = field(default_factory=lambda: Rect(0, 0, 100, 100))
    display_id: str | None = "DISPLAY1"
    metadata: ProcessMetadata = field(default_factory=ProcessMetadata)


class FakeWindowApi:
    def __init__(self, windows: dict[int, FakeWindow], order: tuple[int, ...]) -> None:
        self.windows = windows
        self.order = order
        self.foreground = order[0] if order else 0

    def foreground_window(self) -> int:
        return self.foreground

    def enumerate_windows(self) -> tuple[int, ...]:
        return self.order

    def window_process_id(self, hwnd: int) -> int:
        return self.windows[hwnd].pid

    def window_title(self, hwnd: int, pid: int) -> str:
        assert pid == self.windows[hwnd].pid
        return self.windows[hwnd].title

    def is_window_visible(self, hwnd: int) -> bool:
        return self.windows[hwnd].visible

    def is_window_cloaked(self, hwnd: int) -> bool:
        return self.windows[hwnd].cloaked

    def is_tool_window(self, hwnd: int) -> bool:
        return self.windows[hwnd].tool

    def is_window_minimized(self, hwnd: int) -> bool:
        return self.windows[hwnd].minimized

    def window_bounds(self, hwnd: int) -> Rect | None:
        return self.windows[hwnd].bounds

    def monitor_id(self, hwnd: int) -> str | None:
        return self.windows[hwnd].display_id

    def process_metadata(self, pid: int) -> ProcessMetadata:
        return next(window.metadata for window in self.windows.values() if window.pid == pid)

    def process_create_time(self, pid: int) -> int:
        return self.process_metadata(pid).create_time


class ScriptedCatalog(WindowCatalogProvider):
    def __init__(
        self,
        stamps: list[WindowRef | None],
        captures: list[WindowCatalogCapture],
    ) -> None:
        self.stamps = stamps
        self.captures = captures
        self.read_calls = 0
        self.capture_calls = 0

    def read_foreground_stamp(self) -> WindowRef | None:
        self.read_calls += 1
        if not self.stamps:
            raise AssertionError("unexpected foreground read")
        return self.stamps.pop(0)

    def capture(self, foreground_hwnd: int | None) -> WindowCatalogCapture:
        del foreground_hwnd
        self.capture_calls += 1
        if not self.captures:
            raise AssertionError("unexpected catalog capture")
        return self.captures.pop(0)


class RecordingWindowsBackend(WindowsBackend):
    def __init__(self, provider: WindowCatalogProvider, clock: FixedClock) -> None:
        super().__init__(
            context_config=ContextConfig(),
            window_catalog=provider,
            monotonic=clock,
        )
        self.capture_requests: list[CaptureRequest] = []
        self.comparison_pairs: list[tuple[WindowRef, WindowRef]] = []

    def capture_context(self, request: CaptureRequest) -> PlatformContextSnapshot:
        self.capture_requests.append(request)
        return super().capture_context(request)

    def compare_window_refs(self, expected: WindowRef, current: WindowRef):  # type: ignore[no-untyped-def]
        self.comparison_pairs.append((expected, current))
        return super().compare_window_refs(expected, current)


class RecordingKeyboard(KeyboardController):
    def __init__(self) -> None:
        super().__init__()
        self.batches: list[int] = []

    def _send_input(self, inputs: Iterable[INPUT]) -> None:
        self.batches.append(len(tuple(inputs)))


class StaticFocusCapture:
    available = True
    preload_diagnostic = ""

    def capture_focus(
        self,
        deadline_monotonic: float,
        active_window: WindowRef | None,
        compare_window_refs: object,
    ) -> UiaFocusCaptureResult:
        del deadline_monotonic, active_window, compare_window_refs
        return UiaFocusCaptureResult(
            focus=FocusContext(role="edit (50004)"),
            obtained=True,
        )

    def capture_rich(
        self,
        deadline_monotonic: float,
        active_window: WindowRef | None,
        compare_window_refs: object,
        *,
        include_selection: bool,
        include_surrounding: bool,
        include_document: bool = False,
    ) -> UiaFocusCaptureResult:
        del deadline_monotonic, active_window, compare_window_refs
        return UiaFocusCaptureResult(
            focus=FocusContext(role="edit (50004)"),
            selection=SelectionContext(text="selected") if include_selection else None,
            document=(
                DocumentContext(
                    title="Document",
                    full_text="document text",
                    full_text_available=True,
                )
                if include_document
                else None
            ),
            surrounding_text=(
                SurroundingTextContext(before="before", selected="selected", after="after")
                if include_surrounding
                else None
            ),
            obtained=True,
            selection_obtained=include_selection,
            text_obtained=include_surrounding,
        )


def catalog_capture(ref: WindowRef, title: str = "Window") -> WindowCatalogCapture:
    components = parse_window_ref(ref)
    return WindowCatalogCapture(
        catalog=WindowCatalog(
            windows=(
                WindowInfo(
                    ref=ref,
                    title=title,
                    app_name="test",
                    process_id=components[1] if components is not None else None,
                    is_active=True,
                    is_visible=True,
                    z_order=0,
                ),
            )
        ),
        enumeration_succeeded=True,
    )


def _window_hwnd(ref: WindowRef) -> int:
    components = parse_window_ref(ref)
    assert components is not None
    return components[0]


@pytest.mark.parametrize(
    ("expected", "current", "matches", "strength", "components"),
    [
        (make_window_ref(10, 20, 30), make_window_ref(10, 20, 30), True, "full", 3),
        (make_window_ref(10, 20, 0), make_window_ref(10, 20, 30), True, "weak", 2),
        (make_window_ref(10, 20, 30), make_window_ref(10, 20, 0), True, "weak", 2),
        (make_window_ref(10, 20, 0), make_window_ref(10, 20, 0), True, "weak", 2),
        (make_window_ref(10, 20, 30), make_window_ref(10, 20, 31), False, "none", 3),
        (make_window_ref(10, 20, 30), make_window_ref(11, 20, 30), False, "none", 1),
        (make_window_ref(10, 20, 30), make_window_ref(10, 21, 30), False, "none", 2),
    ],
)
def test_windows_reference_comparison_table(
    expected: WindowRef,
    current: WindowRef,
    matches: bool,
    strength: str,
    components: int,
) -> None:
    comparison = WindowsBackend(
        context_config=ContextConfig()
    ).compare_window_refs(expected, current)

    assert comparison.matches is matches
    assert comparison.strength == strength
    assert len(comparison.compared_components) == components


def test_unknown_creation_time_uses_named_weak_policy_not_dataclass_equality() -> None:
    expected = make_window_ref(10, 20, 0)
    current = make_window_ref(10, 20, 30)

    assert expected != current
    comparison = WindowsBackend(
        context_config=ContextConfig()
    ).compare_window_refs(expected, current)
    assert comparison.matches
    assert comparison.compared_components == ("hwnd", "pid")


def test_catalog_always_keeps_filtered_foreground_and_isolates_process_failure() -> None:
    windows = {
        1: FakeWindow(
            101,
            "Editor",
            metadata=ProcessMetadata(11, r"C:\Apps\Code.EXE"),
        ),
        2: FakeWindow(
            202,
            "",
            visible=False,
            cloaked=True,
            tool=True,
            metadata=ProcessMetadata(
                error="OpenProcess failed with WinError 5",
                permission_denied=True,
            ),
        ),
        3: FakeWindow(303, "Hidden", visible=False),
        4: FakeWindow(404, "Tool", tool=True),
    }
    reader = WindowCatalogReader(FakeWindowApi(windows, (1, 2, 3, 4)))

    result = reader.capture(foreground_hwnd=2)

    assert result.enumeration_succeeded
    assert [_window_hwnd(window.ref) for window in result.catalog.windows] == [1, 2]
    assert result.catalog.windows[0].app_name == "code"
    assert result.catalog.windows[1].is_active
    assert result.catalog.windows[1].title == ""
    assert "windows.process_metadata" in result.permission_denied_fields


def test_catalog_reads_foreground_handle_when_no_reliable_stamp_was_available() -> None:
    windows = {
        1: FakeWindow(101, "Visible", metadata=ProcessMetadata(11)),
        2: FakeWindow(202, "", visible=False, tool=True),
    }
    api = FakeWindowApi(windows, (1, 2))
    api.foreground = 2

    result = WindowCatalogReader(api).capture(foreground_hwnd=None)

    assert [_window_hwnd(window.ref) for window in result.catalog.windows] == [1, 2]
    assert result.catalog.windows[1].is_active


class FailingProcessBindings:
    def __init__(self) -> None:
        self.closed: list[int] = []

    def open_process(self, pid: int) -> int:
        assert pid == 42
        return 99

    def process_create_time(self, handle: int) -> int:
        assert handle == 99
        raise OSError(5, "denied")

    def process_image_path(self, handle: int) -> str:
        assert handle == 99
        return r"C:\Apps\Example.exe"

    def close_handle(self, handle: int) -> None:
        self.closed.append(handle)

    def last_error(self) -> int:
        return 0


def test_open_process_handle_is_closed_when_metadata_read_fails() -> None:
    bindings = FailingProcessBindings()
    api = CtypesWindowApi(bindings)  # type: ignore[arg-type]

    metadata = api.process_metadata(42)

    assert metadata.create_time == 0
    assert metadata.image_path == r"C:\Apps\Example.exe"
    assert bindings.closed == [99]


def test_stable_capture_resolves_canonical_weak_reference_with_named_comparator() -> None:
    endpoint = make_window_ref(10, 20, 30)
    catalog_ref = make_window_ref(10, 20, 0)
    provider = ScriptedCatalog(
        stamps=[endpoint, endpoint],
        captures=[catalog_capture(catalog_ref)],
    )
    clock = FixedClock()
    backend = RecordingWindowsBackend(provider, clock)

    result = backend.capture_context(CaptureRequest("diagnostic", 11.0, WINDOWS))

    assert result.obtained_groups == WINDOWS
    assert result.foreground_consistent
    assert result.windows.active_window is catalog_ref
    assert result.windows.active_info() is result.windows.windows[0]
    assert "windows.active_window" in result.quality.approximate_fields
    assert (endpoint, catalog_ref) in backend.comparison_pairs


def test_rich_capture_validates_foreground_again_after_focus_group() -> None:
    captured = make_window_ref(10, 20, 30)
    changed = make_window_ref(11, 21, 31)
    provider = ScriptedCatalog(
        stamps=[captured, captured, changed],
        captures=[catalog_capture(captured)],
    )
    backend = WindowsBackend(
        context_config=ContextConfig(),
        window_catalog=provider,
        monotonic=FixedClock(),
        uia_factory=lambda config, clock: StaticFocusCapture(),
    )

    result = backend.capture_context(
        CaptureRequest(
            "diagnostic",
            11.0,
            frozenset({CaptureGroup.WINDOWS, CaptureGroup.FOCUS}),
        )
    )

    assert result.obtained_groups == frozenset(
        {CaptureGroup.WINDOWS, CaptureGroup.FOCUS}
    )
    assert not result.foreground_consistent
    assert provider.read_calls == 3
    assert any(error.startswith("foreground final mismatch") for error in result.quality.errors)


def test_m8c_orchestration_returns_selection_surrounding_and_document() -> None:
    captured = make_window_ref(10, 20, 30)
    provider = ScriptedCatalog(
        stamps=[captured, captured, captured],
        captures=[catalog_capture(captured)],
    )
    backend = WindowsBackend(
        context_config=ContextConfig(),
        window_catalog=provider,
        monotonic=FixedClock(),
        uia_factory=lambda config, clock: StaticFocusCapture(),
    )

    result = backend.capture_context(
        CaptureRequest("diagnostic", 11.0, frozenset(CaptureGroup))
    )

    assert result.obtained_groups == frozenset(CaptureGroup)
    assert result.selection == SelectionContext(text="selected")
    assert result.surrounding_text == SurroundingTextContext(
        before="before",
        selected="selected",
        after="after",
    )
    assert result.document == DocumentContext(
        title="Document",
        full_text="document text",
        full_text_available=True,
    )
    assert "document" not in result.quality.unavailable_fields
    assert result.capabilities.can_get_selection_text
    assert result.capabilities.can_get_surrounding_text
    assert result.capabilities.can_get_full_document_text


def test_capture_prefetch_and_preflight_share_the_weak_windows_comparator() -> None:
    endpoint = make_window_ref(10, 20, 30)
    catalog_ref = make_window_ref(10, 20, 0)
    provider = ScriptedCatalog(
        stamps=[endpoint, endpoint, endpoint, endpoint],
        captures=[catalog_capture(catalog_ref)],
    )
    clock = FixedClock()
    backend = RecordingWindowsBackend(provider, clock)
    keyboard = RecordingKeyboard()
    backend.keyboard = keyboard
    source = FakeInvalidationSource()
    generation = EnvironmentGenerationCounter()
    generation.attach(source)
    service = CaptureService(backend, generation, monotonic=clock)
    prefetcher = ContextPrefetcher(
        service,
        backend,
        generation,
        WINDOWS,
        invalidation_source=source,
        monotonic=clock,
    )

    pending = prefetcher.maybe_start()
    assert pending is not None and pending.wait_worker_exited(timeout=1)
    candidate = prefetcher.take_for_barrier(clock())
    assert candidate is not None and candidate.platform_result is not None
    assert candidate.platform_result.windows.active_window is catalog_ref

    execution = backend.execute(
        input_plan(OpKeyTap(Chord("a")), expected=catalog_ref),
    )

    assert execution.status == "success"
    assert keyboard.batches == [2]
    assert backend.comparison_pairs.count((catalog_ref, endpoint)) >= 2


def test_first_torn_windows_capture_then_stable_retry_selects_retry() -> None:
    first_ref = make_window_ref(10, 20, 30)
    second_ref = make_window_ref(11, 21, 31)
    provider = ScriptedCatalog(
        stamps=[first_ref, second_ref, second_ref, second_ref],
        captures=[
            catalog_capture(first_ref, "First"),
            catalog_capture(second_ref, "Second"),
        ],
    )
    clock = FixedClock()
    backend = RecordingWindowsBackend(provider, clock)
    generation = EnvironmentGenerationCounter()
    service = CaptureService(backend, generation, monotonic=clock)
    builder = ContextBuilder(
        service,
        generation,
        StateStore(),
        WINDOWS,
        capture_timeout_ms=400,
        monotonic=clock,
        app_rules=shipped_app_rules,
    )

    outcome = builder.capture_for_utterance("retry")

    assert outcome.source == "fresh"
    assert [request.attempt for request in backend.capture_requests] == [1, 2]
    assert backend.capture_requests[0].deadline_monotonic == (
        backend.capture_requests[1].deadline_monotonic
    )
    assert outcome.snapshot.windows.active_info().title == "Second"  # type: ignore[union-attr]


def test_two_torn_windows_captures_keep_catalog_and_remove_active_window() -> None:
    first_ref = make_window_ref(10, 20, 30)
    second_ref = make_window_ref(11, 21, 31)
    provider = ScriptedCatalog(
        stamps=[first_ref, second_ref, second_ref, first_ref],
        captures=[
            catalog_capture(first_ref, "First"),
            catalog_capture(second_ref, "Second"),
        ],
    )
    clock = FixedClock()
    backend = RecordingWindowsBackend(provider, clock)
    generation = EnvironmentGenerationCounter()
    service = CaptureService(backend, generation, monotonic=clock)
    builder = ContextBuilder(
        service,
        generation,
        StateStore(),
        WINDOWS,
        capture_timeout_ms=400,
        monotonic=clock,
        app_rules=shipped_app_rules,
    )

    outcome = builder.capture_for_utterance("two-torn")

    assert outcome.source == "degraded"
    assert outcome.snapshot.windows.active_window is None
    assert outcome.snapshot.windows.windows[0].title == "Second"
    assert outcome.snapshot.consistency.status == "changed_during_capture"


def test_expired_request_starts_no_window_group_calls() -> None:
    provider = ScriptedCatalog([], [])
    backend = RecordingWindowsBackend(provider, FixedClock())

    result = backend.capture_context(CaptureRequest("diagnostic", 10.0, WINDOWS))

    assert result.obtained_groups == frozenset()
    assert result.quality.errors == ("windows_capture_timed_out",)
    assert provider.read_calls == 0
    assert provider.capture_calls == 0


def test_window_group_exception_becomes_quality_degradation() -> None:
    provider = ScriptedCatalog([], [])
    backend = RecordingWindowsBackend(provider, FixedClock())

    result = backend.capture_context(CaptureRequest("diagnostic", 11.0, WINDOWS))

    assert result.obtained_groups == frozenset()
    assert result.quality.unavailable_fields == ("windows",)
    assert any("unexpected foreground read" in error for error in result.quality.errors)


def test_incomplete_enumeration_preserves_entries_but_not_active_identity() -> None:
    ref = make_window_ref(10, 20, 30)
    incomplete = catalog_capture(ref, "Fallback")
    incomplete = WindowCatalogCapture(
        catalog=incomplete.catalog,
        enumeration_succeeded=False,
        errors=("EnumWindows failed",),
    )
    provider = ScriptedCatalog([ref, ref], [incomplete])
    backend = RecordingWindowsBackend(provider, FixedClock())

    result = backend.capture_context(CaptureRequest("diagnostic", 11.0, WINDOWS))

    assert result.obtained_groups == frozenset()
    assert result.windows.windows[0].title == "Fallback"
    assert result.windows.active_window is None
    assert "windows" in result.quality.unavailable_fields


def input_plan(
    *ops: object,
    expected: WindowRef | None = None,
) -> ActionPlan:
    return ActionPlan(
        plan_id="test-plan",
        ops=ops,  # type: ignore[arg-type]
        source_utterance_id="test",
        risk="low",
        preconditions=ActionPreconditions(expected_active_window=expected),
    )


def test_preflight_mismatch_after_delay_sends_no_input() -> None:
    expected = make_window_ref(10, 20, 30)
    current = make_window_ref(11, 21, 31)
    provider = ScriptedCatalog([current], [])
    keyboard = RecordingKeyboard()
    backend = WindowsBackend(
        keyboard,
        context_config=ContextConfig(),
        window_catalog=provider,
    )

    result = backend.execute(input_plan(OpSleep(0), OpKeyTap(Chord("a")), expected=expected))

    assert result.status == "precondition_failed"
    assert result.executed_ops == 0
    assert result.total_ops == 1
    assert keyboard.batches == []
    assert provider.read_calls == 1
    assert "compared=hwnd" in result.details


def test_no_expected_window_skips_preflight() -> None:
    provider = ScriptedCatalog([], [])
    keyboard = RecordingKeyboard()
    backend = WindowsBackend(
        keyboard,
        context_config=ContextConfig(),
        window_catalog=provider,
    )

    result = backend.execute(input_plan(OpKeyTap(Chord("a"))))

    assert result.status == "success"
    assert keyboard.batches == [2]
    assert provider.read_calls == 0


def test_focus_change_after_execution_starts_does_not_trigger_second_read() -> None:
    expected = make_window_ref(10, 20, 30)
    later = make_window_ref(11, 21, 31)
    provider = ScriptedCatalog([expected, later], [])
    keyboard = RecordingKeyboard()
    backend = WindowsBackend(
        keyboard,
        context_config=ContextConfig(),
        window_catalog=provider,
    )

    result = backend.execute(
        input_plan(
            OpKeyTap(Chord("a")),
            OpKeyTap(Chord("b")),
            expected=expected,
        )
    )

    assert result.status == "success"
    assert keyboard.batches == [2, 2]
    assert provider.read_calls == 1


class BlockingCaptureBackend(DryRunBackend):
    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()
        self.capture_thread: threading.Thread | None = None

    def capture_context(self, request: CaptureRequest) -> PlatformContextSnapshot:
        self.capture_thread = threading.current_thread()
        self.started.set()
        try:
            self.release.wait()
            return super().capture_context(request)
        finally:
            self.finished.set()


def test_show_context_raw_capture_is_bounded_and_runs_on_capture_service_worker() -> None:
    backend = BlockingCaptureBackend()
    inspector = ContextInspector(
        backend,
        ContextConfig(capture_timeout_ms=30, max_capture_threads=2),
    )
    started = time.perf_counter()
    try:
        result = inspector.capture(raw=True)
        elapsed = time.perf_counter() - started

        assert backend.started.is_set()
        assert backend.capture_thread is not threading.current_thread()
        assert elapsed < 0.5
        assert result.source == "diagnostic_raw"
        assert len(result.snapshot.quality.errors) == 1
        detail = result.snapshot.quality.errors[0]
        assert detail.startswith("capture_timeout: capture deadline expired")
        assert "last_stage=backend.capture_context" in detail
        assert "live_workers=1/2" in detail
        assert "abandoned_live_workers=1" in detail
    finally:
        backend.release.set()
        assert backend.finished.wait(timeout=1)
        inspector.close()


def test_show_context_json_keeps_non_console_uia_text_ascii_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output: list[str] = []
    monkeypatch.setattr(show_context.typer, "echo", output.append)
    capture = show_context.DiagnosticCapture(
        snapshot=ContextSnapshot(
            selection=SelectionContext(text="\ufffc"),
            document=DocumentContext(
                title="Document",
                full_text="document \ufffc",
                full_text_available=True,
            ),
            surrounding_text=SurroundingTextContext(selected="\ufffc"),
        ),
        source="diagnostic_raw",
        requested_groups=frozenset(CaptureGroup),
        obtained_groups=frozenset(CaptureGroup),
        foreground_consistent=True,
        barrier_wait_ms=0.0,
    )

    show_context._print_json(
        capture,
        policy=SensitiveDebugPolicy(allow_sensitive_transcript_text=True),
    )

    assert len(output) == 1
    assert "\\ufffc" in output[0]
    assert "\ufffc" not in output[0]
    payload = json.loads(output[0])
    assert payload["selection"]["text"] == "\ufffc"
    assert payload["document"]["title"] == "Document"
    assert payload["document"]["full_text"] == "document \ufffc"
    assert payload["document"]["full_text_available"] is True
    assert payload["surrounding_text"]["selected"] == "\ufffc"


def test_show_context_human_preview_escapes_text_outside_console_encoding() -> None:
    preview = show_context._text_preview("before \ufffc after", encoding="cp1252")

    assert "\\ufffc" in preview
    assert "\ufffc" not in preview


def test_show_context_before_preview_keeps_text_nearest_cursor() -> None:
    preview = show_context._text_preview(
        "discard this context before ends here",
        maximum=27,
        preserve_end=True,
    )

    assert preview == "'...context before ends here'"


def test_show_context_raw_view_escapes_text_outside_console_encoding(tmp_path: Path) -> None:
    output_path = tmp_path / "context.txt"
    capture = show_context.DiagnosticCapture(
        snapshot=ContextSnapshot(
            surrounding_text=SurroundingTextContext(after="after \ufffc"),
        ),
        source="diagnostic_raw",
        requested_groups=frozenset(CaptureGroup),
        obtained_groups=frozenset(CaptureGroup),
        foreground_consistent=True,
        barrier_wait_ms=0.0,
        raw_platform=PlatformContextSnapshot(
            surrounding_text=SurroundingTextContext(after="raw \ufffc"),
        ),
    )
    with output_path.open("w", encoding="cp1252") as stream:
        console = show_context.Console(file=stream, force_terminal=False, width=160)

        show_context._render_capture(
            console,
            capture,
            raw=True,
            policy=SensitiveDebugPolicy(allow_sensitive_transcript_text=True),
        )

    rendered = output_path.read_text(encoding="cp1252")
    assert "\\ufffc" in rendered
    assert "\ufffc" not in rendered


def test_show_context_defaults_to_redacted_text_and_reports_mixed_strategy() -> None:
    secret = "private context value"
    capture = show_context.DiagnosticCapture(
        snapshot=ContextSnapshot(
            selection=SelectionContext(text=secret, text_hash="forbidden-hash"),
            document=DocumentContext(
                full_text=secret,
                full_text_available=True,
            ),
            surrounding_text=SurroundingTextContext(selected=secret),
        ),
        source="diagnostic",
        requested_groups=frozenset(CaptureGroup),
        obtained_groups=frozenset(CaptureGroup),
        foreground_consistent=True,
        barrier_wait_ms=0.0,
    )

    payload = show_context._capture_payload(capture)

    assert payload["recognition_strategy"] == "mixed"
    assert payload["selection"]["text"] == ""
    assert payload["selection"]["text_hash"] is None
    assert payload["document"]["full_text"] == ""
    assert payload["surrounding_text"]["selected"] == ""
    assert secret not in repr(payload)

    visible = show_context._capture_payload(
        capture,
        policy=SensitiveDebugPolicy(allow_sensitive_transcript_text=True),
    )
    assert visible["document"]["full_text"] == secret

    # Observe-only: password focus no longer overrides the opted-in policy
    # (see AGENTS.md core design decision).
    password_capture = replace(
        capture,
        snapshot=replace(
            capture.snapshot,
            focus=FocusContext(is_password=True),
        ),
    )
    password = show_context._capture_payload(
        password_capture,
        policy=SensitiveDebugPolicy(allow_sensitive_transcript_text=True),
    )
    assert password["document"]["full_text"] == secret
    assert password["focus"]["is_password"] is True


def test_show_context_raw_capture_adjudicates_docs_shell_but_keeps_raw_dump() -> None:
    docs_ref = WindowRef("dryrun", "docs-window")
    info = WindowInfo(
        ref=docs_ref,
        title="Notes - Google Docs - Google Chrome",
        app_name="chrome",
        is_active=True,
        is_visible=True,
        z_order=0,
    )
    shell_text = "Document content\n\ufffc\n\ufffc\nBanner hidden \n\ufffc"
    docs_context = replace(
        DryRunBackend().platform_context,
        windows=WindowCatalog(active_window=docs_ref, windows=(info,)),
        document=DocumentContext(full_text=shell_text, full_text_available=True),
        surrounding_text=SurroundingTextContext(before="Banner hidden "),
    )
    backend = DryRunBackend(
        platform_context=docs_context,
        current_foreground_stamp=docs_ref,
    )
    inspector = ContextInspector(backend, ContextConfig())
    try:
        result = inspector.capture(raw=True)
    finally:
        inspector.close()

    assert result.snapshot.document is None
    assert result.snapshot.surrounding_text is None
    assert [hint.id for hint in result.snapshot.quality.hints] == [DOCS_DEGRADED_HINT_ID]
    assert result.raw_platform is not None
    assert result.raw_platform.document is not None
    assert result.raw_platform.document.full_text == shell_text


def test_show_context_raw_capture_keeps_sheets_observed_editability() -> None:
    sheets_ref = WindowRef("windows", "sheets-window")
    info = WindowInfo(
        ref=sheets_ref,
        title="Budget - Google Sheets - Google Chrome",
        app_name="chrome",
        is_active=True,
        is_visible=True,
    )
    sheets_context = replace(
        DryRunBackend().platform_context,
        platform=PlatformContext(backend="windows"),
        windows=WindowCatalog(active_window=sheets_ref, windows=(info,)),
        focus=FocusContext(
            role="data_item (50029)",
            is_editable=False,
            is_password=False,
            owner_window=sheets_ref,
        ),
        foreground_consistent=True,
    )
    backend = DryRunBackend(
        platform_context=sheets_context,
        current_foreground_stamp=sheets_ref,
    )
    inspector = ContextInspector(backend, ContextConfig())
    try:
        result = inspector.capture(raw=True)
    finally:
        inspector.close()

    assert result.snapshot.focus is not None
    assert result.snapshot.focus.is_editable is True
    assert result.snapshot.focus.text_entry_mode == "replace_entire_target"
    assert [hint.id for hint in result.snapshot.quality.hints] == [
        GRIDCELL_KEYBOARD_EDITABLE_HINT_ID,
        GRIDCELL_FRESH_ENTRY_HINT_ID,
    ]
    assert result.raw_platform is not None
    assert result.raw_platform.focus is not None
    assert result.raw_platform.focus.is_editable is False
    assert result.raw_platform.focus.text_entry_mode is None
    payload = show_context._capture_payload(result)
    assert payload["focus"]["is_editable"] is True
    assert payload["focus"]["text_entry_mode"] == "replace_entire_target"
    assert payload["raw_platform"]["focus"]["is_editable"] is False
    assert payload["raw_platform"]["focus"]["text_entry_mode"] is None


def test_show_context_render_includes_quality_hints() -> None:
    hint = ContextHint(
        id=DOCS_DEGRADED_HINT_ID,
        severity="warning",
        rule_id="google_docs_degraded_a11y",
        app_name="chrome",
    )
    capture = show_context.DiagnosticCapture(
        snapshot=ContextSnapshot(quality=ContextQuality(hints=(hint,))),
        source="diagnostic_raw",
        requested_groups=frozenset(CaptureGroup),
        obtained_groups=frozenset(CaptureGroup),
        foreground_consistent=True,
        barrier_wait_ms=0.0,
    )
    stream = io.StringIO()
    console = show_context.Console(file=stream, force_terminal=False, width=200)

    show_context._render_capture(console, capture, raw=False)

    rendered = stream.getvalue()
    assert f"hints: {DOCS_DEGRADED_HINT_ID}(warning)@chrome" in rendered
