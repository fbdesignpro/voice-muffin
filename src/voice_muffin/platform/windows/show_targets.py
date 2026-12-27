# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import ctypes
import math
import queue
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import CancelledError
from ctypes import wintypes
from dataclasses import dataclass
from functools import partial
from typing import Any, Protocol, TypeVar, cast

from voice_muffin.context.model import ElementRef, Rect, WindowRef
from voice_muffin.core.config import (
    SHOW_MAX_TARGETS_LIMIT,
    ContextConfig,
    ShowConfig,
)
from voice_muffin.core.show_numbers import show_target_numbers
from voice_muffin.platform.show_targets import (
    ExcludedWindow,
    GenerationSampler,
    InputEvidence,
    InputEvidenceSampler,
    InputObservationSource,
    MonotonicClock,
    PhysicalPoint,
    ProgressiveShowTargetCapture,
    ShowCaptureStage,
    ShowTarget,
    ShowTargetCapture,
    ShowTargetEnumerator,
    ShowTargetValidation,
    excluded_window_handles,
    intersect_rect,
    point_in_rect,
    sample_rect_points,
    subtract_rects,
)
from voice_muffin.platform.windows.uia import (
    _UIA_E_TIMEOUT,
    ComtypesDefinitions,
    ComtypesLoader,
    Ole32Protocol,
    ProviderInvoker,
    RawOle32,
    UiaCaptureAbort,
    _exception_hresult,
    decode_element_ref,
    encode_element_ref,
    normalize_runtime_id,
    own_uia_pointer,
    release_uia_pointers,
    uia_control_type_name,
    uia_primitive_diagnostic,
)
from voice_muffin.platform.windows.window_catalog import (
    CtypesWindowApi,
    WindowApi,
    make_window_ref,
    parse_window_ref,
)

_S_OK = 0
_S_FALSE = 1
_PER_MONITOR_AWARE_V2 = -4
_MAX_DIAGNOSTICS = 128
_MAX_DIAGNOSTIC_LENGTH = 512
_MAX_UIA_NODES = 50_000
_MAX_HIT_ANCESTORS = 64
_MAX_ABSOLUTE_COORDINATE = 1 << 30
_TREE_SCOPE_ELEMENT = 1
_TREE_SCOPE_DESCENDANTS = 4
# UIA work is provider-RPC-bound. A small fixed pool overlaps independent
# windows without flooding fragile providers or multiplying abandoned workers.
_MAX_OWNER_WORKERS = 4
# Chromium's UIA provider slows sharply under wider concurrent point probes;
# three workers are the measured balance after bounding each preferred-point proof.
_MAX_HIT_WORKERS = 3

# Controls with a direct physical action in their ordinary visible body.
_ACTIONABLE_CONTROL_TYPES = frozenset(
    {
        50000,  # button
        50002,  # check box
        50003,  # combo box
        50004,  # edit
        50005,  # hyperlink
        50007,  # list item
        50011,  # menu item
        50013,  # radio button
        50014,  # scroll bar
        50015,  # slider
        50016,  # spinner
        50019,  # tab item
        50024,  # tree item
        50027,  # thumb
        50029,  # data item
        50031,  # split button
        50039,  # semantic zoom
        50040,  # app bar
    }
)
_FOCUSABLE_ACTION_ROLES = frozenset(
    {
        50003,  # combo box
        50004,  # edit
        50007,  # list item
        50011,  # menu item
        50019,  # tab item
        50024,  # tree item
        50029,  # data item
        50030,  # document
    }
)
_PATTERN_ACTION_CONTROL_TYPES = frozenset(
    {
        50006,  # image
        50020,  # text
        50025,  # custom
        50035,  # header item
    }
)
# UI Automation exposes pattern availability through standard property IDs;
# IUIAutomationElement does not generate CurrentIs* convenience properties.
_ACTIONABLE_PATTERN_PROPERTIES = (
    ("invoke", 30031),
    ("toggle", 30041),
    ("selection_item", 30036),
    ("expand_collapse", 30028),
    ("range_value", 30033),
    ("scroll_item", 30035),
)
_SHOW_CACHED_PROPERTY_IDS = (
    30000,  # runtime ID
    30001,  # bounding rectangle
    30003,  # control type
    30009,  # keyboard focusable
    30010,  # enabled
    30014,  # clickable point
    30016,  # control element
    30022,  # offscreen
    *(property_id for _name, property_id in _ACTIONABLE_PATTERN_PROPERTIES),
)
_T = TypeVar("_T")


class ThreadDpiAwareness(Protocol):
    def enter_per_monitor_v2(self) -> object: ...

    def restore(self, previous: object) -> None: ...


class ShowUiaSession(Protocol):
    @property
    def diagnostics(self) -> tuple[str, ...]: ...

    @property
    def truncated(self) -> bool: ...

    def iter_candidates(
        self,
        hwnd: int,
        deadline_monotonic: float,
    ) -> Iterator[UiaShowCandidate]: ...

    def element_matches_point(
        self,
        runtime_id: tuple[int, ...],
        point: PhysicalPoint,
        deadline_monotonic: float,
    ) -> bool: ...

    def close(self) -> None: ...


class ShowUiaProvider(Protocol):
    @property
    def available(self) -> bool: ...

    @property
    def preload_diagnostic(self) -> str: ...

    def open(self, deadline_monotonic: float) -> ShowUiaSession: ...


@dataclass(frozen=True)
class UiaShowCandidate:
    """Primitive UIA evidence detached from every live COM pointer."""

    runtime_id: tuple[int, ...] | None
    control_type_id: int | None
    rect: Rect | None
    is_enabled: bool | None
    is_offscreen: bool | None
    is_control_element: bool | None
    is_keyboard_focusable: bool | None
    has_actionable_pattern: bool | None
    uia_preorder_index: int
    clickable_point: PhysicalPoint | None = None
    diagnostics: tuple[str, ...] = ()


@dataclass(frozen=True)
class _WindowRecord:
    hwnd: int
    bounds: Rect
    z_order: int
    ref: WindowRef | None
    is_foreground: bool
    target_owner: bool


@dataclass(frozen=True)
class _AcceptedTarget:
    window_ref: WindowRef
    runtime_id: tuple[int, ...]
    control_type_id: int
    rect: Rect
    visible_rect: Rect
    click_point: PhysicalPoint
    window_rank: int
    uia_preorder_index: int


@dataclass(frozen=True)
class _PendingTarget:
    window_ref: WindowRef
    runtime_id: tuple[int, ...]
    control_type_id: int
    rect: Rect
    fragments: tuple[Rect, ...]
    expected_hwnd: int
    window_rank: int
    uia_preorder_index: int
    preferred_point: PhysicalPoint | None


@dataclass(frozen=True)
class _OwnerDiscovery:
    targets: tuple[_PendingTarget, ...]
    candidates_seen: int
    discovery_filter_ms: int


@dataclass(frozen=True)
class _FrozenCaptureState:
    targets: tuple[_AcceptedTarget, ...]
    foreground_window: WindowRef | None
    considered_window_count: int
    captured_window_count: int
    candidates_seen: int
    omitted_disabled: int
    omitted_geometry: int
    omitted_occluded: int
    omitted_hit_test: int
    truncated: bool
    diagnostics: tuple[str, ...]


class _CaptureState:
    """Capture-local publication gate; abandonment prevents cross-capture leaks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._foreground_ready = threading.Event()
        self._frozen = False
        self._targets: list[_AcceptedTarget] = []
        self._foreground_window: WindowRef | None = None
        self._considered_window_count = 0
        self._captured_window_count = 0
        self._candidates_seen = 0
        self._omitted_disabled = 0
        self._omitted_geometry = 0
        self._omitted_occluded = 0
        self._omitted_hit_test = 0
        self._truncated = False
        self._diagnostics: list[str] = []

    def set_windows(
        self,
        foreground_window: WindowRef | None,
        considered_window_count: int,
    ) -> None:
        with self._lock:
            if self._frozen:
                return
            self._foreground_window = foreground_window
            self._considered_window_count = considered_window_count

    def candidate_seen(self) -> None:
        self._increment("_candidates_seen")

    def omitted_disabled(self) -> None:
        self._increment("_omitted_disabled")

    def omitted_geometry(self) -> None:
        self._increment("_omitted_geometry")

    def omitted_occluded(self) -> None:
        self._increment("_omitted_occluded")

    def omitted_hit_test(self) -> None:
        self._increment("_omitted_hit_test")

    def window_captured(self) -> None:
        self._increment("_captured_window_count")

    def foreground_captured(self) -> None:
        """Signal only after rank zero can no longer accept another target."""

        with self._lock:
            publish = not self._frozen and not self._foreground_ready.is_set()
        if publish:
            self._foreground_ready.set()

    @property
    def foreground_ready(self) -> threading.Event:
        return self._foreground_ready

    def accept(self, target: _AcceptedTarget) -> int:
        with self._lock:
            if self._frozen:
                return len(self._targets)
            self._targets.append(target)
            return len(self._targets)

    def truncate(self, diagnostic: str | None = None) -> None:
        with self._lock:
            if self._frozen:
                return
            self._truncated = True
            if diagnostic:
                self._append_diagnostic_locked(diagnostic)

    def diagnostic(self, value: str) -> None:
        with self._lock:
            if not self._frozen:
                self._append_diagnostic_locked(value)

    def freeze(
        self,
        *,
        timed_out: bool,
    ) -> _FrozenCaptureState:
        with self._lock:
            if timed_out:
                self._truncated = True
                self._append_diagnostic_locked("show_target_capture_timeout")
            self._frozen = True
            return self._snapshot_locked()

    def snapshot(self) -> _FrozenCaptureState:
        """Copy current evidence without closing the publication gate."""

        with self._lock:
            return self._snapshot_locked()

    def _increment(self, name: str) -> None:
        with self._lock:
            if not self._frozen:
                setattr(self, name, int(getattr(self, name)) + 1)

    def _append_diagnostic_locked(self, value: str) -> None:
        bounded = _bounded_diagnostic(value)
        if (
            bounded
            and bounded not in self._diagnostics
            and len(self._diagnostics) < _MAX_DIAGNOSTICS
        ):
            self._diagnostics.append(bounded)

    def _snapshot_locked(self) -> _FrozenCaptureState:
        return _FrozenCaptureState(
            targets=tuple(self._targets),
            foreground_window=self._foreground_window,
            considered_window_count=self._considered_window_count,
            captured_window_count=min(
                self._captured_window_count,
                self._considered_window_count,
            ),
            candidates_seen=self._candidates_seen,
            omitted_disabled=self._omitted_disabled,
            omitted_geometry=self._omitted_geometry,
            omitted_occluded=self._omitted_occluded,
            omitted_hit_test=self._omitted_hit_test,
            truncated=self._truncated,
            diagnostics=tuple(self._diagnostics),
        )


class _WindowsProgressiveShowTargetCapture:
    """Own one deadline-bounded capture and expose its stable rank-zero prefix."""

    def __init__(
        self,
        enumerator: WindowsShowTargetEnumerator,
        max_targets: int,
        deadline_monotonic: float,
        excluded: frozenset[int],
    ) -> None:
        self._enumerator = enumerator
        self._max_targets = max_targets
        self._started = enumerator._monotonic()
        self._deadline = deadline_monotonic
        self._excluded = excluded
        self._evidence_before = enumerator._evidence.before_capture()
        self._state = _CaptureState()
        verification = str(enumerator._verify_targets).lower()
        self._state.diagnostic(
            "show_target_capture_verification:"
            f"enabled={verification}:ownership={verification}:"
            f"uia_identity={verification}"
        )
        self._capture_done = threading.Event()
        self._wake_finalizer = threading.Event()
        self._final_ready = threading.Event()
        self._cancelled = threading.Event()
        self._lock = threading.Lock()
        self._foreground_result: ShowTargetCapture | None = None
        self._foreground_sampled = False
        self._final_result: ShowTargetCapture | None = None
        self._final_error: BaseException | None = None
        self._callbacks: list[Callable[[], None]] = []
        self._thread = threading.Thread(
            target=self._run,
            name="voice-muffin-show-progressive-capture",
            daemon=True,
        )
        self._thread.start()

    @property
    def started_at_monotonic(self) -> float:
        return self._started

    @property
    def deadline_monotonic(self) -> float:
        return self._deadline

    @property
    def final_done(self) -> bool:
        return self._final_ready.is_set()

    def wait_foreground(self) -> ShowTargetCapture | None:
        while not self._state.foreground_ready.is_set():
            if self._final_ready.is_set() or self._cancelled.is_set():
                return None
            remaining = max(0.0, self._deadline - self._enumerator._monotonic())
            if remaining <= 0:
                self._final_ready.wait()
                return None
            self._state.foreground_ready.wait(min(0.02, remaining))
        with self._lock:
            if self._foreground_sampled:
                return self._foreground_result
            self._foreground_sampled = True
            if self._cancelled.is_set():
                return None
            captured_at = self._enumerator._monotonic()
            evidence = self._enumerator._evidence.after_capture(
                self._evidence_before
            )
            self._foreground_result = _build_target_capture(
                self._state.snapshot(),
                self._max_targets,
                self._started,
                captured_at,
                evidence,
                capture_stage="foreground",
                foreground_only=True,
            )
            return self._foreground_result

    def final_result(self) -> ShowTargetCapture:
        self._final_ready.wait()
        with self._lock:
            if self._final_error is not None:
                raise self._final_error
            if self._final_result is None:
                raise RuntimeError("Show target capture completed without a result")
            return self._final_result

    def add_done_callback(self, callback: Callable[[], None]) -> None:
        if not callable(callback):
            raise TypeError("Show capture completion callback must be callable")
        invoke = False
        with self._lock:
            if self._final_ready.is_set():
                invoke = not self._cancelled.is_set()
            else:
                self._callbacks.append(callback)
        if invoke:
            callback()

    def cancel(self) -> None:
        if self._cancelled.is_set():
            return
        self._cancelled.set()
        self._state.diagnostic("show_target_capture_cancelled")
        self._wake_finalizer.set()

    def _run(self) -> None:
        worker = threading.Thread(
            target=self._run_capture,
            name="voice-muffin-show-targets",
            daemon=True,
        )
        worker.start()
        remaining = max(0.0, self._deadline - self._enumerator._monotonic())
        if math.isinf(remaining):
            self._wake_finalizer.wait()
        else:
            self._wake_finalizer.wait(remaining)
        cancelled = self._cancelled.is_set()
        completed = self._capture_done.is_set()
        frozen = self._state.freeze(timed_out=not completed and not cancelled)
        callbacks: tuple[Callable[[], None], ...] = ()
        try:
            if cancelled:
                raise CancelledError("Show target capture was cancelled")
            captured_at = self._enumerator._monotonic()
            evidence = self._enumerator._evidence.after_capture(
                self._evidence_before
            )
            result = _build_target_capture(
                frozen,
                self._max_targets,
                self._started,
                captured_at,
                evidence,
                capture_stage="final",
            )
            with self._lock:
                self._final_result = result
                callbacks = tuple(self._callbacks)
                self._callbacks.clear()
                self._final_ready.set()
        except BaseException as error:
            with self._lock:
                self._final_error = error
                if not self._cancelled.is_set():
                    callbacks = tuple(self._callbacks)
                self._callbacks.clear()
                self._final_ready.set()
        for callback in callbacks:
            if self._cancelled.is_set():
                break
            try:
                callback()
            except BaseException as error:
                # Completion observers are isolated from capture worker cleanup.
                self._state.diagnostic(
                    uia_primitive_diagnostic(
                        "show_target_completion_callback",
                        error,
                    )
                )

    def _run_capture(self) -> None:
        try:
            self._enumerator._capture_worker(
                self._state,
                self._deadline,
                self._excluded,
                self._cancelled,
            )
        except BaseException as error:
            self._state.diagnostic(
                uia_primitive_diagnostic("show_target_worker", error)
            )
        finally:
            self._capture_done.set()
            self._wake_finalizer.set()


class WindowsShowTargetEnumerator:
    """Deadline-bounded Windows discovery with physical-pixel hit-test proof."""

    def __init__(
        self,
        window_api: WindowApi,
        uia_provider: ShowUiaProvider,
        ole32: Ole32Protocol,
        dpi_awareness: ThreadDpiAwareness,
        *,
        min_target_px: int,
        validation_timeout_ms: int,
        background_discovery_grace_ms: int = 1000,
        verify_targets: bool = True,
        generation_sampler: GenerationSampler | None = None,
        input_source: InputObservationSource | None = None,
        monotonic: MonotonicClock = time.monotonic,
    ) -> None:
        if (
            not isinstance(min_target_px, int)
            or isinstance(min_target_px, bool)
            or min_target_px <= 0
        ):
            raise ValueError("min_target_px must be a positive integer")
        if (
            not isinstance(validation_timeout_ms, int)
            or isinstance(validation_timeout_ms, bool)
            or validation_timeout_ms <= 0
        ):
            raise ValueError("validation_timeout_ms must be a positive integer")
        if (
            not isinstance(background_discovery_grace_ms, int)
            or isinstance(background_discovery_grace_ms, bool)
            or background_discovery_grace_ms <= 0
        ):
            raise ValueError(
                "background_discovery_grace_ms must be a positive integer"
            )
        if not isinstance(verify_targets, bool):
            raise TypeError("verify_targets must be a boolean")
        self._window_api = window_api
        self._uia_provider = uia_provider
        self._ole32 = ole32
        self._dpi_awareness = dpi_awareness
        self._min_target_px = min_target_px
        self._validation_timeout_ms = validation_timeout_ms
        self._background_discovery_grace_ms = background_discovery_grace_ms
        self._verify_targets = verify_targets
        self._monotonic = monotonic
        self._owner_worker_slots = threading.BoundedSemaphore(_MAX_OWNER_WORKERS)
        self._hit_worker_slots = threading.BoundedSemaphore(_MAX_HIT_WORKERS)
        # Concurrent CUIAutomation construction is unreliable on some machines;
        # serialize only object creation, never the provider-bound tree walks.
        self._uia_open_lock = threading.Lock()
        selected_generation = generation_sampler
        if selected_generation is None and input_source is not None:
            selected_generation = input_source.generation
        self._evidence = InputEvidenceSampler(selected_generation, input_source)

    @property
    def available(self) -> bool:
        return self._uia_provider.available

    def enumerate(
        self,
        max_targets: int,
        deadline_monotonic: float,
        excluded_windows: Sequence[ExcludedWindow] = (),
    ) -> ShowTargetCapture:
        return self.begin_enumeration(
            max_targets,
            deadline_monotonic,
            excluded_windows,
        ).final_result()

    def begin_enumeration(
        self,
        max_targets: int,
        deadline_monotonic: float,
        excluded_windows: Sequence[ExcludedWindow] = (),
    ) -> ProgressiveShowTargetCapture:
        if not isinstance(max_targets, int) or isinstance(max_targets, bool):
            raise TypeError("max_targets must be an integer")
        if max_targets <= 0:
            raise ValueError("max_targets must be positive")
        if max_targets > SHOW_MAX_TARGETS_LIMIT:
            raise ValueError(
                "max_targets exceeds the reviewed maximum of "
                f"{SHOW_MAX_TARGETS_LIMIT}"
            )
        if not isinstance(deadline_monotonic, int | float) or isinstance(
            deadline_monotonic,
            bool,
        ):
            raise TypeError("deadline_monotonic must be numeric")
        return _WindowsProgressiveShowTargetCapture(
            self,
            max_targets,
            deadline_monotonic,
            excluded_window_handles(excluded_windows),
        )

    def validate(
        self,
        target: ShowTarget,
        excluded_windows: Sequence[ExcludedWindow] = (),
    ) -> ShowTargetValidation:
        parsed = parse_window_ref(target.window_ref)
        decoded = decode_element_ref(target.element_ref.opaque_id)
        if parsed is None or decoded is None:
            return "unavailable"
        expected_hwnd = parsed[0]
        encoded_owner, runtime_id = decoded
        if encoded_owner != target.window_ref.opaque_id:
            return "element_mismatch"
        excluded = excluded_window_handles(excluded_windows)
        if expected_hwnd in excluded:
            return "owner_mismatch"
        deadline = self._monotonic() + self._validation_timeout_ms / 1000
        done = threading.Event()
        result: list[ShowTargetValidation] = []

        def run() -> None:
            status: ShowTargetValidation = "unavailable"
            previous: object | None = None
            initialized = False
            session: ShowUiaSession | None = None
            try:
                previous = self._dpi_awareness.enter_per_monitor_v2()
                hresult = self._ole32.co_initialize_mta()
                if hresult not in {_S_OK, _S_FALSE}:
                    return
                initialized = True
                windows, _owners, _foreground = self._collect_windows(excluded, None)
                actual = self._root_window_at_point(target.click_point, windows, excluded)
                if actual != expected_hwnd:
                    status = "owner_mismatch"
                    return
                session = self._uia_provider.open(deadline)
                status = (
                    "valid"
                    if session.element_matches_point(
                        runtime_id,
                        target.click_point,
                        deadline,
                    )
                    else "element_mismatch"
                )
            except BaseException:
                status = "unavailable"
            finally:
                if session is not None:
                    try:
                        session.close()
                    except BaseException:
                        status = "unavailable"
                if initialized:
                    try:
                        self._ole32.co_uninitialize()
                    except BaseException:
                        status = "unavailable"
                if previous is not None:
                    try:
                        self._dpi_awareness.restore(previous)
                    except BaseException:
                        status = "unavailable"
                result.append(status)
                done.set()

        threading.Thread(
            target=run,
            name="voice-muffin-show-target-validation",
            daemon=True,
        ).start()
        remaining = max(0.0, deadline - self._monotonic())
        if remaining > 0:
            done.wait(remaining)
        return result[0] if done.is_set() and result else "unavailable"

    def _capture_worker(
        self,
        state: _CaptureState,
        deadline: float,
        excluded: frozenset[int],
        cancel: threading.Event,
    ) -> None:
        """Snapshot desktop geometry, then coordinate independent owner walks."""

        started = self._monotonic()
        background_start = threading.Event()
        previous: object | None = None
        try:
            previous = self._dpi_awareness.enter_per_monitor_v2()
            if cancel.is_set():
                return
            if self._monotonic() >= deadline:
                state.truncate("show_target_deadline_expired:window_capture")
                return
            windows, owners, foreground = self._collect_windows(excluded, state)
            state.set_windows(foreground, len(owners))
            if not owners or not owners[0][1].is_foreground:
                state.foreground_captured()
                background_start.set()
            if cancel.is_set():
                return
            if self._monotonic() >= deadline:
                state.truncate("show_target_deadline_expired:uia_open")
                return
            self._capture_owners_parallel(
                state,
                owners,
                windows,
                excluded,
                started,
                deadline,
                cancel,
                background_start,
            )
        except BaseException as error:
            state.diagnostic(uia_primitive_diagnostic("show_target_capture", error))
        finally:
            if previous is not None:
                try:
                    self._dpi_awareness.restore(previous)
                except BaseException as error:
                    state.diagnostic(
                        uia_primitive_diagnostic("show_target_dpi_restore", error)
                    )

    def _capture_owners_parallel(
        self,
        state: _CaptureState,
        owners: tuple[tuple[int, _WindowRecord], ...],
        windows: tuple[_WindowRecord, ...],
        excluded: frozenset[int],
        started: float,
        deadline: float,
        cancel: threading.Event,
        background_start: threading.Event,
    ) -> None:
        """Pipeline concurrent owner walks into concurrent physical hit tests."""

        if not owners:
            return
        statuses = ["pending"] * len(owners)
        discoveries: list[_OwnerDiscovery | None] = [None] * len(owners)
        owner_hit_completed = [0] * len(owners)
        owner_hit_failed = [0] * len(owners)
        owner_hit_seconds = [0.0] * len(owners)
        owner_accepted = [0] * len(owners)
        owner_capture_published = [False] * len(owners)
        status_lock = threading.Lock()
        foreground_owner_queue: queue.Queue[int] = queue.Queue()
        foreground_owner_queue.put_nowait(0)
        background_owner_queue: queue.Queue[int] = queue.Queue()
        # A foreground-only UIA session exits after rank zero; background
        # sessions keep the continuation moving without retaining that capacity.
        for owner_index in range(1, len(owners)):
            background_owner_queue.put_nowait(owner_index)
        hit_queue: queue.PriorityQueue[
            tuple[int, int, int, tuple[int, ...], _PendingTarget]
        ] = queue.PriorityQueue()
        discovery_done = threading.Event()

        requested_owner_workers = min(_MAX_OWNER_WORKERS, len(owners))
        owner_worker_diagnostics: list[list[str]] = [
            [] for _worker in range(requested_owner_workers)
        ]
        requested_hit_workers = _MAX_HIT_WORKERS
        hit_worker_diagnostics: list[list[str]] = [
            [] for _worker in range(requested_hit_workers)
        ]
        owner_start_gate = threading.Event()
        hit_start_gate = threading.Event()
        owner_workers: list[threading.Thread] = []
        hit_workers: list[threading.Thread] = []
        try:
            for worker_index in range(requested_owner_workers):
                if not self._owner_worker_slots.acquire(blocking=False):
                    state.diagnostic("show_target_owner_worker_capacity_exhausted")
                    break
                worker = threading.Thread(
                    target=self._run_owner_worker,
                    args=(
                        worker_index,
                        state,
                        (
                            foreground_owner_queue
                            if worker_index == 0
                            else background_owner_queue
                        ),
                        hit_queue,
                        owners,
                        statuses,
                        discoveries,
                        owner_capture_published,
                        status_lock,
                        owner_worker_diagnostics,
                        owner_start_gate,
                        windows,
                        excluded,
                        started,
                        deadline,
                        cancel,
                        background_start,
                    ),
                    name=f"voice-muffin-show-owner-{worker_index}",
                    daemon=True,
                )
                try:
                    worker.start()
                except BaseException:
                    self._owner_worker_slots.release()
                    raise
                owner_workers.append(worker)
            for worker_index in range(requested_hit_workers):
                if not self._hit_worker_slots.acquire(blocking=False):
                    state.diagnostic("show_target_hit_worker_capacity_exhausted")
                    break
                worker = threading.Thread(
                    target=self._run_hit_test_worker,
                    args=(
                        worker_index,
                        state,
                        hit_queue,
                        discovery_done,
                        statuses,
                        discoveries,
                        owner_hit_completed,
                        owner_hit_failed,
                        owner_hit_seconds,
                        owner_accepted,
                        owner_capture_published,
                        status_lock,
                        hit_worker_diagnostics,
                        hit_start_gate,
                        windows,
                        excluded,
                        deadline,
                        cancel,
                        worker_index == 0,
                    ),
                    name=f"voice-muffin-show-hit-{worker_index}",
                    daemon=True,
                )
                try:
                    worker.start()
                except BaseException:
                    self._hit_worker_slots.release()
                    raise
                hit_workers.append(worker)
        finally:
            owner_start_gate.set()
            hit_start_gate.set()
        state.diagnostic(
            "show_target_parallel_discovery:"
            f"workers={len(owner_workers)}:owners={len(owners)}"
        )

        for worker in owner_workers:
            if cancel.is_set():
                break
            worker.join(timeout=max(0.0, deadline - self._monotonic()))
        discovery_done.set()
        for worker in hit_workers:
            if cancel.is_set():
                break
            worker.join(timeout=max(0.0, deadline - self._monotonic()))

        with status_lock:
            frozen_statuses = tuple(statuses)
            frozen_discoveries = tuple(discoveries)
            frozen_owner_hit_completed = tuple(owner_hit_completed)
            frozen_owner_hit_failed = tuple(owner_hit_failed)
            frozen_owner_hit_seconds = tuple(owner_hit_seconds)
            frozen_owner_accepted = tuple(owner_accepted)
            frozen_owner_worker_diagnostics = tuple(
                tuple(values) for values in owner_worker_diagnostics
            )
            frozen_hit_worker_diagnostics = tuple(
                tuple(values) for values in hit_worker_diagnostics
            )
        deadline_expired = self._monotonic() >= deadline
        for owner_index, status in enumerate(frozen_statuses):
            if status != "completed":
                window_rank, owner = owners[owner_index]
                state.truncate(
                    "show_target_owner_incomplete:"
                    f"window_rank={window_rank}:hwnd={owner.hwnd}:status={status}"
                )
                if deadline_expired:
                    state.truncate("show_target_capture_timeout")
        for diagnostics in (
            *frozen_owner_worker_diagnostics,
            *frozen_hit_worker_diagnostics,
        ):
            for diagnostic in diagnostics:
                state.diagnostic(diagnostic)
        if any(worker.is_alive() for worker in owner_workers):
            state.truncate("show_target_parallel_worker_timeout")
        if any(worker.is_alive() for worker in hit_workers):
            state.truncate("show_target_parallel_hit_worker_timeout")

        total_hit_tests = sum(
            len(discovery.targets)
            for discovery in frozen_discoveries
            if discovery is not None
        )
        initial_hit_points = tuple(
            target.preferred_point or sample_rect_points(target.fragments[0])[0]
            for discovery in frozen_discoveries
            if discovery is not None
            for target in discovery.targets
        )
        state.diagnostic(
            "show_target_parallel_hit_testing:"
            f"workers={len(hit_workers)}:candidates={total_hit_tests}:"
            f"verification_enabled={str(self._verify_targets).lower()}:"
            f"unique_initial_points={len(set(initial_hit_points))}"
        )
        for owner_index, ((window_rank, owner), status, discovery) in enumerate(
            zip(owners, frozen_statuses, frozen_discoveries, strict=True)
        ):
            if status != "completed" or discovery is None:
                continue
            expected = len(discovery.targets)
            complete = (
                frozen_owner_hit_completed[owner_index] == expected
                and frozen_owner_hit_failed[owner_index] == 0
            )
            if complete:
                publish_capture = False
                with status_lock:
                    if not owner_capture_published[owner_index]:
                        owner_capture_published[owner_index] = True
                        publish_capture = True
                if publish_capture:
                    state.window_captured()
                    if owner_index == 0:
                        state.foreground_captured()
            else:
                state.truncate(
                    "show_target_owner_hit_tests_incomplete:"
                    f"window_rank={window_rank}:hwnd={owner.hwnd}"
                )
            preferred_count = sum(
                target.preferred_point is not None for target in discovery.targets
            )
            state.diagnostic(
                "show_target_owner_profile:"
                f"window_rank={window_rank}:hwnd={owner.hwnd}:"
                f"candidates={discovery.candidates_seen}:"
                f"point_jobs={expected}:"
                f"hit_tests={expected if self._verify_targets else 0}:"
                f"preferred_points={preferred_count}:"
                f"accepted={frozen_owner_accepted[owner_index]}:"
                f"discovery_filter_ms={discovery.discovery_filter_ms}:"
                "point_job_ms="
                f"{round(frozen_owner_hit_seconds[owner_index] * 1000)}:"
                "hit_test_ms="
                f"{round(frozen_owner_hit_seconds[owner_index] * 1000) if self._verify_targets else 0}"
            )
            if not complete and deadline_expired:
                state.truncate("show_target_capture_timeout")

    def _run_hit_test_worker(
        self,
        worker_index: int,
        state: _CaptureState,
        job_queue: queue.PriorityQueue[
            tuple[int, int, int, tuple[int, ...], _PendingTarget]
        ],
        discovery_done: threading.Event,
        owner_statuses: list[str],
        discoveries: list[_OwnerDiscovery | None],
        owner_hit_completed: list[int],
        owner_hit_failed: list[int],
        owner_hit_seconds: list[float],
        owner_accepted: list[int],
        owner_capture_published: list[bool],
        status_lock: threading.Lock,
        worker_diagnostics: list[list[str]],
        start_gate: threading.Event,
        windows: tuple[_WindowRecord, ...],
        excluded: frozenset[int],
        deadline: float,
        cancel: threading.Event,
        foreground_only: bool,
    ) -> None:
        """Select candidate points, optionally proving them in an MTA/UIA session."""

        previous: object | None = None
        initialized = False
        session: ShowUiaSession | None = None

        def diagnostic(value: str) -> None:
            with status_lock:
                worker_diagnostics[worker_index].append(value)

        try:
            previous = self._dpi_awareness.enter_per_monitor_v2()
            if self._verify_targets:
                hresult = self._ole32.co_initialize_mta()
                if hresult not in {_S_OK, _S_FALSE}:
                    diagnostic(
                        "show_target_mta_initialization_failed:"
                        f"hresult=0x{hresult:08X}"
                    )
                    return
                initialized = True
                session = self._open_uia_session(deadline)
            if not start_gate.wait(max(0.0, deadline - self._monotonic())):
                return
            while self._monotonic() < deadline and not cancel.is_set():
                if foreground_only and state.foreground_ready.is_set():
                    return
                try:
                    remaining = max(0.0, deadline - self._monotonic())
                    rank, preorder, owner_index, runtime_id, job = job_queue.get(
                        timeout=min(0.025, remaining)
                    )
                except queue.Empty:
                    if discovery_done.is_set():
                        return
                    continue
                if foreground_only and rank != 0:
                    # Reserve one UIA point session for rank zero until its full
                    # verified group is publishable, then release the slot entirely.
                    job_queue.put_nowait(
                        (rank, preorder, owner_index, runtime_id, job)
                    )
                    cancel.wait(min(0.002, remaining))
                    continue
                job_started = self._monotonic()
                job_completed = False
                abort_worker = False
                try:
                    verified = self._verify_fragments(
                        session,
                        job.runtime_id,
                        job.expected_hwnd,
                        job.fragments,
                        job.preferred_point,
                        windows,
                        excluded,
                        deadline,
                        cancel,
                    )
                except UiaCaptureAbort as error:
                    state.truncate(error.diagnostic)
                    abort_worker = True
                except BaseException as error:
                    state.diagnostic(
                        uia_primitive_diagnostic(
                            f"show_target_hit_test_{job.expected_hwnd}",
                            error,
                        )
                    )
                    state.truncate()
                else:
                    if verified is None:
                        state.omitted_hit_test()
                    else:
                        visible_rect, click_point = verified
                        state.accept(
                            _AcceptedTarget(
                                window_ref=job.window_ref,
                                runtime_id=job.runtime_id,
                                control_type_id=job.control_type_id,
                                rect=job.rect,
                                visible_rect=visible_rect,
                                click_point=click_point,
                                window_rank=job.window_rank,
                                uia_preorder_index=job.uia_preorder_index,
                            )
                        )
                        with status_lock:
                            owner_accepted[owner_index] += 1
                    job_completed = True
                finally:
                    publish_capture = False
                    with status_lock:
                        owner_hit_seconds[owner_index] += (
                            self._monotonic() - job_started
                        )
                        if job_completed:
                            owner_hit_completed[owner_index] += 1
                        else:
                            owner_hit_failed[owner_index] += 1
                        discovery = discoveries[owner_index]
                        if (
                            owner_statuses[owner_index] == "completed"
                            and discovery is not None
                            and owner_hit_failed[owner_index] == 0
                            and owner_hit_completed[owner_index]
                            == len(discovery.targets)
                            and not owner_capture_published[owner_index]
                        ):
                            owner_capture_published[owner_index] = True
                            publish_capture = True
                    if publish_capture:
                        state.window_captured()
                        if owner_index == 0:
                            state.foreground_captured()
                if abort_worker:
                    return
        except BaseException as error:
            diagnostic(uia_primitive_diagnostic("show_target_hit_worker", error))
        finally:
            if session is not None:
                for value in session.diagnostics:
                    diagnostic(value)
                if session.truncated:
                    state.truncate("show_target_uia_hit_test_truncated")
                try:
                    session.close()
                except BaseException as error:
                    diagnostic(uia_primitive_diagnostic("show_target_uia_close", error))
            if initialized:
                try:
                    self._ole32.co_uninitialize()
                except BaseException as error:
                    diagnostic(
                        uia_primitive_diagnostic(
                            "show_target_mta_uninitialize",
                            error,
                        )
                    )
            if previous is not None:
                try:
                    self._dpi_awareness.restore(previous)
                except BaseException as error:
                    diagnostic(
                        uia_primitive_diagnostic("show_target_dpi_restore", error)
                    )
            self._hit_worker_slots.release()

    def _run_owner_worker(
        self,
        worker_index: int,
        state: _CaptureState,
        owner_queue: queue.Queue[int],
        hit_queue: queue.PriorityQueue[
            tuple[int, int, int, tuple[int, ...], _PendingTarget]
        ],
        owners: tuple[tuple[int, _WindowRecord], ...],
        statuses: list[str],
        discoveries: list[_OwnerDiscovery | None],
        owner_capture_published: list[bool],
        status_lock: threading.Lock,
        worker_diagnostics: list[list[str]],
        start_gate: threading.Event,
        windows: tuple[_WindowRecord, ...],
        excluded: frozenset[int],
        started: float,
        deadline: float,
        cancel: threading.Event,
        background_start: threading.Event,
    ) -> None:
        """Own one MTA/UIA session and consume independent owner jobs."""

        previous: object | None = None
        initialized = False
        session: ShowUiaSession | None = None

        def diagnostic(value: str) -> None:
            with status_lock:
                worker_diagnostics[worker_index].append(value)

        try:
            previous = self._dpi_awareness.enter_per_monitor_v2()
            hresult = self._ole32.co_initialize_mta()
            if hresult not in {_S_OK, _S_FALSE}:
                diagnostic(
                    f"show_target_mta_initialization_failed:hresult=0x{hresult:08X}"
                )
                return
            initialized = True
            if self._monotonic() >= deadline:
                return
            if worker_index >= 1:
                # Give rank zero only a bounded share of the capture budget, so a
                # hung foreground provider cannot starve independent windows.
                grace = min(
                    self._background_discovery_grace_ms / 1000,
                    max(0.0, 0.25 * (deadline - started)),
                )
                background_start.wait(
                    min(grace, max(0.0, deadline - self._monotonic()))
                )
                if cancel.is_set() or self._monotonic() >= deadline:
                    return
            session = self._open_uia_session(deadline)
            if not start_gate.wait(max(0.0, deadline - self._monotonic())):
                return
            while self._monotonic() < deadline and not cancel.is_set():
                try:
                    owner_index = owner_queue.get_nowait()
                except queue.Empty:
                    return
                window_rank, owner = owners[owner_index]
                with status_lock:
                    statuses[owner_index] = "running"
                owner_started = self._monotonic()
                abort_worker = False
                owner_status = "failed"
                try:
                    discovery = self._discover_owner(
                        state,
                        session,
                        owner,
                        window_rank,
                        windows,
                        excluded,
                        deadline,
                        cancel,
                    )
                except UiaCaptureAbort as error:
                    state.truncate(error.diagnostic)
                    abort_worker = True
                except BaseException as error:
                    state.diagnostic(
                        uia_primitive_diagnostic(
                            f"show_target_owner_{owner.hwnd}",
                            error,
                        )
                    )
                    state.truncate()
                else:
                    if discovery is None:
                        state.truncate()
                    else:
                        publish_empty_capture = False
                        with status_lock:
                            discoveries[owner_index] = discovery
                            statuses[owner_index] = "completed"
                            if (
                                not discovery.targets
                                and not owner_capture_published[owner_index]
                            ):
                                owner_capture_published[owner_index] = True
                                publish_empty_capture = True
                        if publish_empty_capture:
                            state.window_captured()
                            if owner_index == 0:
                                state.foreground_captured()
                        for target in discovery.targets:
                            hit_queue.put_nowait(
                                (
                                    target.window_rank,
                                    target.uia_preorder_index,
                                    owner_index,
                                    target.runtime_id,
                                    target,
                                )
                            )
                        owner_status = "completed"
                finally:
                    for value in session.diagnostics:
                        state.diagnostic(value)
                    if session.truncated:
                        state.truncate("show_target_uia_walk_truncated")
                    state.diagnostic(
                        "show_target_owner_discovery_complete:"
                        f"worker={worker_index}:window_rank={window_rank}:"
                        f"hwnd={owner.hwnd}:"
                        f"capture_ms={round((self._monotonic() - owner_started) * 1000)}"
                    )
                    with status_lock:
                        statuses[owner_index] = owner_status
                    if owner_index == 0:
                        background_start.set()
                if abort_worker:
                    return
        except BaseException as error:
            diagnostic(uia_primitive_diagnostic("show_target_owner_worker", error))
        finally:
            if session is not None:
                try:
                    session.close()
                except BaseException as error:
                    diagnostic(uia_primitive_diagnostic("show_target_uia_close", error))
            if initialized:
                try:
                    self._ole32.co_uninitialize()
                except BaseException as error:
                    diagnostic(
                        uia_primitive_diagnostic(
                            "show_target_mta_uninitialize",
                            error,
                        )
                    )
            if previous is not None:
                try:
                    self._dpi_awareness.restore(previous)
                except BaseException as error:
                    diagnostic(
                        uia_primitive_diagnostic("show_target_dpi_restore", error)
                    )
            self._owner_worker_slots.release()

    def _open_uia_session(self, deadline: float) -> ShowUiaSession:
        """Serialize fragile COM construction without exceeding the capture budget."""

        remaining = max(0.0, deadline - self._monotonic())
        if remaining <= 0 or not self._uia_open_lock.acquire(timeout=remaining):
            raise UiaCaptureAbort("show_target_deadline_expired:uia_open_lock")
        try:
            if self._monotonic() >= deadline:
                raise UiaCaptureAbort("show_target_deadline_expired:uia_open")
            return self._uia_provider.open(deadline)
        finally:
            self._uia_open_lock.release()

    def _collect_windows(
        self,
        excluded: frozenset[int],
        state: _CaptureState | None,
    ) -> tuple[
        tuple[_WindowRecord, ...],
        tuple[tuple[int, _WindowRecord], ...],
        WindowRef | None,
    ]:
        """Capture complete occluder Z-order before foreground-first owner grouping."""

        foreground_hwnd = _safe_window_call(
            self._window_api.foreground_window,
            0,
            state,
            "foreground_window",
        )
        raw_order: tuple[int, ...] = _safe_window_call(
            self._window_api.enumerate_windows,
            cast(tuple[int, ...], ()),
            state,
            "enumerate_windows",
        )
        handles: list[int] = list(
            dict.fromkeys(hwnd for hwnd in raw_order if hwnd > 0)
        )
        if foreground_hwnd > 0 and foreground_hwnd not in handles:
            # An EnumWindows race has unknown Z placement; the tail is conservative.
            handles.append(foreground_hwnd)
        virtual_screen = _safe_window_call(
            self._window_api.virtual_screen_bounds,
            None,
            state,
            "virtual_screen_bounds",
        )
        if virtual_screen is None or virtual_screen.width <= 0 or virtual_screen.height <= 0:
            if state is not None:
                state.diagnostic("show_target_virtual_screen_unavailable")
            return (), (), None

        windows: list[_WindowRecord] = []
        foreground_ref: WindowRef | None = None
        for z_order, hwnd in enumerate(handles):
            if hwnd in excluded:
                continue
            visible = _safe_window_call(
                partial(self._window_api.is_window_visible, hwnd),
                False,
                state,
                f"window_{hwnd}_visible",
            )
            cloaked = _safe_window_call(
                partial(self._window_api.is_window_cloaked, hwnd),
                True,
                state,
                f"window_{hwnd}_cloaked",
            )
            minimized = _safe_window_call(
                partial(self._window_api.is_window_minimized, hwnd),
                True,
                state,
                f"window_{hwnd}_minimized",
            )
            bounds = _safe_window_call(
                partial(self._window_api.window_bounds, hwnd),
                None,
                state,
                f"window_{hwnd}_bounds",
            )
            if (
                not visible
                or cloaked
                or minimized
                or bounds is None
                or intersect_rect(bounds, virtual_screen) is None
            ):
                continue
            pid = _safe_window_call(
                partial(self._window_api.window_process_id, hwnd),
                0,
                state,
                f"window_{hwnd}_pid",
            )
            create_time = _safe_window_call(
                partial(self._window_api.process_create_time, pid),
                0,
                state,
                f"window_{hwnd}_create_time",
            )
            ref = make_window_ref(hwnd, pid, create_time) if pid > 0 else None
            is_foreground = hwnd == foreground_hwnd
            if is_foreground:
                foreground_ref = ref
            tool = _safe_window_call(
                partial(self._window_api.is_tool_window, hwnd),
                True,
                state,
                f"window_{hwnd}_tool",
            )
            title = _safe_window_call(
                partial(self._window_api.window_title, hwnd, pid),
                "",
                state,
                f"window_{hwnd}_title",
            )
            target_owner = ref is not None and (is_foreground or (not tool and bool(title)))
            windows.append(
                _WindowRecord(
                    hwnd=hwnd,
                    bounds=bounds,
                    z_order=z_order,
                    ref=ref,
                    is_foreground=is_foreground,
                    target_owner=target_owner,
                )
            )

        eligible = [window for window in windows if window.target_owner]
        foreground_owner = next(
            (window for window in eligible if window.is_foreground),
            None,
        )
        grouped: list[tuple[int, _WindowRecord]] = []
        if foreground_owner is not None:
            grouped.append((0, foreground_owner))
        next_rank = 1
        for window in eligible:
            if window is foreground_owner:
                continue
            grouped.append((next_rank, window))
            next_rank += 1
        return tuple(windows), tuple(grouped), foreground_ref

    def _discover_owner(
        self,
        state: _CaptureState,
        session: ShowUiaSession,
        owner: _WindowRecord,
        window_rank: int,
        windows: tuple[_WindowRecord, ...],
        excluded: frozenset[int],
        deadline: float,
        cancel: threading.Event,
    ) -> _OwnerDiscovery | None:
        """Walk and filter one owner into detached hit-test jobs."""

        if owner.ref is None:
            return _OwnerDiscovery(targets=(), candidates_seen=0, discovery_filter_ms=0)
        virtual_screen = self._window_api.virtual_screen_bounds()
        if virtual_screen is None:
            state.diagnostic("show_target_virtual_screen_unavailable_during_walk")
            return None
        occluders = tuple(
            window.bounds
            for window in windows
            if window.z_order < owner.z_order and window.hwnd not in excluded
        )
        runtime_ids: set[tuple[int, ...]] = set()
        owner_started = self._monotonic()
        candidate_count = 0
        pending: list[_PendingTarget] = []
        try:
            candidates = session.iter_candidates(owner.hwnd, deadline)
            for candidate in candidates:
                if cancel.is_set():
                    raise UiaCaptureAbort("show_target_capture_cancelled")
                if self._monotonic() >= deadline:
                    state.truncate("show_target_deadline_expired:candidate")
                    return None
                state.candidate_seen()
                candidate_count += 1
                for diagnostic in candidate.diagnostics:
                    state.diagnostic(diagnostic)
                if candidate.is_enabled is not True:
                    state.omitted_disabled()
                    continue
                if (
                    candidate.is_control_element is not True
                    or candidate.is_offscreen is not False
                    or candidate.runtime_id is None
                    or candidate.control_type_id is None
                    or candidate.rect is None
                ):
                    state.omitted_geometry()
                    continue
                if candidate.runtime_id in runtime_ids:
                    state.diagnostic(
                        "show_target_duplicate_runtime_id:"
                        f"hwnd={owner.hwnd}:runtime_id={candidate.runtime_id}"
                    )
                    continue
                runtime_ids.add(candidate.runtime_id)
                if not _candidate_actionable(candidate):
                    continue
                rect = candidate.rect
                if rect.width < self._min_target_px or rect.height < self._min_target_px:
                    state.omitted_geometry()
                    continue
                clipped = intersect_rect(rect, owner.bounds)
                if clipped is not None:
                    clipped = intersect_rect(clipped, virtual_screen)
                if clipped is None:
                    state.omitted_geometry()
                    continue
                fragments = subtract_rects(clipped, occluders)
                if not fragments:
                    state.omitted_occluded()
                    continue
                pending.append(
                    _PendingTarget(
                        window_ref=owner.ref,
                        runtime_id=candidate.runtime_id,
                        control_type_id=candidate.control_type_id,
                        rect=rect,
                        fragments=tuple(fragments),
                        expected_hwnd=owner.hwnd,
                        window_rank=window_rank,
                        uia_preorder_index=candidate.uia_preorder_index,
                        preferred_point=candidate.clickable_point,
                    )
                )
        except UiaCaptureAbort:
            raise
        except BaseException as error:
            state.diagnostic(
                uia_primitive_diagnostic(f"show_target_owner_{owner.hwnd}", error)
            )
            return None
        return _OwnerDiscovery(
            targets=tuple(pending),
            candidates_seen=candidate_count,
            discovery_filter_ms=round((self._monotonic() - owner_started) * 1000),
        )

    def _verify_fragments(
        self,
        session: ShowUiaSession | None,
        runtime_id: tuple[int, ...],
        expected_hwnd: int,
        fragments: Sequence[Rect],
        preferred_point: PhysicalPoint | None,
        windows: tuple[_WindowRecord, ...],
        excluded: frozenset[int],
        deadline: float,
        cancel: threading.Event,
    ) -> tuple[Rect, PhysicalPoint] | None:
        """Select a visible point, with optional Win32 and UIA proof."""

        if not self._verify_targets:
            # Fast capture deliberately defers both physical-owner and UIA-identity
            # proof; retain the provider point only when geometry says it is visible.
            if preferred_point is not None:
                preferred_fragment = next(
                    (
                        fragment
                        for fragment in fragments
                        if point_in_rect(preferred_point, fragment)
                    ),
                    None,
                )
                if preferred_fragment is not None:
                    return preferred_fragment, preferred_point
            if not fragments:
                return None
            return fragments[0], sample_rect_points(fragments[0])[0]
        if session is None:
            raise RuntimeError("show target verification session is unavailable")

        if preferred_point is not None:
            if cancel.is_set():
                raise UiaCaptureAbort("show_target_capture_cancelled")
            preferred_fragment = next(
                (
                    fragment
                    for fragment in fragments
                    if point_in_rect(preferred_point, fragment)
                ),
                None,
            )
            if preferred_fragment is not None:
                if self._monotonic() >= deadline:
                    raise UiaCaptureAbort("show_target_deadline_expired:hit_test")
                actual_hwnd = self._root_window_at_point(
                    preferred_point,
                    windows,
                    excluded,
                )
                if actual_hwnd == expected_hwnd and session.element_matches_point(
                    runtime_id,
                    preferred_point,
                    deadline,
                ):
                    return preferred_fragment, preferred_point
                # A provider-designated clickable point that fails physical proof
                # makes the candidate unreliable; omit it conservatively.
                return None

        for fragment in fragments:
            for point in sample_rect_points(fragment):
                if cancel.is_set():
                    raise UiaCaptureAbort("show_target_capture_cancelled")
                if self._monotonic() >= deadline:
                    raise UiaCaptureAbort("show_target_deadline_expired:hit_test")
                actual_hwnd = self._root_window_at_point(point, windows, excluded)
                if actual_hwnd != expected_hwnd:
                    continue
                if session.element_matches_point(runtime_id, point, deadline):
                    return fragment, point
        return None

    def _root_window_at_point(
        self,
        point: PhysicalPoint,
        windows: Sequence[_WindowRecord],
        excluded: frozenset[int],
    ) -> int:
        """Resolve WindowFromPoint while treating explicit renderer HWNDs as absent."""

        hit = self._window_api.window_from_point(point.x, point.y)
        root = self._window_api.root_window(hit) if hit > 0 else 0
        if root not in excluded:
            return root
        # The renderer is explicitly absent from capture truth. If Win32 still
        # reports it, resolve the first non-excluded Z-order rectangle below it.
        for window in windows:
            if window.hwnd not in excluded and point_in_rect(point, window.bounds):
                return window.hwnd
        return 0


class WindowsShowTargetValidator:
    def __init__(self, enumerator: WindowsShowTargetEnumerator) -> None:
        self._enumerator = enumerator

    def validate(
        self,
        target: ShowTarget,
        excluded_windows: Sequence[ExcludedWindow] = (),
    ) -> ShowTargetValidation:
        return self._enumerator.validate(target, excluded_windows)


class ComtypesShowUiaProvider:
    def __init__(
        self,
        definitions: ComtypesDefinitions,
        configured_timeout_ms: int,
        *,
        bulk_fetch_timeout_ms: int = 3000,
        monotonic: MonotonicClock = time.monotonic,
    ) -> None:
        self._definitions = definitions
        self._configured_timeout_ms = configured_timeout_ms
        self._bulk_fetch_timeout_ms = bulk_fetch_timeout_ms
        self._monotonic = monotonic
        self._automation_open_lock = threading.Lock()

    @property
    def available(self) -> bool:
        return True

    @property
    def preload_diagnostic(self) -> str:
        return ""

    def open(self, deadline_monotonic: float) -> ShowUiaSession:
        return _ComtypesShowUiaSession(
            self._definitions,
            self._configured_timeout_ms,
            deadline_monotonic,
            monotonic=self._monotonic,
            automation_open_lock=self._automation_open_lock,
            bulk_fetch_timeout_ms=self._bulk_fetch_timeout_ms,
        )


class _ComtypesShowUiaSession:
    """One MTA-owned automation/walker bundle; only primitives escape it."""

    def __init__(
        self,
        definitions: ComtypesDefinitions,
        configured_timeout_ms: int,
        deadline_monotonic: float,
        *,
        monotonic: MonotonicClock,
        automation_open_lock: threading.Lock | None = None,
        bulk_fetch_timeout_ms: int = 3000,
        candidate_prefilter: bool = True,
    ) -> None:
        self._owned: list[Any] = []
        self._diagnostics: list[str] = []
        self._truncated = False
        self._monotonic = monotonic
        self._definitions = definitions
        self._configured_timeout_ms = configured_timeout_ms
        self._bulk_fetch_timeout_ms = bulk_fetch_timeout_ms
        self._deadline_monotonic = deadline_monotonic
        self._automation_open_lock = automation_open_lock or threading.Lock()
        self._cache_request: Any | None = None
        self._control_view_condition: Any | None = None
        self._candidate_condition: Any | None = None
        self._candidate_prefiltered = False
        self._hit_probes = 0
        self._hit_element_seconds = 0.0
        self._hit_runtime_reads = 0
        self._hit_runtime_seconds = 0.0
        self._hit_parent_reads = 0
        self._hit_parent_seconds = 0.0
        self._hit_ancestor_cache: dict[
            tuple[int, ...], tuple[frozenset[tuple[int, ...]], bool]
        ] = {}
        self._hit_ancestor_cache_hits = 0
        try:
            remaining = max(0.0, deadline_monotonic - monotonic())
            if remaining <= 0 or not self._automation_open_lock.acquire(
                timeout=remaining
            ):
                raise UiaCaptureAbort("show_target_deadline_expired:automation_open")
            try:
                automation = own_uia_pointer(
                    self._owned,
                    definitions.create_automation(),
                )
            finally:
                self._automation_open_lock.release()
            self._invoke = ProviderInvoker(
                automation,
                configured_timeout_ms,
                deadline_monotonic,
                monotonic,
                # CUIAutomation rejects very small timeout property values.
                minimum_timeout_ms=min(100, configured_timeout_ms),
            )
            self._automation = automation
            self._walker = own_uia_pointer(
                self._owned,
                self._invoke.call(
                    "show.control_view_walker",
                    lambda: automation.ControlViewWalker,
                ),
            )
            if _missing_pointer(self._walker):
                raise RuntimeError("show_control_view_walker_unavailable")
            try:
                self._control_view_condition = own_uia_pointer(
                    self._owned,
                    automation.ControlViewCondition,
                )
                cache_request = own_uia_pointer(
                    self._owned,
                    automation.CreateCacheRequest(),
                )
                if _missing_pointer(self._control_view_condition) or _missing_pointer(
                    cache_request
                ):
                    raise RuntimeError("show_cache_request_unavailable")
                self._candidate_condition = self._control_view_condition
                cache_request.TreeScope = _TREE_SCOPE_ELEMENT
                cache_request.TreeFilter = self._control_view_condition
                for property_id in _SHOW_CACHED_PROPERTY_IDS:
                    cache_request.AddProperty(property_id)
                self._cache_request = cache_request
            except BaseException as error:
                # Cache setup is an optimization; the walker remains a complete
                # compatibility path for providers that reject cache requests.
                self._diagnostics.append(
                    uia_primitive_diagnostic("show_uia_cache_setup", error)
                )
            if candidate_prefilter and self._control_view_condition is not None:
                try:
                    onscreen_condition = own_uia_pointer(
                        self._owned,
                        automation.CreatePropertyCondition(30022, False),
                    )
                    candidate_condition = own_uia_pointer(
                        self._owned,
                        automation.CreateAndCondition(
                            self._control_view_condition,
                            onscreen_condition,
                        ),
                    )
                    if any(
                        _missing_pointer(value)
                        for value in (
                            onscreen_condition,
                            candidate_condition,
                        )
                    ):
                        raise RuntimeError("show_candidate_condition_unavailable")
                    self._candidate_condition = candidate_condition
                    self._candidate_prefiltered = True
                    self._diagnostics.append(
                        "show_uia_provider_prefilter:offscreen=false"
                    )
                except BaseException as error:
                    # Provider-side filtering still traverses every descendant;
                    # broad ControlView results remain the compatibility path.
                    self._diagnostics.append(
                        uia_primitive_diagnostic(
                            "show_uia_candidate_condition_setup",
                            error,
                        )
                    )
        except BaseException:
            # Construction failures must release automation before CoUninitialize.
            release_uia_pointers(self._owned)
            raise

    @property
    def diagnostics(self) -> tuple[str, ...]:
        diagnostics = list(self._diagnostics)
        if self._hit_probes:
            diagnostics.append(
                "show_uia_hit_call_profile:"
                f"probes={self._hit_probes}:"
                f"element_ms={round(self._hit_element_seconds * 1000)}:"
                f"runtime_reads={self._hit_runtime_reads}:"
                f"runtime_ms={round(self._hit_runtime_seconds * 1000)}:"
                f"parent_reads={self._hit_parent_reads}:"
                f"parent_ms={round(self._hit_parent_seconds * 1000)}:"
                f"ancestor_cache_hits={self._hit_ancestor_cache_hits}"
            )
        return tuple(dict.fromkeys(diagnostics))

    @property
    def truncated(self) -> bool:
        return self._truncated

    def iter_candidates(
        self,
        hwnd: int,
        deadline_monotonic: float,
    ) -> Iterator[UiaShowCandidate]:
        root = own_uia_pointer(
            self._owned,
            self._invoke.call(
                f"show.window_{hwnd}.element",
                lambda: self._automation.ElementFromHandle(hwnd),
            ),
        )
        if _missing_pointer(root):
            self._diagnostics.append(f"show_window_element_unavailable:hwnd={hwnd}")
            return
        if self._cache_request is not None and self._candidate_condition is not None:
            operation = f"show.window_{hwnd}.bulk_cache"
            try:
                elements = own_uia_pointer(
                    self._owned,
                    self._invoke.call(
                        operation,
                        lambda: root.FindAllBuildCache(
                            _TREE_SCOPE_DESCENDANTS,
                            self._candidate_condition,
                            self._cache_request,
                        ),
                        timeout_ms=self._bulk_fetch_timeout_ms,
                    ),
                )
            except UiaCaptureAbort:
                raise
            except BaseException as error:
                if _exception_hresult(error) == _UIA_E_TIMEOUT:
                    # The walker is for providers that reject cache requests, not
                    # slow providers that would make the fallback even costlier.
                    self._diagnostics.append(
                        "show_uia_bulk_fetch_timeout:"
                        f"hwnd={hwnd}:timeout_ms={self._bulk_fetch_timeout_ms}"
                    )
                    self._truncated = True
                    return
                self._diagnostics.append(uia_primitive_diagnostic(operation, error))
                if self._candidate_prefiltered:
                    yield from self._iter_fresh_broad_candidates(
                        hwnd,
                        deadline_monotonic,
                    )
                    return
            else:
                expired = self._invoke.deadline_expired_diagnostic(operation)
                if expired is not None:
                    raise UiaCaptureAbort(expired)
                if not _missing_pointer(elements):
                    yield from self._iter_cached_candidates(
                        elements,
                        hwnd,
                        deadline_monotonic,
                    )
                    return
                self._diagnostics.append(
                    f"show_window_cached_elements_unavailable:hwnd={hwnd}"
                )
                if self._candidate_prefiltered:
                    yield from self._iter_fresh_broad_candidates(
                        hwnd,
                        deadline_monotonic,
                    )
                    return

        yield from self._iter_walked_candidates(root, hwnd)

    def _iter_fresh_broad_candidates(
        self,
        hwnd: int,
        deadline_monotonic: float,
    ) -> Iterator[UiaShowCandidate]:
        """Retry a rejected provider filter without reusing its COM proxies."""

        self._diagnostics.append(
            f"show_uia_provider_prefilter_fallback:hwnd={hwnd}:fresh_session=true"
        )
        fallback = _ComtypesShowUiaSession(
            self._definitions,
            self._configured_timeout_ms,
            self._deadline_monotonic,
            monotonic=self._monotonic,
            automation_open_lock=self._automation_open_lock,
            bulk_fetch_timeout_ms=self._bulk_fetch_timeout_ms,
            candidate_prefilter=False,
        )
        try:
            yield from fallback.iter_candidates(hwnd, deadline_monotonic)
        finally:
            self._truncated = self._truncated or fallback.truncated
            self._diagnostics.extend(fallback.diagnostics)
            fallback.close()

    def _iter_cached_candidates(
        self,
        elements: Any,
        hwnd: int,
        deadline_monotonic: float,
    ) -> Iterator[UiaShowCandidate]:
        """Detach cached primitives without another RPC for every property."""

        try:
            length = max(0, int(elements.Length))
        except BaseException as error:
            self._truncated = True
            self._diagnostics.append(
                uia_primitive_diagnostic(
                    f"show.window_{hwnd}.cached_elements_length",
                    error,
                )
            )
            return
        if length > _MAX_UIA_NODES:
            self._truncated = True
            self._diagnostics.append(
                f"show_uia_node_limit_reached:hwnd={hwnd}:limit={_MAX_UIA_NODES}"
            )
            length = _MAX_UIA_NODES
        for preorder in range(length):
            if self._monotonic() >= deadline_monotonic:
                self._truncated = True
                self._diagnostics.append(
                    f"show_uia_cached_read_deadline_expired:hwnd={hwnd}:"
                    f"preorder={preorder}"
                )
                return
            operation = f"show.window_{hwnd}.node_{preorder}"
            try:
                element = elements.GetElement(preorder)
            except BaseException as error:
                self._diagnostics.append(
                    uia_primitive_diagnostic(f"{operation}.cached_element", error)
                )
                continue
            if _missing_pointer(element):
                self._diagnostics.append(f"{operation}.cached_element_unavailable")
                continue
            try:
                yield self._read_cached_candidate(element, preorder, operation)
            finally:
                del element

    def _iter_walked_candidates(
        self,
        root: Any,
        hwnd: int,
    ) -> Iterator[UiaShowCandidate]:
        """Compatibility traversal for UIA providers without bulk-cache support."""

        first = self._invoke.call(
            f"show.window_{hwnd}.first_child",
            lambda: self._walker.GetFirstChildElement(root),
        )
        stack: list[Any] = []
        if not _missing_pointer(first):
            stack.append(first)
        preorder = 0
        while stack:
            if preorder >= _MAX_UIA_NODES:
                self._truncated = True
                self._diagnostics.append(
                    f"show_uia_node_limit_reached:hwnd={hwnd}:limit={_MAX_UIA_NODES}"
                )
                return
            element = stack.pop()
            operation = f"show.window_{hwnd}.node_{preorder}"

            def next_sibling(element: Any = element) -> Any:
                return self._walker.GetNextSiblingElement(element)

            sibling = self._invoke.call(
                f"{operation}.next_sibling",
                next_sibling,
            )

            def first_child(element: Any = element) -> Any:
                return self._walker.GetFirstChildElement(element)

            child = self._invoke.call(
                f"{operation}.first_child",
                first_child,
            )
            if not _missing_pointer(sibling):
                stack.append(sibling)
            if not _missing_pointer(child):
                stack.append(child)
            candidate = self._read_candidate(element, preorder, operation)
            preorder += 1
            yield candidate
            del element

    def _read_cached_candidate(
        self,
        element: Any,
        preorder: int,
        operation: str,
    ) -> UiaShowCandidate:
        """Read one element's detached fields from the client-side UIA cache."""

        diagnostics: list[str] = []
        runtime_id = normalize_runtime_id(
            self._read_cached_property(
                element,
                30000,
                f"{operation}.runtime_id",
                diagnostics,
            )
        )
        control_type = _as_positive_int(
            self._read_cached_property(
                element,
                30003,
                f"{operation}.control_type",
                diagnostics,
            )
        )
        rect = _physical_rect(
            self._read_cached_property(
                element,
                30001,
                f"{operation}.bounds",
                diagnostics,
            )
        )
        clickable_point = _physical_point(
            self._read_cached_property(
                element,
                30014,
                f"{operation}.clickable_point",
                diagnostics,
            )
        )
        enabled = _as_bool(
            self._read_cached_property(
                element,
                30010,
                f"{operation}.enabled",
                diagnostics,
            )
        )
        offscreen = _as_bool(
            self._read_cached_property(
                element,
                30022,
                f"{operation}.offscreen",
                diagnostics,
            )
        )
        control_element = _as_bool(
            self._read_cached_property(
                element,
                30016,
                f"{operation}.control_element",
                diagnostics,
            )
        )
        focusable = _as_bool(
            self._read_cached_property(
                element,
                30009,
                f"{operation}.keyboard_focusable",
                diagnostics,
            )
        )
        actionable_pattern = (
            False
            if control_type in _ACTIONABLE_CONTROL_TYPES
            else self._read_cached_actionable_pattern(
                element,
                operation,
                diagnostics,
            )
        )
        return UiaShowCandidate(
            runtime_id=runtime_id,
            control_type_id=control_type,
            rect=rect,
            is_enabled=enabled,
            is_offscreen=offscreen,
            is_control_element=control_element,
            is_keyboard_focusable=focusable,
            has_actionable_pattern=actionable_pattern,
            uia_preorder_index=preorder,
            clickable_point=clickable_point,
            diagnostics=tuple(diagnostics),
        )

    def _read_cached_actionable_pattern(
        self,
        element: Any,
        operation: str,
        diagnostics: list[str],
    ) -> bool | None:
        """Classify cached pattern availability without provider round trips."""

        observed = False
        for pattern_name, property_id in _ACTIONABLE_PATTERN_PROPERTIES:
            value = self._read_cached_property(
                element,
                property_id,
                f"{operation}.{pattern_name}_pattern_available",
                diagnostics,
            )
            normalized = _as_bool(value)
            if normalized is True:
                return True
            if normalized is False:
                observed = True
        return False if observed else None

    @staticmethod
    def _read_cached_property(
        element: Any,
        property_id: int,
        operation: str,
        diagnostics: list[str],
    ) -> Any:
        try:
            return element.GetCachedPropertyValue(property_id)
        except BaseException as error:
            diagnostics.append(uia_primitive_diagnostic(operation, error))
            return None

    def element_matches_point(
        self,
        runtime_id: tuple[int, ...],
        point: PhysicalPoint,
        deadline_monotonic: float,
    ) -> bool:
        del deadline_monotonic
        local_owned: list[Any] = []
        self._hit_probes += 1
        try:
            element_started = self._monotonic()
            try:
                hit = own_uia_pointer(
                    local_owned,
                    self._invoke.call(
                        "show.element_from_point",
                        lambda: self._automation.ElementFromPoint(
                            wintypes.POINT(point.x, point.y)
                        ),
                    ),
                )
            finally:
                self._hit_element_seconds += self._monotonic() - element_started
            if _missing_pointer(hit):
                return False
            current = hit
            path: list[tuple[int, ...]] = []
            for ancestor in range(_MAX_HIT_ANCESTORS + 1):
                runtime_started = self._monotonic()
                self._hit_runtime_reads += 1
                try:
                    current_runtime = self._read_runtime_id(
                        current,
                        f"show.hit_{ancestor}.runtime_id",
                    )
                finally:
                    self._hit_runtime_seconds += (
                        self._monotonic() - runtime_started
                    )
                if current_runtime is not None:
                    path.append(current_runtime)
                    cached = self._hit_ancestor_cache.get(current_runtime)
                    if cached is not None:
                        cached_path, complete = cached
                        if runtime_id in cached_path or complete:
                            self._hit_ancestor_cache_hits += 1
                            return runtime_id in cached_path
                if current_runtime == runtime_id:
                    self._remember_hit_path(path, complete=False)
                    return True

                def parent_element(current: Any = current) -> Any:
                    return self._walker.GetParentElement(current)

                parent_started = self._monotonic()
                self._hit_parent_reads += 1
                try:
                    parent = self._invoke.call(
                        f"show.hit_{ancestor}.parent",
                        parent_element,
                    )
                finally:
                    self._hit_parent_seconds += self._monotonic() - parent_started
                if _missing_pointer(parent):
                    self._remember_hit_path(path, complete=True)
                    return False
                current = own_uia_pointer(local_owned, parent)
            self._diagnostics.append("show_hit_ancestor_limit_reached")
            return False
        finally:
            release_uia_pointers(local_owned)

    def _remember_hit_path(
        self,
        path: Sequence[tuple[int, ...]],
        *,
        complete: bool,
    ) -> None:
        """Memoize primitive ancestry suffixes for this short-lived UIA session."""

        for index, element_runtime_id in enumerate(path):
            observed = frozenset(path[index:])
            previous = self._hit_ancestor_cache.get(element_runtime_id)
            if previous is None or complete or not previous[1]:
                self._hit_ancestor_cache[element_runtime_id] = (observed, complete)

    def close(self) -> None:
        release_uia_pointers(self._owned)

    def _read_candidate(
        self,
        element: Any,
        preorder: int,
        operation: str,
    ) -> UiaShowCandidate:
        """Detach the eligibility fields for one ControlView element."""

        diagnostics: list[str] = []
        runtime_id = self._read_runtime_id(
            element,
            f"{operation}.runtime_id",
            diagnostics,
        )
        control_type = _as_positive_int(
            self._read_property(
                f"{operation}.control_type",
                lambda: element.CurrentControlType,
                diagnostics,
            )
        )
        rect = _physical_rect(
            self._read_property(
                f"{operation}.bounds",
                lambda: element.CurrentBoundingRectangle,
                diagnostics,
            )
        )
        enabled = _as_bool(
            self._read_property(
                f"{operation}.enabled",
                lambda: element.CurrentIsEnabled,
                diagnostics,
            )
        )
        offscreen = _as_bool(
            self._read_property(
                f"{operation}.offscreen",
                lambda: element.CurrentIsOffscreen,
                diagnostics,
            )
        )
        control_element = _as_bool(
            self._read_property(
                f"{operation}.control_element",
                lambda: element.CurrentIsControlElement,
                diagnostics,
            )
        )
        focusable = _as_bool(
            self._read_property(
                f"{operation}.keyboard_focusable",
                lambda: element.CurrentIsKeyboardFocusable,
                diagnostics,
            )
        )
        actionable_pattern = (
            False
            if control_type in _ACTIONABLE_CONTROL_TYPES
            else self._read_actionable_pattern(
                element,
                operation,
                diagnostics,
            )
        )
        return UiaShowCandidate(
            runtime_id=runtime_id,
            control_type_id=control_type,
            rect=rect,
            is_enabled=enabled,
            is_offscreen=offscreen,
            is_control_element=control_element,
            is_keyboard_focusable=focusable,
            has_actionable_pattern=actionable_pattern,
            uia_preorder_index=preorder,
            diagnostics=tuple(diagnostics),
        )

    def _read_runtime_id(
        self,
        element: Any,
        operation: str,
        diagnostics: list[str] | None = None,
    ) -> tuple[int, ...] | None:
        selected = diagnostics if diagnostics is not None else self._diagnostics
        value = self._read_property(operation, element.GetRuntimeId, selected)
        return normalize_runtime_id(value)

    def _read_actionable_pattern(
        self,
        element: Any,
        operation: str,
        diagnostics: list[str],
    ) -> bool | None:
        """Read pattern availability properties without obtaining effectful patterns."""

        observed = False
        for pattern_name, property_id in _ACTIONABLE_PATTERN_PROPERTIES:
            def read_pattern(property_id: int = property_id) -> Any:
                return element.GetCurrentPropertyValue(property_id)

            try:
                value = self._invoke.call(
                    f"{operation}.{pattern_name}_pattern_available",
                    read_pattern,
                )
            except UiaCaptureAbort:
                raise
            except BaseException as error:
                diagnostics.append(
                    uia_primitive_diagnostic(
                        f"{operation}.{pattern_name}_pattern_available",
                        error,
                    )
                )
                continue
            normalized = _as_bool(value)
            if normalized is True:
                return True
            if normalized is False:
                observed = True
        return False if observed else None

    def _read_property(
        self,
        operation: str,
        getter: Callable[[], Any],
        diagnostics: list[str],
    ) -> Any:
        try:
            return self._invoke.call(operation, getter)
        except UiaCaptureAbort:
            raise
        except BaseException as error:
            diagnostics.append(uia_primitive_diagnostic(operation, error))
            return None


class CtypesThreadDpiAwareness:
    """Set only the worker thread's DPI context and restore it on every exit."""

    def __init__(self, user32: Any | None = None) -> None:
        if user32 is None:
            win_dll = getattr(ctypes, "WinDLL", None)
            if win_dll is None:
                raise OSError("ctypes.WinDLL is unavailable on this platform")
            user32 = win_dll("user32", use_last_error=True)
        setter = user32.SetThreadDpiAwarenessContext
        setter.argtypes = (ctypes.c_void_p,)
        setter.restype = ctypes.c_void_p
        self._setter = setter

    def enter_per_monitor_v2(self) -> object:
        previous = self._setter(ctypes.c_void_p(_PER_MONITOR_AWARE_V2))
        if not previous:
            raise OSError("SetThreadDpiAwarenessContext(PER_MONITOR_AWARE_V2) failed")
        return previous

    def restore(self, previous: object) -> None:
        raw = getattr(previous, "value", previous)
        if not isinstance(raw, int) or not raw:
            raise OSError("invalid previous thread DPI awareness context")
        if not self._setter(ctypes.c_void_p(raw)):
            raise OSError("SetThreadDpiAwarenessContext restore failed")


def create_windows_show_target_enumerator(
    show_config: ShowConfig,
    context_config: ContextConfig,
    *,
    generation_sampler: GenerationSampler | None = None,
    input_source: InputObservationSource | None = None,
    monotonic: MonotonicClock = time.monotonic,
) -> ShowTargetEnumerator:
    """Preload comtypes on the caller thread, then retain only factories."""

    preload = ComtypesLoader().preload()
    if not preload.available or preload.definitions is None:
        from voice_muffin.platform.show_targets import UnavailableShowTargetEnumerator

        return UnavailableShowTargetEnumerator(
            preload.diagnostic or "show_target_uia_preload_unavailable",
            generation_sampler=generation_sampler,
            input_source=input_source,
            monotonic=monotonic,
        )
    return WindowsShowTargetEnumerator(
        CtypesWindowApi(),
        ComtypesShowUiaProvider(
            preload.definitions,
            context_config.uia_call_timeout_ms,
            bulk_fetch_timeout_ms=show_config.bulk_fetch_timeout_ms,
            monotonic=monotonic,
        ),
        RawOle32(),
        CtypesThreadDpiAwareness(),
        min_target_px=show_config.min_target_px,
        validation_timeout_ms=context_config.uia_call_timeout_ms,
        background_discovery_grace_ms=show_config.background_discovery_grace_ms,
        verify_targets=show_config.verify_targets,
        generation_sampler=generation_sampler,
        input_source=input_source,
        monotonic=monotonic,
    )


def _candidate_actionable(candidate: UiaShowCandidate) -> bool:
    control_type = candidate.control_type_id
    if control_type is None:
        return False
    return (
        control_type in _ACTIONABLE_CONTROL_TYPES
        # Container roles often expose Selection/Scroll patterns for their
        # children; only leaf-like roles may rely on pattern availability alone.
        or (
            control_type in _PATTERN_ACTION_CONTROL_TYPES
            and candidate.has_actionable_pattern is True
        )
        or (
            control_type in _FOCUSABLE_ACTION_ROLES
            and candidate.is_keyboard_focusable is True
        )
    )


def _order_targets(targets: Sequence[_AcceptedTarget]) -> tuple[_AcceptedTarget, ...]:
    """Apply owner grouping, spatial order, and stable UIA identity tie breakers."""

    return tuple(
        sorted(
            targets,
            key=lambda target: (
                target.window_rank,
                target.rect.y,
                target.rect.x,
                target.rect.y + target.rect.height,
                target.rect.x + target.rect.width,
                target.uia_preorder_index,
                target.runtime_id,
            ),
        )
    )


def _build_target_capture(
    frozen: _FrozenCaptureState,
    max_targets: int,
    started: float,
    captured_at: float,
    evidence: InputEvidence,
    *,
    capture_stage: ShowCaptureStage,
    foreground_only: bool = False,
) -> ShowTargetCapture:
    """Number one frozen state through the shared deterministic ordering path."""

    accepted = (
        tuple(target for target in frozen.targets if target.window_rank == 0)
        if foreground_only
        else frozen.targets
    )
    ordered = _order_targets(accepted)
    capped = ordered[:max_targets]
    targets = tuple(
        ShowTarget(
            number=number,
            window_ref=target.window_ref,
            element_ref=ElementRef(
                backend="windows",
                opaque_id=(
                    encode_element_ref(
                        target.window_ref.opaque_id,
                        target.runtime_id,
                    )
                    or ""
                ),
            ),
            control_type_id=target.control_type_id,
            control_type_name=uia_control_type_name(target.control_type_id),
            rect=target.rect,
            visible_rect=target.visible_rect,
            click_point=target.click_point,
            window_rank=target.window_rank,
            uia_preorder_index=target.uia_preorder_index,
        )
        for number, target in zip(show_target_numbers(len(capped)), capped, strict=True)
    )
    cap_diagnostics = (
        (f"show_target_max_targets_reached:limit={max_targets}",)
        if len(ordered) > max_targets
        else ()
    )
    diagnostics = tuple(
        dict.fromkeys((*frozen.diagnostics, *cap_diagnostics, *evidence.diagnostics))
    )
    return ShowTargetCapture(
        targets=targets,
        foreground_window=frozen.foreground_window,
        considered_window_count=frozen.considered_window_count,
        captured_window_count=frozen.captured_window_count,
        candidates_seen=frozen.candidates_seen,
        omitted_disabled=frozen.omitted_disabled,
        omitted_geometry=frozen.omitted_geometry,
        omitted_occluded=frozen.omitted_occluded,
        omitted_hit_test=frozen.omitted_hit_test,
        truncated=frozen.truncated or len(ordered) > max_targets,
        capture_ms=max(0.0, (captured_at - started) * 1000),
        captured_at_monotonic=max(0.0, captured_at),
        environment_generation=evidence.environment_generation,
        input_observation_status=evidence.status,
        input_counts=evidence.counts,
        diagnostics=diagnostics,
        capture_stage=capture_stage,
    )


def _physical_rect(value: object) -> Rect | None:
    """Round a finite UIA rectangle outward to physical integer pixels."""

    if isinstance(value, Rect):
        return value if value.width > 0 and value.height > 0 else None
    parts: tuple[float, float, float, float]
    names = ("left", "top", "right", "bottom")
    if all(hasattr(value, name) for name in names):
        try:
            left, top, right, bottom = (
                float(getattr(value, name)) for name in names
            )
        except (TypeError, ValueError):
            return None
        parts = left, top, right - left, bottom - top
    else:
        if not isinstance(value, Iterable):
            return None
        try:
            raw: tuple[Any, ...] = tuple(value)
            if len(raw) != 4:
                return None
            parts = (
                float(raw[0]),
                float(raw[1]),
                float(raw[2]),
                float(raw[3]),
            )
        except (TypeError, ValueError):
            return None
    x, y, width, height = parts
    if not all(math.isfinite(part) for part in parts) or width <= 0 or height <= 0:
        return None
    left_i = math.floor(x)
    top_i = math.floor(y)
    right_i = math.ceil(x + width)
    bottom_i = math.ceil(y + height)
    if any(
        abs(value_i) > _MAX_ABSOLUTE_COORDINATE
        for value_i in (left_i, top_i, right_i, bottom_i)
    ):
        return None
    if right_i <= left_i or bottom_i <= top_i:
        return None
    return Rect(left_i, top_i, right_i - left_i, bottom_i - top_i)


def _physical_point(value: object) -> PhysicalPoint | None:
    """Normalize one finite integral UIA point in physical screen coordinates."""

    if isinstance(value, PhysicalPoint):
        return value
    parts: tuple[float, float]
    for names in (("x", "y"), ("X", "Y")):
        if all(hasattr(value, name) for name in names):
            try:
                parts = (
                    float(getattr(value, names[0])),
                    float(getattr(value, names[1])),
                )
            except (TypeError, ValueError):
                return None
            break
    else:
        if not isinstance(value, Iterable):
            return None
        try:
            raw = tuple(value)
            if len(raw) != 2:
                return None
            parts = float(raw[0]), float(raw[1])
        except (TypeError, ValueError):
            return None
    if not all(math.isfinite(part) for part in parts):
        return None
    rounded = tuple(round(part) for part in parts)
    if any(
        not math.isclose(part, value_i, abs_tol=1e-6)
        or abs(value_i) > _MAX_ABSOLUTE_COORDINATE
        for part, value_i in zip(parts, rounded, strict=True)
    ):
        return None
    return PhysicalPoint(*rounded)


def _as_bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    return None


def _as_positive_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _missing_pointer(value: object) -> bool:
    if value is None:
        return True
    try:
        return not bool(value)
    except BaseException:
        return False


def _safe_window_call(
    getter: Callable[[], _T],
    default: _T,
    state: _CaptureState | None,
    operation: str,
) -> _T:
    try:
        return getter()
    except BaseException as error:
        if state is not None:
            state.diagnostic(uia_primitive_diagnostic(operation, error))
        return default


def _bounded_diagnostic(value: str) -> str:
    return " ".join(value.split())[:_MAX_DIAGNOSTIC_LENGTH]


__all__ = [
    "ComtypesShowUiaProvider",
    "CtypesThreadDpiAwareness",
    "ShowUiaProvider",
    "ShowUiaSession",
    "ThreadDpiAwareness",
    "UiaShowCandidate",
    "WindowsShowTargetEnumerator",
    "WindowsShowTargetValidator",
    "create_windows_show_target_enumerator",
]
