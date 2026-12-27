# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import replace
from typing import TypeAlias

from tests.m136_helpers import no_app_rules, shipped_app_rules
from voice_muffin.context.app_rules import (
    DOCS_DEGRADED_HINT_ID,
    GRIDCELL_FRESH_ENTRY_HINT_ID,
    GRIDCELL_KEYBOARD_EDITABLE_HINT_ID,
)
from voice_muffin.context.builder import ContextBuilder
from voice_muffin.context.capture_service import CaptureService
from voice_muffin.context.generation import EnvironmentGenerationCounter
from voice_muffin.context.model import (
    CaretDiagnostics,
    ContextQuality,
    DocumentContext,
    FocusContext,
    PlatformContext,
    SelectionContext,
    SurroundingTextContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.context.prefetch import ContextPrefetcher
from voice_muffin.context.state_store import StateStore, UtteranceStateTransaction
from voice_muffin.platform.base import CaptureGroup, CaptureRequest, PlatformContextSnapshot
from voice_muffin.platform.dryrun import DryRunBackend, FakeInvalidationSource

GROUPS = frozenset(CaptureGroup)
Effect: TypeAlias = (
    PlatformContextSnapshot | BaseException | Callable[[CaptureRequest], PlatformContextSnapshot]
)


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self._now = now
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def set(self, now: float) -> None:
        with self._lock:
            self._now = now


class SequenceBackend(DryRunBackend):
    def __init__(self, effects: list[Effect] | None = None) -> None:
        super().__init__()
        self.effects = effects or []
        self._effect_lock = threading.Lock()

    def capture_context(self, request: CaptureRequest) -> PlatformContextSnapshot:
        self.capture_requests.append(request)
        self.requested_groups.append(request.groups)
        with self._effect_lock:
            effect = self.effects.pop(0) if self.effects else self.platform_context
        if isinstance(effect, BaseException):
            raise effect
        result = effect(request) if callable(effect) else effect
        return replace(result, obtained_groups=result.obtained_groups & request.groups)


class BlockingBackend(DryRunBackend):
    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def capture_context(self, request: CaptureRequest) -> PlatformContextSnapshot:
        self.started.set()
        assert self.release.wait(timeout=2)
        return super().capture_context(request)


def make_builder(
    backend: DryRunBackend,
    generation: EnvironmentGenerationCounter,
    store: StateStore,
    clock: FakeClock,
    *,
    prefetcher: ContextPrefetcher | None = None,
    enabled: bool = True,
    max_capture_threads: int = 4,
) -> tuple[CaptureService, ContextBuilder]:
    service = CaptureService(
        backend,
        generation,
        max_capture_threads=max_capture_threads,
        monotonic=clock,
    )
    builder = ContextBuilder(
        service,
        generation,
        store,
        GROUPS,
        prefetcher=prefetcher,
        enabled=enabled,
        capture_timeout_ms=400,
        monotonic=clock,
        snapshot_id_factory=lambda: "snapshot-1",
        app_rules=shipped_app_rules,
    )
    return service, builder


def test_fresh_capture_merges_one_platform_result_and_fresh_state_snapshot() -> None:
    backend = DryRunBackend()
    generation = EnvironmentGenerationCounter()
    store = StateStore()
    receipt = store.commit_utterance_result(
        transaction=UtteranceStateTransaction(
            "state:prior",
            "prior",
            None,
            None,
        ),
        prior_utterance="prior",
        prior_command="command",
        plan_outcome="success",
        mic_state="asleep",
    )
    assert receipt.committed
    state = store.snapshot()
    clock = FakeClock(1.0)
    _, builder = make_builder(backend, generation, store, clock)

    outcome = builder.capture_for_utterance("utterance-1")

    assert outcome.source == "fresh"
    assert outcome.wait_ms == 0.0
    assert outcome.snapshot.snapshot_id == "snapshot-1"
    assert outcome.snapshot.utterance_id == "utterance-1"
    assert outcome.snapshot.windows.active_info() is not None
    assert outcome.snapshot.voice_muffin_state_epoch == state.voice_muffin_state_epoch
    assert outcome.snapshot.voice_muffin == state.voice_muffin
    assert outcome.snapshot.environment_generation == 0
    assert backend.capture_call_count == 1
    assert backend.capture_requests[0].reason == "barrier"
    assert backend.capture_requests[0].attempt == 1
    assert backend.capture_requests[0].groups == GROUPS


def test_disabled_context_skips_backend_but_still_builds_snapshot() -> None:
    backend = DryRunBackend()
    generation = EnvironmentGenerationCounter()
    store = StateStore()
    clock = FakeClock(2.0)
    _, builder = make_builder(backend, generation, store, clock, enabled=False)

    outcome = builder.capture_for_utterance("disabled")

    assert outcome.source == "disabled"
    assert outcome.receipt.source == "disabled"
    assert backend.capture_call_count == 0
    assert outcome.snapshot.windows.active_window is None
    assert outcome.snapshot.voice_muffin == store.snapshot().voice_muffin
    assert outcome.snapshot.quality.errors == ("context_disabled",)
    assert outcome.snapshot.consistency.status == "partially_consistent"


def test_valid_prefetch_avoids_barrier_capture() -> None:
    source = FakeInvalidationSource()
    backend = DryRunBackend(invalidation_source=source)
    generation = EnvironmentGenerationCounter()
    generation.attach(source)
    store = StateStore()
    clock = FakeClock(3.0)
    service = CaptureService(backend, generation, monotonic=clock)
    prefetcher = ContextPrefetcher(
        service,
        backend,
        generation,
        GROUPS,
        invalidation_source=source,
        monotonic=clock,
    )
    builder = ContextBuilder(
        service,
        generation,
        store,
        GROUPS,
        prefetcher=prefetcher,
        monotonic=clock,
        app_rules=shipped_app_rules,
    )
    pending = prefetcher.maybe_start()
    assert pending is not None and pending.wait_worker_exited(timeout=1)

    outcome = builder.capture_for_utterance("prefetched")

    assert outcome.source == "prefetch"
    assert outcome.receipt.source == "prefetch"
    assert backend.capture_call_count == 1
    assert backend.capture_requests == [pending.request]
    assert outcome.snapshot.windows.active_info() is not None


def test_prefetch_snapshot_carries_caret_diagnostics() -> None:
    caret = CaretDiagnostics(
        source="legacy_selection",
        contained=False,
        repair="boundary_text_mismatch",
        retry_disposition="still_mismatched",
    )
    source = FakeInvalidationSource()
    base = DryRunBackend()
    backend = DryRunBackend(
        platform_context=replace(
            base.platform_context,
            quality=ContextQuality(caret=caret),
        ),
        invalidation_source=source,
    )
    generation = EnvironmentGenerationCounter()
    generation.attach(source)
    store = StateStore()
    clock = FakeClock(3.0)
    service = CaptureService(backend, generation, monotonic=clock)
    prefetcher = ContextPrefetcher(
        service,
        backend,
        generation,
        GROUPS,
        invalidation_source=source,
        monotonic=clock,
    )
    builder = ContextBuilder(
        service,
        generation,
        store,
        GROUPS,
        prefetcher=prefetcher,
        monotonic=clock,
        app_rules=shipped_app_rules,
    )
    pending = prefetcher.maybe_start()
    assert pending is not None and pending.wait_worker_exited(timeout=1)

    outcome = builder.capture_for_utterance("caret-prefetch")

    # The speculative snapshot bypasses fresh capture, so the typed caret
    # evidence must ride ContextQuality to stay measurable on prefetch.
    assert outcome.source == "prefetch"
    assert outcome.snapshot.quality.caret == caret


def test_stale_prefetch_falls_back_to_full_fresh_profile() -> None:
    source = FakeInvalidationSource()
    backend = DryRunBackend(invalidation_source=source)
    generation = EnvironmentGenerationCounter()
    generation.attach(source)
    store = StateStore()
    clock = FakeClock(4.0)
    service = CaptureService(backend, generation, monotonic=clock)
    prefetcher = ContextPrefetcher(
        service,
        backend,
        generation,
        GROUPS,
        invalidation_source=source,
        monotonic=clock,
    )
    builder = ContextBuilder(
        service,
        generation,
        store,
        GROUPS,
        prefetcher=prefetcher,
        monotonic=clock,
        app_rules=shipped_app_rules,
    )
    pending = prefetcher.maybe_start()
    assert pending is not None and pending.wait_worker_exited(timeout=1)
    source.increment("foreground")

    outcome = builder.capture_for_utterance("fresh-after-stale")

    assert outcome.source == "fresh"
    assert backend.capture_call_count == 2
    assert backend.capture_requests[-1].reason == "barrier"
    assert backend.capture_requests[-1].groups == GROUPS
    assert outcome.snapshot.environment_generation == generation.generation()


def test_candidate_missing_frozen_profile_groups_uses_full_fresh_request() -> None:
    source = FakeInvalidationSource()
    backend = DryRunBackend(invalidation_source=source)
    generation = EnvironmentGenerationCounter()
    generation.attach(source)
    clock = FakeClock(4.5)
    service = CaptureService(backend, generation, monotonic=clock)
    prefetcher = ContextPrefetcher(
        service,
        backend,
        generation,
        {CaptureGroup.WINDOWS},
        invalidation_source=source,
        monotonic=clock,
    )
    pending = prefetcher.maybe_start()
    assert pending is not None and pending.wait_worker_exited(timeout=1)
    builder = ContextBuilder(
        service,
        generation,
        StateStore(),
        GROUPS,
        prefetcher=prefetcher,
        monotonic=clock,
        app_rules=shipped_app_rules,
    )

    outcome = builder.capture_for_utterance("missing-groups")

    assert outcome.source == "fresh"
    assert backend.capture_call_count == 2
    assert backend.capture_requests[0].groups == frozenset({CaptureGroup.WINDOWS})
    assert backend.capture_requests[1].groups == GROUPS


def test_backend_exception_becomes_degraded_context_without_retry() -> None:
    backend = SequenceBackend([RuntimeError("provider unavailable")])
    generation = EnvironmentGenerationCounter()
    clock = FakeClock(5.0)
    _, builder = make_builder(backend, generation, StateStore(), clock)

    outcome = builder.capture_for_utterance("exception")

    assert outcome.source == "degraded"
    assert backend.capture_call_count == 1
    assert any("capture_backend_error" in error for error in outcome.snapshot.quality.errors)
    assert any("provider unavailable" in error for error in outcome.snapshot.quality.errors)
    assert outcome.snapshot.windows.active_window is None


def test_result_without_windows_is_degraded_even_for_empty_supported_profile() -> None:
    backend = DryRunBackend()
    generation = EnvironmentGenerationCounter()
    clock = FakeClock(5.5)
    service = CaptureService(backend, generation, monotonic=clock)
    builder = ContextBuilder(
        service,
        generation,
        StateStore(),
        frozenset(),
        monotonic=clock,
        app_rules=shipped_app_rules,
    )

    outcome = builder.capture_for_utterance("unsupported")

    assert outcome.source == "degraded"
    assert outcome.snapshot.consistency.status == "partially_consistent"
    assert backend.capture_requests[0].groups == frozenset()


def test_generation_change_without_windows_degrades_without_consistency_retry() -> None:
    generation = EnvironmentGenerationCounter()
    backend = SequenceBackend()

    def no_windows(request: CaptureRequest) -> PlatformContextSnapshot:
        del request
        generation.increment("during_capture")
        return replace(
            backend.platform_context,
            obtained_groups=frozenset({CaptureGroup.FOCUS}),
        )

    backend.effects.append(no_windows)
    _, builder = make_builder(backend, generation, StateStore(), FakeClock(5.75))

    outcome = builder.capture_for_utterance("no-windows")

    assert outcome.source == "degraded"
    assert backend.capture_call_count == 1
    assert outcome.snapshot.consistency.status == "partially_consistent"


def test_completion_after_deadline_becomes_capture_timeout() -> None:
    clock = FakeClock(6.0)
    backend = SequenceBackend()

    def finish_late(request: CaptureRequest) -> PlatformContextSnapshot:
        clock.set(request.deadline_monotonic + 0.001)
        return backend.platform_context

    backend.effects.append(finish_late)
    _, builder = make_builder(backend, EnvironmentGenerationCounter(), StateStore(), clock)

    outcome = builder.capture_for_utterance("late")

    assert outcome.source == "degraded"
    assert len(outcome.snapshot.quality.errors) == 1
    detail = outcome.snapshot.quality.errors[0]
    assert detail.startswith(
        "capture_timeout: capture completed after its absolute deadline"
    )
    assert "reason=barrier" in detail
    assert "attempt=1" in detail
    assert "last_stage=backend.capture_context" in detail
    assert backend.capture_call_count == 1


def test_torn_first_attempt_retries_once_with_same_deadline() -> None:
    generation = EnvironmentGenerationCounter()
    backend = SequenceBackend()
    first = replace(
        backend.platform_context,
        windows=replace(
            backend.platform_context.windows,
            windows=(replace(backend.platform_context.windows.windows[0], title="First"),),
        ),
    )
    second = replace(
        backend.platform_context,
        windows=replace(
            backend.platform_context.windows,
            windows=(replace(backend.platform_context.windows.windows[0], title="Second"),),
        ),
    )

    def tear_first(request: CaptureRequest) -> PlatformContextSnapshot:
        del request
        generation.increment("during_capture")
        return first

    backend.effects.extend([tear_first, second])
    _, builder = make_builder(backend, generation, StateStore(), FakeClock(7.0))

    outcome = builder.capture_for_utterance("retry")

    assert outcome.source == "fresh"
    assert len(backend.capture_requests) == 2
    assert [item.attempt for item in backend.capture_requests] == [1, 2]
    assert backend.capture_requests[0].deadline_monotonic == (
        backend.capture_requests[1].deadline_monotonic
    )
    active = outcome.snapshot.windows.active_info()
    assert active is not None and active.title == "Second"


def test_torn_first_then_exception_retains_and_sanitizes_first_result() -> None:
    generation = EnvironmentGenerationCounter()
    backend = SequenceBackend()
    rich = replace(
        backend.platform_context,
        focus=FocusContext(role="edit"),
        selection=SelectionContext(text="selected"),
        document=DocumentContext(title="Document"),
        surrounding_text=SurroundingTextContext(before="before", after="after"),
    )

    def torn(request: CaptureRequest) -> PlatformContextSnapshot:
        del request
        generation.increment("during_capture")
        return rich

    backend.effects.extend([torn, RuntimeError("retry failed")])
    _, builder = make_builder(backend, generation, StateStore(), FakeClock(8.0))

    outcome = builder.capture_for_utterance("retained")
    snapshot = outcome.snapshot

    assert outcome.source == "degraded"
    assert len(backend.capture_requests) == 2
    assert snapshot.windows.windows == rich.windows.windows
    assert snapshot.windows.active_window is None
    assert snapshot.focus is None
    assert snapshot.selection is None
    assert snapshot.document is None
    assert snapshot.surrounding_text is None
    assert snapshot.consistency.status == "changed_during_capture"
    assert "environment_generation_changed" in snapshot.consistency.details
    assert "capture_changed_during_capture" in snapshot.quality.errors
    assert any("retry failed" in error for error in snapshot.quality.errors)


def test_two_torn_attempts_sanitize_the_second_result_and_never_try_a_third() -> None:
    generation = EnvironmentGenerationCounter()
    backend = SequenceBackend()

    def torn_with_title(title: str) -> Callable[[CaptureRequest], PlatformContextSnapshot]:
        def capture(request: CaptureRequest) -> PlatformContextSnapshot:
            del request
            generation.increment("during_capture")
            window = replace(backend.platform_context.windows.windows[0], title=title)
            return replace(
                backend.platform_context,
                windows=replace(backend.platform_context.windows, windows=(window,)),
            )

        return capture

    backend.effects.extend([torn_with_title("First"), torn_with_title("Second")])
    _, builder = make_builder(backend, generation, StateStore(), FakeClock(9.0))

    outcome = builder.capture_for_utterance("two-torn")

    assert len(backend.capture_requests) == 2
    assert outcome.source == "degraded"
    assert outcome.snapshot.windows.active_window is None
    assert outcome.snapshot.windows.windows[0].title == "Second"
    assert outcome.snapshot.consistency.status == "changed_during_capture"


_DOCS_REF = WindowRef("dryrun", "docs-window")
_DOCS_SHELL = "Document content\n￼\n￼\n￼\nBanner hidden \n￼"


def _docs_platform_context(full_text: str = _DOCS_SHELL) -> PlatformContextSnapshot:
    base = DryRunBackend().platform_context
    info = WindowInfo(
        ref=_DOCS_REF,
        title="ProdCom - Google Docs - Google Chrome",
        app_name="chrome",
        is_active=True,
        is_visible=True,
        z_order=0,
    )
    return replace(
        base,
        windows=WindowCatalog(active_window=_DOCS_REF, windows=(info,)),
        selection=SelectionContext(text="shell", is_collapsed=False),
        document=DocumentContext(full_text=full_text, full_text_available=True),
        surrounding_text=SurroundingTextContext(before="Banner hidden "),
    )


def test_fresh_docs_shell_capture_is_adjudicated() -> None:
    backend = DryRunBackend(
        platform_context=_docs_platform_context(),
        current_foreground_stamp=_DOCS_REF,
    )
    _, builder = make_builder(
        backend, EnvironmentGenerationCounter(), StateStore(), FakeClock(11.0)
    )

    snapshot = builder.capture_for_utterance("docs-shell").snapshot

    assert snapshot.document is None
    assert snapshot.surrounding_text is None
    assert snapshot.selection is not None
    assert snapshot.selection.is_collapsed is False
    assert "document" in snapshot.quality.unavailable_fields
    assert "surrounding_text" in snapshot.quality.unavailable_fields
    assert "selection.text" in snapshot.quality.approximate_fields
    assert [hint.id for hint in snapshot.quality.hints] == [DOCS_DEGRADED_HINT_ID]


def test_fresh_docs_healthy_capture_is_not_adjudicated() -> None:
    healthy_text = "hello world. " * 100
    backend = DryRunBackend(
        platform_context=_docs_platform_context(full_text=healthy_text),
        current_foreground_stamp=_DOCS_REF,
    )
    _, builder = make_builder(
        backend, EnvironmentGenerationCounter(), StateStore(), FakeClock(12.0)
    )

    snapshot = builder.capture_for_utterance("docs-healthy").snapshot

    assert snapshot.document is not None
    assert snapshot.document.full_text == healthy_text
    assert snapshot.surrounding_text is not None
    assert [hint.id for hint in snapshot.quality.hints] == ["docs_a11y_ok"]


def test_prefetched_docs_shell_capture_is_adjudicated() -> None:
    source = FakeInvalidationSource()
    backend = DryRunBackend(
        platform_context=_docs_platform_context(),
        current_foreground_stamp=_DOCS_REF,
        invalidation_source=source,
    )
    generation = EnvironmentGenerationCounter()
    generation.attach(source)
    clock = FakeClock(13.0)
    service = CaptureService(backend, generation, monotonic=clock)
    prefetcher = ContextPrefetcher(
        service,
        backend,
        generation,
        GROUPS,
        invalidation_source=source,
        monotonic=clock,
    )
    builder = ContextBuilder(
        service,
        generation,
        StateStore(),
        GROUPS,
        prefetcher=prefetcher,
        monotonic=clock,
        app_rules=shipped_app_rules,
    )
    pending = prefetcher.maybe_start()
    assert pending is not None and pending.wait_worker_exited(timeout=1)

    outcome = builder.capture_for_utterance("docs-prefetch")

    assert outcome.source == "prefetch"
    assert outcome.snapshot.document is None
    assert [hint.id for hint in outcome.snapshot.quality.hints] == [DOCS_DEGRADED_HINT_ID]


_SHEETS_REF = WindowRef("windows", "sheets")


def _sheets_platform_context() -> PlatformContextSnapshot:
    base = DryRunBackend().platform_context
    return replace(
        base,
        platform=PlatformContext(backend="windows"),
        windows=WindowCatalog(
            active_window=_SHEETS_REF,
            windows=(
                WindowInfo(
                    _SHEETS_REF,
                    title="Budget - Google Sheets - Google Chrome",
                    app_name="chrome",
                    is_active=True,
                    is_visible=True,
                ),
            ),
        ),
        focus=FocusContext(
            role="data_item (50029)",
            is_editable=False,
            is_password=False,
            owner_window=_SHEETS_REF,
        ),
        foreground_consistent=True,
    )


def test_fresh_sheets_gridcell_capture_is_adjudicated() -> None:
    backend = DryRunBackend(
        platform_context=_sheets_platform_context(),
        current_foreground_stamp=_SHEETS_REF,
    )
    _, builder = make_builder(
        backend,
        EnvironmentGenerationCounter(),
        StateStore(),
        FakeClock(13.5),
    )

    snapshot = builder.capture_for_utterance("sheets-fresh").snapshot

    assert backend.platform_context.focus is not None
    assert backend.platform_context.focus.is_editable is False
    assert backend.platform_context.focus.text_entry_mode is None
    assert snapshot.focus is not None
    assert snapshot.focus.is_editable is True
    assert snapshot.focus.text_entry_mode == "replace_entire_target"
    assert [hint.id for hint in snapshot.quality.hints] == [
        GRIDCELL_KEYBOARD_EDITABLE_HINT_ID,
        GRIDCELL_FRESH_ENTRY_HINT_ID,
    ]


def test_empty_builder_rule_registry_disables_sheets_adjudication() -> None:
    backend = DryRunBackend(
        platform_context=_sheets_platform_context(),
        current_foreground_stamp=_SHEETS_REF,
    )
    generation = EnvironmentGenerationCounter()
    clock = FakeClock(13.6)
    service = CaptureService(backend, generation, monotonic=clock)
    builder = ContextBuilder(
        service,
        generation,
        StateStore(),
        GROUPS,
        monotonic=clock,
        app_rules=no_app_rules,
    )

    snapshot = builder.capture_for_utterance("sheets-disabled").snapshot

    assert snapshot.focus is not None
    assert snapshot.focus.is_editable is False
    assert snapshot.focus.text_entry_mode is None
    assert snapshot.quality.hints == ()


def test_prefetched_sheets_gridcell_capture_is_adjudicated() -> None:
    source = FakeInvalidationSource()
    backend = DryRunBackend(
        platform_context=_sheets_platform_context(),
        current_foreground_stamp=_SHEETS_REF,
        invalidation_source=source,
    )
    generation = EnvironmentGenerationCounter()
    generation.attach(source)
    clock = FakeClock(13.75)
    service = CaptureService(backend, generation, monotonic=clock)
    prefetcher = ContextPrefetcher(
        service,
        backend,
        generation,
        GROUPS,
        invalidation_source=source,
        monotonic=clock,
    )
    builder = ContextBuilder(
        service,
        generation,
        StateStore(),
        GROUPS,
        prefetcher=prefetcher,
        monotonic=clock,
        app_rules=shipped_app_rules,
    )
    pending = prefetcher.maybe_start()
    assert pending is not None and pending.wait_worker_exited(timeout=1)

    outcome = builder.capture_for_utterance("sheets-prefetch")

    assert outcome.source == "prefetch"
    assert outcome.snapshot.focus is not None
    assert outcome.snapshot.focus.is_editable is True
    assert outcome.snapshot.focus.text_entry_mode == "replace_entire_target"
    assert [hint.id for hint in outcome.snapshot.quality.hints] == [
        GRIDCELL_KEYBOARD_EDITABLE_HINT_ID,
        GRIDCELL_FRESH_ENTRY_HINT_ID,
    ]


def test_torn_docs_capture_sanitizes_without_docs_hint() -> None:
    generation = EnvironmentGenerationCounter()
    backend = SequenceBackend()
    docs = _docs_platform_context()

    def torn(request: CaptureRequest) -> PlatformContextSnapshot:
        del request
        generation.increment("during_capture")
        return docs

    backend.effects.extend([torn, torn])
    _, builder = make_builder(backend, generation, StateStore(), FakeClock(14.0))

    snapshot = builder.capture_for_utterance("docs-torn").snapshot

    assert snapshot.windows.active_window is None
    assert snapshot.document is None
    assert snapshot.surrounding_text is None
    assert snapshot.quality.hints == ()
    assert snapshot.consistency.status == "changed_during_capture"


def test_cap_exhaustion_degrades_immediately_without_an_extra_backend_call() -> None:
    backend = BlockingBackend()
    generation = EnvironmentGenerationCounter()
    clock = FakeClock(10.0)
    service, builder = make_builder(
        backend,
        generation,
        StateStore(),
        clock,
        max_capture_threads=1,
    )
    held = service.begin(CaptureRequest("diagnostic", 20.0, groups=GROUPS))
    assert backend.started.wait(timeout=1)

    outcome = builder.capture_for_utterance("exhausted")

    assert outcome.source == "degraded"
    assert len(outcome.snapshot.quality.errors) == 1
    detail = outcome.snapshot.quality.errors[0]
    assert detail.startswith("capture_threads_exhausted: live_workers=1/1")
    assert "abandoned_live_workers=0" in detail
    assert "calling_live_workers=1" in detail
    assert backend.capture_call_count == 0

    backend.release.set()
    assert held.wait_worker_exited(timeout=1)
