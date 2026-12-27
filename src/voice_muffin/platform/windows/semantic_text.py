# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import ctypes
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Protocol, TypeAlias

from voice_muffin.commands.model import (
    CaretTargetEdge,
    ExecutionStatus,
    ResolvedTextTarget,
    TextTargetSignature,
)
from voice_muffin.commands.slots import normalize_text_with_indices
from voice_muffin.context.model import ElementRef, WindowRef
from voice_muffin.core.config import ContextConfig
from voice_muffin.platform.base import (
    EffectEvidence,
    ExecutionResult,
    SemanticDisposition,
    SemanticEffectBoundary,
    WindowRefComparison,
)
from voice_muffin.platform.windows.semantic_runner import EffectBoundaryMarker
from voice_muffin.platform.windows.uia import (
    ComtypesDefinitions,
    ComtypesLoader,
    ComtypesUiaCapture,
    CtypesOwnerResolver,
    Ole32Protocol,
    OwnerResolver,
    RawOle32,
    UiaCaptureProvider,
    UnavailableUiaCapture,
    encode_element_ref,
)
from voice_muffin.platform.windows.window_catalog import make_window_ref

MonotonicClock: TypeAlias = Callable[[], float]
WindowComparator: TypeAlias = Callable[[WindowRef, WindowRef], WindowRefComparison]
ForegroundReader: TypeAlias = Callable[[], WindowRef | None]
PatternWrapper: TypeAlias = Callable[[object, type[Any]], Any]
PointerStack: TypeAlias = list[Any]

_S_OK = 0x00000000
_S_FALSE = 0x00000001
_E_ACCESSDENIED = 0x80070005
_MAX_OWNER_ANCESTORS = 64
_MAX_RUNTIME_ID_LENGTH = 256
_MAX_DIAGNOSTIC_LENGTH = 512
_MAX_UIA_TEXT_REQUEST = 0x7FFFFFFF
_TEXT_PATTERN_RANGE_ENDPOINT_START = 0
_TEXT_PATTERN_RANGE_ENDPOINT_END = 1
_TEXT_UNIT_CHARACTER = 0
_SUPPORTED_TEXT_SELECTION_NONE = 0


@dataclass(frozen=True)
class SemanticSelectionRequest:
    target: ResolvedTextTarget
    expected_active_window: WindowRef
    compare_window_refs: WindowComparator
    read_foreground_stamp: ForegroundReader


@dataclass(frozen=True)
class SemanticCaretRequest:
    target: ResolvedTextTarget
    edge: CaretTargetEdge
    expected_active_window: WindowRef
    compare_window_refs: WindowComparator
    read_foreground_stamp: ForegroundReader

    def __post_init__(self) -> None:
        if self.edge not in {"before", "after"}:
            raise ValueError("caret target edge must be 'before' or 'after'")


SemanticMutationRequest: TypeAlias = SemanticSelectionRequest | SemanticCaretRequest


class SemanticTextClient(Protocol):
    def select(
        self,
        request: SemanticSelectionRequest,
        deadline_monotonic: float,
        cancel: threading.Event,
        mark_effect_boundary: EffectBoundaryMarker,
    ) -> ExecutionResult: ...

    def move_caret(
        self,
        request: SemanticCaretRequest,
        deadline_monotonic: float,
        cancel: threading.Event,
        mark_effect_boundary: EffectBoundaryMarker,
    ) -> ExecutionResult: ...


@dataclass(frozen=True)
class WindowsUiaClients:
    capture: UiaCaptureProvider
    semantic_text: SemanticTextClient | None
    diagnostic: str = ""


class ComtypesSemanticText:
    """Relocate one captured complete-document target and mutate its UIA range."""

    def __init__(
        self,
        config: ContextConfig,
        definitions: ComtypesDefinitions,
        ole32: Ole32Protocol,
        owner_resolver: OwnerResolver,
        *,
        monotonic: MonotonicClock = time.monotonic,
        pattern_wrapper: PatternWrapper | None = None,
    ) -> None:
        self._config = config
        self._definitions = definitions
        self._ole32 = ole32
        self._owner_resolver = owner_resolver
        self._monotonic = monotonic
        self._pattern_wrapper = pattern_wrapper or _wrap_comtypes_pattern_pointer

    def select(
        self,
        request: SemanticSelectionRequest,
        deadline_monotonic: float,
        cancel: threading.Event,
        mark_effect_boundary: EffectBoundaryMarker,
    ) -> ExecutionResult:
        return self._execute(
            request,
            deadline_monotonic,
            cancel,
            mark_effect_boundary,
            edge=None,
        )

    def move_caret(
        self,
        request: SemanticCaretRequest,
        deadline_monotonic: float,
        cancel: threading.Event,
        mark_effect_boundary: EffectBoundaryMarker,
    ) -> ExecutionResult:
        return self._execute(
            request,
            deadline_monotonic,
            cancel,
            mark_effect_boundary,
            edge=request.edge,
        )

    def _execute(
        self,
        request: SemanticMutationRequest,
        deadline_monotonic: float,
        cancel: threading.Event,
        mark_effect_boundary: EffectBoundaryMarker,
        *,
        edge: CaretTargetEdge | None,
    ) -> ExecutionResult:
        if cancel.is_set():
            return _failure(
                "interrupted",
                (
                    "semantic_selection_cancelled"
                    if edge is None
                    else "semantic_caret_cancelled"
                ),
                SemanticDisposition.CANCELLED_OR_DEADLINE,
            )
        try:
            hresult = self._ole32.co_initialize_mta()
        except BaseException as error:
            result = _provider_failure("uia_mta_initialization", error)
            _clear_exception_references(error)
            return result
        if hresult not in {_S_OK, _S_FALSE}:
            return _failure(
                "error",
                f"uia_mta_initialization_failed:hresult=0x{hresult:08X}",
                SemanticDisposition.PROVIDER_UNAVAILABLE,
            )

        owned: PointerStack = []
        effect_started = False
        cleanup_detail = ""

        def boundary() -> None:
            nonlocal effect_started
            effect_started = True
            mark_effect_boundary()

        try:
            try:
                result = self._select_owned(
                    owned,
                    request,
                    deadline_monotonic,
                    cancel,
                    boundary,
                    edge=edge,
                )
            except _SemanticAbort as error:
                result = (
                    _indeterminate(error.result.details)
                    if effect_started
                    else error.result
                )
                _clear_exception_references(error)
            except BaseException as error:
                if effect_started:
                    result = _indeterminate(_provider_detail("semantic_select", error))
                else:
                    result = _provider_failure("semantic_selection", error)
                _clear_exception_references(error)
        finally:
            _drop_owned_pointers(owned)
            try:
                self._ole32.co_uninitialize()
            except BaseException as error:
                cleanup_detail = _provider_detail("uia_mta_uninitialize", error)
                _clear_exception_references(error)

        if cleanup_detail:
            if effect_started or result.executed_ops:
                return _indeterminate(cleanup_detail)
            return _failure(
                "error",
                cleanup_detail,
                SemanticDisposition.PROVIDER_UNAVAILABLE,
            )
        return result

    def _select_owned(
        self,
        owned: PointerStack,
        request: SemanticMutationRequest,
        deadline: float,
        cancel: threading.Event,
        mark_effect_boundary: EffectBoundaryMarker,
        *,
        edge: CaretTargetEdge | None,
    ) -> ExecutionResult:
        target = request.target
        if target.source != "document" or target.source_segment != "document":
            return _failure(
                "unsupported",
                "surrounding_target_unsupported",
                SemanticDisposition.SURROUNDING_TARGET,
            )
        signature = target.signature
        if signature is None or not _signature_is_valid(signature):
            return _failure("precondition_failed", "target_signature_invalid")

        try:
            automation = _own(owned, self._definitions.create_automation())
        except BaseException as error:
            result = _provider_failure("uia_automation_create", error)
            _clear_exception_references(error)
            return result
        if automation is None:
            return _failure(
                "error",
                "uia_automation_unavailable",
                SemanticDisposition.PROVIDER_UNAVAILABLE,
            )

        invoke = _ProviderInvoker(
            automation,
            self._config.uia_call_timeout_ms,
            deadline,
            cancel,
            self._monotonic,
        )
        focused = _own(
            owned,
            invoke.call("get_focused_element", automation.GetFocusedElement),
        )
        if focused is None:
            return _failure(
                "precondition_failed",
                "focus_owner_unavailable",
                SemanticDisposition.ENVIRONMENT_DRIFT,
            )

        live_owner = self._focused_owner(invoke, owned, automation, focused)
        owner_failure = _owner_precondition(
            request.expected_active_window,
            live_owner,
            request.compare_window_refs,
        )
        if owner_failure is not None:
            return owner_failure

        live_ref = self._element_ref(invoke, focused, request.expected_active_window)
        if target.focus_ref is not None and live_ref is not None and target.focus_ref != live_ref:
            return _failure(
                "precondition_failed",
                "focus_changed",
                SemanticDisposition.ENVIRONMENT_DRIFT,
            )

        # Observe-only: password state is not read here because it fed only a
        # refusal; it never gates the semantic text read
        # (see AGENTS.md core design decision).
        raw_pattern = invoke.call(
            "selection.text_pattern",
            lambda: focused.GetCurrentPatternAs(
                self._definitions.text_pattern_id,
                self._definitions.iui_automation_text_pattern._iid_,
            ),
        )
        if raw_pattern is None or raw_pattern == 0:
            return _failure(
                "unsupported",
                "text_pattern_unavailable",
                SemanticDisposition.TEXT_PATTERN_UNAVAILABLE,
            )
        pattern = _own(
            owned,
            self._pattern_wrapper(
                raw_pattern,
                self._definitions.iui_automation_text_pattern,
            ),
        )
        if pattern is None:
            return _failure(
                "unsupported",
                "text_pattern_unavailable",
                SemanticDisposition.TEXT_PATTERN_UNAVAILABLE,
            )

        selection_support = invoke.call(
            "selection.supported_text_selection",
            lambda: pattern.SupportedTextSelection,
        )
        if (
            not isinstance(selection_support, int)
            or isinstance(selection_support, bool)
            or selection_support == _SUPPORTED_TEXT_SELECTION_NONE
        ):
            return _failure(
                "unsupported",
                "text_selection_unsupported",
                SemanticDisposition.TEXT_SELECTION_UNSUPPORTED,
            )

        document_range = _own(
            owned,
            invoke.call("document.range", lambda: pattern.DocumentRange),
        )
        if document_range is None:
            return _failure(
                "unsupported",
                "document_range_unavailable",
                SemanticDisposition.RANGE_UNAVAILABLE,
            )
        live_text_result = self._read_live_document(invoke, document_range)
        if isinstance(live_text_result, ExecutionResult):
            return live_text_result
        live_text = live_text_result

        relocation = _relocate_signature(live_text, signature)
        if isinstance(relocation, ExecutionResult):
            return relocation
        signature_start, signature_end, target_start, target_end = relocation

        target_range = _own(
            owned,
            invoke.call("target.range.clone", document_range.Clone),
        )
        verification_range = _own(
            owned,
            invoke.call("signature.range.clone", document_range.Clone),
        )
        if target_range is None or verification_range is None:
            return _failure(
                "precondition_failed",
                "target_range_clone_failed",
                SemanticDisposition.RANGE_UNAVAILABLE,
            )

        movement_failure = _move_range(
            invoke,
            target_range,
            target_start,
            target_end,
            len(live_text),
            "target.range",
        )
        if movement_failure is not None:
            return movement_failure
        movement_failure = _move_range(
            invoke,
            verification_range,
            signature_start,
            signature_end,
            len(live_text),
            "signature.range",
        )
        if movement_failure is not None:
            return movement_failure

        target_readback = _read_exact_range(
            invoke,
            target_range,
            live_text[target_start:target_end],
            "target.readback",
        )
        if isinstance(target_readback, ExecutionResult):
            return target_readback
        signature_readback = _read_exact_range(
            invoke,
            verification_range,
            live_text[signature_start:signature_end],
            "signature.readback",
        )
        if isinstance(signature_readback, ExecutionResult):
            return signature_readback

        readback_failure = _verify_readback(
            target_readback,
            signature_readback,
            target_start - signature_start,
            target_end - signature_start,
            signature,
        )
        if readback_failure is not None:
            return readback_failure

        if edge is not None:
            boundary_range = _own(
                owned,
                invoke.call("caret.boundary_range.clone", target_range.Clone),
            )
            if boundary_range is None:
                return _failure(
                    "precondition_failed",
                    "caret_boundary_range_clone_failed",
                    SemanticDisposition.RANGE_UNAVAILABLE,
                )
            moved_endpoint = (
                _TEXT_PATTERN_RANGE_ENDPOINT_END
                if edge == "before"
                else _TEXT_PATTERN_RANGE_ENDPOINT_START
            )
            boundary_endpoint = (
                _TEXT_PATTERN_RANGE_ENDPOINT_START
                if edge == "before"
                else _TEXT_PATTERN_RANGE_ENDPOINT_END
            )
            invoke.call(
                "caret.range.collapse",
                lambda: target_range.MoveEndpointByRange(
                    moved_endpoint,
                    target_range,
                    boundary_endpoint,
                ),
            )
            collapse_failure = _verify_collapsed_range(
                invoke,
                target_range,
                boundary_range,
                edge,
            )
            if collapse_failure is not None:
                return collapse_failure

        invoke.checkpoint("final_guard")
        try:
            foreground = request.read_foreground_stamp()
        except BaseException as error:
            _clear_exception_references(error)
            foreground = None
        if foreground is None:
            return _failure(
                "precondition_failed",
                "final_foreground_unavailable",
                SemanticDisposition.ENVIRONMENT_DRIFT,
            )
        try:
            foreground_comparison = request.compare_window_refs(
                request.expected_active_window,
                foreground,
            )
        except BaseException as error:
            result = _provider_failure("final_foreground_comparison", error)
            _clear_exception_references(error)
            return replace(
                result,
                status="precondition_failed",
                semantic_disposition=SemanticDisposition.ENVIRONMENT_DRIFT,
            )
        if not foreground_comparison.matches:
            return _failure(
                "precondition_failed",
                "final_foreground_mismatch",
                SemanticDisposition.ENVIRONMENT_DRIFT,
            )

        final_focused = _own(
            owned,
            invoke.call("final.get_focused_element", automation.GetFocusedElement),
        )
        if final_focused is None:
            return _failure(
                "precondition_failed",
                "focus_owner_unavailable",
                SemanticDisposition.ENVIRONMENT_DRIFT,
            )
        final_owner = self._focused_owner(invoke, owned, automation, final_focused)
        final_owner_failure = _owner_precondition(
            request.expected_active_window,
            final_owner,
            request.compare_window_refs,
        )
        if final_owner_failure is not None:
            return final_owner_failure
        final_ref = self._element_ref(
            invoke,
            final_focused,
            request.expected_active_window,
        )
        if live_ref is not None and final_ref is not None and live_ref != final_ref:
            return _failure(
                "precondition_failed",
                "focus_changed",
                SemanticDisposition.ENVIRONMENT_DRIFT,
            )
        if target.focus_ref is not None and final_ref is not None and target.focus_ref != final_ref:
            return _failure(
                "precondition_failed",
                "focus_changed",
                SemanticDisposition.ENVIRONMENT_DRIFT,
            )

        invoke.checkpoint("select" if edge is None else "caret.select")
        try:
            invoke.call(
                "select",
                target_range.Select,
                before_call=mark_effect_boundary,
            )
        except _ProviderFailure as error:
            detail = error.diagnostic
            _clear_exception_references(error)
            return _indeterminate(f"semantic_select_indeterminate:{detail}")
        return ExecutionResult(
            "success",
            (
                "semantic_select_provider_acknowledged"
                if edge is None
                else f"semantic_caret_provider_acknowledged:edge={edge}"
            ),
            executed_ops=1,
            total_ops=1,
            effect_evidence=EffectEvidence.PROVIDER_ACKNOWLEDGED,
            semantic_disposition=SemanticDisposition.SELECTED,
            semantic_effect_boundary=SemanticEffectBoundary.INVOKED,
        )

    def _read_live_document(
        self,
        invoke: _ProviderInvoker,
        document_range: Any,
    ) -> str | ExecutionResult:
        maximum = self._config.full_document_max_chars
        if maximum <= 0:
            return _failure(
                "unsupported",
                "live_document_truncated",
                SemanticDisposition.LIVE_DOCUMENT_UNAVAILABLE,
            )
        request_units = min(maximum + 1, _MAX_UIA_TEXT_REQUEST)
        raw_text = invoke.call(
            "document.full_text",
            lambda: document_range.GetText(request_units),
        )
        if not isinstance(raw_text, str):
            return _failure(
                "error",
                "document_text_non_string",
                SemanticDisposition.LIVE_DOCUMENT_UNAVAILABLE,
            )
        returned_units = _utf16_units(raw_text)
        if returned_units >= maximum or returned_units > request_units:
            return _failure(
                "unsupported",
                "live_document_truncated",
                SemanticDisposition.LIVE_DOCUMENT_UNAVAILABLE,
            )
        return raw_text

    def _focused_owner(
        self,
        invoke: _ProviderInvoker,
        owned: PointerStack,
        automation: Any,
        focused: Any,
    ) -> WindowRef | None:
        current = focused
        resolved = self._owner_from_element(invoke, current)
        if resolved is not None:
            return resolved
        try:
            walker = _own(
                owned,
                invoke.call("focus.raw_view_walker", lambda: automation.RawViewWalker),
            )
        except _ProviderFailure:
            walker = None
        for _depth in range(_MAX_OWNER_ANCESTORS):
            if walker is None:
                break
            try:
                def parent_call(current: Any = current) -> Any:
                    return walker.GetParentElement(current)

                parent = invoke.call(
                    "focus.owner_parent",
                    parent_call,
                )
            except _ProviderFailure:
                break
            if parent is None:
                break
            current = _own(owned, parent)
            resolved = self._owner_from_element(invoke, current)
            if resolved is not None:
                return resolved
        return None

    def _owner_from_element(
        self,
        invoke: _ProviderInvoker,
        element: Any,
    ) -> WindowRef | None:
        try:
            hwnd_value = invoke.call(
                "focus.native_window_handle",
                lambda: element.CurrentNativeWindowHandle,
            )
            pid_value = invoke.call(
                "focus.process_id",
                lambda: element.CurrentProcessId,
            )
        except _ProviderFailure:
            return None
        hwnd = _positive_int(hwnd_value)
        pid = _positive_int(pid_value)
        if hwnd is None:
            return None
        try:
            resolved = self._owner_resolver.top_level_owner(hwnd, pid or 0)
        except BaseException as error:
            _clear_exception_references(error)
            return None
        if resolved is None:
            return None
        owner_hwnd, owner_pid, owner_create_time = resolved
        return make_window_ref(owner_hwnd, owner_pid, owner_create_time)

    def _element_ref(
        self,
        invoke: _ProviderInvoker,
        focused: Any,
        owner: WindowRef,
    ) -> ElementRef | None:
        try:
            runtime_value = invoke.call("focus.runtime_id", focused.GetRuntimeId)
        except _ProviderFailure:
            return None
        runtime_id = _normalize_runtime_id(runtime_value)
        if runtime_id is None:
            return None
        opaque_id = encode_element_ref(owner.opaque_id, runtime_id)
        if opaque_id is None:
            return None
        return ElementRef("windows", opaque_id)


class _ProviderInvoker:
    def __init__(
        self,
        automation: Any,
        configured_timeout_ms: int,
        deadline_monotonic: float,
        cancel: threading.Event,
        monotonic: MonotonicClock,
    ) -> None:
        self._automation = automation
        self._configured_timeout_ms = configured_timeout_ms
        self._deadline = deadline_monotonic
        self._cancel = cancel
        self._monotonic = monotonic

    def checkpoint(self, operation: str) -> None:
        if self._cancel.is_set():
            raise _SemanticAbort(
                _failure(
                    "interrupted",
                    "semantic_selection_cancelled",
                    SemanticDisposition.CANCELLED_OR_DEADLINE,
                )
            )
        if self._monotonic() >= self._deadline:
            raise _SemanticAbort(
                _failure(
                    "error",
                    f"semantic_deadline_expired:{operation}",
                    SemanticDisposition.CANCELLED_OR_DEADLINE,
                )
            )

    def call(
        self,
        operation: str,
        provider_call: Callable[[], Any],
        *,
        before_call: Callable[[], None] | None = None,
    ) -> Any:
        self.checkpoint(operation)
        remaining_ms = _remaining_whole_milliseconds(
            self._deadline,
            self._monotonic(),
        )
        timeout_ms = min(self._configured_timeout_ms, remaining_ms)
        if timeout_ms < 1:
            raise _SemanticAbort(
                _failure(
                    "error",
                    f"semantic_deadline_expired:{operation}",
                    SemanticDisposition.CANCELLED_OR_DEADLINE,
                )
            )
        try:
            self._automation.ConnectionTimeout = timeout_ms
            self._automation.TransactionTimeout = timeout_ms
        except BaseException as error:
            failure = _ProviderFailure(operation, error)
            _clear_exception_references(error)
            raise failure from None
        self.checkpoint(operation)
        if before_call is not None:
            before_call()
        try:
            result = provider_call()
        except BaseException as error:
            failure = _ProviderFailure(operation, error)
            _clear_exception_references(error)
            raise failure from None
        self.checkpoint(f"{operation}.after")
        return result


class _SemanticAbort(Exception):
    def __init__(self, result: ExecutionResult) -> None:
        super().__init__(result.details)
        self.result = result


class _ProviderFailure(Exception):
    def __init__(self, operation: str, error: BaseException) -> None:
        self.operation = operation
        self.category = type(error).__name__
        self.hresult = _exception_hresult(error)
        self.diagnostic = _provider_detail(operation, error)
        super().__init__(self.diagnostic)


def create_windows_uia_clients(
    config: ContextConfig,
    monotonic: MonotonicClock = time.monotonic,
) -> WindowsUiaClients:
    """Preload definitions once, then construct capture and selection clients."""

    preload = ComtypesLoader().preload()
    if not preload.available or preload.definitions is None:
        diagnostic = preload.diagnostic or "uia_preload_unavailable"
        return WindowsUiaClients(UnavailableUiaCapture(diagnostic), None, diagnostic)
    try:
        ole32 = RawOle32()
    except BaseException as error:
        diagnostic = _provider_detail("uia_ole32_binding", error)
        _clear_exception_references(error)
        return WindowsUiaClients(UnavailableUiaCapture(diagnostic), None, diagnostic)
    try:
        owner_resolver = CtypesOwnerResolver()
    except BaseException as error:
        diagnostic = _provider_detail("uia_owner_binding", error)
        _clear_exception_references(error)
        return WindowsUiaClients(UnavailableUiaCapture(diagnostic), None, diagnostic)

    definitions = preload.definitions
    capture = ComtypesUiaCapture(
        config,
        definitions,
        ole32,
        owner_resolver,
        monotonic=monotonic,
    )
    semantic = ComtypesSemanticText(
        config,
        definitions,
        ole32,
        owner_resolver,
        monotonic=monotonic,
    )
    return WindowsUiaClients(capture, semantic)


def _owner_precondition(
    expected: WindowRef,
    current: WindowRef | None,
    compare: WindowComparator,
) -> ExecutionResult | None:
    if current is None:
        return _failure(
            "precondition_failed",
            "focus_owner_unavailable",
            SemanticDisposition.ENVIRONMENT_DRIFT,
        )
    try:
        comparison = compare(expected, current)
    except BaseException as error:
        _clear_exception_references(error)
        return _failure(
            "precondition_failed",
            "focus_owner_unavailable",
            SemanticDisposition.ENVIRONMENT_DRIFT,
        )
    if not comparison.matches:
        return _failure(
            "precondition_failed",
            "focus_owner_mismatch",
            SemanticDisposition.ENVIRONMENT_DRIFT,
        )
    return None


def _signature_is_valid(signature: TextTargetSignature) -> bool:
    indexed = normalize_text_with_indices(signature.raw_text)
    if indexed.normalized != signature.normalized_text:
        return False
    if not (
        0
        <= signature.normalized_target_start
        < signature.normalized_target_end
        <= len(signature.normalized_text)
    ):
        return False
    return (
        indexed.raw_boundary(signature.normalized_target_start) is not None
        and indexed.raw_boundary(signature.normalized_target_end) is not None
    )


def _relocate_signature(
    live_text: str,
    signature: TextTargetSignature,
) -> tuple[int, int, int, int] | ExecutionResult:
    live = normalize_text_with_indices(live_text)
    matches: list[tuple[int, int, int, int]] = []
    search_from = 0
    while True:
        start = live.normalized.find(signature.normalized_text, search_from)
        if start < 0:
            break
        end = start + len(signature.normalized_text)
        signature_start = live.raw_boundary(start)
        signature_end = live.raw_boundary(end)
        target_start = live.raw_boundary(start + signature.normalized_target_start)
        target_end = live.raw_boundary(start + signature.normalized_target_end)
        if None not in {signature_start, signature_end, target_start, target_end}:
            assert signature_start is not None
            assert signature_end is not None
            assert target_start is not None
            assert target_end is not None
            matches.append((signature_start, signature_end, target_start, target_end))
        search_from = start + 1
    if not matches:
        return _failure("target_disappeared", "target_disappeared")
    if len(matches) > 1:
        return _failure(
            "precondition_failed",
            "target_ambiguous",
            SemanticDisposition.REPEATED_SIGNATURE,
        )
    return matches[0]


def _move_range(
    invoke: _ProviderInvoker,
    text_range: Any,
    start: int,
    end: int,
    document_length: int,
    field: str,
) -> ExecutionResult | None:
    requested_start = start
    moved_start = invoke.call(
        f"{field}.start",
        lambda: text_range.MoveEndpointByUnit(
            _TEXT_PATTERN_RANGE_ENDPOINT_START,
            _TEXT_UNIT_CHARACTER,
            requested_start,
        ),
    )
    if (
        not isinstance(moved_start, int)
        or isinstance(moved_start, bool)
        or moved_start != requested_start
    ):
        return _failure(
            "precondition_failed",
            "target_range_movement_mismatch",
            SemanticDisposition.RANGE_UNAVAILABLE,
        )
    requested_end = end - document_length
    moved_end = invoke.call(
        f"{field}.end",
        lambda: text_range.MoveEndpointByUnit(
            _TEXT_PATTERN_RANGE_ENDPOINT_END,
            _TEXT_UNIT_CHARACTER,
            requested_end,
        ),
    )
    if (
        not isinstance(moved_end, int)
        or isinstance(moved_end, bool)
        or moved_end != requested_end
    ):
        return _failure(
            "precondition_failed",
            "target_range_movement_mismatch",
            SemanticDisposition.RANGE_UNAVAILABLE,
        )
    return None


def _read_exact_range(
    invoke: _ProviderInvoker,
    text_range: Any,
    expected: str,
    field: str,
) -> str | ExecutionResult:
    request_units = min(_utf16_units(expected) + 1, _MAX_UIA_TEXT_REQUEST)
    raw_text = invoke.call(field, lambda: text_range.GetText(request_units))
    if not isinstance(raw_text, str):
        return _failure("precondition_failed", "target_readback_mismatch")
    if _utf16_units(raw_text) >= request_units:
        return _failure("precondition_failed", "target_readback_mismatch")
    return raw_text


def _verify_collapsed_range(
    invoke: _ProviderInvoker,
    collapsed_range: Any,
    original_target_range: Any,
    edge: CaretTargetEdge,
) -> ExecutionResult | None:
    degenerate = invoke.call(
        "caret.range.compare_degenerate",
        lambda: collapsed_range.CompareEndpoints(
            _TEXT_PATTERN_RANGE_ENDPOINT_START,
            collapsed_range,
            _TEXT_PATTERN_RANGE_ENDPOINT_END,
        ),
    )
    original_endpoint = (
        _TEXT_PATTERN_RANGE_ENDPOINT_START
        if edge == "before"
        else _TEXT_PATTERN_RANGE_ENDPOINT_END
    )
    requested_boundary = invoke.call(
        "caret.range.compare_boundary",
        lambda: collapsed_range.CompareEndpoints(
            _TEXT_PATTERN_RANGE_ENDPOINT_START,
            original_target_range,
            original_endpoint,
        ),
    )
    if any(
        not isinstance(value, int) or isinstance(value, bool) or value != 0
        for value in (degenerate, requested_boundary)
    ):
        return _failure(
            "precondition_failed",
            "caret_collapse_mismatch",
            SemanticDisposition.RANGE_UNAVAILABLE,
        )
    return None


def _verify_readback(
    target_text: str,
    signature_text: str,
    raw_target_start: int,
    raw_target_end: int,
    signature: TextTargetSignature,
) -> ExecutionResult | None:
    target_indexed = normalize_text_with_indices(target_text)
    signature_indexed = normalize_text_with_indices(signature_text)
    expected_target = signature.normalized_text[
        signature.normalized_target_start : signature.normalized_target_end
    ]
    if target_indexed.normalized != expected_target:
        return _failure("precondition_failed", "target_readback_mismatch")
    if signature_indexed.normalized != signature.normalized_text:
        return _failure("precondition_failed", "target_readback_mismatch")
    try:
        start_boundary = signature_indexed.normalized_boundary(raw_target_start)
        end_boundary = signature_indexed.normalized_boundary(raw_target_end)
    except ValueError:
        return _failure("precondition_failed", "target_readback_mismatch")
    if (
        start_boundary != signature.normalized_target_start
        or end_boundary != signature.normalized_target_end
    ):
        return _failure("precondition_failed", "target_readback_mismatch")
    return None


def _failure(
    status: ExecutionStatus,
    details: str,
    disposition: SemanticDisposition = SemanticDisposition.CONTEXT_CONTRADICTION,
) -> ExecutionResult:
    return ExecutionResult(
        status,
        _bounded_detail(details),
        executed_ops=0,
        total_ops=1,
        effect_evidence=EffectEvidence.NOT_APPLICABLE,
        semantic_disposition=disposition,
        semantic_effect_boundary=SemanticEffectBoundary.PROVEN_PRE_EFFECT,
    )


def _indeterminate(details: str) -> ExecutionResult:
    return ExecutionResult(
        "error",
        _bounded_detail(details),
        executed_ops=1,
        total_ops=1,
        effect_evidence=EffectEvidence.INDETERMINATE,
        semantic_disposition=SemanticDisposition.EFFECT_INVOKED,
        semantic_effect_boundary=SemanticEffectBoundary.INVOKED,
    )


def _provider_failure(operation: str, error: BaseException) -> ExecutionResult:
    status: ExecutionStatus = (
        "permission_denied"
        if _exception_hresult(error) == _E_ACCESSDENIED
        else "error"
    )
    disposition = (
        SemanticDisposition.PERMISSION_REFUSED
        if status == "permission_denied"
        else SemanticDisposition.PROVIDER_UNAVAILABLE
    )
    return _failure(status, _provider_detail(operation, error), disposition)


def _provider_detail(operation: str, error: BaseException) -> str:
    if isinstance(error, _ProviderFailure):
        return error.diagnostic
    hresult = _exception_hresult(error)
    hresult_text = f":hresult=0x{hresult:08X}" if hresult is not None else ""
    return _bounded_detail(f"{operation}_failed:{type(error).__name__}{hresult_text}")


def _wrap_comtypes_pattern_pointer(raw_pointer: object, interface: type[Any]) -> Any:
    if isinstance(raw_pointer, bool):
        raise TypeError("UIA returned a non-pointer pattern value")
    address: int | None
    if isinstance(raw_pointer, int):
        address = raw_pointer
    elif isinstance(raw_pointer, ctypes.c_void_p):
        address = raw_pointer.value
    else:
        raise TypeError("UIA returned an unsupported pattern pointer value")
    if address is None or address <= 0:
        raise ValueError("UIA returned a null pattern pointer")
    return ctypes.cast(ctypes.c_void_p(address), ctypes.POINTER(interface))


def _own(owned: PointerStack, pointer: Any) -> Any:
    if pointer is not None:
        owned.append(pointer)
    return pointer


def _drop_owned_pointers(owned: PointerStack) -> None:
    while owned:
        pointer = owned.pop()
        del pointer


def _normalize_runtime_id(value: object) -> tuple[int, ...] | None:
    if not isinstance(value, tuple | list) or not 0 < len(value) <= _MAX_RUNTIME_ID_LENGTH:
        return None
    normalized: list[int] = []
    for item in value:
        if not isinstance(item, int) or isinstance(item, bool):
            return None
        if item < -0x80000000 or item > 0x7FFFFFFF:
            return None
        normalized.append(item)
    return tuple(normalized)


def _positive_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _utf16_units(value: str) -> int:
    return len(value.encode("utf-16-le", errors="surrogatepass")) // 2


def _remaining_whole_milliseconds(deadline: float, now: float) -> int:
    remaining = deadline - now
    if math.isnan(remaining) or remaining <= 0:
        return 0
    if math.isinf(remaining):
        return _MAX_UIA_TEXT_REQUEST
    milliseconds = remaining * 1000
    if math.isinf(milliseconds) or milliseconds >= _MAX_UIA_TEXT_REQUEST:
        return _MAX_UIA_TEXT_REQUEST
    return math.floor(milliseconds)


def _exception_hresult(error: BaseException) -> int | None:
    value = getattr(error, "hresult", None)
    if not isinstance(value, int) and error.args and isinstance(error.args[0], int):
        value = error.args[0]
    return ctypes.c_uint32(value).value if isinstance(value, int) else None


def _bounded_detail(value: str) -> str:
    return " ".join(value.split())[:_MAX_DIAGNOSTIC_LENGTH]


def _clear_exception_references(error: BaseException) -> None:
    error.__traceback__ = None
    error.__context__ = None
    error.__cause__ = None


__all__ = [
    "ComtypesSemanticText",
    "SemanticCaretRequest",
    "SemanticSelectionRequest",
    "SemanticTextClient",
    "WindowsUiaClients",
    "create_windows_uia_clients",
]
