# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import base64
import ctypes
import hashlib
import importlib
import math
import sys
import threading
import time
from collections.abc import Callable, Mapping
from ctypes import wintypes
from dataclasses import dataclass, field, replace
from types import ModuleType
from typing import Any, Literal, Protocol, TypeAlias

from voice_muffin.context.capture_progress import report_capture_progress
from voice_muffin.context.model import (
    AdjacentEdgeStatus,
    CaretDiagnostics,
    CaretRepairKind,
    CaretRetryDisposition,
    CaretRetrySkipReason,
    CaretSourceKind,
    DocumentContext,
    DocumentRef,
    ElementRef,
    FocusContext,
    SelectionContext,
    SurroundingTextContext,
    WindowRef,
)
from voice_muffin.core.config import ContextConfig
from voice_muffin.platform.base import WindowRefComparison
from voice_muffin.platform.windows.window_catalog import make_window_ref, parse_window_ref

MonotonicClock: TypeAlias = Callable[[], float]
WindowComparator: TypeAlias = Callable[[WindowRef, WindowRef], WindowRefComparison]
PointerStack: TypeAlias = list[Any]
UiaFactory: TypeAlias = Callable[[ContextConfig, MonotonicClock], "UiaCaptureProvider"]
PatternWrapper: TypeAlias = Callable[[object, type[Any]], Any]
SleepFunction: TypeAlias = Callable[[float], None]
_RepairReason: TypeAlias = Literal[
    # collapsed-caret repair
    "boundary_text_match",
    "boundary_text_mismatch",
    "surrounding_text_limit_zero",
    "document_text_unavailable",
    "document_text_truncated",
    "document_text_incomplete",
    "adjacent_text_unavailable",
    # selected-range repair
    "selected_text_match",
    "repaired_text_mismatch",
    "selected_text_unavailable",
    "selected_text_truncated",
    "selected_text_incomplete",
    "selected_text_empty_after_boundary_trim",
    "repaired_text_unavailable",
    "repaired_text_truncated",
    "repaired_text_incomplete",
    # both repair paths
    "repair_provider_abort",
    "repair_provider_exception",
    # not-attempted classifier
    "selection_collapse_state_unavailable",
    "caret_outside_both_document_boundaries",
    "caret_repair_not_applicable",
    "multiple_selection_ranges",
    "selected_range_repair_not_applicable",
]
_CaretRetryTrigger: TypeAlias = Literal[
    "",
    "boundary_text_mismatch",
    "repaired_text_mismatch",
    "selection_outside_document",
    "endpoint_comparison_invalid",
]

_COINIT_MULTITHREADED = 0
_S_OK = 0x00000000
_S_FALSE = 0x00000001
_RPC_E_CHANGED_MODE = 0x80010106
_E_ACCESSDENIED = 0x80070005
_UIA_E_TIMEOUT = 0x80131505
_GA_ROOT = 2
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_MAX_OWNER_ANCESTORS = 64
_MAX_RUNTIME_ID_LENGTH = 256
_MAX_FOCUS_NAME_UNITS = 4096
_MAX_DIAGNOSTIC_LENGTH = 512
_MAX_RANGE_MISMATCH_PREVIEW_CHARS = 96
_MAX_UIA_TEXT_REQUEST = 0x7FFFFFFF
_TEXT_PATTERN_RANGE_ENDPOINT_START = 0
_TEXT_PATTERN_RANGE_ENDPOINT_END = 1
_TEXT_UNIT_CHARACTER = 0

_CONTROL_TYPE_NAMES = {
    50000: "button",
    50001: "calendar",
    50002: "check_box",
    50003: "combo_box",
    50004: "edit",
    50005: "hyperlink",
    50006: "image",
    50007: "list_item",
    50008: "list",
    50009: "menu",
    50010: "menu_bar",
    50011: "menu_item",
    50012: "progress_bar",
    50013: "radio_button",
    50014: "scroll_bar",
    50015: "slider",
    50016: "spinner",
    50017: "status_bar",
    50018: "tab",
    50019: "tab_item",
    50020: "text",
    50021: "tool_bar",
    50022: "tool_tip",
    50023: "tree",
    50024: "tree_item",
    50025: "custom",
    50026: "group",
    50027: "thumb",
    50028: "data_grid",
    50029: "data_item",
    50030: "document",
    50031: "split_button",
    50032: "window",
    50033: "pane",
    50034: "header",
    50035: "header_item",
    50036: "table",
    50037: "title_bar",
    50038: "separator",
    50039: "semantic_zoom",
    50040: "app_bar",
}


def _wrap_comtypes_pattern_pointer(
    raw_pointer: object,
    interface: type[Any],
) -> Any:
    """Turn GetCurrentPatternAs's raw void pointer into its owning COM wrapper."""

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


def split_caret_range_result(raw: object) -> tuple[object, Any | None]:
    """Identify GetCaretRange out values without assuming comtypes tuple order."""

    active: object = None
    candidate: object = raw
    if isinstance(raw, tuple | list):
        if len(raw) != 2:
            return None, None
        first, second = raw
        if hasattr(first, "CompareEndpoints"):
            active, candidate = second, first
        else:
            active, candidate = first, second
    if candidate is None or not hasattr(candidate, "CompareEndpoints"):
        return active, None
    raw_pointer = getattr(candidate, "value", candidate)
    if isinstance(raw_pointer, int) and raw_pointer == 0:
        return active, None
    try:
        if not bool(candidate):
            return active, None
    except (OSError, TypeError, ValueError):
        # Some COM proxy wrappers do not implement a side-effect-free truth test.
        return active, candidate
    return active, candidate


@dataclass(frozen=True)
class BoundedText:
    text: str
    truncated: bool
    complete: bool
    returned_uia_units: int
    adjacent_edge: AdjacentEdgeStatus = "unknown"


@dataclass(frozen=True)
class UiaFocusCaptureResult:
    focus: FocusContext | None = None
    selection: SelectionContext | None = None
    document: DocumentContext | None = None
    surrounding_text: SurroundingTextContext | None = None
    obtained: bool = False
    selection_obtained: bool = False
    text_obtained: bool = False
    unavailable_fields: tuple[str, ...] = ()
    approximate_fields: tuple[str, ...] = ()
    permission_denied_fields: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    dependent_groups_blocked: bool = False
    caret: CaretDiagnostics = field(default_factory=CaretDiagnostics)


@dataclass(frozen=True)
class _CaretEvidence:
    """Typed caret classification for one text-capture attempt.

    The retry predicate consumes ``retry_trigger`` directly; it never parses
    diagnostic strings.
    """

    source: CaretSourceKind = "none"
    contained: bool | None = None
    repair: CaretRepairKind = "unknown"
    retry_trigger: _CaretRetryTrigger = ""


@dataclass(frozen=True)
class _DiagnosticTextPreview:
    """One bounded text edge to append after repair metadata."""

    field: str
    value: str
    preserve_end: bool


@dataclass(frozen=True)
class _RangeRepair:
    """A repair attempt's range plus its typed reason and details string."""

    range: Any | None
    reason: _RepairReason
    details: str = ""
    previews: tuple[_DiagnosticTextPreview, ...] = ()


def _repair_refusal(
    reason: _RepairReason,
    details: str = "",
    *,
    previews: tuple[_DiagnosticTextPreview, ...] = (),
) -> _RangeRepair:
    return _RangeRepair(None, reason, details, previews)


# Repair-not-attempted reasons that still prove the boundary mismatch itself
# (pure provider geometry), as opposed to read failures or app state.
_GEOMETRY_NOT_ATTEMPTED_REASONS: frozenset[str] = frozenset(
    {
        "caret_outside_both_document_boundaries",
        "caret_repair_not_applicable",
        "selection_collapse_state_unavailable",
        "selected_range_repair_not_applicable",
    }
)


def _classify_repair_outcome(
    repair_kind: str,
    repair: _RangeRepair,
) -> tuple[CaretRepairKind, _CaretRetryTrigger]:
    """Map a repair attempt to typed caret evidence and the retry trigger."""

    if repair.range is not None:
        return (
            "caret_clamped"
            if repair_kind == "collapsed_caret"
            else "selection_clamped",
            "",
        )
    if repair.reason == "boundary_text_mismatch":
        return "boundary_text_mismatch", "boundary_text_mismatch"
    if repair.reason == "repaired_text_mismatch":
        return "repaired_text_mismatch", "repaired_text_mismatch"
    if repair_kind == "not_attempted":
        if repair.reason in _GEOMETRY_NOT_ATTEMPTED_REASONS:
            return "not_attempted", "selection_outside_document"
        return "not_attempted", ""
    # Aborts, provider exceptions, and truncation/read failures: retrying
    # would not change configured caps or deterministic COM failures.
    return "repair_failed", ""


@dataclass(frozen=True)
class _UiaTextCaptureResult:
    selection: SelectionContext | None = None
    surrounding_text: SurroundingTextContext | None = None
    selection_obtained: bool = False
    text_obtained: bool = False
    unavailable_fields: tuple[str, ...] = ()
    approximate_fields: tuple[str, ...] = ()
    permission_denied_fields: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    caret: _CaretEvidence = _CaretEvidence()


@dataclass(frozen=True)
class _UiaDocumentCaptureResult:
    document: DocumentContext | None = None
    obtained: bool = False
    unavailable_fields: tuple[str, ...] = ()
    approximate_fields: tuple[str, ...] = ()
    permission_denied_fields: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


class UiaCaptureProvider(Protocol):
    @property
    def available(self) -> bool: ...

    @property
    def preload_diagnostic(self) -> str: ...

    def capture_focus(
        self,
        deadline_monotonic: float,
        active_window: WindowRef | None,
        compare_window_refs: WindowComparator,
    ) -> UiaFocusCaptureResult: ...

    def capture_rich(
        self,
        deadline_monotonic: float,
        active_window: WindowRef | None,
        compare_window_refs: WindowComparator,
        *,
        include_selection: bool,
        include_surrounding: bool,
        include_document: bool = False,
    ) -> UiaFocusCaptureResult: ...


class Ole32Protocol(Protocol):
    def co_initialize_mta(self) -> int: ...

    def co_uninitialize(self) -> None: ...


class OwnerResolver(Protocol):
    def top_level_owner(self, hwnd: int, pid: int) -> tuple[int, int, int] | None: ...


@dataclass(frozen=True)
class ComtypesDefinitions:
    create_automation: Callable[[], Any]
    iui_automation_value_pattern: type[Any]
    iui_automation_text_pattern: type[Any]
    value_pattern_id: int
    text_pattern_id: int
    is_read_only_attribute_id: int = 40015


@dataclass(frozen=True)
class ComtypesPreloadResult:
    available: bool
    diagnostic: str = ""
    definitions: ComtypesDefinitions | None = None
    imported_on_main_thread: bool = False
    external_import: bool = False


class ComtypesLoader:
    """Preload comtypes and UIA definitions before disposable workers exist."""

    def __init__(
        self,
        *,
        modules: Mapping[str, object] = sys.modules,
        import_module: Callable[[str], ModuleType] = importlib.import_module,
        definitions_loader: Callable[[], ComtypesDefinitions] | None = None,
        current_thread: Callable[[], threading.Thread] = threading.current_thread,
        main_thread: Callable[[], threading.Thread] = threading.main_thread,
        coinit_target: object = sys,
    ) -> None:
        self._modules = modules
        self._import_module = import_module
        self._definitions_loader = definitions_loader or _load_comtypes_definitions
        self._current_thread = current_thread
        self._main_thread = main_thread
        self._coinit_target = coinit_target
        self._lock = threading.Lock()
        self._result: ComtypesPreloadResult | None = None

    def preload(self) -> ComtypesPreloadResult:
        with self._lock:
            if self._result is None:
                self._result = self._preload_once()
            return self._result

    def _preload_once(self) -> ComtypesPreloadResult:
        externally_loaded = "comtypes" in self._modules
        if not externally_loaded and self._current_thread() is not self._main_thread():
            return ComtypesPreloadResult(
                available=False,
                diagnostic="uia_preload_requires_main_thread",
            )

        imported_on_main = False
        try:
            if not externally_loaded:
                setattr(  # noqa: B010 -- module-like targets expose this dynamically
                    self._coinit_target,
                    "coinit_flags",
                    _COINIT_MULTITHREADED,
                )
                self._import_module("comtypes")
                imported_on_main = True
            definitions = self._definitions_loader()
        except Exception as error:
            diagnostic = _primitive_diagnostic("uia_preload", error)
            _clear_exception_references(error)
            return ComtypesPreloadResult(
                available=False,
                diagnostic=diagnostic,
                imported_on_main_thread=imported_on_main,
                external_import=externally_loaded,
            )

        return ComtypesPreloadResult(
            available=True,
            definitions=definitions,
            imported_on_main_thread=imported_on_main,
            external_import=externally_loaded,
        )


class RawOle32:
    """Exact-HRESULT Ole32 calls used only for worker apartment ownership."""

    def __init__(self, library: object | None = None) -> None:
        if library is None:
            win_dll = getattr(ctypes, "WinDLL", None)
            if win_dll is None:
                raise OSError("ctypes.WinDLL is unavailable on this platform")
            library = win_dll("ole32", use_last_error=True)

        initialize = getattr(library, "CoInitializeEx")  # noqa: B009 -- dynamic DLL export
        initialize.argtypes = (ctypes.c_void_p, wintypes.DWORD)
        initialize.restype = ctypes.c_long
        uninitialize = getattr(library, "CoUninitialize")  # noqa: B009 -- dynamic DLL export
        uninitialize.argtypes = ()
        uninitialize.restype = None
        self._initialize = initialize
        self._uninitialize = uninitialize

    def co_initialize_mta(self) -> int:
        return _normalize_hresult(self._initialize(None, _COINIT_MULTITHREADED))

    def co_uninitialize(self) -> None:
        self._uninitialize()


class CtypesOwnerResolver:
    def __init__(
        self,
        user32: object | None = None,
        kernel32: object | None = None,
    ) -> None:
        if user32 is None or kernel32 is None:
            win_dll = getattr(ctypes, "WinDLL", None)
            if win_dll is None:
                raise OSError("ctypes.WinDLL is unavailable on this platform")
            if user32 is None:
                user32 = win_dll("user32", use_last_error=True)
            if kernel32 is None:
                kernel32 = win_dll("kernel32", use_last_error=True)

        get_ancestor = getattr(user32, "GetAncestor")  # noqa: B009 -- dynamic DLL export
        get_ancestor.argtypes = (wintypes.HWND, wintypes.UINT)
        get_ancestor.restype = wintypes.HWND
        get_pid = getattr(  # noqa: B009 -- dynamic DLL export
            user32,
            "GetWindowThreadProcessId",
        )
        get_pid.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
        get_pid.restype = wintypes.DWORD
        open_process = getattr(kernel32, "OpenProcess")  # noqa: B009 -- dynamic DLL export
        open_process.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        open_process.restype = wintypes.HANDLE
        get_process_times = getattr(  # noqa: B009 -- dynamic DLL export
            kernel32,
            "GetProcessTimes",
        )
        get_process_times.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
        )
        get_process_times.restype = wintypes.BOOL
        close_handle = getattr(kernel32, "CloseHandle")  # noqa: B009 -- dynamic DLL export
        close_handle.argtypes = (wintypes.HANDLE,)
        close_handle.restype = wintypes.BOOL
        self._get_ancestor = get_ancestor
        self._get_pid = get_pid
        self._open_process = open_process
        self._get_process_times = get_process_times
        self._close_handle = close_handle

    def top_level_owner(self, hwnd: int, pid: int) -> tuple[int, int, int] | None:
        if hwnd <= 0:
            return None
        root = _handle_value(self._get_ancestor(hwnd, _GA_ROOT)) or hwnd
        process_id = wintypes.DWORD()
        self._get_pid(root, ctypes.byref(process_id))
        resolved_pid = int(process_id.value) or pid
        if root <= 0 or resolved_pid <= 0:
            return None
        return root, resolved_pid, self._process_create_time(resolved_pid)

    def _process_create_time(self, pid: int) -> int:
        """Read the owner's creation time; 0 keeps the ref honestly approximate."""

        handle = _handle_value(
            self._open_process(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        )
        if not handle:
            return 0
        try:
            creation = wintypes.FILETIME()
            exit_time = wintypes.FILETIME()
            kernel = wintypes.FILETIME()
            user = wintypes.FILETIME()
            if not self._get_process_times(
                handle,
                ctypes.byref(creation),
                ctypes.byref(exit_time),
                ctypes.byref(kernel),
                ctypes.byref(user),
            ):
                return 0
            return (int(creation.dwHighDateTime) << 32) | int(creation.dwLowDateTime)
        finally:
            self._close_handle(handle)


class UnavailableUiaCapture:
    def __init__(self, diagnostic: str) -> None:
        self._diagnostic = diagnostic or "uia_preload_unavailable"

    @property
    def available(self) -> bool:
        return False

    @property
    def preload_diagnostic(self) -> str:
        return self._diagnostic

    def capture_focus(
        self,
        deadline_monotonic: float,
        active_window: WindowRef | None,
        compare_window_refs: WindowComparator,
    ) -> UiaFocusCaptureResult:
        del deadline_monotonic, active_window, compare_window_refs
        return UiaFocusCaptureResult(
            unavailable_fields=("focus",),
            errors=(self._diagnostic,),
            dependent_groups_blocked=True,
        )

    def capture_rich(
        self,
        deadline_monotonic: float,
        active_window: WindowRef | None,
        compare_window_refs: WindowComparator,
        *,
        include_selection: bool,
        include_surrounding: bool,
        include_document: bool = False,
    ) -> UiaFocusCaptureResult:
        del deadline_monotonic, active_window, compare_window_refs
        return UiaFocusCaptureResult(
            unavailable_fields=_requested_rich_fields(
                include_selection=include_selection,
                include_surrounding=include_surrounding,
                include_document=include_document,
            ),
            errors=(self._diagnostic,),
            dependent_groups_blocked=True,
        )


class ComtypesUiaCapture:
    """One immutable UIA definition/configuration bundle; no COM pointer is retained."""

    def __init__(
        self,
        config: ContextConfig,
        definitions: ComtypesDefinitions,
        ole32: Ole32Protocol,
        owner_resolver: OwnerResolver,
        *,
        monotonic: MonotonicClock = time.monotonic,
        pattern_wrapper: PatternWrapper = _wrap_comtypes_pattern_pointer,
        sleep: SleepFunction = time.sleep,
    ) -> None:
        self._config = config
        self._definitions = definitions
        self._ole32 = ole32
        self._owner_resolver = owner_resolver
        self._monotonic = monotonic
        self._pattern_wrapper = pattern_wrapper
        self._sleep = sleep

    @property
    def available(self) -> bool:
        return True

    @property
    def preload_diagnostic(self) -> str:
        return ""

    @property
    def config(self) -> ContextConfig:
        return self._config

    def capture_focus(
        self,
        deadline_monotonic: float,
        active_window: WindowRef | None,
        compare_window_refs: WindowComparator,
    ) -> UiaFocusCaptureResult:
        return self._capture(
            deadline_monotonic,
            active_window,
            compare_window_refs,
            include_selection=False,
            include_surrounding=False,
            include_document=False,
        )

    def capture_rich(
        self,
        deadline_monotonic: float,
        active_window: WindowRef | None,
        compare_window_refs: WindowComparator,
        *,
        include_selection: bool,
        include_surrounding: bool,
        include_document: bool = False,
    ) -> UiaFocusCaptureResult:
        return self._capture(
            deadline_monotonic,
            active_window,
            compare_window_refs,
            include_selection=include_selection,
            include_surrounding=include_surrounding,
            include_document=include_document,
        )

    def _capture(
        self,
        deadline_monotonic: float,
        active_window: WindowRef | None,
        compare_window_refs: WindowComparator,
        *,
        include_selection: bool,
        include_surrounding: bool,
        include_document: bool,
    ) -> UiaFocusCaptureResult:
        requested_fields = _requested_rich_fields(
            include_selection=include_selection,
            include_surrounding=include_surrounding,
            include_document=include_document,
        )
        report_capture_progress("uia.initialize_mta")
        try:
            hresult = self._ole32.co_initialize_mta()
        except Exception as error:
            diagnostic = _primitive_diagnostic("uia_mta_initialization", error)
            _clear_exception_references(error)
            return UiaFocusCaptureResult(
                unavailable_fields=requested_fields,
                errors=(diagnostic,),
                dependent_groups_blocked=True,
            )
        if hresult not in {_S_OK, _S_FALSE}:
            return UiaFocusCaptureResult(
                unavailable_fields=requested_fields,
                errors=(f"uia_mta_initialization_failed: hresult=0x{hresult:08X}",),
                dependent_groups_blocked=True,
            )

        owned: PointerStack = []
        result: UiaFocusCaptureResult
        cleanup_error = ""
        try:
            try:
                result = self._capture_owned(
                    owned,
                    deadline_monotonic,
                    active_window,
                    compare_window_refs,
                    include_selection=include_selection,
                    include_surrounding=include_surrounding,
                    include_document=include_document,
                )
            except _CaptureAbort as error:
                result = UiaFocusCaptureResult(
                    unavailable_fields=requested_fields,
                    permission_denied_fields=(
                        requested_fields if error.permission_denied else ()
                    ),
                    errors=(error.diagnostic,),
                    dependent_groups_blocked=True,
                )
                _clear_exception_references(error)
            except Exception as error:
                diagnostic = _primitive_diagnostic("uia_focus_capture", error)
                permission_denied = _exception_hresult(error) == _E_ACCESSDENIED
                _clear_exception_references(error)
                result = UiaFocusCaptureResult(
                    unavailable_fields=requested_fields,
                    permission_denied_fields=(requested_fields if permission_denied else ()),
                    errors=(diagnostic,),
                    dependent_groups_blocked=True,
                )
        finally:
            report_capture_progress("uia.release_pointers")
            _drop_owned_pointers(owned)
            try:
                report_capture_progress("uia.uninitialize_mta")
                self._ole32.co_uninitialize()
            except Exception as error:
                cleanup_error = _primitive_diagnostic("uia_mta_uninitialize", error)
                _clear_exception_references(error)
        if cleanup_error:
            result = replace(result, errors=_unique((*result.errors, cleanup_error)))
        report_capture_progress("uia.capture.complete")
        return result

    def _capture_owned(
        self,
        owned: PointerStack,
        deadline_monotonic: float,
        active_window: WindowRef | None,
        compare_window_refs: WindowComparator,
        *,
        include_selection: bool,
        include_surrounding: bool,
        include_document: bool,
    ) -> UiaFocusCaptureResult:
        unavailable: list[str] = []
        approximate: list[str] = []
        permission_denied: list[str] = []
        errors: list[str] = []
        requested_fields = _requested_rich_fields(
            include_selection=include_selection,
            include_surrounding=include_surrounding,
            include_document=include_document,
        )

        report_capture_progress("uia.create_automation")
        try:
            automation = _own(owned, self._definitions.create_automation())
        except Exception as error:
            diagnostic = _primitive_diagnostic("uia_automation_create", error)
            denied = _exception_hresult(error) == _E_ACCESSDENIED
            _clear_exception_references(error)
            raise _CaptureAbort(diagnostic, permission_denied=denied) from None

        invoke = _ProviderInvoker(
            automation,
            self._config.uia_call_timeout_ms,
            deadline_monotonic,
            self._monotonic,
        )
        try:
            focused = _own(owned, invoke.call("get_focused_element", automation.GetFocusedElement))
        except _CaptureAbort:
            raise
        except Exception as error:
            diagnostic = _primitive_diagnostic("get_focused_element", error)
            denied = _exception_hresult(error) == _E_ACCESSDENIED
            _clear_exception_references(error)
            raise _CaptureAbort(diagnostic, permission_denied=denied) from None
        if focused is None:
            raise _CaptureAbort("get_focused_element_failed: provider returned no element")

        control_type = self._read_optional(
            invoke,
            "focus.control_type",
            lambda: focused.CurrentControlType,
            unavailable,
            permission_denied,
            errors,
        )
        name_value = self._read_optional(
            invoke,
            "focus.name",
            lambda: focused.CurrentName,
            unavailable,
            permission_denied,
            errors,
        )
        runtime_value = self._read_optional(
            invoke,
            "focus.runtime_id",
            focused.GetRuntimeId,
            unavailable,
            permission_denied,
            errors,
        )
        password_value = self._read_optional(
            invoke,
            "focus.is_password",
            lambda: focused.CurrentIsPassword,
            unavailable,
            permission_denied,
            errors,
        )

        role = _control_role(control_type)
        if role is None:
            unavailable.append("focus.role")
        name, name_truncated = _bounded_focus_name(name_value)
        if name_value is not _MISSING and name is None:
            unavailable.append("focus.name")
        if name_truncated:
            approximate.append("focus.name")
        runtime_id = _normalize_runtime_id(runtime_value)
        if runtime_id is None:
            unavailable.append("focus.element_ref")

        owner = self._focused_owner(
            invoke,
            owned,
            automation,
            focused,
            unavailable,
            permission_denied,
            errors,
        )
        canonical_owner: WindowRef | None = owner
        if owner is not None and active_window is not None:
            try:
                comparison = compare_window_refs(active_window, owner)
            except Exception as error:
                diagnostic = _primitive_diagnostic("focus_owner_comparison", error)
                _clear_exception_references(error)
                return UiaFocusCaptureResult(
                    unavailable_fields=_unique((*requested_fields, *unavailable)),
                    approximate_fields=_unique(approximate),
                    permission_denied_fields=_unique(permission_denied),
                    errors=_unique((*errors, diagnostic)),
                    dependent_groups_blocked=True,
                )
            if not comparison.matches:
                return UiaFocusCaptureResult(
                    unavailable_fields=_unique((*requested_fields, *unavailable)),
                    approximate_fields=_unique(approximate),
                    permission_denied_fields=_unique(permission_denied),
                    errors=_unique((
                        *errors,
                        f"focus_owner_mismatch: {comparison.details}",
                    )),
                    dependent_groups_blocked=True,
                )
            canonical_owner = active_window
            if comparison.strength == "weak":
                approximate.append("focus.owner_window")
        elif owner is None:
            unavailable.extend(("focus.owner_window", "focus.element_ref"))

        element_ref: ElementRef | None = None
        if canonical_owner is not None and runtime_id is not None:
            opaque_id = encode_element_ref(canonical_owner.opaque_id, runtime_id)
            if opaque_id is not None:
                element_ref = ElementRef(backend="windows", opaque_id=opaque_id)
        if element_ref is None:
            unavailable.append("focus.element_ref")
        elif canonical_owner is not None:
            owner_components = parse_window_ref(canonical_owner)
            if owner_components is not None and owner_components[2] == 0:
                approximate.append("focus.element_ref")

        is_password = _normalize_uia_bool(password_value)
        # Observe-only: password state is recorded but never gates capture
        # (see AGENTS.md core design decision). Editability, value preview,
        # and the dependent text groups are read regardless of password state.
        if is_password is None:
            unavailable.append("focus.is_password")
        is_editable: bool | None = self._read_editable(
            invoke,
            owned,
            focused,
            unavailable,
            permission_denied,
            errors,
        )
        value_preview: str | None = self._read_value_preview(
            invoke,
            owned,
            focused,
            unavailable,
            approximate,
            permission_denied,
            errors,
        )

        focus = FocusContext(
            element_ref=element_ref,
            role=role,
            name=name,
            value_preview=value_preview,
            is_editable=is_editable,
            is_password=is_password,
            owner_window=canonical_owner,
        )
        optional_deadline = _optional_uia_deadline(
            deadline_monotonic,
            self._config.uia_call_timeout_ms,
        )
        rich_invoke = _ProviderInvoker(
            automation,
            self._config.uia_call_timeout_ms,
            optional_deadline,
            self._monotonic,
            deadline_error="uia_optional_budget_exhausted",
        )
        text_result = _UiaTextCaptureResult()
        document_result = _UiaDocumentCaptureResult()
        retry_disposition: CaretRetryDisposition = "not_attempted"
        retry_skip: CaretRetrySkipReason = ""
        retry_yield_applied_ms = 0
        document_element = focused
        if include_selection or include_surrounding:
            requested_text_fields = _requested_rich_fields(
                include_selection=include_selection,
                include_surrounding=include_surrounding,
                include_document=False,
            )[1:]
            text_mark = len(owned)
            aborted = False
            try:
                text_result = self._read_selection_and_surrounding(
                    rich_invoke,
                    owned,
                    focused,
                    include_selection=include_selection,
                    include_surrounding=include_surrounding,
                )
            except _CaptureAbort as error:
                aborted = True
                unavailable.extend(requested_text_fields)
                if error.permission_denied:
                    permission_denied.extend(requested_text_fields)
                errors.append(error.diagnostic)
                _clear_exception_references(error)
            retry_skip = "no_trigger"
            if not aborted and text_result.caret.retry_trigger:
                (
                    retry_disposition,
                    retry_skip,
                    retry_yield_applied_ms,
                    text_result,
                    document_element,
                ) = self._retry_text_capture(
                    rich_invoke,
                    owned,
                    text_mark,
                    optional_deadline,
                    first_result=text_result,
                    first_runtime_id=runtime_id,
                    automation=automation,
                    fallback_element=focused,
                    include_selection=include_selection,
                    include_surrounding=include_surrounding,
                    errors=errors,
                )
            unavailable.extend(text_result.unavailable_fields)
            approximate.extend(text_result.approximate_fields)
            permission_denied.extend(text_result.permission_denied_fields)
            errors.extend(text_result.errors)

        # Surrounding text is captured first so it remains a useful fallback
        # if a full-document provider call reaches its bound or deadline.
        if include_document:
            try:
                document_result = self._read_document(
                    rich_invoke,
                    owned,
                    document_element,
                    element_ref=element_ref,
                    title=name or None,
                    identity_approximate="focus.element_ref" in approximate,
                    title_approximate=name_truncated,
                )
            except _CaptureAbort as error:
                unavailable.append("document")
                if error.permission_denied:
                    permission_denied.append("document")
                errors.append(error.diagnostic)
                _clear_exception_references(error)
            unavailable.extend(document_result.unavailable_fields)
            approximate.extend(document_result.approximate_fields)
            permission_denied.extend(document_result.permission_denied_fields)
            errors.extend(document_result.errors)

        return UiaFocusCaptureResult(
            focus=focus,
            selection=text_result.selection,
            document=document_result.document,
            surrounding_text=text_result.surrounding_text,
            obtained=True,
            selection_obtained=text_result.selection_obtained,
            text_obtained=text_result.text_obtained or document_result.obtained,
            unavailable_fields=_unique(unavailable),
            approximate_fields=_unique(approximate),
            permission_denied_fields=_unique(permission_denied),
            errors=_unique(errors),
            dependent_groups_blocked=False,
            caret=CaretDiagnostics(
                source=text_result.caret.source,
                active=None,
                contained=text_result.caret.contained,
                repair=text_result.caret.repair,
                retry_disposition=retry_disposition,
                retry_skip_reason=retry_skip,
                retry_yield_applied_ms=retry_yield_applied_ms,
            ),
        )

    def _retry_text_capture(
        self,
        rich_invoke: _ProviderInvoker,
        owned: PointerStack,
        text_mark: int,
        optional_deadline: float,
        *,
        first_result: _UiaTextCaptureResult,
        first_runtime_id: tuple[int, ...] | None,
        automation: Any,
        fallback_element: Any,
        include_selection: bool,
        include_surrounding: bool,
        errors: list[str],
    ) -> tuple[
        CaretRetryDisposition,
        CaretRetrySkipReason,
        int,
        _UiaTextCaptureResult,
        Any,
    ]:
        """Run exactly one fresh text re-acquisition after a caret mismatch.

        Focus-element identity is proven here via runtime-id equality;
        foreground-window, environment-generation, and input-count stability
        are enforced structurally by the post-capture foreground re-stamp and
        the builder's torn-capture rejection, so a retry that races such a
        change produces a torn capture that is discarded one layer up.

        The disposition measures mismatch recurrence only: a second attempt
        that fails differently (for example a lost TextPattern) still reads
        as ``repaired``; measurement readers should cross-check
        ``unavailable=`` on the context event.
        """

        # One provider call must still fit after the configured yield; the
        # yield loses to the deadline — never extend it (flagged for review).
        remaining_ms = _remaining_whole_milliseconds(
            optional_deadline,
            self._monotonic(),
        )
        required_ms = self._config.retry_yield_ms + self._config.uia_call_timeout_ms
        if remaining_ms < required_ms:
            if self._config.retry_yield_ms > 0:
                errors.append(
                    "caret_retry_yield_skipped_by_deadline: "
                    f"remaining_ms={remaining_ms} required_ms={required_ms}"
                )
            return ("not_attempted", "deadline_insufficient", 0, first_result, fallback_element)

        # Release the first attempt's ranges before reacquisition, in reverse
        # order like _drop_owned_pointers, never dropping below the mark.
        while len(owned) > text_mark:
            pointer = owned.pop()
            del pointer

        applied_ms = self._config.retry_yield_ms
        if applied_ms > 0:
            self._sleep(applied_ms / 1000.0)

        try:
            fresh = _own(
                owned,
                rich_invoke.call(
                    "caret_retry.get_focused_element",
                    automation.GetFocusedElement,
                ),
            )
            if fresh is None:
                return (
                    "not_attempted",
                    "reacquire_failed",
                    applied_ms,
                    first_result,
                    fallback_element,
                )
            fresh_runtime_id = _normalize_runtime_id(
                rich_invoke.call("caret_retry.runtime_id", fresh.GetRuntimeId)
            )
        except _CaptureAbort as error:
            errors.append(error.diagnostic)
            _clear_exception_references(error)
            return (
                "not_attempted",
                "reacquire_failed",
                applied_ms,
                first_result,
                fallback_element,
            )
        except Exception as error:
            errors.append(_primitive_diagnostic("caret_retry.reacquire", error))
            _clear_exception_references(error)
            return (
                "not_attempted",
                "reacquire_failed",
                applied_ms,
                first_result,
                fallback_element,
            )
        if first_runtime_id is None or fresh_runtime_id != first_runtime_id:
            return (
                "not_attempted",
                "identity_changed",
                applied_ms,
                first_result,
                fallback_element,
            )

        try:
            second = self._read_selection_and_surrounding(
                rich_invoke,
                owned,
                fresh,
                include_selection=include_selection,
                include_surrounding=include_surrounding,
                retry_attempt=True,
            )
        except _CaptureAbort as error:
            errors.append(error.diagnostic)
            _clear_exception_references(error)
            return (
                "not_attempted",
                "reacquire_failed",
                applied_ms,
                first_result,
                fallback_element,
            )

        # Never loops: the second attempt's trigger is recorded, never
        # re-dispatched.
        merged_errors = _unique((*first_result.errors, *second.errors))
        if second.caret.retry_trigger:
            merged_errors = _unique(
                (
                    *merged_errors,
                    (
                        "caret_retry_still_mismatched: "
                        f"yield_ms={applied_ms} "
                        f"trigger={first_result.caret.retry_trigger} "
                        f"retry_trigger={second.caret.retry_trigger}"
                    ),
                )
            )
            return (
                "still_mismatched",
                "",
                applied_ms,
                replace(second, errors=merged_errors),
                fresh,
            )
        return (
            "repaired",
            "",
            applied_ms,
            replace(second, errors=merged_errors),
            fresh,
        )

    def _read_selection_and_surrounding(
        self,
        invoke: _ProviderInvoker,
        owned: PointerStack,
        focused: Any,
        *,
        include_selection: bool,
        include_surrounding: bool,
        retry_attempt: bool = False,
    ) -> _UiaTextCaptureResult:
        unavailable: list[str] = []
        approximate: list[str] = []
        permission_denied: list[str] = []
        errors: list[str] = []
        requested_fields = _requested_rich_fields(
            include_selection=include_selection,
            include_surrounding=include_surrounding,
            include_document=False,
        )[1:]
        caret_source: CaretSourceKind = "none"
        caret_contained: bool | None = None
        caret_repair: CaretRepairKind = "unknown"
        caret_trigger: _CaretRetryTrigger = ""
        # A distinct stable code attributes second-attempt refusals without
        # string prefixes (which would corrupt stable-code projection).
        document_range_failed_code = (
            "surrounding_text.document_range_failed_after_retry"
            if retry_attempt
            else "surrounding_text.document_range_failed"
        )

        def result(
            *,
            selection: SelectionContext | None = None,
            surrounding_text: SurroundingTextContext | None = None,
            selection_obtained: bool = False,
            text_obtained: bool = False,
        ) -> _UiaTextCaptureResult:
            return _UiaTextCaptureResult(
                selection=selection,
                surrounding_text=surrounding_text,
                selection_obtained=selection_obtained,
                text_obtained=text_obtained,
                unavailable_fields=_unique(unavailable),
                approximate_fields=_unique(approximate),
                permission_denied_fields=_unique(permission_denied),
                errors=_unique(errors),
                caret=_CaretEvidence(
                    source=caret_source,
                    contained=caret_contained,
                    repair=caret_repair,
                    retry_trigger=caret_trigger,
                ),
            )

        pattern = self._query_pattern(
            invoke,
            owned,
            focused,
            self._definitions.text_pattern_id,
            self._definitions.iui_automation_text_pattern,
            "selection.text_pattern",
            unavailable,
            permission_denied,
            errors,
        )
        if pattern is None:
            unavailable.extend(requested_fields)
            return result()

        try:
            ranges = _own(
                owned,
                invoke.call("selection.ranges", pattern.GetSelection),
            )
            if ranges is None:
                errors.append("selection.ranges_failed: provider returned no range array")
                unavailable.extend(requested_fields)
                return result()
            range_count_value = invoke.call(
                "selection.range_count",
                lambda: ranges.Length,
            )
            if (
                not isinstance(range_count_value, int)
                or isinstance(range_count_value, bool)
                or range_count_value < 1
            ):
                errors.append("selection.range_count_failed: provider returned no usable range")
                unavailable.extend(requested_fields)
                return result()
            selection_range = _own(
                owned,
                invoke.call(
                    "selection.first_range",
                    lambda: ranges.GetElement(0),
                ),
            )
            if selection_range is None:
                errors.append("selection.first_range_failed: provider returned no range")
                unavailable.extend(requested_fields)
                return result()
            caret_source = "legacy_selection"
        except _CaptureAbort:
            raise
        except Exception as error:
            _record_provider_exception(
                "selection.ranges",
                error,
                requested_fields,
                unavailable,
                permission_denied,
                errors,
            )
            return result()

        multiple_ranges = range_count_value > 1
        if multiple_ranges:
            if include_selection:
                approximate.append("selection.ranges")
            if include_surrounding:
                approximate.append("surrounding_text.selection_range")

        is_collapsed: bool | None = None
        try:
            endpoint_comparison = invoke.call(
                "selection.is_collapsed",
                lambda: selection_range.CompareEndpoints(
                    _TEXT_PATTERN_RANGE_ENDPOINT_START,
                    selection_range,
                    _TEXT_PATTERN_RANGE_ENDPOINT_END,
                ),
            )
        except _CaptureAbort as error:
            _record_capture_abort(error, requested_fields, unavailable, permission_denied, errors)
            partial_selection = SelectionContext() if include_selection else None
            return result(
                selection=partial_selection,
                selection_obtained=include_selection,
            )
        except Exception as error:
            _record_provider_exception(
                "selection.is_collapsed",
                error,
                ("selection.is_collapsed",),
                unavailable,
                permission_denied,
                errors,
            )
        else:
            if isinstance(endpoint_comparison, int) and not isinstance(
                endpoint_comparison, bool
            ):
                is_collapsed = endpoint_comparison == 0
            else:
                unavailable.append("selection.is_collapsed")
                errors.append(
                    "selection.is_collapsed_failed: provider returned a non-integer comparison"
                )

        try:
            selected_text = self._read_bounded_range_text(
                invoke,
                selection_range,
                self._config.selection_max_chars,
                "selection.text",
                unavailable,
                permission_denied,
                errors,
            )
        except _CaptureAbort as error:
            _record_capture_abort(error, requested_fields, unavailable, permission_denied, errors)
            partial_selection = (
                SelectionContext(is_collapsed=is_collapsed) if include_selection else None
            )
            partial_surrounding = (
                SurroundingTextContext() if include_surrounding else None
            )
            return result(
                selection=partial_selection,
                surrounding_text=partial_surrounding,
                selection_obtained=include_selection,
                text_obtained=include_surrounding,
            )

        selection: SelectionContext | None = None
        selected = selected_text.text if selected_text is not None else ""
        selection_complete = (
            selected_text is not None and selected_text.complete and not multiple_ranges
        )
        if selected_text is None:
            if include_selection:
                unavailable.append("selection.text")
            if include_surrounding:
                unavailable.append("surrounding_text.selected")
        elif selected_text.truncated or not selection_complete:
            if include_selection:
                approximate.append("selection.text")
            if include_surrounding:
                approximate.append("surrounding_text.selected")

        if include_selection:
            text_hash = (
                _hash_text(selected_text.text)
                if selected_text is not None and selection_complete
                else None
            )
            selection = SelectionContext(
                text=selected_text.text if selected_text is not None else None,
                text_hash=text_hash,
                is_collapsed=is_collapsed,
                text_truncated=(
                    selected_text.truncated if selected_text is not None else False
                ),
            )

        if not include_surrounding:
            return result(
                selection=selection,
                selection_obtained=include_selection,
            )

        # Some Chromium/WebView providers let a focused edit's selection range
        # move through the ancestor document even though DocumentRange is
        # correctly scoped to the edit.  Treat that focused range as the
        # authoritative boundary for surrounding text.
        surrounding_range = selection_range
        document_range = None
        document_edges: tuple[bool, bool] | None = None
        try:
            document_range = _own(
                owned,
                invoke.call(
                    "surrounding_text.document_range",
                    lambda: pattern.DocumentRange,
                ),
            )
        except _CaptureAbort as error:
            _record_capture_abort(
                error,
                ("surrounding_text.before", "surrounding_text.after"),
                unavailable,
                permission_denied,
                errors,
            )
            return result(
                selection=selection,
                surrounding_text=SurroundingTextContext(selected=selected),
                selection_obtained=include_selection,
                text_obtained=True,
            )
        except Exception as error:
            errors.append(
                _primitive_diagnostic("surrounding_text.document_range", error)
            )
            _clear_exception_references(error)
        if document_range is None:
            errors.append(
                f"{document_range_failed_code}: "
                "provider returned no document range"
            )
        else:
            try:
                start_comparison = invoke.call(
                    "surrounding_text.compare_document_start",
                    lambda: selection_range.CompareEndpoints(
                        _TEXT_PATTERN_RANGE_ENDPOINT_START,
                        document_range,
                        _TEXT_PATTERN_RANGE_ENDPOINT_START,
                    ),
                )
                end_comparison = invoke.call(
                    "surrounding_text.compare_document_end",
                    lambda: selection_range.CompareEndpoints(
                        _TEXT_PATTERN_RANGE_ENDPOINT_END,
                        document_range,
                        _TEXT_PATTERN_RANGE_ENDPOINT_END,
                    ),
                )
            except _CaptureAbort as error:
                _record_capture_abort(
                    error,
                    ("surrounding_text.before", "surrounding_text.after"),
                    unavailable,
                    permission_denied,
                    errors,
                )
                return result(
                    selection=selection,
                    surrounding_text=SurroundingTextContext(selected=selected),
                    selection_obtained=include_selection,
                    text_obtained=True,
                )
            except Exception as error:
                _record_provider_exception(
                    "surrounding_text.document_range",
                    error,
                    ("surrounding_text.before", "surrounding_text.after"),
                    unavailable,
                    permission_denied,
                    errors,
                )
                return result(
                    selection=selection,
                    surrounding_text=SurroundingTextContext(selected=selected),
                    selection_obtained=include_selection,
                    text_obtained=True,
                )
            if (
                not isinstance(start_comparison, int)
                or isinstance(start_comparison, bool)
                or not isinstance(end_comparison, int)
                or isinstance(end_comparison, bool)
            ):
                errors.append(
                    f"{document_range_failed_code}: provider "
                    "returned a non-integer endpoint comparison"
                )
                # A live range returning garbage comparisons suggests a stale
                # provider view; a fresh acquisition may recover it.
                caret_trigger = "endpoint_comparison_invalid"
                unavailable.extend(
                    ("surrounding_text.before", "surrounding_text.after")
                )
                return result(
                    selection=selection,
                    surrounding_text=SurroundingTextContext(selected=selected),
                    selection_obtained=include_selection,
                    text_obtained=True,
                )
            outside_start = start_comparison < 0
            outside_end = end_comparison > 0
            if outside_start or outside_end:
                caret_contained = False
                # Chromium may expose an ancestor-scoped selection beside a focused edit.
                # Repair only when text proves the focused DocumentRange boundary.
                repairable_caret = (
                    is_collapsed is True
                    and outside_start is not outside_end
                )
                if repairable_caret:
                    repair_kind = "collapsed_caret"
                    repair = self._repair_collapsed_caret_anchor(
                        invoke,
                        owned,
                        selection_range,
                        document_range,
                        at_start=outside_start,
                        unavailable=unavailable,
                        permission_denied=permission_denied,
                        errors=errors,
                    )
                elif (
                    is_collapsed is False
                    and selection_complete
                    and selected_text is not None
                ):
                    repair_kind = "selected_range"
                    repair = self._repair_selected_range_anchor(
                        invoke,
                        owned,
                        selection_range,
                        document_range,
                        selected_text=selected_text,
                        outside_start=outside_start,
                        outside_end=outside_end,
                        unavailable=unavailable,
                        permission_denied=permission_denied,
                        errors=errors,
                    )
                else:
                    repair_kind = "not_attempted"
                    repair = _range_repair_not_attempted(
                        is_collapsed=is_collapsed,
                        multiple_ranges=multiple_ranges,
                        selected_text=selected_text,
                        outside_start=outside_start,
                        outside_end=outside_end,
                    )
                caret_repair, caret_trigger = _classify_repair_outcome(
                    repair_kind,
                    repair,
                )
                if repair.range is not None:
                    surrounding_range = repair.range
                    document_edges = (
                        outside_start or start_comparison == 0,
                        outside_end or end_comparison == 0,
                    )
                    errors.append(
                        _range_repair_diagnostic(
                            "surrounding_text.selection_clamped_to_document_boundary",
                            range_count=range_count_value,
                            is_collapsed=is_collapsed,
                            start_comparison=start_comparison,
                            end_comparison=end_comparison,
                            outside_start=outside_start,
                            outside_end=outside_end,
                            repair_kind=repair_kind,
                            repair=repair,
                        )
                    )
                else:
                    errors.append(
                        _range_repair_diagnostic(
                            document_range_failed_code,
                            range_count=range_count_value,
                            is_collapsed=is_collapsed,
                            start_comparison=start_comparison,
                            end_comparison=end_comparison,
                            outside_start=outside_start,
                            outside_end=outside_end,
                            repair_kind=repair_kind,
                            repair=repair,
                        )
                    )
                    unavailable.extend(
                        ("surrounding_text.before", "surrounding_text.after")
                    )
                    return result(
                        selection=selection,
                        surrounding_text=SurroundingTextContext(
                            selected=selected
                        ),
                        selection_obtained=include_selection,
                        text_obtained=True,
                    )
            else:
                caret_contained = True
                caret_repair = "none"
                document_edges = (
                    start_comparison == 0,
                    end_comparison == 0,
                )

        before: BoundedText | None = None
        after: BoundedText | None = None
        try:
            before = self._read_surrounding_side(
                invoke,
                owned,
                surrounding_range,
                document_range,
                at_document_edge=(
                    None if document_edges is None else document_edges[0]
                ),
                before=True,
                maximum_units=self._config.surrounding_before_chars,
                unavailable=unavailable,
                permission_denied=permission_denied,
                errors=errors,
            )
        except _CaptureAbort as error:
            remaining_fields = ("surrounding_text.before", "surrounding_text.after")
            _record_capture_abort(
                error,
                remaining_fields,
                unavailable,
                permission_denied,
                errors,
            )
            surrounding = SurroundingTextContext(selected=selected)
            return result(
                selection=selection,
                surrounding_text=surrounding,
                selection_obtained=include_selection,
                text_obtained=True,
            )

        try:
            after = self._read_surrounding_side(
                invoke,
                owned,
                surrounding_range,
                document_range,
                at_document_edge=(
                    None if document_edges is None else document_edges[1]
                ),
                before=False,
                maximum_units=self._config.surrounding_after_chars,
                unavailable=unavailable,
                permission_denied=permission_denied,
                errors=errors,
            )
        except _CaptureAbort as error:
            _record_capture_abort(
                error,
                ("surrounding_text.after",),
                unavailable,
                permission_denied,
                errors,
            )

        if before is not None and before.truncated:
            approximate.append("surrounding_text.before")
        if after is not None and after.truncated:
            approximate.append("surrounding_text.after")
        surrounding = SurroundingTextContext(
            before=before.text if before is not None else "",
            selected=selected,
            after=after.text if after is not None else "",
            before_truncated=before.truncated if before is not None else False,
            after_truncated=after.truncated if after is not None else False,
            before_edge=(
                before.adjacent_edge if before is not None else "unknown"
            ),
            after_edge=after.adjacent_edge if after is not None else "unknown",
        )
        return result(
            selection=selection,
            surrounding_text=surrounding,
            selection_obtained=include_selection,
            text_obtained=True,
        )

    def _repair_selected_range_anchor(
        self,
        invoke: _ProviderInvoker,
        owned: PointerStack,
        selection_range: Any,
        document_range: Any,
        *,
        selected_text: BoundedText,
        outside_start: bool,
        outside_end: bool,
        unavailable: list[str],
        permission_denied: list[str],
        errors: list[str],
    ) -> _RangeRepair:
        """Repair outside selection endpoints only when selected text still matches."""

        preserve_end = outside_start and not outside_end
        if selected_text.truncated:
            return _repair_refusal(
                "selected_text_truncated",
                (
                    f"selected_text_complete={selected_text.complete} "
                    f"selected_text_truncated={selected_text.truncated} "
                    f"selected_text_edge={selected_text.adjacent_edge} "
                    f"returned_uia_units={selected_text.returned_uia_units}"
                ),
                previews=(
                    _DiagnosticTextPreview(
                        "selected_text",
                        selected_text.text,
                        preserve_end,
                    ),
                ),
            )
        if not selected_text.complete:
            return _repair_refusal(
                "selected_text_incomplete",
                (
                    f"selected_text_complete={selected_text.complete} "
                    f"selected_text_truncated={selected_text.truncated} "
                    f"selected_text_edge={selected_text.adjacent_edge} "
                    f"returned_uia_units={selected_text.returned_uia_units}"
                ),
                previews=(
                    _DiagnosticTextPreview(
                        "selected_text",
                        selected_text.text,
                        preserve_end,
                    ),
                ),
            )

        provider_boundaries = "\r\n\uFFFC"
        expected_text = selected_text.text.strip(provider_boundaries)
        if not expected_text:
            return _repair_refusal(
                "selected_text_empty_after_boundary_trim",
                (
                    f"selected_text_complete={selected_text.complete} "
                    f"selected_text_truncated={selected_text.truncated} "
                    f"selected_text_edge={selected_text.adjacent_edge}"
                ),
                previews=(
                    _DiagnosticTextPreview(
                        "selected_text",
                        selected_text.text,
                        preserve_end,
                    ),
                ),
            )

        internal_unavailable: list[str] = []
        internal_permission_denied: list[str] = []
        internal_errors: list[str] = []
        try:
            repaired = _own(
                owned,
                invoke.call(
                    "surrounding_text.repair_selection.clone",
                    selection_range.Clone,
                ),
            )
            if repaired is None:
                raise ValueError("provider returned no cloned selection range")
            if outside_start:
                invoke.call(
                    "surrounding_text.repair_selection.start",
                    lambda: repaired.MoveEndpointByRange(
                        _TEXT_PATTERN_RANGE_ENDPOINT_START,
                        document_range,
                        _TEXT_PATTERN_RANGE_ENDPOINT_START,
                    ),
                )
            if outside_end:
                invoke.call(
                    "surrounding_text.repair_selection.end",
                    lambda: repaired.MoveEndpointByRange(
                        _TEXT_PATTERN_RANGE_ENDPOINT_END,
                        document_range,
                        _TEXT_PATTERN_RANGE_ENDPOINT_END,
                    ),
                )
            repaired_text = self._read_bounded_range_text(
                invoke,
                repaired,
                self._config.selection_max_chars,
                "surrounding_text.repair_selection.text",
                internal_unavailable,
                internal_permission_denied,
                internal_errors,
            )
        except _CaptureAbort as error:
            _record_capture_abort(
                error,
                ("surrounding_text.before", "surrounding_text.after"),
                unavailable,
                permission_denied,
                errors,
            )
            return _repair_refusal("repair_provider_abort")
        except Exception as error:
            _record_provider_exception(
                "surrounding_text.repair_selection",
                error,
                ("surrounding_text.before", "surrounding_text.after"),
                unavailable,
                permission_denied,
                errors,
            )
            return _repair_refusal("repair_provider_exception")

        if repaired_text is None:
            errors.extend(internal_errors)
            return _repair_refusal(
                "repaired_text_unavailable",
                f"internal_unavailable={tuple(internal_unavailable)!r}",
            )
        if repaired_text.truncated:
            errors.extend(internal_errors)
            return _repair_refusal(
                "repaired_text_truncated",
                (
                    f"repaired_text_complete={repaired_text.complete} "
                    f"repaired_text_truncated={repaired_text.truncated} "
                    f"repaired_text_edge={repaired_text.adjacent_edge} "
                    f"returned_uia_units={repaired_text.returned_uia_units}"
                ),
                previews=(
                    _DiagnosticTextPreview(
                        "repaired_text",
                        repaired_text.text,
                        preserve_end,
                    ),
                ),
            )
        if not repaired_text.complete:
            errors.extend(internal_errors)
            return _repair_refusal(
                "repaired_text_incomplete",
                (
                    f"repaired_text_complete={repaired_text.complete} "
                    f"repaired_text_truncated={repaired_text.truncated} "
                    f"repaired_text_edge={repaired_text.adjacent_edge} "
                    f"returned_uia_units={repaired_text.returned_uia_units}"
                ),
                previews=(
                    _DiagnosticTextPreview(
                        "repaired_text",
                        repaired_text.text,
                        preserve_end,
                    ),
                ),
            )
        normalized_repaired_text = repaired_text.text.strip(provider_boundaries)
        if normalized_repaired_text != expected_text:
            return _repair_refusal(
                "repaired_text_mismatch",
                (
                    f"selected_length={len(selected_text.text)} "
                    f"repaired_length={len(repaired_text.text)} "
                    "first_mismatch_index="
                    f"{_first_mismatch_index(expected_text, normalized_repaired_text)}"
                ),
                previews=(
                    _DiagnosticTextPreview(
                        "expected",
                        expected_text,
                        preserve_end,
                    ),
                    _DiagnosticTextPreview(
                        "repaired",
                        normalized_repaired_text,
                        preserve_end,
                    ),
                ),
            )
        return _RangeRepair(
            repaired,
            "selected_text_match",
            (
                f"selected_length={len(selected_text.text)} "
                f"expected_length={len(expected_text)} "
                f"repaired_length={len(repaired_text.text)} "
                f"normalized_repaired_length={len(normalized_repaired_text)} "
                f"selected_complete={selected_text.complete} "
                f"selected_truncated={selected_text.truncated} "
                f"repaired_complete={repaired_text.complete} "
                f"repaired_truncated={repaired_text.truncated} "
                f"selected_edge={selected_text.adjacent_edge} "
                f"repaired_edge={repaired_text.adjacent_edge}"
            ),
        )

    def _repair_collapsed_caret_anchor(
        self,
        invoke: _ProviderInvoker,
        owned: PointerStack,
        selection_range: Any,
        document_range: Any,
        *,
        at_start: bool,
        unavailable: list[str],
        permission_denied: list[str],
        errors: list[str],
    ) -> _RangeRepair:
        """Repair an outside caret only when adjacent text proves the boundary."""

        preserve_end = not at_start
        maximum_units = (
            self._config.surrounding_after_chars
            if at_start
            else self._config.surrounding_before_chars
        )
        if maximum_units <= 0:
            return _repair_refusal("surrounding_text_limit_zero")

        internal_unavailable: list[str] = []
        internal_permission_denied: list[str] = []
        internal_errors: list[str] = []
        try:
            document_text = self._read_bounded_range_text(
                invoke,
                document_range,
                maximum_units,
                "surrounding_text.repair_document",
                internal_unavailable,
                internal_permission_denied,
                internal_errors,
            )
            adjacent = self._read_surrounding_side(
                invoke,
                owned,
                selection_range,
                None,
                at_document_edge=None,
                before=not at_start,
                maximum_units=maximum_units,
                unavailable=internal_unavailable,
                permission_denied=internal_permission_denied,
                errors=internal_errors,
            )
        except _CaptureAbort as error:
            _record_capture_abort(
                error,
                ("surrounding_text.before", "surrounding_text.after"),
                unavailable,
                permission_denied,
                errors,
            )
            return _repair_refusal("repair_provider_abort")

        if document_text is None:
            errors.extend(internal_errors)
            return _repair_refusal(
                "document_text_unavailable",
                f"internal_unavailable={tuple(internal_unavailable)!r}",
            )
        if document_text.truncated:
            errors.extend(internal_errors)
            return _repair_refusal(
                "document_text_truncated",
                (
                    f"at_start={at_start} "
                    f"document_text_complete={document_text.complete} "
                    f"document_text_truncated={document_text.truncated} "
                    f"document_text_edge={document_text.adjacent_edge} "
                    f"returned_uia_units={document_text.returned_uia_units}"
                ),
                previews=(
                    _DiagnosticTextPreview(
                        "document_text",
                        document_text.text,
                        preserve_end,
                    ),
                ),
            )
        if not document_text.complete:
            errors.extend(internal_errors)
            return _repair_refusal(
                "document_text_incomplete",
                (
                    f"at_start={at_start} "
                    f"document_text_complete={document_text.complete} "
                    f"document_text_truncated={document_text.truncated} "
                    f"document_text_edge={document_text.adjacent_edge} "
                    f"returned_uia_units={document_text.returned_uia_units}"
                ),
                previews=(
                    _DiagnosticTextPreview(
                        "document_text",
                        document_text.text,
                        preserve_end,
                    ),
                ),
            )
        if adjacent is None:
            errors.extend(internal_errors)
            return _repair_refusal(
                "adjacent_text_unavailable",
                f"internal_unavailable={tuple(internal_unavailable)!r}",
            )

        provider_boundaries = "\r\n\uFFFC"
        focused_text = document_text.text.strip(provider_boundaries)
        adjacent_text = (
            adjacent.text.lstrip(provider_boundaries)
            if at_start
            else adjacent.text.rstrip(provider_boundaries)
        )
        boundary_matches = (
            bool(focused_text)
            and (
                adjacent_text.startswith(focused_text)
                if at_start
                else adjacent_text.endswith(focused_text)
            )
        )
        if not boundary_matches:
            # Ancestor ranges can contain the whole application. Preserve only
            # the caret-side edge needed to diagnose this boundary mismatch.
            return _repair_refusal(
                "boundary_text_mismatch",
                (
                    f"at_start={at_start} "
                    f"adjacent_edge={adjacent.adjacent_edge}"
                ),
                previews=(
                    _DiagnosticTextPreview(
                        "expected",
                        focused_text,
                        preserve_end,
                    ),
                    _DiagnosticTextPreview(
                        "adjacent",
                        adjacent_text,
                        preserve_end,
                    ),
                ),
            )

        boundary_endpoint = (
            _TEXT_PATTERN_RANGE_ENDPOINT_START
            if at_start
            else _TEXT_PATTERN_RANGE_ENDPOINT_END
        )
        collapse_endpoint = (
            _TEXT_PATTERN_RANGE_ENDPOINT_END
            if at_start
            else _TEXT_PATTERN_RANGE_ENDPOINT_START
        )
        try:
            repaired = _own(
                owned,
                invoke.call(
                    "surrounding_text.repair_caret.clone",
                    document_range.Clone,
                ),
            )
            if repaired is None:
                raise ValueError("provider returned no cloned document range")
            invoke.call(
                "surrounding_text.repair_caret.collapse",
                lambda: repaired.MoveEndpointByRange(
                    collapse_endpoint,
                    document_range,
                    boundary_endpoint,
                ),
            )
        except _CaptureAbort as error:
            _record_capture_abort(
                error,
                ("surrounding_text.before", "surrounding_text.after"),
                unavailable,
                permission_denied,
                errors,
            )
            return _repair_refusal("repair_provider_abort")
        except Exception as error:
            _record_provider_exception(
                "surrounding_text.repair_caret",
                error,
                ("surrounding_text.before", "surrounding_text.after"),
                unavailable,
                permission_denied,
                errors,
            )
            return _repair_refusal("repair_provider_exception")
        return _RangeRepair(
            repaired,
            "boundary_text_match",
            (
                f"at_start={at_start} "
                # The successful comparison already proves the text relationship;
                # host-adjacent text can otherwise repeat an entire application.
                f"document_length={len(document_text.text)} "
                f"focused_length={len(focused_text)} "
                f"adjacent_length={len(adjacent.text)} "
                f"normalized_adjacent_length={len(adjacent_text)} "
                f"document_complete={document_text.complete} "
                f"document_truncated={document_text.truncated} "
                f"adjacent_complete={adjacent.complete} "
                f"adjacent_truncated={adjacent.truncated} "
                f"adjacent_edge={adjacent.adjacent_edge}"
            ),
        )

    def _read_document(
        self,
        invoke: _ProviderInvoker,
        owned: PointerStack,
        focused: Any,
        *,
        element_ref: ElementRef | None,
        title: str | None,
        identity_approximate: bool,
        title_approximate: bool,
    ) -> _UiaDocumentCaptureResult:
        unavailable: list[str] = []
        approximate: list[str] = []
        permission_denied: list[str] = []
        errors: list[str] = []

        def result(
            document: DocumentContext | None = None,
            *,
            obtained: bool = False,
        ) -> _UiaDocumentCaptureResult:
            return _UiaDocumentCaptureResult(
                document=document,
                obtained=obtained,
                unavailable_fields=_unique(unavailable),
                approximate_fields=_unique(approximate),
                permission_denied_fields=_unique(permission_denied),
                errors=_unique(errors),
            )

        pattern = self._query_pattern(
            invoke,
            owned,
            focused,
            self._definitions.text_pattern_id,
            self._definitions.iui_automation_text_pattern,
            "document.text_pattern",
            unavailable,
            permission_denied,
            errors,
        )
        if pattern is None:
            unavailable.append("document")
            return result()

        document_ref = (
            DocumentRef(backend=element_ref.backend, opaque_id=element_ref.opaque_id)
            if element_ref is not None
            else None
        )
        if document_ref is None:
            unavailable.append("document.ref")
        elif identity_approximate:
            approximate.append("document.ref")
        if title is None:
            unavailable.append("document.title")
        elif title_approximate:
            approximate.append("document.title")
        document = DocumentContext(ref=document_ref, title=title)

        try:
            document_range = _own(
                owned,
                invoke.call("document.range", lambda: pattern.DocumentRange),
            )
        except _CaptureAbort as error:
            _record_capture_abort(
                error,
                ("document.full_text",),
                unavailable,
                permission_denied,
                errors,
            )
            return result(document, obtained=True)
        except Exception as error:
            _record_provider_exception(
                "document.range",
                error,
                ("document.full_text",),
                unavailable,
                permission_denied,
                errors,
            )
            return result(document, obtained=True)
        if document_range is None:
            errors.append("document.range_failed: provider returned no document range")
            unavailable.append("document.full_text")
            return result(document, obtained=True)

        try:
            bounded = self._read_bounded_range_text(
                invoke,
                document_range,
                self._config.full_document_max_chars,
                "document.full_text",
                unavailable,
                permission_denied,
                errors,
            )
        except _CaptureAbort as error:
            _record_capture_abort(
                error,
                ("document.full_text",),
                unavailable,
                permission_denied,
                errors,
            )
            return result(document, obtained=True)
        if bounded is None:
            return result(document, obtained=True)

        full_text_available = bounded.complete
        full_text_truncated = bounded.truncated or not bounded.complete
        if not full_text_available:
            approximate.append("document.full_text")
        return result(
            replace(
                document,
                full_text=bounded.text,
                full_text_available=full_text_available,
                full_text_truncated=full_text_truncated,
            ),
            obtained=True,
        )

    def _read_bounded_range_text(
        self,
        invoke: _ProviderInvoker,
        text_range: Any,
        maximum_units: int,
        field: str,
        unavailable: list[str],
        permission_denied: list[str],
        errors: list[str],
        preserve_end: bool = False,
    ) -> BoundedText | None:
        try:
            requested = _provider_text_request(maximum_units)
        except ValueError as error:
            errors.append(f"{field}_failed: {error}")
            unavailable.append(field)
            return None
        # Providers fill GetText from the range start, so a code-unit cap on
        # before-caret text drops the caret-side tail whenever a grapheme in
        # the range spans two UTF-16 units (emoji, combining marks). The range
        # is already bounded by its validated Character-unit move, so read it
        # whole and keep the caret-side suffix instead.
        if preserve_end:
            requested = _MAX_UIA_TEXT_REQUEST

        try:
            raw_text = invoke.call(field, lambda: text_range.GetText(requested))
        except _CaptureAbort:
            raise
        except Exception as error:
            _record_provider_exception(
                field,
                error,
                (field,),
                unavailable,
                permission_denied,
                errors,
            )
            return None
        if not isinstance(raw_text, str):
            errors.append(f"{field}_failed: provider returned non-text data")
            unavailable.append(field)
            return None

        bounded = _bound_provider_text(
            raw_text,
            maximum_units,
            requested,
            preserve_end=preserve_end,
        )
        if bounded.returned_uia_units > requested:
            errors.append(f"{field}_failed: provider exceeded requested UIA text cap")
            bounded = replace(bounded, truncated=True, complete=False)
        deadline_error = invoke.deadline_expired_diagnostic(field)
        if deadline_error is not None:
            errors.append(deadline_error)
            bounded = replace(bounded, truncated=True, complete=False)
        return bounded

    def _read_surrounding_side(
        self,
        invoke: _ProviderInvoker,
        owned: PointerStack,
        selection_range: Any,
        document_range: Any | None,
        *,
        at_document_edge: bool | None,
        before: bool,
        maximum_units: int,
        unavailable: list[str],
        permission_denied: list[str],
        errors: list[str],
    ) -> BoundedText | None:
        field = "surrounding_text.before" if before else "surrounding_text.after"
        try:
            requested = _provider_text_request(maximum_units)
        except ValueError as error:
            errors.append(f"{field}_failed: {error}")
            unavailable.append(field)
            return None

        if at_document_edge is True:
            return BoundedText(
                text="",
                truncated=False,
                complete=True,
                returned_uia_units=0,
                adjacent_edge="document_edge",
            )

        try:
            text_range = _own(
                owned,
                invoke.call(f"{field}.clone", selection_range.Clone),
            )
            if text_range is None:
                errors.append(f"{field}_failed: provider returned no cloned range")
                unavailable.append(field)
                return None

            if before:
                invoke.call(
                    f"{field}.collapse",
                    lambda: text_range.MoveEndpointByRange(
                        _TEXT_PATTERN_RANGE_ENDPOINT_END,
                        selection_range,
                        _TEXT_PATTERN_RANGE_ENDPOINT_START,
                    ),
                )
                requested_movement = -requested
                moved = (
                    0
                    if at_document_edge
                    else invoke.call(
                        f"{field}.expand",
                        lambda: text_range.MoveEndpointByUnit(
                            _TEXT_PATTERN_RANGE_ENDPOINT_START,
                            _TEXT_UNIT_CHARACTER,
                            requested_movement,
                        ),
                    )
                )
            else:
                invoke.call(
                    f"{field}.collapse",
                    lambda: text_range.MoveEndpointByRange(
                        _TEXT_PATTERN_RANGE_ENDPOINT_START,
                        selection_range,
                        _TEXT_PATTERN_RANGE_ENDPOINT_END,
                    ),
                )
                requested_movement = requested
                moved = (
                    0
                    if at_document_edge
                    else invoke.call(
                        f"{field}.expand",
                        lambda: text_range.MoveEndpointByUnit(
                            _TEXT_PATTERN_RANGE_ENDPOINT_END,
                            _TEXT_UNIT_CHARACTER,
                            requested_movement,
                        ),
                    )
                )
        except _CaptureAbort:
            raise
        except Exception as error:
            _record_provider_exception(
                field,
                error,
                (field,),
                unavailable,
                permission_denied,
                errors,
            )
            return None

        if not isinstance(moved, int) or isinstance(moved, bool):
            errors.append(f"{field}_failed: provider returned a non-integer movement count")
            unavailable.append(field)
            return None
        if before:
            movement_valid = requested_movement <= moved <= 0
        else:
            movement_valid = 0 <= moved <= requested_movement
        if not movement_valid:
            errors.append(f"{field}_failed: provider returned an invalid movement count")
            unavailable.append(field)
            return None

        clamped_to_document = False
        if document_range is not None and not at_document_edge:
            outer_endpoint = (
                _TEXT_PATTERN_RANGE_ENDPOINT_START
                if before
                else _TEXT_PATTERN_RANGE_ENDPOINT_END
            )
            try:
                boundary_comparison = invoke.call(
                    f"{field}.compare_expanded_document_edge",
                    lambda: text_range.CompareEndpoints(
                        outer_endpoint,
                        document_range,
                        outer_endpoint,
                    ),
                )
                if (
                    not isinstance(boundary_comparison, int)
                    or isinstance(boundary_comparison, bool)
                ):
                    errors.append(
                        f"{field}_failed: provider returned a non-integer "
                        "expanded-range comparison"
                    )
                    unavailable.append(field)
                    return None
                crossed_document_edge = (
                    boundary_comparison < 0
                    if before
                    else boundary_comparison > 0
                )
                if crossed_document_edge:
                    invoke.call(
                        f"{field}.clamp_document_edge",
                        lambda: text_range.MoveEndpointByRange(
                            outer_endpoint,
                            document_range,
                            outer_endpoint,
                        ),
                    )
                    clamped_to_document = True
            except _CaptureAbort:
                raise
            except Exception as error:
                _record_provider_exception(
                    field,
                    error,
                    (field,),
                    unavailable,
                    permission_denied,
                    errors,
                )
                return None

        hit_provider_cap = (
            moved == requested_movement and not clamped_to_document
        )
        overread_available = maximum_units < _MAX_UIA_TEXT_REQUEST
        if hit_provider_cap and overread_available:
            trim_endpoint = (
                _TEXT_PATTERN_RANGE_ENDPOINT_START
                if before
                else _TEXT_PATTERN_RANGE_ENDPOINT_END
            )
            trim_count = 1 if before else -1
            try:
                trimmed = invoke.call(
                    f"{field}.trim_overread",
                    lambda: text_range.MoveEndpointByUnit(
                        trim_endpoint,
                        _TEXT_UNIT_CHARACTER,
                        trim_count,
                    ),
                )
            except _CaptureAbort:
                raise
            except Exception as error:
                _record_provider_exception(
                    field,
                    error,
                    (field,),
                    unavailable,
                    permission_denied,
                    errors,
                )
                return None
            if trimmed != trim_count:
                errors.append(f"{field}_failed: provider could not trim the over-read unit")
                unavailable.append(field)
                return None

        bounded = self._read_bounded_range_text(
            invoke,
            text_range,
            maximum_units,
            field,
            unavailable,
            permission_denied,
            errors,
            preserve_end=before,
        )
        if bounded is not None:
            bounded = replace(
                bounded,
                truncated=bounded.truncated or hit_provider_cap,
                complete=bounded.complete and not hit_provider_cap,
                adjacent_edge=(
                    "document_edge"
                    if (
                        at_document_edge is True
                        or (at_document_edge is None and moved == 0)
                    )
                    else "contiguous"
                ),
            )
        return bounded

    def _read_optional(
        self,
        invoke: _ProviderInvoker,
        field: str,
        operation: Callable[[], object],
        unavailable: list[str],
        permission_denied: list[str],
        errors: list[str],
    ) -> object:
        try:
            return invoke.call(field, operation)
        except _CaptureAbort:
            raise
        except Exception as error:
            errors.append(_primitive_diagnostic(field, error))
            unavailable.append(field)
            if _exception_hresult(error) == _E_ACCESSDENIED:
                permission_denied.append(field)
            _clear_exception_references(error)
            return _MISSING

    def _focused_owner(
        self,
        invoke: _ProviderInvoker,
        owned: PointerStack,
        automation: Any,
        focused: Any,
        unavailable: list[str],
        permission_denied: list[str],
        errors: list[str],
    ) -> WindowRef | None:
        current = focused
        resolved = self._owner_from_element(
            invoke,
            current,
            unavailable,
            permission_denied,
            errors,
        )
        if resolved is not None:
            return resolved

        try:
            walker = _own(
                owned,
                invoke.call("focus.raw_view_walker", lambda: automation.RawViewWalker),
            )
        except _CaptureAbort:
            raise
        except Exception as error:
            errors.append(_primitive_diagnostic("focus.raw_view_walker", error))
            if _exception_hresult(error) == _E_ACCESSDENIED:
                permission_denied.append("focus.owner_window")
            _clear_exception_references(error)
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
            except _CaptureAbort:
                raise
            except Exception as error:
                errors.append(_primitive_diagnostic("focus.owner_parent", error))
                if _exception_hresult(error) == _E_ACCESSDENIED:
                    permission_denied.append("focus.owner_window")
                _clear_exception_references(error)
                break
            if parent is None:
                break
            current = _own(owned, parent)
            resolved = self._owner_from_element(
                invoke,
                current,
                unavailable,
                permission_denied,
                errors,
            )
            if resolved is not None:
                return resolved
        return None

    def _owner_from_element(
        self,
        invoke: _ProviderInvoker,
        element: Any,
        unavailable: list[str],
        permission_denied: list[str],
        errors: list[str],
    ) -> WindowRef | None:
        hwnd_value = self._read_optional(
            invoke,
            "focus.native_window_handle",
            lambda: element.CurrentNativeWindowHandle,
            unavailable,
            permission_denied,
            errors,
        )
        pid_value = self._read_optional(
            invoke,
            "focus.process_id",
            lambda: element.CurrentProcessId,
            unavailable,
            permission_denied,
            errors,
        )
        hwnd = _positive_int(hwnd_value)
        pid = _positive_int(pid_value)
        if hwnd is None:
            return None
        report_capture_progress("uia.focus.owner_resolve")
        try:
            resolved = self._owner_resolver.top_level_owner(hwnd, pid or 0)
        except Exception as error:
            errors.append(_primitive_diagnostic("focus.owner_window", error))
            _clear_exception_references(error)
            return None
        if resolved is None:
            return None
        owner_hwnd, owner_pid, owner_create_time = resolved
        return make_window_ref(owner_hwnd, owner_pid, owner_create_time)

    def _read_editable(
        self,
        invoke: _ProviderInvoker,
        owned: PointerStack,
        focused: Any,
        unavailable: list[str],
        permission_denied: list[str],
        errors: list[str],
    ) -> bool | None:
        value_pattern = self._query_pattern(
            invoke,
            owned,
            focused,
            self._definitions.value_pattern_id,
            self._definitions.iui_automation_value_pattern,
            "focus.value_pattern",
            unavailable,
            permission_denied,
            errors,
        )
        value_read_only: bool | None = None
        if value_pattern is not None:
            value = self._read_optional(
                invoke,
                "focus.is_read_only",
                lambda: value_pattern.CurrentIsReadOnly,
                unavailable,
                permission_denied,
                errors,
            )
            value_read_only = _normalize_uia_bool(value)
            if value_read_only is False:
                return True

        # Rich document providers can reject whole-value replacement while
        # still exposing keyboard-editable text through TextPattern.
        text_read_only = self._read_text_read_only(
            invoke,
            owned,
            focused,
            unavailable,
            permission_denied,
            errors,
        )
        if text_read_only is not None:
            return not text_read_only
        if value_read_only is True:
            return False
        unavailable.append("focus.is_editable")
        return None

    def _read_text_read_only(
        self,
        invoke: _ProviderInvoker,
        owned: PointerStack,
        focused: Any,
        unavailable: list[str],
        permission_denied: list[str],
        errors: list[str],
    ) -> bool | None:
        pattern = self._query_pattern(
            invoke,
            owned,
            focused,
            self._definitions.text_pattern_id,
            self._definitions.iui_automation_text_pattern,
            "focus.text_pattern",
            unavailable,
            permission_denied,
            errors,
        )
        if pattern is None:
            return None
        document_range = self._read_optional(
            invoke,
            "focus.document_range",
            lambda: pattern.DocumentRange,
            unavailable,
            permission_denied,
            errors,
        )
        if document_range is _MISSING or document_range is None:
            return None
        document_range = _own(owned, document_range)
        value = self._read_optional(
            invoke,
            "focus.text_is_read_only",
            lambda: document_range.GetAttributeValue(
                self._definitions.is_read_only_attribute_id
            ),
            unavailable,
            permission_denied,
            errors,
        )
        return _normalize_uia_bool(value)

    def _read_value_preview(
        self,
        invoke: _ProviderInvoker,
        owned: PointerStack,
        focused: Any,
        unavailable: list[str],
        approximate: list[str],
        permission_denied: list[str],
        errors: list[str],
    ) -> str | None:
        maximum = self._config.value_preview_max_chars
        if maximum <= 0:
            unavailable.append("focus.value_preview")
            return None

        pattern = self._query_pattern(
            invoke,
            owned,
            focused,
            self._definitions.text_pattern_id,
            self._definitions.iui_automation_text_pattern,
            "focus.text_pattern",
            unavailable,
            permission_denied,
            errors,
        )
        if pattern is None:
            unavailable.append("focus.value_preview")
            return None
        try:
            document_range = _own(
                owned,
                invoke.call("focus.document_range", lambda: pattern.DocumentRange),
            )
            if document_range is None:
                unavailable.append("focus.value_preview")
                return None
            requested = _provider_text_request(maximum)
            raw_text = invoke.call(
                "focus.value_preview",
                lambda: document_range.GetText(requested),
            )
        except _CaptureAbort:
            raise
        except Exception as error:
            errors.append(_primitive_diagnostic("focus.value_preview", error))
            unavailable.append("focus.value_preview")
            if _exception_hresult(error) == _E_ACCESSDENIED:
                permission_denied.append("focus.value_preview")
            _clear_exception_references(error)
            return None

        if not isinstance(raw_text, str):
            errors.append("focus.value_preview_failed: provider returned non-text data")
            unavailable.append("focus.value_preview")
            return None
        bounded = _bound_provider_text(raw_text, maximum, requested)
        if bounded.truncated or not bounded.complete:
            approximate.append("focus.value_preview")
        if bounded.returned_uia_units > requested:
            errors.append("focus.value_preview_failed: provider exceeded requested UIA text cap")
        return bounded.text

    def _query_pattern(
        self,
        invoke: _ProviderInvoker,
        owned: PointerStack,
        focused: Any,
        pattern_id: int,
        interface: type[Any],
        field: str,
        unavailable: list[str],
        permission_denied: list[str],
        errors: list[str],
    ) -> Any | None:
        try:
            raw_pointer = invoke.call(
                field,
                lambda: focused.GetCurrentPatternAs(pattern_id, interface._iid_),
            )
            if raw_pointer is None or raw_pointer == 0:
                # A missing pattern is useful evidence when an application
                # exposes focus but cannot provide adjacent text.
                errors.append(f"{field}_unsupported: provider returned no pattern")
                return None
            pattern = self._pattern_wrapper(raw_pointer, interface)
            if pattern is None:
                raise TypeError("pattern wrapper returned no COM interface")
            return _own(owned, pattern)
        except _CaptureAbort:
            raise
        except Exception as error:
            errors.append(_primitive_diagnostic(field, error))
            if _exception_hresult(error) == _E_ACCESSDENIED:
                permission_denied.append(field)
            _clear_exception_references(error)
            return None


class _ProviderInvoker:
    def __init__(
        self,
        automation: Any,
        configured_timeout_ms: int,
        deadline_monotonic: float,
        monotonic: MonotonicClock,
        *,
        deadline_error: str = "uia_deadline_expired",
        minimum_timeout_ms: int = 1,
    ) -> None:
        self._automation = automation
        self._configured_timeout_ms = configured_timeout_ms
        self._deadline = deadline_monotonic
        self._monotonic = monotonic
        self._deadline_error = deadline_error
        self._minimum_timeout_ms = max(1, minimum_timeout_ms)

    def call(
        self,
        operation: str,
        provider_call: Callable[[], Any],
        *,
        timeout_ms: int | None = None,
    ) -> Any:
        report_capture_progress(f"uia.provider.{operation}")
        remaining_ms = _remaining_whole_milliseconds(self._deadline, self._monotonic())
        if remaining_ms < self._minimum_timeout_ms:
            raise _CaptureAbort(f"{self._deadline_error}: {operation}")
        requested_timeout_ms = (
            self._configured_timeout_ms if timeout_ms is None else timeout_ms
        )
        effective_timeout_ms = min(requested_timeout_ms, remaining_ms)
        if effective_timeout_ms < 1:
            raise _CaptureAbort(f"uia_timeout_not_positive: {operation}")
        try:
            self._automation.ConnectionTimeout = effective_timeout_ms
        except Exception as error:
            diagnostic = _primitive_diagnostic("uia_connection_timeout", error)
            denied = _exception_hresult(error) == _E_ACCESSDENIED
            _clear_exception_references(error)
            raise _CaptureAbort(diagnostic, permission_denied=denied) from None
        try:
            self._automation.TransactionTimeout = effective_timeout_ms
        except Exception as error:
            diagnostic = _primitive_diagnostic("uia_transaction_timeout", error)
            denied = _exception_hresult(error) == _E_ACCESSDENIED
            _clear_exception_references(error)
            raise _CaptureAbort(diagnostic, permission_denied=denied) from None
        if (
            _remaining_whole_milliseconds(self._deadline, self._monotonic())
            < self._minimum_timeout_ms
        ):
            raise _CaptureAbort(f"{self._deadline_error}: {operation}")
        return provider_call()

    def deadline_expired_diagnostic(self, operation: str) -> str | None:
        if self._monotonic() < self._deadline:
            return None
        return f"{self._deadline_error}_after_provider_call: {operation}"


class _CaptureAbort(Exception):
    def __init__(self, diagnostic: str, *, permission_denied: bool = False) -> None:
        super().__init__(diagnostic)
        self.diagnostic = _bounded_diagnostic(diagnostic)
        self.permission_denied = permission_denied


_MISSING = object()


def _optional_uia_deadline(
    capture_deadline_monotonic: float,
    configured_timeout_ms: int,
) -> float:
    """Reserve one provider-call budget for cleanup and snapshot publication."""

    return capture_deadline_monotonic - configured_timeout_ms / 1000.0


def create_uia_capture(
    config: ContextConfig,
    monotonic: MonotonicClock = time.monotonic,
) -> UiaCaptureProvider:
    preload = ComtypesLoader().preload()
    if not preload.available or preload.definitions is None:
        return UnavailableUiaCapture(preload.diagnostic)
    try:
        ole32 = RawOle32()
    except Exception as error:
        diagnostic = _primitive_diagnostic("uia_ole32_binding", error)
        _clear_exception_references(error)
        return UnavailableUiaCapture(diagnostic)
    try:
        owner_resolver: OwnerResolver = CtypesOwnerResolver()
    except Exception:
        owner_resolver = _UnavailableOwnerResolver()
    return ComtypesUiaCapture(
        config,
        preload.definitions,
        ole32,
        owner_resolver,
        monotonic=monotonic,
    )


class _UnavailableOwnerResolver:
    def top_level_owner(self, hwnd: int, pid: int) -> tuple[int, int, int] | None:
        del hwnd, pid
        return None


def _requested_rich_fields(
    *,
    include_selection: bool,
    include_surrounding: bool,
    include_document: bool,
) -> tuple[str, ...]:
    fields = ["focus"]
    if include_selection:
        fields.append("selection")
    if include_surrounding:
        fields.append("surrounding_text")
    if include_document:
        fields.append("document")
    return tuple(fields)


def _range_repair_not_attempted(
    *,
    is_collapsed: bool | None,
    multiple_ranges: bool,
    selected_text: BoundedText | None,
    outside_start: bool,
    outside_end: bool,
) -> _RangeRepair:
    reason: _RepairReason
    if is_collapsed is None:
        reason = "selection_collapse_state_unavailable"
    elif is_collapsed:
        reason = (
            "caret_outside_both_document_boundaries"
            if outside_start and outside_end
            else "caret_repair_not_applicable"
        )
    elif multiple_ranges:
        reason = "multiple_selection_ranges"
    elif selected_text is None:
        reason = "selected_text_unavailable"
    elif selected_text.truncated:
        reason = "selected_text_truncated"
    elif not selected_text.complete:
        reason = "selected_text_incomplete"
    else:
        reason = "selected_range_repair_not_applicable"
    if selected_text is None:
        details = ""
        previews: tuple[_DiagnosticTextPreview, ...] = ()
    else:
        details = (
            f"selected_text_complete={selected_text.complete} "
            f"selected_text_truncated={selected_text.truncated} "
            f"selected_text_edge={selected_text.adjacent_edge}"
        )
        previews = (
            _DiagnosticTextPreview(
                "selected_text",
                selected_text.text,
                outside_start and not outside_end,
            ),
        )
    return _RangeRepair(
        None,
        reason,
        details,
        previews,
    )


def _range_repair_diagnostic(
    label: str,
    *,
    range_count: int,
    is_collapsed: bool | None,
    start_comparison: int,
    end_comparison: int,
    outside_start: bool,
    outside_end: bool,
    repair_kind: str,
    repair: _RangeRepair,
) -> str:
    # Put disposition and scalar evidence ahead of previews so bounding cannot
    # hide why the provider range was accepted or refused.
    metadata = (
        f"{label}: repair_kind={repair_kind} reason={repair.reason} "
        f"range_count={range_count} "
        f"is_collapsed={is_collapsed!r} "
        f"start_comparison={start_comparison} "
        f"end_comparison={end_comparison} "
        f"outside_start={outside_start} "
        f"outside_end={outside_end}"
    )
    if repair.details:
        metadata = f"{metadata} {repair.details}"
    return _bounded_range_repair_diagnostic(metadata, repair.previews)


def _record_provider_exception(
    operation: str,
    error: BaseException,
    fields: tuple[str, ...],
    unavailable: list[str],
    permission_denied: list[str],
    errors: list[str],
) -> None:
    errors.append(_primitive_diagnostic(operation, error))
    unavailable.extend(fields)
    if _exception_hresult(error) == _E_ACCESSDENIED:
        permission_denied.extend(fields)
    _clear_exception_references(error)


def _record_capture_abort(
    error: _CaptureAbort,
    fields: tuple[str, ...],
    unavailable: list[str],
    permission_denied: list[str],
    errors: list[str],
) -> None:
    unavailable.extend(fields)
    if error.permission_denied:
        permission_denied.extend(fields)
    errors.append(error.diagnostic)
    _clear_exception_references(error)


def _provider_text_request(maximum_units: int) -> int:
    if maximum_units < 0:
        raise ValueError("configured UIA text bound must be non-negative")
    return min(maximum_units + 1, _MAX_UIA_TEXT_REQUEST)


def _bound_provider_text(
    text: str,
    maximum_units: int,
    provider_cap: int,
    *,
    preserve_end: bool = False,
) -> BoundedText:
    bounded = bound_uia_text(text, maximum_units, preserve_end=preserve_end)
    if bounded.returned_uia_units >= provider_cap:
        return replace(bounded, truncated=True, complete=False)
    return bounded


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


def encode_element_ref(
    owner_opaque_id: str | None,
    runtime_id: tuple[int, ...] | None,
) -> str | None:
    """Encode primitive owner/runtime identity into a deterministic opaque value."""

    if not owner_opaque_id or runtime_id is None:
        return None
    normalized = _normalize_runtime_id(runtime_id)
    if normalized is None:
        return None
    try:
        owner_bytes = owner_opaque_id.encode("utf-8", errors="strict")
    except UnicodeError:
        return None
    payload = b"\x01" + len(owner_bytes).to_bytes(4, "big") + owner_bytes
    payload += len(normalized).to_bytes(2, "big")
    payload += b"".join(value.to_bytes(4, "big", signed=True) for value in normalized)
    encoded = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    return f"v1:{encoded}"


def decode_element_ref(value: str) -> tuple[str, tuple[int, ...]] | None:
    """Decode a Windows owner/runtime identity without reacquiring a COM object."""

    if not isinstance(value, str) or not value.startswith("v1:"):
        return None
    encoded = value[3:]
    try:
        padding = "=" * (-len(encoded) % 4)
        payload = base64.urlsafe_b64decode(encoded + padding)
    except (ValueError, UnicodeError):
        return None
    if len(payload) < 7 or payload[0] != 1:
        return None
    owner_length = int.from_bytes(payload[1:5], "big")
    owner_end = 5 + owner_length
    if owner_length <= 0 or owner_end + 2 > len(payload):
        return None
    try:
        owner_opaque_id = payload[5:owner_end].decode("utf-8", errors="strict")
    except UnicodeError:
        return None
    runtime_length = int.from_bytes(payload[owner_end : owner_end + 2], "big")
    runtime_payload = payload[owner_end + 2 :]
    if runtime_length <= 0 or len(runtime_payload) != runtime_length * 4:
        return None
    runtime_id = tuple(
        int.from_bytes(runtime_payload[index : index + 4], "big", signed=True)
        for index in range(0, len(runtime_payload), 4)
    )
    normalized = _normalize_runtime_id(runtime_id)
    if normalized is None:
        return None
    return owner_opaque_id, normalized


# Public read-only aliases let other UIA capture services share the exact
# timeout, apartment-pointer, identity, and diagnostic rules used here.
ProviderInvoker = _ProviderInvoker
UiaCaptureAbort = _CaptureAbort


def own_uia_pointer(owned: PointerStack, pointer: Any) -> Any:
    return _own(owned, pointer)


def release_uia_pointers(owned: PointerStack) -> None:
    _drop_owned_pointers(owned)


def normalize_runtime_id(value: object) -> tuple[int, ...] | None:
    return _normalize_runtime_id(value)


def uia_control_type_name(value: int) -> str:
    return _CONTROL_TYPE_NAMES.get(value, "unknown")


def uia_primitive_diagnostic(operation: str, error: BaseException) -> str:
    return _primitive_diagnostic(operation, error)


def bound_uia_text(
    text: str,
    maximum_units: int,
    *,
    preserve_end: bool = False,
) -> BoundedText:
    """Bound text to UTF-16 units, keeping the prefix or (preserve_end) the suffix."""

    if maximum_units < 0:
        raise ValueError("maximum_units must be non-negative")
    returned_units = _utf16_units(text)
    if maximum_units == 0:
        return BoundedText("", True, False, returned_units)

    # Before-caret text must keep its caret-side suffix: the adjacency checks
    # compare the characters touching the caret, not the distant ones.
    used = 0
    kept = 0
    for character in reversed(text) if preserve_end else text:
        units = 2 if ord(character) > 0xFFFF else 1
        if used + units > maximum_units:
            break
        used += units
        kept += 1
    bounded = text[len(text) - kept :] if preserve_end else text[:kept]
    incomplete = returned_units >= maximum_units
    return BoundedText(
        text=bounded,
        truncated=incomplete,
        complete=not incomplete,
        returned_uia_units=returned_units,
    )


def _load_comtypes_definitions() -> ComtypesDefinitions:
    client = importlib.import_module("comtypes.client")
    get_module = getattr(client, "GetModule")  # noqa: B009 -- dynamic comtypes module
    get_module("UIAutomationCore.dll")
    module = importlib.import_module("comtypes.gen.UIAutomationClient")

    def create_automation() -> Any:
        return client.CreateObject(
            module.CUIAutomation8,
            interface=module.IUIAutomation2,
        )

    return ComtypesDefinitions(
        create_automation=create_automation,
        iui_automation_value_pattern=module.IUIAutomationValuePattern,
        iui_automation_text_pattern=module.IUIAutomationTextPattern,
        value_pattern_id=int(module.UIA_ValuePatternId),
        text_pattern_id=int(module.UIA_TextPatternId),
        is_read_only_attribute_id=int(module.UIA_IsReadOnlyAttributeId),
    )


def _own(owned: PointerStack, pointer: Any) -> Any:
    if pointer is not None:
        owned.append(pointer)
    return pointer


def _drop_owned_pointers(owned: PointerStack) -> None:
    while owned:
        pointer = owned.pop()
        del pointer


def _normalize_hresult(value: Any) -> int:
    return ctypes.c_uint32(int(value)).value


def _exception_hresult(error: BaseException) -> int | None:
    value = getattr(error, "hresult", None)
    if not isinstance(value, int) and error.args and isinstance(error.args[0], int):
        value = error.args[0]
    return _normalize_hresult(value) if isinstance(value, int) else None


def _primitive_diagnostic(operation: str, error: BaseException) -> str:
    category = type(error).__name__
    hresult = _exception_hresult(error)
    hresult_text = f" hresult=0x{hresult:08X}" if hresult is not None else ""
    try:
        message = " ".join(str(error).split())
    except Exception:
        message = "message unavailable"
    return _bounded_diagnostic(f"{operation}_failed: {category}{hresult_text}: {message}")


def _bounded_diagnostic(value: str) -> str:
    return value[:_MAX_DIAGNOSTIC_LENGTH]


def _bounded_range_repair_diagnostic(
    metadata: str,
    previews: tuple[_DiagnosticTextPreview, ...],
) -> str:
    preview_lengths = [
        min(len(preview.value), _MAX_RANGE_MISMATCH_PREVIEW_CHARS)
        for preview in previews
    ]

    def render() -> str:
        preview_metadata: list[str] = []
        preview_text: list[str] = []
        for preview, preview_length in zip(
            previews,
            preview_lengths,
            strict=True,
        ):
            excerpt, preview_kind = _range_repair_preview(
                preview,
                preview_length,
            )
            length = len(preview.value)
            preview_metadata.append(
                f"{preview.field}_length={length} "
                f"{preview.field}_omitted={length - len(excerpt)} "
                f"{preview.field}_preview={preview_kind}"
            )
            preview_text.append(
                f"{preview.field}_preview_text={excerpt!r}"
            )
        return " ".join(
            (metadata, *preview_metadata, *preview_text)
        )

    rendered = render()
    while len(rendered) > _MAX_DIAGNOSTIC_LENGTH and any(preview_lengths):
        candidates = [
            index
            for index, preview_length in enumerate(preview_lengths)
            if preview_length
        ]
        index = max(
            candidates,
            key=lambda candidate: len(
                repr(
                    _range_repair_preview(
                        previews[candidate],
                        preview_lengths[candidate],
                    )[0]
                )
            ),
        )
        preview_lengths[index] -= 1
        rendered = render()
    return _bounded_diagnostic(rendered)


def _range_repair_preview(
    preview: _DiagnosticTextPreview,
    maximum_chars: int,
) -> tuple[str, Literal["complete", "prefix", "suffix"]]:
    if len(preview.value) <= maximum_chars:
        return preview.value, "complete"
    if preview.preserve_end:
        return preview.value[-maximum_chars:] if maximum_chars else "", "suffix"
    return preview.value[:maximum_chars], "prefix"


def _first_mismatch_index(left: str, right: str) -> int:
    for index, (left_char, right_char) in enumerate(zip(left, right, strict=False)):
        if left_char != right_char:
            return index
    return min(len(left), len(right))


def _clear_exception_references(error: BaseException) -> None:
    error.__traceback__ = None
    error.__context__ = None
    error.__cause__ = None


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


def _control_role(value: object) -> str | None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        return None
    name = _CONTROL_TYPE_NAMES.get(value, "unknown")
    return f"{name} ({value})"


def _bounded_focus_name(value: object) -> tuple[str | None, bool]:
    if value is _MISSING:
        return None, False
    if not isinstance(value, str):
        return None, False
    bounded = bound_uia_text(value, _MAX_FOCUS_NAME_UNITS)
    return bounded.text, bounded.truncated


def _normalize_uia_bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    return None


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


def _handle_value(value: Any) -> int:
    raw = getattr(value, "value", value)
    return int(raw or 0)


def _unique(values: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


__all__ = [
    "BoundedText",
    "ComtypesDefinitions",
    "ComtypesLoader",
    "ComtypesPreloadResult",
    "ComtypesUiaCapture",
    "CtypesOwnerResolver",
    "Ole32Protocol",
    "OwnerResolver",
    "ProviderInvoker",
    "RawOle32",
    "UiaCaptureAbort",
    "UiaCaptureProvider",
    "UiaFactory",
    "UiaFocusCaptureResult",
    "UnavailableUiaCapture",
    "bound_uia_text",
    "create_uia_capture",
    "decode_element_ref",
    "encode_element_ref",
    "normalize_runtime_id",
    "own_uia_pointer",
    "release_uia_pointers",
    "split_caret_range_result",
    "uia_control_type_name",
    "uia_primitive_diagnostic",
]
