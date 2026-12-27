# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import ctypes
import hashlib
import importlib
import queue
import re
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, ClassVar

from voice_muffin.platform.windows.uia import (
    RawOle32,
    _drop_owned_pointers,
    _primitive_diagnostic,
)

_OBJID_CLIENT = 0xFFFFFFFC
_CHILDID_SELF = 0
_S_OK = 0
_S_FALSE = 1
_MAX_SELECTIONS = 8

_MSAA_STATES: tuple[tuple[int, str], ...] = (
    (0x00000001, "unavailable"),
    (0x00000002, "selected"),
    (0x00000004, "focused"),
    (0x00000008, "pressed"),
    (0x00000010, "checked"),
    (0x00000020, "mixed"),
    (0x00000040, "readonly"),
    (0x00000080, "hottracked"),
    (0x00000100, "default"),
    (0x00000200, "expanded"),
    (0x00000400, "collapsed"),
    (0x00000800, "busy"),
    (0x00008000, "invisible"),
    (0x00010000, "offscreen"),
    (0x00100000, "focusable"),
    (0x00200000, "selectable"),
    (0x00400000, "linked"),
    (0x00800000, "traversed"),
    (0x01000000, "multiselectable"),
    (0x02000000, "extselectable"),
    (0x20000000, "protected"),
)

_IA2_STATES: tuple[tuple[int, str], ...] = (
    (0x00000001, "active"),
    (0x00000002, "armed"),
    (0x00000004, "defunct"),
    (0x00000008, "editable"),
    (0x00000010, "horizontal"),
    (0x00000020, "iconified"),
    (0x00000040, "invalid_entry"),
    (0x00000080, "manages_descendants"),
    (0x00000100, "modal"),
    (0x00000200, "multi_line"),
    (0x00000400, "opaque"),
    (0x00000800, "required"),
    (0x00001000, "selectable_text"),
    (0x00002000, "single_line"),
    (0x00004000, "stale"),
    (0x00008000, "supports_autocompletion"),
    (0x00010000, "transient"),
    (0x00020000, "vertical"),
    (0x00040000, "checkable"),
    (0x00080000, "pinned"),
)


@dataclass(frozen=True)
class Ia2SelectionRange:
    index: int
    start: int
    end: int
    text: str | None = None
    text_truncated: bool = False


@dataclass(frozen=True)
class Ia2TextSnapshot:
    n_characters: int | None = None
    caret_offset: int | None = None
    n_selections: int | None = None
    selections: tuple[Ia2SelectionRange, ...] = ()
    text: str | None = None
    text_truncated: bool = False
    text_sha256: str | None = None
    query_ranges: tuple[tuple[int, int], ...] = ()
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class Ia2NodeSnapshot:
    depth: int
    parent_index: int | None = None
    relation: str = "focus_path"
    child_id: int = _CHILDID_SELF
    name: str | None = None
    value: str | None = None
    msaa_role: int | str | None = None
    msaa_role_name: str | None = None
    msaa_state: int | None = None
    msaa_states: tuple[str, ...] = ()
    child_count: int | None = None
    location: tuple[int, int, int, int] | None = None
    supports_ia2: bool = False
    ia2_role: int | None = None
    ia2_state: int | None = None
    ia2_states: tuple[str, ...] = ()
    unique_id: int | None = None
    caret_via_container: int | None = None
    text: Ia2TextSnapshot | None = None
    errors: tuple[str, ...] = ()

    @property
    def stable_id(self) -> str:
        if self.unique_id is not None:
            return f"ia2:{self.unique_id}"
        location = ",".join(str(value) for value in self.location or ())
        return f"msaa:{self.msaa_role!r}:{self.name!r}:{location}:{self.child_id}"


@dataclass(frozen=True)
class Ia2Snapshot:
    captured_at: str
    capture_duration_ms: float
    query: str | None
    hwnd: int | None = None
    process_id: int | None = None
    window_title: str | None = None
    focus_path: tuple[Ia2NodeSnapshot, ...] = ()
    best_text_node: int | None = None
    timed_out: bool = False
    errors: tuple[str, ...] = ()

    @property
    def best_node(self) -> Ia2NodeSnapshot | None:
        if self.best_text_node is None:
            return None
        if not 0 <= self.best_text_node < len(self.focus_path):
            return None
        return self.focus_path[self.best_text_node]


@dataclass(frozen=True)
class Ia2SelectionAttempt:
    occurrence: int
    requested_start: int
    requested_end: int
    requested_text: str
    set_succeeded: bool
    observed_start: int | None = None
    observed_end: int | None = None
    observed_text: str | None = None
    same_accessible: bool | None = None
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class Ia2SelectionTest:
    query: str
    original_caret: int | None = None
    original_selections: tuple[Ia2SelectionRange, ...] = ()
    attempts: tuple[Ia2SelectionAttempt, ...] = ()
    restored: bool = False
    restore_observed_caret: int | None = None
    restore_observed_selections: tuple[Ia2SelectionRange, ...] = ()
    timed_out: bool = False
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Ia2Bindings:
    iaccessible: type[Any]
    iaccessible2: type[Any]
    iaccessible2_2: type[Any]
    iaccessible_text: type[Any]
    iservice_provider: type[Any]
    iunknown: type[Any]
    guid: type[Any]
    variant: type[Any]


_BINDINGS: _Ia2Bindings | None = None
_BINDINGS_LOCK = threading.Lock()


def preload_ia2() -> tuple[_Ia2Bindings | None, str | None]:
    """Load type declarations before worker COM apartments are created."""

    if sys.platform != "win32":
        return None, "ia2_requires_windows"
    global _BINDINGS
    with _BINDINGS_LOCK:
        if _BINDINGS is not None:
            return _BINDINGS, None
        try:
            _BINDINGS = _create_bindings()
        except BaseException as error:
            return None, _primitive_diagnostic("ia2_preload", error)
        return _BINDINGS, None


def _create_bindings() -> _Ia2Bindings:
    import comtypes.client
    from comtypes import COMMETHOD, GUID, HRESULT, IUnknown
    from comtypes.automation import BSTR, VARIANT

    comtypes.client.GetModule("oleacc.dll")
    accessibility = importlib.import_module("comtypes.gen.Accessibility")
    iaccessible = accessibility.IAccessible

    class IServiceProvider(IUnknown):
        _iid_ = GUID("{6D5140C1-7436-11CE-8034-00AA006009FA}")
        _methods_: ClassVar[list[Any]] = []  # comtypes reads interface metadata from the class

    IServiceProvider._methods_ = [
        COMMETHOD(
            [],
            HRESULT,
            "QueryService",
            (["in"], ctypes.POINTER(GUID), "guidService"),
            (["in"], ctypes.POINTER(GUID), "riid"),
            (["out", "retval"], ctypes.POINTER(ctypes.c_void_p), "ppvObject"),
        )
    ]

    class IAccessible2(iaccessible):  # type: ignore[misc, valid-type]
        _iid_ = GUID("{E89F726E-C4F4-4C19-BB19-B647D7FA8478}")
        _methods_: ClassVar[list[Any]] = []  # comtypes reads interface metadata from the class

    relation_pointer = ctypes.c_void_p
    IAccessible2._methods_ = [
        COMMETHOD([], HRESULT, "nRelations", (["out", "retval"], ctypes.POINTER(ctypes.c_long), "value")),
        COMMETHOD([], HRESULT, "relation", (["in"], ctypes.c_long, "index"), (["out", "retval"], ctypes.POINTER(relation_pointer), "value")),
        COMMETHOD([], HRESULT, "relations", (["in"], ctypes.c_long, "maximum"), (["out"], ctypes.POINTER(relation_pointer), "values"), (["out", "retval"], ctypes.POINTER(ctypes.c_long), "count")),
        COMMETHOD([], HRESULT, "role", (["out", "retval"], ctypes.POINTER(ctypes.c_long), "value")),
        COMMETHOD([], HRESULT, "scrollTo", (["in"], ctypes.c_int, "scrollType")),
        COMMETHOD([], HRESULT, "scrollToPoint", (["in"], ctypes.c_int, "coordinateType"), (["in"], ctypes.c_long, "x"), (["in"], ctypes.c_long, "y")),
        COMMETHOD([], HRESULT, "groupPosition", (["out"], ctypes.POINTER(ctypes.c_long), "level"), (["out"], ctypes.POINTER(ctypes.c_long), "similar"), (["out", "retval"], ctypes.POINTER(ctypes.c_long), "position")),
        COMMETHOD([], HRESULT, "states", (["out", "retval"], ctypes.POINTER(ctypes.c_long), "value")),
        COMMETHOD([], HRESULT, "extendedRole", (["out", "retval"], ctypes.POINTER(BSTR), "value")),
        COMMETHOD([], HRESULT, "localizedExtendedRole", (["out", "retval"], ctypes.POINTER(BSTR), "value")),
        COMMETHOD([], HRESULT, "nExtendedStates", (["out", "retval"], ctypes.POINTER(ctypes.c_long), "value")),
        COMMETHOD([], HRESULT, "extendedStates", (["in"], ctypes.c_long, "maximum"), (["out"], ctypes.POINTER(ctypes.POINTER(BSTR)), "values"), (["out", "retval"], ctypes.POINTER(ctypes.c_long), "count")),
        COMMETHOD([], HRESULT, "localizedExtendedStates", (["in"], ctypes.c_long, "maximum"), (["out"], ctypes.POINTER(ctypes.POINTER(BSTR)), "values"), (["out", "retval"], ctypes.POINTER(ctypes.c_long), "count")),
        COMMETHOD([], HRESULT, "uniqueID", (["out", "retval"], ctypes.POINTER(ctypes.c_long), "value")),
    ]

    class IAccessible2_2(IAccessible2):
        _iid_ = GUID("{6C9430E9-299D-4E6F-BD01-A82A1E88D3FF}")
        _methods_: ClassVar[list[Any]] = []  # comtypes reads interface metadata from the class

    IAccessible2_2._methods_ = [
        COMMETHOD(
            [],
            HRESULT,
            "attribute",
            (["in"], BSTR, "name"),
            (["out", "retval"], ctypes.POINTER(VARIANT), "value"),
        ),
        COMMETHOD(
            [],
            HRESULT,
            "accessibleWithCaret",
            (["out"], ctypes.POINTER(ctypes.POINTER(IUnknown)), "accessible"),
            (["out", "retval"], ctypes.POINTER(ctypes.c_long), "caretOffset"),
        ),
        COMMETHOD(
            [],
            HRESULT,
            "relationTargetsOfType",
            (["in"], BSTR, "relationType"),
            (["in"], ctypes.c_long, "maximum"),
            (
                ["out"],
                ctypes.POINTER(ctypes.POINTER(ctypes.POINTER(IUnknown))),
                "targets",
            ),
            (["out", "retval"], ctypes.POINTER(ctypes.c_long), "count"),
        ),
    ]

    class IAccessibleText(IUnknown):
        _iid_ = GUID("{24FD2FFB-3AAD-4A08-8335-A3AD89C0FB4B}")
        _methods_: ClassVar[list[Any]] = []  # comtypes reads interface metadata from the class

    long_out = ctypes.POINTER(ctypes.c_long)
    IAccessibleText._methods_ = [
        COMMETHOD([], HRESULT, "addSelection", (["in"], ctypes.c_long, "start"), (["in"], ctypes.c_long, "end")),
        COMMETHOD([], HRESULT, "attributes", (["in"], ctypes.c_long, "offset"), (["out"], long_out, "start"), (["out"], long_out, "end"), (["out", "retval"], ctypes.POINTER(BSTR), "value")),
        COMMETHOD([], HRESULT, "caretOffset", (["out", "retval"], long_out, "value")),
        COMMETHOD([], HRESULT, "characterExtents", (["in"], ctypes.c_long, "offset"), (["in"], ctypes.c_int, "coordinateType"), (["out"], long_out, "x"), (["out"], long_out, "y"), (["out"], long_out, "width"), (["out", "retval"], long_out, "height")),
        COMMETHOD([], HRESULT, "nSelections", (["out", "retval"], long_out, "value")),
        COMMETHOD([], HRESULT, "offsetAtPoint", (["in"], ctypes.c_long, "x"), (["in"], ctypes.c_long, "y"), (["in"], ctypes.c_int, "coordinateType"), (["out", "retval"], long_out, "value")),
        COMMETHOD([], HRESULT, "selection", (["in"], ctypes.c_long, "index"), (["out"], long_out, "start"), (["out", "retval"], long_out, "end")),
        COMMETHOD([], HRESULT, "text", (["in"], ctypes.c_long, "start"), (["in"], ctypes.c_long, "end"), (["out", "retval"], ctypes.POINTER(BSTR), "value")),
        COMMETHOD([], HRESULT, "textBeforeOffset", (["in"], ctypes.c_long, "offset"), (["in"], ctypes.c_int, "boundary"), (["out"], long_out, "start"), (["out"], long_out, "end"), (["out", "retval"], ctypes.POINTER(BSTR), "value")),
        COMMETHOD([], HRESULT, "textAfterOffset", (["in"], ctypes.c_long, "offset"), (["in"], ctypes.c_int, "boundary"), (["out"], long_out, "start"), (["out"], long_out, "end"), (["out", "retval"], ctypes.POINTER(BSTR), "value")),
        COMMETHOD([], HRESULT, "textAtOffset", (["in"], ctypes.c_long, "offset"), (["in"], ctypes.c_int, "boundary"), (["out"], long_out, "start"), (["out"], long_out, "end"), (["out", "retval"], ctypes.POINTER(BSTR), "value")),
        COMMETHOD([], HRESULT, "removeSelection", (["in"], ctypes.c_long, "index")),
        COMMETHOD([], HRESULT, "setCaretOffset", (["in"], ctypes.c_long, "offset")),
        COMMETHOD([], HRESULT, "setSelection", (["in"], ctypes.c_long, "index"), (["in"], ctypes.c_long, "start"), (["in"], ctypes.c_long, "end")),
        COMMETHOD([], HRESULT, "nCharacters", (["out", "retval"], long_out, "value")),
    ]

    return _Ia2Bindings(
        iaccessible=iaccessible,
        iaccessible2=IAccessible2,
        iaccessible2_2=IAccessible2_2,
        iaccessible_text=IAccessibleText,
        iservice_provider=IServiceProvider,
        iunknown=IUnknown,
        guid=GUID,
        variant=VARIANT,
    )


def capture_ia2_snapshot(
    *,
    query: str | None = None,
    text_chars: int = 4096,
    max_focus_depth: int = 24,
    max_scan_nodes: int = 600,
    timeout_seconds: float = 4.0,
    monotonic: Callable[[], float] = time.monotonic,
) -> Ia2Snapshot:
    if text_chars < 0:
        raise ValueError("text_chars must be non-negative")
    if max_focus_depth < 1:
        raise ValueError("max_focus_depth must be positive")
    if max_scan_nodes < 1:
        raise ValueError("max_scan_nodes must be positive")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")

    captured_at = datetime.now(UTC).isoformat()
    started = monotonic()
    bindings, preload_error = preload_ia2()
    if bindings is None:
        return _failure_snapshot(
            captured_at,
            started,
            monotonic,
            query,
            preload_error or "ia2_preload_unavailable",
        )

    result_queue: queue.Queue[Ia2Snapshot] = queue.Queue(maxsize=1)

    def run() -> None:
        result = _capture_snapshot_worker(
            bindings,
            captured_at=captured_at,
            started=started,
            query=query,
            text_chars=text_chars,
            max_focus_depth=max_focus_depth,
            max_scan_nodes=max_scan_nodes,
            deadline=started + timeout_seconds,
            monotonic=monotonic,
        )
        try:
            result_queue.put_nowait(result)
        except queue.Full:
            return

    worker = threading.Thread(target=run, name="voice-muffin-ia2-inspect", daemon=True)
    worker.start()
    try:
        return result_queue.get(timeout=timeout_seconds)
    except queue.Empty:
        return Ia2Snapshot(
            captured_at=captured_at,
            capture_duration_ms=max(0.0, (monotonic() - started) * 1000),
            query=query,
            timed_out=True,
            errors=("ia2_diagnostic_timeout",),
        )


def run_ia2_selection_test(
    query: str,
    *,
    text_chars: int = 10000,
    max_occurrences: int = 3,
    settle_seconds: float = 0.15,
    max_focus_depth: int = 24,
    timeout_seconds: float = 10.0,
) -> Ia2SelectionTest:
    """Select bounded query occurrences and restore the original IA2 selection."""

    if not query:
        raise ValueError("query must not be empty")
    if text_chars < 1:
        raise ValueError("text_chars must be positive")
    if max_occurrences < 1:
        raise ValueError("max_occurrences must be positive")
    if settle_seconds < 0:
        raise ValueError("settle_seconds must be non-negative")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")

    bindings, preload_error = preload_ia2()
    if bindings is None:
        return Ia2SelectionTest(
            query=query,
            restored=True,
            errors=(preload_error or "ia2_preload_unavailable",),
        )

    result_queue: queue.Queue[Ia2SelectionTest] = queue.Queue(maxsize=1)

    def run() -> None:
        result = _selection_test_worker(
            bindings,
            query=query,
            text_chars=text_chars,
            max_occurrences=max_occurrences,
            settle_seconds=settle_seconds,
            max_focus_depth=max_focus_depth,
        )
        try:
            result_queue.put_nowait(result)
        except queue.Full:
            return

    worker = threading.Thread(
        target=run,
        name="voice-muffin-ia2-selection-test",
        daemon=True,
    )
    worker.start()
    try:
        return result_queue.get(timeout=timeout_seconds)
    except queue.Empty:
        return Ia2SelectionTest(
            query=query,
            timed_out=True,
            errors=(
                "ia2_selection_test_timeout: restoration continues best-effort in worker",
            ),
        )


def _selection_test_worker(
    bindings: _Ia2Bindings,
    *,
    query: str,
    text_chars: int,
    max_occurrences: int,
    settle_seconds: float,
    max_focus_depth: int,
) -> Ia2SelectionTest:
    owned: list[Any] = []
    errors: list[str] = []
    attempts: list[Ia2SelectionAttempt] = []
    original_caret: int | None = None
    original_selections: tuple[Ia2SelectionRange, ...] = ()
    restore_caret: int | None = None
    restore_selections: tuple[Ia2SelectionRange, ...] = ()
    restored = False
    initialized = False
    mutated = False
    initial_hwnd: int | None = None
    original_id: str | None = None
    original_text: Any | None = None
    try:
        ole32 = RawOle32()
        hresult = ole32.co_initialize_mta()
        if hresult not in {_S_OK, _S_FALSE}:
            raise RuntimeError(
                f"ia2_mta_initialization_failed: hresult=0x{hresult:08X}"
            )
        initialized = True
        apis = _WindowsApis(bindings)
        initial_hwnd, _, _ = apis.foreground()
        candidate = _acquire_live_candidate(
            bindings,
            apis,
            owned,
            hwnd=initial_hwnd,
            query=query,
            text_chars=text_chars,
            max_focus_depth=max_focus_depth,
        )
        if candidate is None:
            raise RuntimeError("no IA2 text candidate exposed the selection-test query")
        original_node, original_text = candidate
        original_id = original_node.stable_id
        if original_node.text is None:
            raise RuntimeError("selected IA2 candidate has no text snapshot")
        original_caret = original_node.text.caret_offset
        original_selections = original_node.text.selections
        restorable_caret = (
            original_caret is not None
            and original_caret >= 0
            and "focused" in original_node.msaa_states
            and (
                "selectable_text" in original_node.ia2_states
                or "editable" in original_node.ia2_states
            )
        )
        if not original_selections and not restorable_caret:
            raise RuntimeError(
                "selection test refused: no focused caret or existing selection can be restored"
            )
        ranges = original_node.text.query_ranges[:max_occurrences]
        if not ranges:
            raise RuntimeError("selection-test query was not found in bounded IA2 text")

        selection_exists = bool(original_selections)
        for occurrence, (start, end) in enumerate(ranges, start=1):
            current_hwnd, _, _ = apis.foreground()
            if current_hwnd != initial_hwnd:
                errors.append("selection test stopped: foreground window changed")
                break
            effect_errors: list[str] = []
            if selection_exists:
                def select_range(start: int = start, end: int = end) -> Any:
                    return original_text.setSelection(0, start, end)
            else:
                def select_range(start: int = start, end: int = end) -> Any:
                    return original_text.addSelection(start, end)

            set_succeeded = _write_selection(
                f"ia2_selection_test.set[{occurrence}]",
                select_range,
                effect_errors,
            )
            mutated = mutated or set_succeeded
            selection_exists = selection_exists or set_succeeded
            if settle_seconds:
                time.sleep(settle_seconds)
            observed = _acquire_live_candidate(
                bindings,
                apis,
                owned,
                hwnd=initial_hwnd,
                query=query,
                text_chars=text_chars,
                max_focus_depth=max_focus_depth,
                preferred_id=original_id,
            )
            observed_range: Ia2SelectionRange | None = None
            same_accessible: bool | None = None
            if observed is not None:
                observed_node, _ = observed
                same_accessible = observed_node.stable_id == original_id
                if observed_node.text is not None and observed_node.text.selections:
                    observed_range = observed_node.text.selections[0]
            attempts.append(
                Ia2SelectionAttempt(
                    occurrence=occurrence,
                    requested_start=start,
                    requested_end=end,
                    requested_text=query,
                    set_succeeded=set_succeeded,
                    observed_start=(
                        observed_range.start if observed_range is not None else None
                    ),
                    observed_end=(observed_range.end if observed_range is not None else None),
                    observed_text=(
                        observed_range.text if observed_range is not None else None
                    ),
                    same_accessible=same_accessible,
                    errors=tuple(effect_errors),
                )
            )
    except BaseException as error:
        errors.append(_primitive_diagnostic("ia2_selection_test", error))
    finally:
        if initialized and mutated:
            restore_errors: list[str] = []
            try:
                assert initial_hwnd is not None
                restore_candidate = _acquire_live_candidate(
                    bindings,
                    apis,
                    owned,
                    hwnd=initial_hwnd,
                    query=query,
                    text_chars=text_chars,
                    max_focus_depth=max_focus_depth,
                    preferred_id=original_id,
                )
                restore_text = (
                    restore_candidate[1] if restore_candidate is not None else original_text
                )
                if restore_text is None:
                    raise RuntimeError("IA2 text interface unavailable during restore")
                if original_selections:
                    first = original_selections[0]
                    restored = _write_selection(
                        "ia2_selection_test.restore_selection[0]",
                        lambda: restore_text.setSelection(0, first.start, first.end),
                        restore_errors,
                    )
                    for selection in original_selections[1:]:
                        def add_original_selection(
                            selection: Ia2SelectionRange = selection,
                        ) -> Any:
                            return restore_text.addSelection(
                                selection.start,
                                selection.end,
                            )

                        restored = (
                            _write_selection(
                                f"ia2_selection_test.restore_selection[{selection.index}]",
                                add_original_selection,
                                restore_errors,
                            )
                            and restored
                        )
                elif original_caret is not None and original_caret >= 0:
                    restored = _write_selection(
                        "ia2_selection_test.restore_caret",
                        lambda: restore_text.setCaretOffset(original_caret),
                        restore_errors,
                    )
                if settle_seconds:
                    time.sleep(settle_seconds)
                verification = _acquire_live_candidate(
                    bindings,
                    apis,
                    owned,
                    hwnd=initial_hwnd,
                    query=query,
                    text_chars=text_chars,
                    max_focus_depth=max_focus_depth,
                    preferred_id=original_id,
                )
                if verification is None or verification[0].text is None:
                    restored = False
                    restore_errors.append("restore verification could not reacquire IA2 text")
                else:
                    verified_text = verification[0].text
                    restore_caret = verified_text.caret_offset
                    restore_selections = verified_text.selections
                    restored = restored and _restoration_matches(
                        original_caret,
                        original_selections,
                        restore_caret,
                        restore_selections,
                    )
                    if not restored:
                        restore_errors.append("restored selection did not match original state")
            except BaseException as error:
                restore_errors.append(
                    _primitive_diagnostic("ia2_selection_test.restore", error)
                )
            errors.extend(restore_errors)
        elif not mutated:
            restored = True

        _drop_owned_pointers(owned)
        if initialized:
            try:
                ole32.co_uninitialize()
            except BaseException as error:
                errors.append(_primitive_diagnostic("ia2_mta_uninitialize", error))

    return Ia2SelectionTest(
        query=query,
        original_caret=original_caret,
        original_selections=original_selections,
        attempts=tuple(attempts),
        restored=restored,
        restore_observed_caret=restore_caret,
        restore_observed_selections=restore_selections,
        errors=tuple(dict.fromkeys(errors)),
    )


def _acquire_live_candidate(
    bindings: _Ia2Bindings,
    apis: _WindowsApis,
    owned: list[Any],
    *,
    hwnd: int,
    query: str,
    text_chars: int,
    max_focus_depth: int,
    preferred_id: str | None = None,
) -> tuple[Ia2NodeSnapshot, Any] | None:
    nodes, accessibles, _ = _acquire_window_paths(
        bindings,
        apis,
        owned,
        hwnd=hwnd,
        query=query,
        text_chars=text_chars,
        max_focus_depth=max_focus_depth,
        max_scan_nodes=600,
        deadline=None,
        monotonic=time.monotonic,
    )
    candidate_indexes = [
        index
        for index, node in enumerate(nodes)
        if node.text is not None and accessibles[index] is not None
    ]
    if preferred_id is not None:
        preferred = [
            index
            for index in candidate_indexes
            if nodes[index].stable_id == preferred_id
        ]
        if not preferred:
            return None
        candidate_indexes = preferred
    if not candidate_indexes:
        return None
    best = _best_text_node([nodes[index] for index in candidate_indexes])
    if best is None:
        return None
    index = candidate_indexes[best]
    node = nodes[index]
    if preferred_id is None and (node.text is None or not node.text.query_ranges):
        return None
    accessible = accessibles[index]
    if accessible is None:
        return None
    ia2 = _query_ia2(accessible, bindings, owned)
    if ia2 is None:
        return None
    text = _query_text(ia2, bindings, owned)
    return (node, text) if text is not None else None


def _write_selection(
    operation: str,
    call: Callable[[], Any],
    errors: list[str],
) -> bool:
    try:
        call()
    except BaseException as error:
        errors.append(_primitive_diagnostic(operation, error))
        return False
    return True


def _restoration_matches(
    original_caret: int | None,
    original_selections: tuple[Ia2SelectionRange, ...],
    observed_caret: int | None,
    observed_selections: tuple[Ia2SelectionRange, ...],
) -> bool:
    original_offsets = tuple(
        (selection.start, selection.end) for selection in original_selections
    )
    observed_offsets = tuple(
        (selection.start, selection.end) for selection in observed_selections
    )
    if original_offsets:
        return observed_offsets == original_offsets
    return not observed_offsets and observed_caret == original_caret


class _WindowsApis:
    def __init__(self, bindings: _Ia2Bindings) -> None:
        win_dll = getattr(ctypes, "WinDLL", None)
        if win_dll is None:
            raise OSError("ctypes.WinDLL is unavailable on this platform")
        self.user32 = win_dll("user32", use_last_error=True)
        self.oleacc = win_dll("oleacc", use_last_error=True)

        self.get_foreground_window = self.user32.GetForegroundWindow
        self.get_foreground_window.argtypes = ()
        self.get_foreground_window.restype = wintypes.HWND

        self.get_window_thread_process_id = self.user32.GetWindowThreadProcessId
        self.get_window_thread_process_id.argtypes = (
            wintypes.HWND,
            ctypes.POINTER(wintypes.DWORD),
        )
        self.get_window_thread_process_id.restype = wintypes.DWORD

        self.get_window_text_length = self.user32.GetWindowTextLengthW
        self.get_window_text_length.argtypes = (wintypes.HWND,)
        self.get_window_text_length.restype = ctypes.c_int

        self.get_window_text = self.user32.GetWindowTextW
        self.get_window_text.argtypes = (
            wintypes.HWND,
            wintypes.LPWSTR,
            ctypes.c_int,
        )
        self.get_window_text.restype = ctypes.c_int

        self.get_class_name = self.user32.GetClassNameW
        self.get_class_name.argtypes = (
            wintypes.HWND,
            wintypes.LPWSTR,
            ctypes.c_int,
        )
        self.get_class_name.restype = ctypes.c_int

        self.enum_child_windows = self.user32.EnumChildWindows
        self.enum_child_windows.argtypes = (
            wintypes.HWND,
            ctypes.c_void_p,
            wintypes.LPARAM,
        )
        self.enum_child_windows.restype = wintypes.BOOL

        self.accessible_object_from_window = self.oleacc.AccessibleObjectFromWindow
        self.accessible_object_from_window.argtypes = (
            wintypes.HWND,
            wintypes.DWORD,
            ctypes.POINTER(bindings.guid),
            ctypes.POINTER(ctypes.c_void_p),
        )
        self.accessible_object_from_window.restype = ctypes.c_long

        self.get_role_text = self.oleacc.GetRoleTextW
        self.get_role_text.argtypes = (
            wintypes.DWORD,
            wintypes.LPWSTR,
            wintypes.UINT,
        )
        self.get_role_text.restype = wintypes.UINT

    def foreground(self) -> tuple[int, int | None, str | None]:
        hwnd = _handle_value(self.get_foreground_window())
        if hwnd <= 0:
            raise RuntimeError("GetForegroundWindow returned no window")
        process_id = wintypes.DWORD()
        self.get_window_thread_process_id(hwnd, ctypes.byref(process_id))
        length = max(0, int(self.get_window_text_length(hwnd)))
        buffer = ctypes.create_unicode_buffer(length + 1)
        copied = int(self.get_window_text(hwnd, buffer, len(buffer)))
        title = buffer.value[:copied] if copied > 0 else None
        return hwnd, int(process_id.value) or None, title

    def root_accessible(self, bindings: _Ia2Bindings, hwnd: int) -> Any:
        raw = ctypes.c_void_p()
        iid = bindings.iaccessible._iid_
        hresult = int(
            self.accessible_object_from_window(
                hwnd,
                _OBJID_CLIENT,
                ctypes.byref(iid),
                ctypes.byref(raw),
            )
        )
        if _hresult_failed(hresult) or not raw.value:
            raise OSError(
                f"AccessibleObjectFromWindow failed: hresult=0x{_hresult_hex(hresult)}"
            )
        return ctypes.cast(raw, ctypes.POINTER(bindings.iaccessible))

    def descendant_windows(self, hwnd: int, maximum: int = 64) -> tuple[tuple[int, str], ...]:
        windows: list[tuple[int, str]] = []
        callback_factory = getattr(ctypes, "WINFUNCTYPE", None)
        if callback_factory is None:
            return ()
        callback_type = callback_factory(
            wintypes.BOOL,
            wintypes.HWND,
            wintypes.LPARAM,
        )

        @callback_type
        def collect(child: object, parameter: int) -> bool:
            del parameter
            handle = _handle_value(child)
            if handle <= 0 or len(windows) >= maximum:
                return len(windows) < maximum
            buffer = ctypes.create_unicode_buffer(256)
            copied = int(self.get_class_name(handle, buffer, len(buffer)))
            windows.append((handle, buffer.value[:copied] if copied > 0 else ""))
            return True

        self.enum_child_windows(hwnd, collect, 0)
        return tuple(
            sorted(
                windows,
                key=lambda item: (
                    0 if "RenderWidgetHost" in item[1] else 1,
                    item[1],
                    item[0],
                ),
            )
        )

    def role_name(self, role: int) -> str | None:
        required = int(self.get_role_text(role, None, 0))
        if required <= 0:
            return None
        buffer = ctypes.create_unicode_buffer(required + 1)
        copied = int(self.get_role_text(role, buffer, len(buffer)))
        return buffer.value[:copied] if copied > 0 else None


def _capture_snapshot_worker(
    bindings: _Ia2Bindings,
    *,
    captured_at: str,
    started: float,
    query: str | None,
    text_chars: int,
    max_focus_depth: int,
    max_scan_nodes: int,
    deadline: float,
    monotonic: Callable[[], float],
) -> Ia2Snapshot:
    owned: list[Any] = []
    errors: list[str] = []
    nodes: list[Ia2NodeSnapshot] = []
    hwnd: int | None = None
    process_id: int | None = None
    title: str | None = None
    initialized = False
    try:
        ole32 = RawOle32()
        hresult = ole32.co_initialize_mta()
        if hresult not in {_S_OK, _S_FALSE}:
            raise RuntimeError(f"ia2_mta_initialization_failed: hresult=0x{hresult:08X}")
        initialized = True
        apis = _WindowsApis(bindings)
        hwnd, process_id, title = apis.foreground()
        nodes, _, path_errors = _acquire_window_paths(
            bindings,
            apis,
            owned,
            hwnd=hwnd,
            query=query,
            text_chars=text_chars,
            max_focus_depth=max_focus_depth,
            max_scan_nodes=max_scan_nodes,
            deadline=deadline,
            monotonic=monotonic,
        )
        errors.extend(path_errors)
    except BaseException as error:
        errors.append(_primitive_diagnostic("ia2_capture", error))
    finally:
        _drop_owned_pointers(owned)
        if initialized:
            try:
                ole32.co_uninitialize()
            except BaseException as error:
                errors.append(_primitive_diagnostic("ia2_mta_uninitialize", error))

    return Ia2Snapshot(
        captured_at=captured_at,
        capture_duration_ms=max(0.0, (monotonic() - started) * 1000),
        query=query,
        hwnd=hwnd,
        process_id=process_id,
        window_title=title,
        focus_path=tuple(nodes),
        best_text_node=_best_text_node(nodes),
        errors=tuple(dict.fromkeys(errors)),
    )


def _acquire_window_paths(
    bindings: _Ia2Bindings,
    apis: _WindowsApis,
    owned: list[Any],
    *,
    hwnd: int,
    query: str | None,
    text_chars: int,
    max_focus_depth: int,
    max_scan_nodes: int,
    deadline: float | None,
    monotonic: Callable[[], float],
) -> tuple[list[Ia2NodeSnapshot], list[Any | None], list[str]]:
    nodes, accessibles, errors = _acquire_live_path(
        bindings,
        apis,
        owned,
        hwnd=hwnd,
        query=query,
        text_chars=text_chars,
        max_focus_depth=max_focus_depth,
        max_scan_nodes=max_scan_nodes,
        deadline=deadline,
        monotonic=monotonic,
    )
    if not _needs_tree_scan(nodes, query):
        return nodes, accessibles, errors

    seen = {node.stable_id for node in nodes}
    for child_hwnd, class_name in apis.descendant_windows(hwnd):
        if len(nodes) >= max_scan_nodes:
            errors.append(f"ia2_all_windows_node_limit: {max_scan_nodes}")
            break
        if deadline is not None and monotonic() >= deadline:
            errors.append("ia2_all_windows_deadline")
            break
        remaining = max(1, max_scan_nodes - len(nodes))
        child_owned_count = len(owned)
        try:
            child_nodes, child_accessibles, child_errors = _acquire_live_path(
                bindings,
                apis,
                owned,
                hwnd=child_hwnd,
                query=query,
                text_chars=text_chars,
                max_focus_depth=max_focus_depth,
                max_scan_nodes=remaining,
                deadline=deadline,
                monotonic=monotonic,
            )
        except BaseException:
            del owned[child_owned_count:]
            continue
        base = len(nodes)
        for index, (node, accessible) in enumerate(
            zip(child_nodes, child_accessibles, strict=True)
        ):
            if node.stable_id in seen:
                continue
            seen.add(node.stable_id)
            parent_index = (
                base + node.parent_index if node.parent_index is not None else None
            )
            relation = (
                f"child_window:{class_name or '(unknown)'}:{child_hwnd}"
                if index == 0
                else node.relation
            )
            nodes.append(
                replace(
                    node,
                    parent_index=parent_index,
                    relation=relation,
                )
            )
            accessibles.append(accessible)
        errors.extend(child_errors)
        if not _needs_tree_scan(nodes, query):
            break
    return nodes, accessibles, errors


def _acquire_live_path(
    bindings: _Ia2Bindings,
    apis: _WindowsApis,
    owned: list[Any],
    *,
    hwnd: int,
    query: str | None,
    text_chars: int,
    max_focus_depth: int,
    max_scan_nodes: int = 600,
    deadline: float | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> tuple[list[Ia2NodeSnapshot], list[Any | None], list[str]]:
    nodes: list[Ia2NodeSnapshot] = []
    accessibles: list[Any | None] = []
    errors: list[str] = []
    current = _own(owned, apis.root_accessible(bindings, hwnd))
    seen: set[str] = set()
    caret_hint: int | None = None

    for depth in range(max_focus_depth):
        node = _inspect_node(
            current,
            bindings,
            apis,
            owned,
            depth=depth,
            parent_index=len(nodes) - 1 if nodes else None,
            child_id=_CHILDID_SELF,
            query=query,
            text_chars=text_chars,
        )
        if caret_hint is not None:
            node = replace(node, caret_via_container=caret_hint)
        if node.stable_id in seen:
            for index, existing in enumerate(nodes):
                if existing.stable_id == node.stable_id and caret_hint is not None:
                    nodes[index] = replace(existing, caret_via_container=caret_hint)
                    break
            break
        seen.add(node.stable_id)
        nodes.append(node)
        accessibles.append(current)

        focus_errors: list[str] = []
        if depth == 0:
            caret_result = _accessible_with_caret(
                current,
                bindings,
                owned,
                focus_errors,
            )
            errors.extend(focus_errors)
            if caret_result is not None:
                current, caret_hint = caret_result
                continue

        caret_hint = None

        def read_focus(current: Any = current) -> Any:
            return current.accFocus

        focus = _read(
            "msaa.accFocus",
            read_focus,
            focus_errors,
        )
        errors.extend(focus_errors)
        if focus is None or focus == _CHILDID_SELF:
            break

        if isinstance(focus, int) and not isinstance(focus, bool):
            def read_child(current: Any = current, focus: Any = focus) -> Any:
                return current.accChild[bindings.variant(focus)]

            child = _read(
                "msaa.accChild",
                read_child,
                focus_errors,
            )
            if child is None:
                virtual = _inspect_node(
                    current,
                    bindings,
                    apis,
                    owned,
                    depth=depth + 1,
                    parent_index=len(nodes) - 1,
                    child_id=focus,
                    query=query,
                    text_chars=text_chars,
                )
                if virtual.stable_id not in seen:
                    nodes.append(virtual)
                    accessibles.append(None)
                errors.extend(focus_errors)
                break
            focus = child

        next_accessible = _as_accessible(focus, bindings, owned, focus_errors)
        errors.extend(focus_errors)
        if next_accessible is None:
            break
        current = next_accessible
    else:
        errors.append("ia2_focus_depth_limit")

    should_scan = _needs_tree_scan(nodes, query)
    if should_scan and accessibles and accessibles[0] is not None:
        scanned_nodes, scanned_accessibles, scan_errors = _scan_accessible_tree(
            accessibles[0],
            bindings,
            apis,
            owned,
            existing_nodes=nodes,
            query=query,
            text_chars=text_chars,
            max_nodes=max_scan_nodes,
            max_depth=max_focus_depth,
            deadline=deadline,
            monotonic=monotonic,
        )
        nodes.extend(scanned_nodes)
        accessibles.extend(scanned_accessibles)
        errors.extend(scan_errors)
    return nodes, accessibles, errors


def _accessible_with_caret(
    accessible: Any,
    bindings: _Ia2Bindings,
    owned: list[Any],
    errors: list[str],
) -> tuple[Any, int] | None:
    ia2 = _query_ia2(accessible, bindings, owned)
    if ia2 is None:
        return None
    try:
        ia2_2 = _own(owned, ia2.QueryInterface(bindings.iaccessible2_2))
    except BaseException:
        return None
    try:
        value = ia2_2.accessibleWithCaret()
    except BaseException:
        return None
    if not isinstance(value, tuple) or len(value) != 2:
        return None
    unknown, caret_offset = value
    offset = _optional_int(caret_offset)
    if offset is None or offset < 0 or unknown is None:
        return None
    _own(owned, unknown)
    result = _as_accessible(unknown, bindings, owned, errors)
    return (result, offset) if result is not None else None


def _needs_tree_scan(nodes: list[Ia2NodeSnapshot], query: str | None) -> bool:
    text_nodes = [node for node in nodes if node.text is not None]
    if query:
        return not any(node.text and node.text.query_ranges for node in text_nodes)
    return not any(
        node.text is not None and _has_substantive_text(node.text.text)
        for node in text_nodes
    )


def _scan_accessible_tree(
    root: Any,
    bindings: _Ia2Bindings,
    apis: _WindowsApis,
    owned: list[Any],
    *,
    existing_nodes: list[Ia2NodeSnapshot],
    query: str | None,
    text_chars: int,
    max_nodes: int,
    max_depth: int,
    deadline: float | None,
    monotonic: Callable[[], float],
) -> tuple[list[Ia2NodeSnapshot], list[Any], list[str]]:
    scanned: list[Ia2NodeSnapshot] = []
    accessibles: list[Any] = []
    errors: list[str] = []
    seen = {node.stable_id for node in existing_nodes}
    root_count = existing_nodes[0].child_count if existing_nodes else None
    pending = deque(
        _tree_children(
            root,
            root_count,
            bindings,
            owned,
            parent_index=0,
            depth=1,
            errors=errors,
        )
    )

    while pending and len(scanned) < max_nodes:
        if deadline is not None and monotonic() >= deadline:
            errors.append("ia2_tree_scan_deadline")
            break
        accessible, depth, parent_index, caret_hint = pending.popleft()
        node = _inspect_node(
            accessible,
            bindings,
            apis,
            owned,
            depth=depth,
            parent_index=parent_index,
            child_id=_CHILDID_SELF,
            query=query,
            text_chars=text_chars,
        )
        if caret_hint is not None:
            node = replace(node, caret_via_container=caret_hint)
        if node.stable_id in seen:
            continue
        seen.add(node.stable_id)
        node = replace(node, relation="tree_scan")
        scanned.append(node)
        accessibles.append(accessible)
        if _scan_goal_reached(node, query):
            break
        if depth >= max_depth:
            continue
        global_index = len(existing_nodes) + len(scanned) - 1
        children = _tree_children(
            accessible,
            node.child_count,
            bindings,
            owned,
            parent_index=global_index,
            depth=depth + 1,
            errors=errors,
        )
        if _prioritize_subtree(node):
            pending.extendleft(reversed(children))
        else:
            pending.extend(children)
    if pending and len(scanned) >= max_nodes:
        errors.append(f"ia2_tree_scan_node_limit: {max_nodes}")
    return scanned, accessibles, errors


def _tree_children(
    accessible: Any,
    child_count: int | None,
    bindings: _Ia2Bindings,
    owned: list[Any],
    *,
    parent_index: int,
    depth: int,
    errors: list[str],
) -> list[tuple[Any, int, int, int | None]]:
    if child_count is None or child_count <= 0:
        return []
    maximum = min(child_count, 256)
    if child_count > maximum:
        errors.append(
            f"ia2_tree_scan_child_limit: reported={child_count}, read={maximum}"
        )
    children: list[tuple[Any, int, int, int | None]] = []
    for child_id in range(1, maximum + 1):
        try:
            child = accessible.accChild[bindings.variant(child_id)]
        except BaseException:  # noqa: S112 -- inaccessible child IDs are expected in MSAA.
            continue
        local_errors: list[str] = []
        child_accessible = _as_accessible(child, bindings, owned, local_errors)
        if child_accessible is not None:
            children.append((child_accessible, depth, parent_index, None))
    return children


def _scan_goal_reached(node: Ia2NodeSnapshot, query: str | None) -> bool:
    if node.text is None:
        return False
    if query:
        return bool(node.text.query_ranges)
    active_text = (
        bool(node.text.selections)
        or node.caret_via_container is not None
        or (
            "focused" in node.msaa_states
            and node.text.caret_offset is not None
            and node.text.caret_offset >= 0
        )
        or "selectable_text" in node.ia2_states
        or "editable" in node.ia2_states
    )
    return active_text and _has_substantive_text(node.text.text)


def _prioritize_subtree(node: Ia2NodeSnapshot) -> bool:
    role = (node.msaa_role_name or "").casefold()
    name = (node.name or "").casefold()
    return (
        role == "document"
        or name == "document content"
        or "focused" in node.msaa_states
        or (
            role == "editable text"
            and "multi_line" in node.ia2_states
            and "selectable_text" in node.ia2_states
        )
    )


def _has_substantive_text(value: str | None) -> bool:
    return bool(value and any(not char.isspace() and char != "\ufffc" for char in value))


def _inspect_node(
    accessible: Any,
    bindings: _Ia2Bindings,
    apis: _WindowsApis,
    owned: list[Any],
    *,
    depth: int,
    parent_index: int | None,
    child_id: int,
    query: str | None,
    text_chars: int,
) -> Ia2NodeSnapshot:
    errors: list[str] = []
    child = bindings.variant(child_id)
    name = _bounded_optional_text(
        _read("msaa.accName", lambda: accessible.accName[child], errors),
        1024,
    )
    value = _bounded_optional_text(
        _read("msaa.accValue", lambda: accessible.accValue[child], errors),
        1024,
    )
    role_value = _read("msaa.accRole", lambda: accessible.accRole[child], errors)
    role = _variant_scalar(role_value)
    state_value = _read("msaa.accState", lambda: accessible.accState[child], errors)
    state = _optional_int(_variant_scalar(state_value))
    location_value = _read(
        "msaa.accLocation",
        lambda: accessible.accLocation(child),
        errors,
    )
    location = _location(location_value)
    child_count = (
        _optional_int(_read("msaa.accChildCount", lambda: accessible.accChildCount, errors))
        if child_id == _CHILDID_SELF
        else None
    )

    ia2 = None
    text_snapshot = None
    ia2_role = None
    ia2_state = None
    unique_id = None
    if child_id == _CHILDID_SELF:
        ia2 = _query_ia2(accessible, bindings, owned)
    if ia2 is not None:
        ia2_role = _optional_int(_read("ia2.role", ia2.role, errors))
        ia2_state = _optional_int(_read("ia2.states", ia2.states, errors))
        unique_id = _optional_int(_read("ia2.uniqueID", ia2.uniqueID, errors))
        text = _query_text(ia2, bindings, owned)
        if text is not None:
            text_snapshot = _inspect_text(text, query=query, text_chars=text_chars)

    role_name = apis.role_name(role) if isinstance(role, int) else None
    return Ia2NodeSnapshot(
        depth=depth,
        parent_index=parent_index,
        child_id=child_id,
        name=name,
        value=value,
        msaa_role=role,
        msaa_role_name=role_name,
        msaa_state=state,
        msaa_states=_state_names(state, _MSAA_STATES),
        child_count=child_count,
        location=location,
        supports_ia2=ia2 is not None,
        ia2_role=ia2_role,
        ia2_state=ia2_state,
        ia2_states=_state_names(ia2_state, _IA2_STATES),
        unique_id=unique_id,
        text=text_snapshot,
        errors=tuple(dict.fromkeys(errors)),
    )


def _query_ia2(
    accessible: Any,
    bindings: _Ia2Bindings,
    owned: list[Any],
) -> Any | None:
    try:
        service = _own(owned, accessible.QueryInterface(bindings.iservice_provider))
        service_id = bindings.iaccessible._iid_
        interface_id = bindings.iaccessible2._iid_
        raw = service.QueryService(
            ctypes.byref(service_id),
            ctypes.byref(interface_id),
        )
        address = _pointer_address(raw)
        if address is None:
            return None
        return _own(
            owned,
            ctypes.cast(ctypes.c_void_p(address), ctypes.POINTER(bindings.iaccessible2)),
        )
    except BaseException:
        return None


def _query_text(
    ia2: Any,
    bindings: _Ia2Bindings,
    owned: list[Any],
) -> Any | None:
    try:
        return _own(owned, ia2.QueryInterface(bindings.iaccessible_text))
    except BaseException:
        return None


def _inspect_text(
    text: Any,
    *,
    query: str | None,
    text_chars: int,
) -> Ia2TextSnapshot:
    errors: list[str] = []
    n_characters = _optional_int(_read("ia2_text.nCharacters", text.nCharacters, errors))
    caret = _optional_int(_read("ia2_text.caretOffset", text.caretOffset, errors))
    n_selections = _optional_int(
        _read("ia2_text.nSelections", text.nSelections, errors)
    )
    selections = _read_selections(
        text,
        n_selections=n_selections,
        text_chars=text_chars,
        errors=errors,
    )

    exposed_text: str | None = None
    truncated = False
    if n_characters is not None and n_characters >= 0:
        requested_end = min(n_characters, text_chars)
        raw_text = _read(
            "ia2_text.text",
            lambda: text.text(0, requested_end),
            errors,
        )
        if raw_text is not None:
            exposed_text = str(raw_text)
            truncated = requested_end < n_characters

    query_ranges = (
        _find_utf16_ranges(exposed_text, query)
        if exposed_text is not None and query
        else ()
    )
    digest = (
        hashlib.sha256(
            exposed_text.encode("utf-8", errors="surrogatepass")
        ).hexdigest()
        if exposed_text is not None
        else None
    )
    return Ia2TextSnapshot(
        n_characters=n_characters,
        caret_offset=caret,
        n_selections=n_selections,
        selections=selections,
        text=exposed_text,
        text_truncated=truncated,
        text_sha256=digest,
        query_ranges=query_ranges,
        errors=tuple(dict.fromkeys(errors)),
    )


def _read_selections(
    text: Any,
    *,
    n_selections: int | None,
    text_chars: int,
    errors: list[str],
) -> tuple[Ia2SelectionRange, ...]:
    if n_selections is None or n_selections <= 0:
        return ()
    ranges: list[Ia2SelectionRange] = []
    for index in range(min(n_selections, _MAX_SELECTIONS)):
        def read_selection(index: int = index) -> Any:
            return text.selection(index)

        value = _read(
            f"ia2_text.selection[{index}]",
            read_selection,
            errors,
        )
        offsets = _offset_pair(value)
        if offsets is None:
            continue
        start, end = offsets
        lower, upper = sorted((start, end))
        requested_end = min(upper, lower + text_chars)

        def read_selection_text(
            lower: int = lower,
            requested_end: int = requested_end,
        ) -> Any:
            return text.text(lower, requested_end)

        selected_text = _read(
            f"ia2_text.selection[{index}].text",
            read_selection_text,
            errors,
        )
        ranges.append(
            Ia2SelectionRange(
                index=index,
                start=start,
                end=end,
                text=str(selected_text) if selected_text is not None else None,
                text_truncated=requested_end < upper,
            )
        )
    if n_selections > _MAX_SELECTIONS:
        errors.append(
            f"ia2_text.selection_limit: reported={n_selections}, read={_MAX_SELECTIONS}"
        )
    return tuple(ranges)


def _as_accessible(
    value: object,
    bindings: _Ia2Bindings,
    owned: list[Any],
    errors: list[str],
) -> Any | None:
    if value is None or not hasattr(value, "QueryInterface"):
        return None
    try:
        return _own(owned, value.QueryInterface(bindings.iaccessible))
    except BaseException as error:
        errors.append(_primitive_diagnostic("msaa.focus_query_interface", error))
        return None


def _best_text_node(nodes: list[Ia2NodeSnapshot]) -> int | None:
    candidates = [
        (index, node)
        for index, node in enumerate(nodes)
        if node.text is not None
    ]
    if not candidates:
        return None

    def rank(
        item: tuple[int, Ia2NodeSnapshot],
    ) -> tuple[int, int, int, int, int, int, int, int, int, int]:
        index, node = item
        text = node.text
        assert text is not None
        role = (node.msaa_role_name or "").casefold()
        name = (node.name or "").casefold()
        return (
            int(bool(text.query_ranges)),
            int(node.caret_via_container is not None),
            int("focused" in node.msaa_states),
            int(name == "document content"),
            int(
                "multi_line" in node.ia2_states
                and "selectable_text" in node.ia2_states
            ),
            int(role == "document"),
            int(bool(text.selections)),
            int(_has_substantive_text(text.text)),
            text.n_characters or 0,
            index,
        )

    return max(candidates, key=rank)[0]


def _failure_snapshot(
    captured_at: str,
    started: float,
    monotonic: Callable[[], float],
    query: str | None,
    error: str,
) -> Ia2Snapshot:
    return Ia2Snapshot(
        captured_at=captured_at,
        capture_duration_ms=max(0.0, (monotonic() - started) * 1000),
        query=query,
        errors=(error,),
    )


def _read(
    operation: str,
    call: Callable[[], Any],
    errors: list[str],
) -> Any | None:
    try:
        return call()
    except BaseException as error:
        errors.append(_primitive_diagnostic(operation, error))
        return None


def _own(owned: list[Any], pointer: Any) -> Any:
    if pointer is not None:
        owned.append(pointer)
    return pointer


def _pointer_address(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, ctypes.c_void_p):
        return value.value if value.value and value.value > 0 else None
    try:
        address = ctypes.cast(value, ctypes.c_void_p).value
    except (TypeError, ValueError):
        return None
    return address if address and address > 0 else None


def _handle_value(value: object) -> int:
    if isinstance(value, int):
        return value
    raw = getattr(value, "value", None)
    return int(raw) if isinstance(raw, int) else 0


def _hresult_failed(value: int) -> bool:
    return bool(ctypes.c_uint32(value).value & 0x80000000)


def _hresult_hex(value: int) -> str:
    return f"{ctypes.c_uint32(value).value:08X}"


def _optional_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    raw = getattr(value, "value", None)
    return int(raw) if isinstance(raw, int) else None


def _variant_scalar(value: object) -> int | str | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, str)):
        return value
    raw = getattr(value, "value", None)
    if isinstance(raw, (int, str)) and not isinstance(raw, bool):
        return raw
    return None


def _bounded_optional_text(value: object, maximum: int) -> str | None:
    if value is None:
        return None
    text = str(value)
    if len(text) <= maximum:
        return text
    return text[:maximum] + "…"


def _location(value: object) -> tuple[int, int, int, int] | None:
    if not isinstance(value, tuple) or len(value) != 4:
        return None
    normalized: list[int] = []
    for item in value:
        converted = _optional_int(item)
        if converted is None:
            return None
        normalized.append(converted)
    return normalized[0], normalized[1], normalized[2], normalized[3]


def _offset_pair(value: object) -> tuple[int, int] | None:
    if not isinstance(value, tuple) or len(value) != 2:
        return None
    start = _optional_int(value[0])
    end = _optional_int(value[1])
    if start is None or end is None:
        return None
    return start, end


def _state_names(
    value: int | None,
    definitions: tuple[tuple[int, str], ...],
) -> tuple[str, ...]:
    if value is None:
        return ()
    unsigned = ctypes.c_uint32(value).value
    return tuple(name for mask, name in definitions if unsigned & mask)


def _find_utf16_ranges(text: str, query: str) -> tuple[tuple[int, int], ...]:
    if not query:
        return ()
    ranges: list[tuple[int, int]] = []
    for match in re.finditer(re.escape(query), text, flags=re.IGNORECASE):
        start = _utf16_units(text[: match.start()])
        end = start + _utf16_units(text[match.start() : match.end()])
        ranges.append((start, end))
    return tuple(ranges)


def _utf16_units(text: str) -> int:
    return len(text.encode("utf-16-le", errors="surrogatepass")) // 2
