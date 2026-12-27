# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import platform as host_platform
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Protocol

from voice_muffin.context.capture_progress import report_capture_progress
from voice_muffin.context.model import (
    CapabilityReport,
    CaretDiagnostics,
    ContextQuality,
    DocumentContext,
    FocusContext,
    PlatformContext,
    SelectionContext,
    SurroundingTextContext,
    WindowCatalog,
    WindowRef,
)
from voice_muffin.platform.base import (
    CaptureGroup,
    CaptureRequest,
    PlatformContextSnapshot,
    WindowRefComparison,
)
from voice_muffin.platform.windows.uia import UiaCaptureProvider, UiaFocusCaptureResult
from voice_muffin.platform.windows.window_catalog import (
    WindowCatalogCapture,
    WindowCatalogReader,
    parse_window_ref,
)

MonotonicClock = Callable[[], float]
WindowComparator = Callable[[WindowRef, WindowRef], WindowRefComparison]
_GROUP_ORDER = (
    CaptureGroup.WINDOWS,
    CaptureGroup.FOCUS,
    CaptureGroup.SELECTION,
    CaptureGroup.TEXT,
)
_RICH_GROUPS = frozenset(
    {CaptureGroup.FOCUS, CaptureGroup.SELECTION, CaptureGroup.TEXT}
)


class WindowCatalogProvider(Protocol):
    def read_foreground_stamp(self) -> WindowRef | None: ...

    def read_foreground_process_id(self) -> int | None: ...

    def capture(self, foreground_hwnd: int | None) -> WindowCatalogCapture: ...


class WindowsContextCapture:
    """Windows group orchestrator; the core remains the sole owner of retries."""

    def __init__(
        self,
        uia: UiaCaptureProvider,
        catalog: WindowCatalogProvider | None = None,
        *,
        can_select_text_range: bool = False,
        can_move_caret_to_text: bool = False,
        can_replace_text_range: bool = False,
        can_enumerate_show_targets: bool = False,
        monotonic: MonotonicClock = time.monotonic,
    ) -> None:
        self._uia = uia
        self._catalog = catalog or WindowCatalogReader()
        self._monotonic = monotonic
        self._capabilities = _capabilities(
            rich_uia_available=uia.available,
            can_select_text_range=can_select_text_range,
            can_move_caret_to_text=can_move_caret_to_text,
            can_replace_text_range=can_replace_text_range,
            can_enumerate_show_targets=can_enumerate_show_targets,
        )

    def read_foreground_stamp(self) -> WindowRef | None:
        return self._catalog.read_foreground_stamp()

    def read_foreground_process_id(self) -> int | None:
        return self._catalog.read_foreground_process_id()

    def capture(
        self,
        request: CaptureRequest,
        compare_window_refs: WindowComparator,
    ) -> PlatformContextSnapshot:
        report_capture_progress("windows.capture")
        started = self._monotonic()
        windows = WindowCatalog()
        focus: FocusContext | None = None
        selection: SelectionContext | None = None
        document: DocumentContext | None = None
        surrounding_text: SurroundingTextContext | None = None
        rich_result: UiaFocusCaptureResult | None = None
        obtained: set[CaptureGroup] = set()
        unavailable: list[str] = []
        approximate: list[str] = []
        permission_denied: list[str] = []
        errors: list[str] = []
        foreground_consistent = False
        dependent_groups_blocked = False
        windows_attempted = False

        for group in _GROUP_ORDER:
            if group not in request.groups:
                continue

            if group is CaptureGroup.SELECTION and rich_result is not None:
                selection = rich_result.selection
                if rich_result.selection_obtained:
                    obtained.add(CaptureGroup.SELECTION)
                else:
                    unavailable.append("selection")
                    if rich_result.dependent_groups_blocked:
                        errors.append("selection_capture_blocked_by_focus_safety")
                continue

            if group is CaptureGroup.TEXT and rich_result is not None:
                document = rich_result.document
                surrounding_text = rich_result.surrounding_text
                if rich_result.text_obtained:
                    obtained.add(CaptureGroup.TEXT)
                else:
                    unavailable.append("text")
                    if rich_result.dependent_groups_blocked:
                        errors.append("text_capture_blocked_by_focus_safety")
                if document is None:
                    unavailable.append("document")
                if surrounding_text is None:
                    unavailable.append("surrounding_text")
                continue

            if self._monotonic() >= request.deadline_monotonic:
                unavailable.append(group.value)
                errors.append(f"{group.value}_capture_timed_out")
                continue

            if group is CaptureGroup.WINDOWS:
                windows_attempted = True
                report_capture_progress("windows.group.windows")
                try:
                    (
                        windows,
                        windows_obtained,
                        foreground_consistent,
                        group_unavailable,
                        group_approximate,
                        group_permission_denied,
                        group_errors,
                    ) = self._capture_windows(compare_window_refs)
                except Exception as exc:
                    windows_obtained = False
                    foreground_consistent = False
                    group_unavailable = ("windows",)
                    group_approximate = ()
                    group_permission_denied = ()
                    group_errors = (
                        f"windows_capture_failed: {type(exc).__name__}: {exc}",
                    )
                if windows_obtained:
                    obtained.add(CaptureGroup.WINDOWS)
                unavailable.extend(group_unavailable)
                approximate.extend(group_approximate)
                permission_denied.extend(group_permission_denied)
                errors.extend(group_errors)
                continue

            if group is CaptureGroup.FOCUS:
                report_capture_progress("uia.capture_rich")
                try:
                    if request.groups & {
                        CaptureGroup.SELECTION,
                        CaptureGroup.TEXT,
                    }:
                        group_result = self._uia.capture_rich(
                            request.deadline_monotonic,
                            windows.active_window,
                            compare_window_refs,
                            include_selection=CaptureGroup.SELECTION in request.groups,
                            include_surrounding=CaptureGroup.TEXT in request.groups,
                            include_document=CaptureGroup.TEXT in request.groups,
                        )
                    else:
                        report_capture_progress("uia.capture_focus")
                        group_result = self._uia.capture_focus(
                            request.deadline_monotonic,
                            windows.active_window,
                            compare_window_refs,
                        )
                except Exception as exc:
                    details = " ".join(str(exc).split())[:384]
                    group_result = UiaFocusCaptureResult(
                        unavailable_fields=("focus",),
                        errors=(
                            f"focus_capture_failed: {type(exc).__name__}: {details}",
                        ),
                        dependent_groups_blocked=True,
                    )
                rich_result = group_result
                focus = group_result.focus
                dependent_groups_blocked = group_result.dependent_groups_blocked
                if group_result.obtained:
                    obtained.add(CaptureGroup.FOCUS)
                unavailable.extend(group_result.unavailable_fields)
                approximate.extend(group_result.approximate_fields)
                permission_denied.extend(group_result.permission_denied_fields)
                errors.extend(group_result.errors)
                continue

            # Selection and text both require an explicitly requested, usable
            # FOCUS contribution. Diagnostic subsets fail closed at that seam.
            unavailable.append(group.value)
            if dependent_groups_blocked:
                errors.append(f"{group.value}_capture_blocked_by_focus_safety")
            else:
                errors.append(f"{group.value}_capture_blocked_by_focus_prerequisite")

        rich_group_requested = bool(request.groups & _RICH_GROUPS)
        if windows_attempted and rich_group_requested:
            report_capture_progress("windows.foreground.final")
            try:
                final_stamp = self.read_foreground_stamp()
            except Exception as exc:
                final_stamp = None
                details = " ".join(str(exc).split())[:384]
                errors.append(
                    f"foreground final read failed: {type(exc).__name__}: {details}"
                )
            canonical = windows.active_window
            if canonical is None or final_stamp is None:
                foreground_consistent = False
                errors.append("foreground stamp unavailable after rich capture")
            else:
                try:
                    final_comparison = compare_window_refs(canonical, final_stamp)
                except Exception as exc:
                    foreground_consistent = False
                    details = " ".join(str(exc).split())[:384]
                    errors.append(
                        f"foreground final comparison failed: {type(exc).__name__}: {details}"
                    )
                else:
                    foreground_consistent = (
                        foreground_consistent and final_comparison.matches
                    )
                    if not final_comparison.matches:
                        errors.append(
                            "foreground final mismatch: "
                            f"{final_comparison.details}"
                        )
                    elif final_comparison.strength == "weak":
                        approximate.append("windows.active_window")

        snapshot = PlatformContextSnapshot(
            platform=_platform_context(),
            windows=windows,
            focus=focus,
            selection=selection,
            document=document,
            surrounding_text=surrounding_text,
            capabilities=self._capabilities,
            quality=ContextQuality(
                unavailable_fields=_unique(unavailable),
                approximate_fields=_unique(approximate),
                permission_denied_fields=_unique(permission_denied),
                errors=_unique(errors),
                caret=(
                    rich_result.caret
                    if rich_result is not None
                    else CaretDiagnostics()
                ),
            ),
            obtained_groups=frozenset(obtained),
            foreground_consistent=foreground_consistent,
            capture_duration_ms=max(0.0, (self._monotonic() - started) * 1000),
        )
        report_capture_progress("windows.capture.complete")
        return snapshot

    def _capture_windows(
        self,
        compare_window_refs: WindowComparator,
    ) -> tuple[
        WindowCatalog,
        bool,
        bool,
        tuple[str, ...],
        tuple[str, ...],
        tuple[str, ...],
        tuple[str, ...],
    ]:
        errors: list[str] = []
        approximate: list[str] = []
        unavailable: list[str] = []

        report_capture_progress("windows.foreground.start")
        start = self.read_foreground_stamp()
        start_components = parse_window_ref(start) if start is not None else None
        foreground_hwnd = start_components[0] if start_components is not None else None

        try:
            report_capture_progress("windows.catalog")
            catalog_capture = self._catalog.capture(foreground_hwnd)
        except Exception as exc:
            catalog_capture = WindowCatalogCapture(
                catalog=WindowCatalog(),
                enumeration_succeeded=False,
                errors=(f"windows_capture_failed: {type(exc).__name__}: {exc}",),
            )

        report_capture_progress("windows.foreground.end")
        end = self.read_foreground_stamp()
        report_capture_progress("windows.foreground.resolve")
        windows = catalog_capture.catalog.windows
        canonical_index: int | None = None
        resolution_comparisons: list[WindowRefComparison] = []
        if start is not None:
            for index, window in enumerate(windows):
                comparison = compare_window_refs(start, window.ref)
                resolution_comparisons.append(comparison)
                if comparison.matches:
                    canonical_index = index
                    break

        if not catalog_capture.enumeration_succeeded:
            canonical_index = None
            unavailable.append("windows")

        if canonical_index is None:
            unavailable.append("windows.active_window")
            canonical = None
            if not catalog_capture.enumeration_succeeded:
                errors.append("window catalog enumeration did not complete")
            elif start is None:
                errors.append("foreground stamp unavailable at capture start")
            elif windows:
                errors.append("foreground window was not resolved in the catalog")
        else:
            canonical = windows[canonical_index].ref

        marked_windows = tuple(
            replace(window, is_active=index == canonical_index)
            for index, window in enumerate(windows)
        )
        catalog = WindowCatalog(
            active_window=canonical,
            windows=marked_windows,
            previous_active_windows=catalog_capture.catalog.previous_active_windows,
        )

        consistency_comparisons: list[WindowRefComparison] = []
        if start is not None and canonical is not None and end is not None:
            consistency_comparisons = [
                compare_window_refs(start, canonical),
                compare_window_refs(canonical, end),
                compare_window_refs(start, end),
            ]
        foreground_consistent = bool(consistency_comparisons) and all(
            comparison.matches for comparison in consistency_comparisons
        )

        successful_comparisons = [
            *[comparison for comparison in resolution_comparisons if comparison.matches],
            *consistency_comparisons,
        ]
        if any(comparison.strength == "weak" for comparison in successful_comparisons):
            approximate.append("windows.active_window")

        if not foreground_consistent:
            if end is None:
                errors.append("foreground stamp unavailable at capture end")
            for comparison in consistency_comparisons:
                if not comparison.matches:
                    errors.append(f"foreground consistency mismatch: {comparison.details}")

        errors.extend(catalog_capture.errors)
        unavailable.extend(catalog_capture.unavailable_fields)
        return (
            catalog,
            catalog_capture.enumeration_succeeded,
            foreground_consistent,
            _unique(unavailable),
            _unique(approximate),
            catalog_capture.permission_denied_fields,
            _unique(errors),
        )


def _platform_context() -> PlatformContext:
    return PlatformContext(
        backend="windows",
        operating_system="Windows",
        operating_system_version=host_platform.version() or None,
        architecture=host_platform.machine() or None,
    )


def _capabilities(
    *,
    rich_uia_available: bool,
    can_select_text_range: bool,
    can_move_caret_to_text: bool,
    can_replace_text_range: bool,
    can_enumerate_show_targets: bool,
) -> CapabilityReport:
    return CapabilityReport(
        can_list_windows=True,
        can_set_window_state=True,
        can_get_focused_element=rich_uia_available,
        can_get_selection_text=rich_uia_available,
        can_get_full_document_text=rich_uia_available,
        can_get_surrounding_text=rich_uia_available,
        can_select_text_range=can_select_text_range,
        can_move_caret_to_text=can_move_caret_to_text,
        can_replace_text_range=can_replace_text_range,
        can_send_keys=True,
        can_insert_text=True,
        can_control_mouse=True,
        can_enumerate_show_targets=can_enumerate_show_targets,
    )


def _unique(values: list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


__all__ = ["WindowCatalogProvider", "WindowsContextCapture"]
