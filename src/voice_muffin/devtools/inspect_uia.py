# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import importlib
import json
import queue
import sys
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any, TypeVar

import typer
from rich.console import Console
from rich.markup import escape as escape_markup
from rich.table import Table
from rich.tree import Tree

from voice_muffin.core.config import DEFAULT_CONFIG_PATH, ContextConfig, load_config
from voice_muffin.platform.windows.uia import (
    _TEXT_PATTERN_RANGE_ENDPOINT_END,
    _TEXT_PATTERN_RANGE_ENDPOINT_START,
    _TEXT_UNIT_CHARACTER,
    ComtypesDefinitions,
    ComtypesLoader,
    RawOle32,
    _CaptureAbort,
    _control_role,
    _drop_owned_pointers,
    _normalize_runtime_id,
    _own,
    _primitive_diagnostic,
    _ProviderInvoker,
    _wrap_comtypes_pattern_pointer,
    bound_uia_text,
    split_caret_range_result,
)

_T = TypeVar("_T")
_TEXT_ROLES = {"custom", "document", "edit", "group", "pane"}


@dataclass(frozen=True)
class UiaCaretProbe:
    """Read-only TextPattern2 caret evidence for the focused element.

    Step 0 of the coherent-caret plan: this probe only reads and clones
    ranges; it never calls Select(), moves a live range, sends input, or
    changes focus.
    """

    text2_available: bool = False
    caret_call_status: str = "not_attempted"
    caret_active: bool | None = None
    caret_collapsed: bool | None = None
    caret_contained: bool | None = None
    caret_start_comparison: int | None = None
    caret_end_comparison: int | None = None
    caret_enclosing_runtime_id: tuple[int, ...] | None = None
    focus_runtime_id: tuple[int, ...] | None = None
    caret_before: str | None = None
    caret_before_truncated: bool = False
    caret_after: str | None = None
    caret_after_truncated: bool = False
    document_text: str | None = None
    document_text_truncated: bool = False
    document_text_complete: bool = False
    selection_enclosing_runtime_id: tuple[int, ...] | None = None
    selection_before: str | None = None
    selection_before_truncated: bool = False
    selection_after: str | None = None
    selection_after_truncated: bool = False


@dataclass(frozen=True)
class UiaNodeDiagnostic:
    index: int
    parent_index: int | None
    depth: int
    relation: str
    is_focused: bool
    runtime_id: tuple[int, ...] | None = None
    role: str | None = None
    name: str | None = None
    automation_id: str | None = None
    class_name: str | None = None
    framework_id: str | None = None
    aria_role: str | None = None
    aria_properties: str | None = None
    provider_description: str | None = None
    process_id: int | None = None
    native_window_handle: int | None = None
    has_keyboard_focus: bool | None = None
    is_keyboard_focusable: bool | None = None
    is_content_element: bool | None = None
    is_control_element: bool | None = None
    is_offscreen: bool | None = None
    bounds: tuple[float, float, float, float] | None = None
    patterns: tuple[str, ...] = ()
    document_text: str | None = None
    document_text_truncated: bool = False
    selection_text: str | None = None
    value: str | None = None
    legacy_name: str | None = None
    legacy_value: str | None = None
    caret_probe: UiaCaretProbe | None = None
    matches_query: bool = False
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class UiaTreeDiagnostic:
    captured_at: str
    capture_duration_ms: float
    query: str | None
    focus_path: tuple[UiaNodeDiagnostic, ...] = ()
    subtree: tuple[UiaNodeDiagnostic, ...] = ()
    root_ancestor_requested: int = 0
    root_ancestor_used: int = 0
    max_nodes: int = 0
    max_depth: int = 0
    truncated: bool = False
    errors: tuple[str, ...] = ()

    @property
    def matches(self) -> tuple[UiaNodeDiagnostic, ...]:
        seen: set[tuple[object, ...]] = set()
        matches: list[UiaNodeDiagnostic] = []
        for node in (*self.focus_path, *self.subtree):
            key: tuple[object, ...]
            if node.runtime_id is not None:
                key = ("runtime", *node.runtime_id)
            else:
                key = (
                    "fallback",
                    node.is_focused,
                    node.role,
                    node.name,
                    node.bounds,
                    node.patterns,
                    node.document_text,
                    node.value,
                )
            if node.matches_query and key not in seen:
                seen.add(key)
                matches.append(node)
        return tuple(matches)


def main(
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="TOML config path."),
    delay: float = typer.Option(
        0.0,
        "--delay",
        min=0.0,
        help="Seconds to wait before capture so the target app can be focused.",
    ),
    find: str | None = typer.Option(
        None,
        "--find",
        help="Case-insensitive text to highlight in exposed UIA fields.",
    ),
    root_ancestor: int = typer.Option(
        1,
        "--root-ancestor",
        min=0,
        max=32,
        help="Start the neighborhood tree this many raw-view parents above focus.",
    ),
    max_ancestors: int = typer.Option(16, "--max-ancestors", min=0, max=64),
    max_depth: int = typer.Option(7, "--max-depth", min=0, max=32),
    max_nodes: int = typer.Option(160, "--max-nodes", min=1, max=2000),
    text_chars: int = typer.Option(
        512,
        "--text-chars",
        min=0,
        max=10000,
        help="Maximum UIA text units previewed per pattern.",
    ),
    timeout: float = typer.Option(
        5.0,
        "--timeout",
        min=0.1,
        max=30.0,
        help="Overall diagnostic deadline in seconds.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON."),
    html_output: Path | None = typer.Option(
        None,
        "--html",
        help="Write a self-contained HTML visualization.",
    ),
) -> None:
    config = load_config(config_path).context
    if delay:
        time.sleep(delay)
    report = capture_uia_tree(
        config,
        query=find,
        root_ancestor=root_ancestor,
        max_ancestors=max_ancestors,
        max_depth=max_depth,
        max_nodes=max_nodes,
        text_chars=text_chars,
        timeout_seconds=timeout,
    )
    if html_output is not None:
        html_output.parent.mkdir(parents=True, exist_ok=True)
        html_output.write_text(_render_html(report), encoding="utf-8", newline="\n")
    if json_output:
        typer.echo(json.dumps(_payload(report), indent=2, ensure_ascii=True))
    else:
        _render_console(Console(), report, html_output=html_output)


def capture_uia_tree(
    config: ContextConfig,
    *,
    query: str | None = None,
    root_ancestor: int = 1,
    max_ancestors: int = 16,
    max_depth: int = 7,
    max_nodes: int = 160,
    text_chars: int = 512,
    timeout_seconds: float = 5.0,
    monotonic: Callable[[], float] = time.monotonic,
) -> UiaTreeDiagnostic:
    started = monotonic()
    captured_at = datetime.now(UTC).isoformat()
    if sys.platform != "win32":
        return _failure_report(captured_at, started, monotonic, query, "uia_requires_windows")

    preload = ComtypesLoader().preload()
    if not preload.available or preload.definitions is None:
        diagnostic = preload.diagnostic or "uia_preload_unavailable"
        return _failure_report(captured_at, started, monotonic, query, diagnostic)
    definitions = preload.definitions

    result_queue: queue.Queue[UiaTreeDiagnostic] = queue.Queue(maxsize=1)
    deadline = started + timeout_seconds

    def run() -> None:
        result = _capture_worker(
            definitions,
            config,
            captured_at=captured_at,
            started=started,
            deadline=deadline,
            query=query,
            root_ancestor=root_ancestor,
            max_ancestors=max_ancestors,
            max_depth=max_depth,
            max_nodes=max_nodes,
            text_chars=text_chars,
            monotonic=monotonic,
        )
        try:
            result_queue.put_nowait(result)
        except queue.Full:
            return

    worker = threading.Thread(target=run, name="voice-muffin-uia-inspect", daemon=True)
    worker.start()
    remaining = max(0.001, deadline - monotonic())
    try:
        return result_queue.get(timeout=remaining)
    except queue.Empty:
        return UiaTreeDiagnostic(
            captured_at=captured_at,
            capture_duration_ms=max(0.0, (monotonic() - started) * 1000),
            query=query,
            root_ancestor_requested=root_ancestor,
            max_nodes=max_nodes,
            max_depth=max_depth,
            truncated=True,
            errors=("uia_diagnostic_timeout",),
        )


def _capture_worker(
    definitions: ComtypesDefinitions,
    config: ContextConfig,
    *,
    captured_at: str,
    started: float,
    deadline: float,
    query: str | None,
    root_ancestor: int,
    max_ancestors: int,
    max_depth: int,
    max_nodes: int,
    text_chars: int,
    monotonic: Callable[[], float],
) -> UiaTreeDiagnostic:
    owned: list[Any] = []
    initialized = False
    path: tuple[UiaNodeDiagnostic, ...] = ()
    subtree: tuple[UiaNodeDiagnostic, ...] = ()
    tree_nodes: list[UiaNodeDiagnostic] = []
    root_used = 0
    truncated = False
    errors: list[str] = []
    try:
        ole32 = RawOle32()
        hresult = ole32.co_initialize_mta()
        if hresult not in {0, 1}:
            raise RuntimeError(f"uia_mta_initialization_failed: hresult=0x{hresult:08X}")
        initialized = True
        automation = _own(owned, definitions.create_automation())
        invoke = _ProviderInvoker(
            automation,
            config.uia_call_timeout_ms,
            deadline,
            monotonic,
        )
        focused = _own(owned, invoke.call("get_focused_element", automation.GetFocusedElement))
        if _missing_pointer(focused):
            raise RuntimeError("get_focused_element_failed: provider returned no element")
        walker = _own(owned, invoke.call("raw_view_walker", lambda: automation.RawViewWalker))
        if _missing_pointer(walker):
            raise RuntimeError("raw_view_walker_failed: provider returned no walker")

        client_module = importlib.import_module("comtypes.gen.UIAutomationClient")
        inspector = _UiaInspector(
            invoke,
            owned,
            definitions,
            client_module,
            query=query,
            text_chars=text_chars,
        )
        focus_up: list[Any] = [focused]
        current = focused
        for ancestor_index in range(max_ancestors):
            def parent_call(current: Any = current) -> Any:
                return walker.GetParentElement(current)

            parent = invoke.call(
                f"ancestor[{ancestor_index}].parent",
                parent_call,
            )
            if _missing_pointer(parent):
                break
            current = _own(owned, parent)
            focus_up.append(current)

        path_nodes: list[UiaNodeDiagnostic] = []
        for depth, element in enumerate(reversed(focus_up)):
            parent_index = path_nodes[-1].index if path_nodes else None
            path_nodes.append(
                inspector.inspect(
                    element,
                    index=depth,
                    parent_index=parent_index,
                    depth=depth,
                    relation="focus_path",
                    is_focused=element is focused,
                    probe_patterns=True,
                )
            )
        path = tuple(path_nodes)

        root_used = min(root_ancestor, len(focus_up) - 1)
        tree_root = focus_up[root_used]
        focus_runtime = _runtime_id(invoke, focused, [])

        def walk(element: Any, depth: int, parent_index: int | None) -> None:
            nonlocal truncated
            if len(tree_nodes) >= max_nodes:
                truncated = True
                return
            node_errors: list[str] = []
            runtime_id = _runtime_id(invoke, element, node_errors)
            is_focused = runtime_id is not None and runtime_id == focus_runtime
            index = len(tree_nodes)
            node = inspector.inspect(
                element,
                index=index,
                parent_index=parent_index,
                depth=depth,
                relation="subtree",
                is_focused=is_focused,
                runtime_id=runtime_id,
                initial_errors=node_errors,
                probe_patterns=is_focused,
            )
            tree_nodes.append(node)
            if depth >= max_depth:
                if _has_child(invoke, walker, element, owned):
                    truncated = True
                return
            child = invoke.call(
                f"subtree[{index}].first_child",
                lambda: walker.GetFirstChildElement(element),
            )
            while not _missing_pointer(child):
                child = _own(owned, child)
                walk(child, depth + 1, index)
                if len(tree_nodes) >= max_nodes:
                    truncated = True
                    return
                def sibling_call(child: Any = child) -> Any:
                    return walker.GetNextSiblingElement(child)

                sibling = invoke.call(
                    f"subtree[{index}].next_sibling",
                    sibling_call,
                )
                child = None if _missing_pointer(sibling) else sibling

        walk(tree_root, 0, None)
        subtree = tuple(tree_nodes)
    except _CaptureAbort as error:
        truncated = True
        errors.append(error.diagnostic)
    except BaseException as error:
        errors.append(_primitive_diagnostic("uia_diagnostic", error))
    finally:
        _drop_owned_pointers(owned)
        if initialized:
            try:
                ole32.co_uninitialize()
            except BaseException as error:
                errors.append(_primitive_diagnostic("uia_mta_uninitialize", error))

    if tree_nodes:
        subtree = tuple(tree_nodes)

    return UiaTreeDiagnostic(
        captured_at=captured_at,
        capture_duration_ms=max(0.0, (monotonic() - started) * 1000),
        query=query,
        focus_path=path,
        subtree=subtree,
        root_ancestor_requested=root_ancestor,
        root_ancestor_used=root_used,
        max_nodes=max_nodes,
        max_depth=max_depth,
        truncated=truncated,
        errors=tuple(dict.fromkeys(errors)),
    )


class _UiaInspector:
    def __init__(
        self,
        invoke: _ProviderInvoker,
        owned: list[Any],
        definitions: ComtypesDefinitions,
        client_module: Any,
        *,
        query: str | None,
        text_chars: int,
    ) -> None:
        self._invoke = invoke
        self._owned = owned
        self._definitions = definitions
        self._client = client_module
        self._query = query.casefold() if query else None
        self._text_chars = text_chars

    def inspect(
        self,
        element: Any,
        *,
        index: int,
        parent_index: int | None,
        depth: int,
        relation: str,
        is_focused: bool,
        runtime_id: tuple[int, ...] | None = None,
        initial_errors: list[str] | None = None,
        probe_patterns: bool = False,
    ) -> UiaNodeDiagnostic:
        errors = list(initial_errors or ())
        if runtime_id is None:
            runtime_id = _runtime_id(self._invoke, element, errors)
        control_type = self._read("control_type", lambda: element.CurrentControlType, errors)
        role = _control_role(control_type)
        name = _as_text(self._read("name", lambda: element.CurrentName, errors))
        node = UiaNodeDiagnostic(
            index=index,
            parent_index=parent_index,
            depth=depth,
            relation=relation,
            is_focused=is_focused,
            runtime_id=runtime_id,
            role=role,
            name=name,
            automation_id=_as_text(
                self._read("automation_id", lambda: element.CurrentAutomationId, errors)
            ),
            class_name=_as_text(
                self._read("class_name", lambda: element.CurrentClassName, errors)
            ),
            framework_id=_as_text(
                self._read("framework_id", lambda: element.CurrentFrameworkId, errors)
            ),
            aria_role=_as_text(
                self._read("aria_role", lambda: element.CurrentAriaRole, errors)
            ),
            aria_properties=_as_text(
                self._read("aria_properties", lambda: element.CurrentAriaProperties, errors)
            ),
            provider_description=_as_text(
                self._read(
                    "provider_description",
                    lambda: element.CurrentProviderDescription,
                    errors,
                )
            ),
            process_id=_as_int(
                self._read("process_id", lambda: element.CurrentProcessId, errors)
            ),
            native_window_handle=_as_int(
                self._read(
                    "native_window_handle",
                    lambda: element.CurrentNativeWindowHandle,
                    errors,
                )
            ),
            has_keyboard_focus=_as_bool(
                self._read(
                    "has_keyboard_focus",
                    lambda: element.CurrentHasKeyboardFocus,
                    errors,
                )
            ),
            is_keyboard_focusable=_as_bool(
                self._read(
                    "is_keyboard_focusable",
                    lambda: element.CurrentIsKeyboardFocusable,
                    errors,
                )
            ),
            is_content_element=_as_bool(
                self._read(
                    "is_content_element",
                    lambda: element.CurrentIsContentElement,
                    errors,
                )
            ),
            is_control_element=_as_bool(
                self._read(
                    "is_control_element",
                    lambda: element.CurrentIsControlElement,
                    errors,
                )
            ),
            is_offscreen=_as_bool(
                self._read("is_offscreen", lambda: element.CurrentIsOffscreen, errors)
            ),
            bounds=_bounds(
                self._read("bounds", lambda: element.CurrentBoundingRectangle, errors)
            ),
        )
        role_name = role.split(" ", 1)[0] if role else ""
        if probe_patterns or role_name in _TEXT_ROLES:
            # The read-only caret probe runs only for the focused element.
            node = self._probe_patterns(
                element,
                node,
                errors,
                probe_caret=is_focused,
            )
        node = replace(node, errors=tuple(dict.fromkeys(errors)))
        return replace(node, matches_query=_node_matches(node, self._query))

    def _probe_patterns(
        self,
        element: Any,
        node: UiaNodeDiagnostic,
        errors: list[str],
        *,
        probe_caret: bool = False,
    ) -> UiaNodeDiagnostic:
        patterns: list[str] = []
        document_text: str | None = None
        document_text_truncated = False
        selection_text: str | None = None
        value: str | None = None
        legacy_name: str | None = None
        legacy_value: str | None = None

        text_pattern = self._pattern(
            element,
            self._definitions.text_pattern_id,
            self._definitions.iui_automation_text_pattern,
            "text_pattern",
            errors,
        )
        if text_pattern is not None:
            patterns.append("Text")
            document_text, document_text_truncated = self._document_text(
                text_pattern,
                errors,
            )
            selection_text = self._selection_text(text_pattern, errors)

        text2_pattern: Any | None = None
        text2_status = "text2_definitions_unavailable"
        text2_id = getattr(self._client, "UIA_TextPattern2Id", None)
        text2_interface = getattr(self._client, "IUIAutomationTextPattern2", None)
        if isinstance(text2_id, int) and text2_interface is not None:
            text2_status = "text2_pattern_unavailable"
            text2_pattern = self._pattern(
                element,
                text2_id,
                text2_interface,
                "text_pattern2",
                errors,
            )
            if text2_pattern is not None:
                patterns.append("Text2")
        caret_probe: UiaCaretProbe | None = None
        if probe_caret:
            caret_probe = self._probe_caret(
                text2_pattern,
                text_pattern,
                text2_status,
                focus_runtime_id=node.runtime_id,
                errors=errors,
            )

        value_pattern = self._pattern(
            element,
            self._definitions.value_pattern_id,
            self._definitions.iui_automation_value_pattern,
            "value_pattern",
            errors,
        )
        if value_pattern is not None:
            patterns.append("Value")
            value = _as_text(
                self._read("value.current", lambda: value_pattern.CurrentValue, errors)
            )

        legacy_id = getattr(self._client, "UIA_LegacyIAccessiblePatternId", None)
        legacy_interface = getattr(self._client, "IUIAutomationLegacyIAccessiblePattern", None)
        if isinstance(legacy_id, int) and legacy_interface is not None:
            legacy_pattern = self._pattern(
                element,
                legacy_id,
                legacy_interface,
                "legacy_pattern",
                errors,
            )
            if legacy_pattern is not None:
                patterns.append("LegacyIAccessible")
                legacy_name = _as_text(
                    self._read(
                        "legacy.current_name",
                        lambda: legacy_pattern.CurrentName,
                        errors,
                    )
                )
                legacy_value = _as_text(
                    self._read(
                        "legacy.current_value",
                        lambda: legacy_pattern.CurrentValue,
                        errors,
                    )
                )

        return replace(
            node,
            patterns=tuple(patterns),
            document_text=document_text,
            document_text_truncated=document_text_truncated,
            selection_text=selection_text,
            value=value,
            legacy_name=legacy_name,
            legacy_value=legacy_value,
            caret_probe=caret_probe,
        )

    def _probe_caret(
        self,
        text2_pattern: Any | None,
        text_pattern: Any | None,
        text2_status: str,
        *,
        focus_runtime_id: tuple[int, ...] | None,
        errors: list[str],
    ) -> UiaCaretProbe:
        """Collect bounded read-only caret evidence for the focused element."""

        probe = UiaCaretProbe(focus_runtime_id=focus_runtime_id)
        probe = self._probe_ordinary_selection_sides(probe, text_pattern, errors)
        if text2_pattern is None:
            return replace(probe, caret_call_status=text2_status)
        probe = replace(probe, text2_available=True)

        raw = self._read(
            "caret.get_caret_range",
            text2_pattern.GetCaretRange,
            errors,
        )
        active_raw, caret_range = split_caret_range_result(raw)
        if caret_range is None:
            status = (
                "caret_range_missing"
                if raw is not None
                else "caret_range_unavailable"
            )
            return replace(probe, caret_call_status=status)
        caret_range = _own(self._owned, caret_range)
        probe = replace(
            probe,
            caret_call_status="success",
            caret_active=_as_bool(active_raw),
        )

        collapsed_comparison = self._read(
            "caret.collapsed_comparison",
            lambda: caret_range.CompareEndpoints(
                _TEXT_PATTERN_RANGE_ENDPOINT_START,
                caret_range,
                _TEXT_PATTERN_RANGE_ENDPOINT_END,
            ),
            errors,
        )
        if isinstance(collapsed_comparison, int):
            probe = replace(probe, caret_collapsed=collapsed_comparison == 0)

        # Containment comparisons must use the same TextPattern2 instance's
        # DocumentRange so both ranges share one provider text stream.
        document_range = self._read(
            "caret.document_range",
            lambda: text2_pattern.DocumentRange,
            errors,
        )
        if document_range is not None:
            document_range = _own(self._owned, document_range)
            if self._text_chars > 0:
                raw_text = self._read(
                    "caret.document_text",
                    lambda: document_range.GetText(self._text_chars + 1),
                    errors,
                )
                if isinstance(raw_text, str):
                    bounded = bound_uia_text(raw_text, self._text_chars)
                    probe = replace(
                        probe,
                        document_text=bounded.text,
                        document_text_truncated=bounded.truncated,
                        document_text_complete=bounded.complete,
                    )
            start_comparison = self._read(
                "caret.start_comparison",
                lambda: caret_range.CompareEndpoints(
                    _TEXT_PATTERN_RANGE_ENDPOINT_START,
                    document_range,
                    _TEXT_PATTERN_RANGE_ENDPOINT_START,
                ),
                errors,
            )
            end_comparison = self._read(
                "caret.end_comparison",
                lambda: caret_range.CompareEndpoints(
                    _TEXT_PATTERN_RANGE_ENDPOINT_END,
                    document_range,
                    _TEXT_PATTERN_RANGE_ENDPOINT_END,
                ),
                errors,
            )
            if isinstance(start_comparison, int) and isinstance(
                end_comparison,
                int,
            ):
                probe = replace(
                    probe,
                    caret_start_comparison=start_comparison,
                    caret_end_comparison=end_comparison,
                    caret_contained=(
                        start_comparison >= 0 and end_comparison <= 0
                    ),
                )

        enclosing = self._read(
            "caret.enclosing_element",
            caret_range.GetEnclosingElement,
            errors,
        )
        if enclosing is not None:
            enclosing = _own(self._owned, enclosing)
            probe = replace(
                probe,
                caret_enclosing_runtime_id=_runtime_id(
                    self._invoke,
                    enclosing,
                    errors,
                ),
            )

        before, before_truncated = self._range_side_text(
            caret_range,
            before=True,
            operation="caret.before",
            errors=errors,
        )
        after, after_truncated = self._range_side_text(
            caret_range,
            before=False,
            operation="caret.after",
            errors=errors,
        )
        return replace(
            probe,
            caret_before=before,
            caret_before_truncated=before_truncated,
            caret_after=after,
            caret_after_truncated=after_truncated,
        )

    def _probe_ordinary_selection_sides(
        self,
        probe: UiaCaretProbe,
        text_pattern: Any | None,
        errors: list[str],
    ) -> UiaCaretProbe:
        if text_pattern is None:
            return probe
        ranges = self._read("caret.selection", text_pattern.GetSelection, errors)
        if ranges is None:
            return probe
        ranges = _own(self._owned, ranges)
        length = self._read(
            "caret.selection.length",
            lambda: ranges.Length,
            errors,
        )
        if not isinstance(length, int) or isinstance(length, bool) or length < 1:
            return probe
        selection_range = self._read(
            "caret.selection.first",
            lambda: ranges.GetElement(0),
            errors,
        )
        if selection_range is None:
            return probe
        selection_range = _own(self._owned, selection_range)
        enclosing = self._read(
            "caret.selection.enclosing_element",
            selection_range.GetEnclosingElement,
            errors,
        )
        if enclosing is not None:
            enclosing = _own(self._owned, enclosing)
            probe = replace(
                probe,
                selection_enclosing_runtime_id=_runtime_id(
                    self._invoke,
                    enclosing,
                    errors,
                ),
            )
        before, before_truncated = self._range_side_text(
            selection_range,
            before=True,
            operation="caret.selection.before",
            errors=errors,
        )
        after, after_truncated = self._range_side_text(
            selection_range,
            before=False,
            operation="caret.selection.after",
            errors=errors,
        )
        return replace(
            probe,
            selection_before=before,
            selection_before_truncated=before_truncated,
            selection_after=after,
            selection_after_truncated=after_truncated,
        )

    def _range_side_text(
        self,
        source_range: Any,
        *,
        before: bool,
        operation: str,
        errors: list[str],
    ) -> tuple[str | None, bool]:
        """Read bounded text adjacent to one side of a range via a clone.

        Only the clone is moved; the source range is never modified, so the
        probe stays read-only for the live caret and selection.
        """

        if self._text_chars <= 0:
            return None, False
        clone = self._read(f"{operation}.clone", source_range.Clone, errors)
        if clone is None:
            return None, False
        clone = _own(self._owned, clone)
        if before:
            collapse_endpoint = _TEXT_PATTERN_RANGE_ENDPOINT_END
            collapse_target = _TEXT_PATTERN_RANGE_ENDPOINT_START
            expand_endpoint = _TEXT_PATTERN_RANGE_ENDPOINT_START
            expand_count = -self._text_chars
        else:
            collapse_endpoint = _TEXT_PATTERN_RANGE_ENDPOINT_START
            collapse_target = _TEXT_PATTERN_RANGE_ENDPOINT_END
            expand_endpoint = _TEXT_PATTERN_RANGE_ENDPOINT_END
            expand_count = self._text_chars
        # _read returns None both for a void success and a failure; use the
        # error count to detect a failed collapse before reading text.
        errors_before_collapse = len(errors)
        self._read(
            f"{operation}.collapse",
            lambda: clone.MoveEndpointByRange(
                collapse_endpoint,
                source_range,
                collapse_target,
            ),
            errors,
        )
        if len(errors) > errors_before_collapse:
            return None, False
        moved = self._read(
            f"{operation}.expand",
            lambda: clone.MoveEndpointByUnit(
                expand_endpoint,
                _TEXT_UNIT_CHARACTER,
                expand_count,
            ),
            errors,
        )
        raw = self._read(
            f"{operation}.text",
            lambda: clone.GetText(self._text_chars + 1),
            errors,
        )
        if not isinstance(raw, str):
            return None, False
        bounded = bound_uia_text(raw, self._text_chars)
        # A full-distance endpoint move means more text may exist beyond the
        # bound even when the provider returned fewer units than requested.
        truncated = bounded.truncated or (
            isinstance(moved, int) and abs(moved) >= self._text_chars
        )
        return bounded.text, truncated

    def _pattern(
        self,
        element: Any,
        pattern_id: int,
        interface: type[Any],
        operation: str,
        errors: list[str],
    ) -> Any | None:
        try:
            raw = self._invoke.call(
                operation,
                lambda: element.GetCurrentPatternAs(pattern_id, interface._iid_),
            )
            if raw is None or raw == 0:
                return None
            pattern = _wrap_comtypes_pattern_pointer(raw, interface)
            return _own(self._owned, pattern)
        except _CaptureAbort:
            raise
        except BaseException as error:
            errors.append(_primitive_diagnostic(operation, error))
            return None

    def _document_text(
        self,
        pattern: Any,
        errors: list[str],
    ) -> tuple[str | None, bool]:
        if self._text_chars <= 0:
            return None, False
        document_range = self._read(
            "text.document_range",
            lambda: pattern.DocumentRange,
            errors,
        )
        if document_range is None:
            return None, False
        document_range = _own(self._owned, document_range)
        raw = self._read(
            "text.document_text",
            lambda: document_range.GetText(self._text_chars + 1),
            errors,
        )
        if not isinstance(raw, str):
            return None, False
        bounded = bound_uia_text(raw, self._text_chars)
        return bounded.text, bounded.truncated or not bounded.complete

    def _selection_text(self, pattern: Any, errors: list[str]) -> str | None:
        if self._text_chars <= 0:
            return None
        ranges = self._read("text.selection", pattern.GetSelection, errors)
        if ranges is None:
            return None
        ranges = _own(self._owned, ranges)
        length = self._read("text.selection.length", lambda: ranges.Length, errors)
        if not isinstance(length, int) or isinstance(length, bool) or length < 1:
            return None
        selection_range = self._read(
            "text.selection.first",
            lambda: ranges.GetElement(0),
            errors,
        )
        if selection_range is None:
            return None
        selection_range = _own(self._owned, selection_range)
        raw = self._read(
            "text.selection.text",
            lambda: selection_range.GetText(self._text_chars + 1),
            errors,
        )
        if not isinstance(raw, str):
            return None
        return bound_uia_text(raw, self._text_chars).text

    def _read(
        self,
        operation: str,
        provider_call: Callable[[], _T],
        errors: list[str],
    ) -> _T | None:
        try:
            return self._invoke.call(operation, provider_call)
        except _CaptureAbort:
            raise
        except BaseException as error:
            errors.append(_primitive_diagnostic(operation, error))
            return None


def _runtime_id(
    invoke: _ProviderInvoker,
    element: Any,
    errors: list[str],
) -> tuple[int, ...] | None:
    try:
        raw = invoke.call("runtime_id", element.GetRuntimeId)
    except _CaptureAbort:
        raise
    except BaseException as error:
        errors.append(_primitive_diagnostic("runtime_id", error))
        return None
    return _normalize_runtime_id(raw)


def _has_child(invoke: _ProviderInvoker, walker: Any, element: Any, owned: list[Any]) -> bool:
    child = invoke.call("truncation.first_child", lambda: walker.GetFirstChildElement(element))
    if _missing_pointer(child):
        return False
    _own(owned, child)
    return True


def _missing_pointer(value: object) -> bool:
    if value is None:
        return True
    try:
        return not bool(value)
    except BaseException:
        return False


def _as_text(value: object) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    return value


def _as_int(value: object) -> int | None:
    if not isinstance(value, int) or isinstance(value, bool):
        return None
    return value


def _as_bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    return None


def _split_caret_range_result(raw: object) -> tuple[object, Any | None]:
    """Backward-compatible devtool alias for the production helper."""

    return split_caret_range_result(raw)


def _bounds(value: object) -> tuple[float, float, float, float] | None:
    names = ("left", "top", "right", "bottom")
    if all(hasattr(value, name) for name in names):
        try:
            left, top, right, bottom = (float(getattr(value, name)) for name in names)
        except (TypeError, ValueError):
            return None
        return left, top, right - left, bottom - top
    if not isinstance(value, Iterable):
        return None
    try:
        parts = tuple(float(part) for part in value)
    except (TypeError, ValueError):
        return None
    if len(parts) != 4:
        return None
    return parts[0], parts[1], parts[2], parts[3]


def _node_matches(node: UiaNodeDiagnostic, query: str | None) -> bool:
    if not query:
        return False
    values = (
        node.name,
        node.automation_id,
        node.class_name,
        node.aria_role,
        node.aria_properties,
        node.document_text,
        node.selection_text,
        node.value,
        node.legacy_name,
        node.legacy_value,
    )
    return any(query in value.casefold() for value in values if value is not None)


def _failure_report(
    captured_at: str,
    started: float,
    monotonic: Callable[[], float],
    query: str | None,
    error: str,
) -> UiaTreeDiagnostic:
    return UiaTreeDiagnostic(
        captured_at=captured_at,
        capture_duration_ms=max(0.0, (monotonic() - started) * 1000),
        query=query,
        errors=(error,),
    )


def _payload(report: UiaTreeDiagnostic) -> dict[str, object]:
    payload = asdict(report)
    payload["match_count"] = len(report.matches)
    return payload


def _render_console(
    console: Console,
    report: UiaTreeDiagnostic,
    *,
    html_output: Path | None,
) -> None:
    console.print(
        f"capture_ms={report.capture_duration_ms:.1f} "
        f"path_nodes={len(report.focus_path)} tree_nodes={len(report.subtree)} "
        f"matches={len(report.matches)} truncated={report.truncated}"
    )
    console.print(
        f"tree_root_ancestor={report.root_ancestor_used}/"
        f"{report.root_ancestor_requested} max_depth={report.max_depth} "
        f"max_nodes={report.max_nodes}"
    )
    if report.query:
        console.print(f"find={_console_safe(console, report.query)!r}")
    if report.errors:
        console.print(f"errors={_console_safe(console, repr(report.errors))}")
    if html_output is not None:
        console.print(f"html={html_output.resolve()}")

    path_tree = Tree("Focus path (raw view)")
    branch = path_tree
    for node in report.focus_path:
        branch = branch.add(_node_label(console, node))
    console.print(path_tree)

    subtree_tree = Tree("Focused neighborhood (raw view)")
    branches: dict[int, Tree] = {}
    for node in report.subtree:
        parent = subtree_tree if node.parent_index is None else branches[node.parent_index]
        branches[node.index] = parent.add(_node_label(console, node))
    console.print(subtree_tree)

    probe = _focused_caret_probe(report)
    if probe is not None:
        console.print("Focused caret probe (TextPattern2, read-only):")
        for name, value in _caret_probe_fields(probe):
            console.print(f"  {name}={_console_safe(console, repr(value))}")

    if report.matches:
        table = Table(title="Query matches")
        table.add_column("Relation")
        table.add_column("Index", justify="right")
        table.add_column("Role")
        table.add_column("Name / exposed text")
        for node in report.matches:
            table.add_row(
                node.relation,
                str(node.index),
                node.role or "-",
                _console_safe(console, _best_text(node) or "-"),
            )
        console.print(table)


def _node_label(console: Console, node: UiaNodeDiagnostic) -> str:
    markers: list[str] = []
    if node.is_focused:
        markers.append("FOCUS")
    if node.matches_query:
        markers.append("MATCH")
    prefix = f"[{' '.join(markers)}] " if markers else ""
    patterns = f" patterns={','.join(node.patterns)}" if node.patterns else ""
    text = _best_text(node)
    preview = f" text={_preview(text)}" if text is not None else ""
    errors = f" errors={len(node.errors)}" if node.errors else ""
    value = f"{prefix}{node.role or 'unknown'} name={node.name or '-'}{patterns}{preview}{errors}"
    return escape_markup(_console_safe(console, value))


def _focused_caret_probe(report: UiaTreeDiagnostic) -> UiaCaretProbe | None:
    for node in (*report.focus_path, *report.subtree):
        if node.is_focused and node.caret_probe is not None:
            return node.caret_probe
    return None


def _caret_probe_fields(probe: UiaCaretProbe) -> tuple[tuple[str, object], ...]:
    return tuple(sorted(asdict(probe).items()))


def _best_text(node: UiaNodeDiagnostic) -> str | None:
    for value in (
        node.document_text,
        node.value,
        node.legacy_value,
        node.legacy_name,
        node.name,
    ):
        if value:
            return value
    return None


def _preview(value: str | None, maximum: int = 120) -> str:
    if value is None:
        return "-"
    compact = " ".join(value.split())
    if len(compact) > maximum:
        compact = f"{compact[:maximum]}..."
    return repr(compact)


def _console_safe(console: Console, value: str) -> str:
    encoding = getattr(console.file, "encoding", None)
    if not encoding:
        return value
    return value.encode(encoding, errors="backslashreplace").decode(encoding)


def _render_html(report: UiaTreeDiagnostic) -> str:
    def node_html(node: UiaNodeDiagnostic) -> str:
        classes = ["node"]
        if node.is_focused:
            classes.append("focus")
        if node.matches_query:
            classes.append("match")
        patterns = ", ".join(node.patterns) or "none"
        details = [
            ("role", node.role),
            ("name", node.name),
            ("patterns", patterns),
            ("document text", node.document_text),
            ("selection text", node.selection_text),
            ("value", node.value),
            ("legacy name", node.legacy_name),
            ("legacy value", node.legacy_value),
            ("automation id", node.automation_id),
            ("class", node.class_name),
            ("framework", node.framework_id),
            ("ARIA role", node.aria_role),
            ("ARIA properties", node.aria_properties),
            ("provider", node.provider_description),
            ("runtime id", repr(node.runtime_id)),
            ("bounds", repr(node.bounds)),
            ("errors", "\n".join(node.errors) or None),
        ]
        if node.caret_probe is not None:
            details.extend(
                (f"caret probe: {name}", repr(value))
                for name, value in _caret_probe_fields(node.caret_probe)
            )
        rows = "".join(
            f"<tr><th>{escape(label)}</th><td><pre>{escape(str(value))}</pre></td></tr>"
            for label, value in details
            if value not in {None, ""}
        )
        badges = ""
        if node.is_focused:
            badges += '<span class="badge focus-badge">focus</span>'
        if node.matches_query:
            badges += '<span class="badge match-badge">match</span>'
        summary = f"{badges}<strong>{escape(node.role or 'unknown')}</strong> {escape(node.name or '')}"
        return (
            f'<details class="{" ".join(classes)}" open>'
            f"<summary>{summary}</summary><table>{rows}</table></details>"
        )

    def nested(nodes: tuple[UiaNodeDiagnostic, ...]) -> str:
        children: dict[int | None, list[UiaNodeDiagnostic]] = {}
        for node in nodes:
            children.setdefault(node.parent_index, []).append(node)

        def render(parent: int | None) -> str:
            items = "".join(
                f"<li>{node_html(node)}{render(node.index)}</li>"
                for node in children.get(parent, ())
            )
            return f"<ul>{items}</ul>" if items else ""

        return render(None)

    path_nodes = tuple(
        replace(node, index=index, parent_index=index - 1 if index else None)
        for index, node in enumerate(report.focus_path)
    )
    metadata = (
        f"Captured {escape(report.captured_at)} in {report.capture_duration_ms:.1f} ms; "
        f"{len(report.focus_path)} focus-path nodes, {len(report.subtree)} neighborhood nodes, "
        f"{len(report.matches)} matches; truncated={str(report.truncated).lower()}."
    )
    errors = "".join(f"<li><code>{escape(error)}</code></li>" for error in report.errors)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Voice Muffin UIA diagnostic</title>
<style>
:root {{ color-scheme: light dark; font-family: system-ui, sans-serif; }}
body {{ max-width: 1200px; margin: 2rem auto; padding: 0 1rem 4rem; }}
ul {{ list-style: none; border-left: 1px solid #8886; padding-left: 1.25rem; }}
li {{ margin: .4rem 0; }}
details.node {{ border: 1px solid #8885; border-radius: .45rem; padding: .35rem .55rem; }}
details.focus {{ border-color: #4b8df8; }}
details.match {{ background: #ffd54f33; border-color: #d59d00; }}
summary {{ cursor: pointer; }}
.badge {{ border-radius: 999px; color: white; font-size: .72rem; margin-right: .4rem; padding: .12rem .45rem; }}
.focus-badge {{ background: #2368c4; }} .match-badge {{ background: #9a6800; }}
table {{ border-collapse: collapse; margin: .45rem 0; width: 100%; }}
th, td {{ border-top: 1px solid #8884; padding: .3rem; text-align: left; vertical-align: top; }}
th {{ width: 10rem; }} pre {{ margin: 0; white-space: pre-wrap; word-break: break-word; }}
code {{ white-space: pre-wrap; }}
</style>
</head>
<body>
<h1>Voice Muffin UIA diagnostic</h1>
<p>{metadata}</p>
<p>Query: <code>{escape(report.query or '(none)')}</code></p>
<h2>Errors</h2><ul>{errors or '<li>None</li>'}</ul>
<h2>Focus path (raw view)</h2>{nested(path_nodes)}
<h2>Focused neighborhood (raw view)</h2>{nested(report.subtree)}
</body>
</html>
"""


if __name__ == "__main__":
    typer.run(main)


__all__ = [
    "UiaCaretProbe",
    "UiaNodeDiagnostic",
    "UiaTreeDiagnostic",
    "capture_uia_tree",
    "main",
]
