# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from rich.console import Console

from voice_muffin.devtools.inspect_uia import (
    UiaCaretProbe,
    UiaNodeDiagnostic,
    UiaTreeDiagnostic,
    _node_matches,
    _payload,
    _render_console,
    _render_html,
    _split_caret_range_result,
    _UiaInspector,
)
from voice_muffin.platform.windows.uia import ComtypesDefinitions, _ProviderInvoker

_STABLE_CARET_FIELDS = {
    "text2_available",
    "caret_call_status",
    "caret_active",
    "caret_collapsed",
    "caret_contained",
    "caret_enclosing_runtime_id",
    "focus_runtime_id",
    "caret_before",
    "caret_after",
    "selection_enclosing_runtime_id",
    "selection_before",
    "selection_after",
}
_FOCUS_RUNTIME_ID = (42, 7)


class _CaretScenario:
    def __init__(
        self,
        text: str,
        caret_start: int,
        caret_end: int,
        *,
        caret_error: Exception | None = None,
        enclosing_runtime_id: tuple[int, ...] = _FOCUS_RUNTIME_ID,
    ) -> None:
        self.text = text
        self.caret_error = caret_error
        self.enclosing_runtime_id = enclosing_runtime_id
        self.live_mutations: list[str] = []
        self.select_calls = 0
        self.caret_range = _FakeTextRange(self, caret_start, caret_end, live=True)
        self.selection_range = _FakeTextRange(self, caret_start, caret_end, live=True)
        self.text2_pattern = _FakeText2Pattern(self)
        self.text_pattern = _FakeTextPattern(self)


class _FakeTextRange:
    def __init__(
        self,
        scenario: _CaretScenario,
        start: int,
        end: int,
        *,
        live: bool,
    ) -> None:
        self.scenario = scenario
        self.start = start
        self.end = end
        self.live = live

    def _record_mutation(self, operation: str) -> None:
        if self.live:
            self.scenario.live_mutations.append(operation)

    def Clone(self) -> _FakeTextRange:
        return _FakeTextRange(self.scenario, self.start, self.end, live=False)

    def CompareEndpoints(
        self,
        source_endpoint: int,
        target: _FakeTextRange,
        target_endpoint: int,
    ) -> int:
        source = self.start if source_endpoint == 0 else self.end
        other = target.start if target_endpoint == 0 else target.end
        return source - other

    def MoveEndpointByRange(
        self,
        source_endpoint: int,
        target: _FakeTextRange,
        target_endpoint: int,
    ) -> None:
        self._record_mutation("move_by_range")
        position = target.start if target_endpoint == 0 else target.end
        if source_endpoint == 0:
            self.start = position
            self.end = max(self.end, self.start)
        else:
            self.end = position
            self.start = min(self.start, self.end)

    def MoveEndpointByUnit(self, endpoint: int, unit: int, count: int) -> int:
        assert unit == 0
        self._record_mutation("move_by_unit")
        limit = len(self.scenario.text)
        if endpoint == 0:
            original = self.start
            self.start = min(max(0, self.start + count), limit)
            self.end = max(self.end, self.start)
            return self.start - original
        original = self.end
        self.end = min(max(0, self.end + count), limit)
        self.start = min(self.start, self.end)
        return self.end - original

    def GetText(self, maximum: int) -> str:
        del maximum
        return self.scenario.text[self.start : self.end]

    def GetEnclosingElement(self) -> _FakeEnclosingElement:
        return _FakeEnclosingElement(self.scenario.enclosing_runtime_id)

    def Select(self) -> None:
        self.scenario.select_calls += 1


class _FakeEnclosingElement:
    def __init__(self, runtime_id: tuple[int, ...]) -> None:
        self._runtime_id = runtime_id

    def GetRuntimeId(self) -> tuple[int, ...]:
        return self._runtime_id


class _FakeText2Pattern:
    def __init__(self, scenario: _CaretScenario) -> None:
        self.scenario = scenario

    def GetCaretRange(self) -> tuple[int, _FakeTextRange]:
        if self.scenario.caret_error is not None:
            raise self.scenario.caret_error
        return (1, self.scenario.caret_range)

    @property
    def DocumentRange(self) -> _FakeTextRange:
        return _FakeTextRange(
            self.scenario,
            0,
            len(self.scenario.text),
            live=True,
        )


class _FakeTextPattern:
    def __init__(self, scenario: _CaretScenario) -> None:
        self.scenario = scenario

    def GetSelection(self) -> _FakeTextRangeArray:
        return _FakeTextRangeArray((self.scenario.selection_range,))

    @property
    def DocumentRange(self) -> _FakeTextRange:
        return _FakeTextRange(
            self.scenario,
            0,
            len(self.scenario.text),
            live=True,
        )


class _FakeTextRangeArray:
    def __init__(self, ranges: tuple[_FakeTextRange, ...]) -> None:
        self.ranges = ranges

    @property
    def Length(self) -> int:
        return len(self.ranges)

    def GetElement(self, index: int) -> _FakeTextRange:
        return self.ranges[index]


class _FakeAutomation:
    ConnectionTimeout = 0
    TransactionTimeout = 0


def _inspector(*, text_chars: int = 512) -> _UiaInspector:
    automation = _FakeAutomation()
    invoke = _ProviderInvoker(
        automation,
        1000,
        time.monotonic() + 30.0,
        time.monotonic,
    )
    definitions = ComtypesDefinitions(
        create_automation=lambda: automation,
        iui_automation_value_pattern=type("_Value", (), {"_iid_": "value"}),
        iui_automation_text_pattern=type("_Text", (), {"_iid_": "text"}),
        value_pattern_id=1,
        text_pattern_id=2,
    )
    owned: list[Any] = []
    return _UiaInspector(
        invoke,
        owned,
        definitions,
        SimpleNamespace(),
        query=None,
        text_chars=text_chars,
    )


def test_node_match_checks_text_and_accessibility_surfaces_case_insensitively() -> None:
    node = UiaNodeDiagnostic(
        index=0,
        parent_index=None,
        depth=0,
        relation="subtree",
        is_focused=True,
        name="Document content",
        document_text="Alpha HELLO omega",
    )

    assert _node_matches(node, "hello")
    assert not _node_matches(node, "missing")


def test_html_visualization_escapes_provider_text_and_marks_focus_and_match() -> None:
    node = UiaNodeDiagnostic(
        index=0,
        parent_index=None,
        depth=0,
        relation="subtree",
        is_focused=True,
        role="edit (50004)",
        name="<Document>",
        patterns=("Text",),
        document_text="hello & goodbye",
        matches_query=True,
    )
    report = UiaTreeDiagnostic(
        captured_at="2026-07-22T00:00:00+00:00",
        capture_duration_ms=12.5,
        query="hello",
        focus_path=(replace(node, relation="focus_path"),),
        subtree=(node,),
        root_ancestor_requested=1,
        root_ancestor_used=0,
        max_nodes=10,
        max_depth=2,
    )

    rendered = _render_html(report)

    assert "&lt;Document&gt;" in rendered
    assert "hello &amp; goodbye" in rendered
    assert "focus-badge" in rendered
    assert "match-badge" in rendered
    assert len(report.matches) == 1


def test_console_visualization_is_safe_for_legacy_windows_encoding(tmp_path: Path) -> None:
    output = tmp_path / "output.txt"
    with output.open("w", encoding="cp1252") as stream:
        console = Console(file=stream, force_terminal=False, width=160)
        node = UiaNodeDiagnostic(
            index=0,
            parent_index=None,
            depth=0,
            relation="subtree",
            is_focused=True,
            role="edit (50004)",
            document_text="before \ufffc after",
        )
        report = UiaTreeDiagnostic(
            captured_at="2026-07-22T00:00:00+00:00",
            capture_duration_ms=1.0,
            query=None,
            focus_path=(replace(node, relation="focus_path"),),
            subtree=(node,),
            max_nodes=1,
            max_depth=0,
        )

        _render_console(console, report, html_output=None)

    assert "\\ufffc" in output.read_text(encoding="cp1252")


def test_caret_probe_reports_contained_collapsed_caret_with_bounded_sides() -> None:
    scenario = _CaretScenario('Hello"', 6, 6)
    errors: list[str] = []

    probe = _inspector()._probe_caret(
        scenario.text2_pattern,
        scenario.text_pattern,
        "text2_pattern_unavailable",
        focus_runtime_id=_FOCUS_RUNTIME_ID,
        errors=errors,
    )

    assert probe.text2_available
    assert probe.caret_call_status == "success"
    assert probe.caret_active is True
    assert probe.caret_collapsed is True
    assert probe.caret_contained is True
    assert probe.caret_start_comparison == 6
    assert probe.caret_end_comparison == 0
    assert probe.caret_before == 'Hello"'
    assert not probe.caret_before_truncated
    assert probe.caret_after == ""
    assert not probe.caret_after_truncated
    assert probe.document_text == 'Hello"'
    assert probe.document_text_complete
    assert not probe.document_text_truncated
    assert probe.caret_enclosing_runtime_id == _FOCUS_RUNTIME_ID
    assert probe.focus_runtime_id == _FOCUS_RUNTIME_ID
    assert probe.selection_enclosing_runtime_id == _FOCUS_RUNTIME_ID
    assert probe.selection_before == 'Hello"'
    assert probe.selection_after == ""
    assert errors == []


def test_caret_probe_mid_document_caret_yields_exact_side_slices() -> None:
    scenario = _CaretScenario("alpha omega", 5, 5)
    errors: list[str] = []

    probe = _inspector()._probe_caret(
        scenario.text2_pattern,
        scenario.text_pattern,
        "text2_pattern_unavailable",
        focus_runtime_id=_FOCUS_RUNTIME_ID,
        errors=errors,
    )

    assert probe.caret_before == "alpha"
    assert probe.caret_after == " omega"
    assert probe.caret_contained is True
    assert probe.caret_collapsed is True
    assert errors == []


def test_caret_probe_provider_exception_keeps_selection_evidence() -> None:
    scenario = _CaretScenario(
        "secret",
        6,
        6,
        caret_error=OSError("caret unavailable"),
    )
    errors: list[str] = []

    probe = _inspector()._probe_caret(
        scenario.text2_pattern,
        scenario.text_pattern,
        "text2_pattern_unavailable",
        focus_runtime_id=_FOCUS_RUNTIME_ID,
        errors=errors,
    )

    assert probe.text2_available
    assert probe.caret_call_status == "caret_range_unavailable"
    assert probe.caret_active is None
    assert probe.caret_collapsed is None
    assert probe.caret_contained is None
    assert probe.caret_before is None
    assert probe.selection_before == "secret"
    assert probe.selection_after == ""
    assert any("caret.get_caret_range" in error for error in errors)


def test_caret_probe_without_text2_definitions_keeps_selection_evidence() -> None:
    scenario = _CaretScenario("hello", 5, 5)
    errors: list[str] = []

    probe = _inspector()._probe_caret(
        None,
        scenario.text_pattern,
        "text2_definitions_unavailable",
        focus_runtime_id=_FOCUS_RUNTIME_ID,
        errors=errors,
    )

    assert not probe.text2_available
    assert probe.caret_call_status == "text2_definitions_unavailable"
    assert probe.selection_before == "hello"
    assert probe.selection_after == ""
    assert errors == []


def test_caret_probe_bounds_side_text_and_reports_truncation() -> None:
    scenario = _CaretScenario("alpha omega", 8, 8)
    errors: list[str] = []

    probe = _inspector(text_chars=4)._probe_caret(
        scenario.text2_pattern,
        scenario.text_pattern,
        "text2_pattern_unavailable",
        focus_runtime_id=_FOCUS_RUNTIME_ID,
        errors=errors,
    )

    assert probe.caret_before == "a om"
    assert probe.caret_before_truncated
    assert probe.caret_after == "ega"
    assert not probe.caret_after_truncated
    assert probe.document_text == "alph"
    assert probe.document_text_truncated
    assert not probe.document_text_complete


def test_caret_probe_never_mutates_live_ranges_or_selects() -> None:
    scenario = _CaretScenario('Hello"', 6, 6)
    errors: list[str] = []

    _inspector()._probe_caret(
        scenario.text2_pattern,
        scenario.text_pattern,
        "text2_pattern_unavailable",
        focus_runtime_id=_FOCUS_RUNTIME_ID,
        errors=errors,
    )

    assert scenario.live_mutations == []
    assert scenario.select_calls == 0


def test_split_caret_range_result_handles_argument_order_variants() -> None:
    scenario = _CaretScenario("text", 0, 0)
    caret = scenario.caret_range

    assert _split_caret_range_result((1, caret)) == (1, caret)
    assert _split_caret_range_result((caret, 1)) == (1, caret)
    assert _split_caret_range_result(caret) == (None, caret)
    assert _split_caret_range_result(None) == (None, None)
    assert _split_caret_range_result((1, None)) == (1, None)
    assert _split_caret_range_result((1, 2, 3)) == (None, None)


class _StubPatternInspector(_UiaInspector):
    def __init__(self, *args: Any, stubs: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._stubs = stubs

    def _pattern(
        self,
        element: Any,
        pattern_id: int,
        interface: type[Any],
        operation: str,
        errors: list[str],
    ) -> Any | None:
        del element, pattern_id, interface, errors
        return self._stubs.get(operation)


class _FakeFocusedElement:
    CurrentControlType = 50004
    CurrentName = "Editor"
    CurrentAutomationId = "editor"
    CurrentClassName = "Edit"
    CurrentFrameworkId = "Win32"
    CurrentAriaRole = "textbox"
    CurrentAriaProperties = ""
    CurrentProviderDescription = "provider"
    CurrentProcessId = 20
    CurrentNativeWindowHandle = 10
    CurrentHasKeyboardFocus = True
    CurrentIsKeyboardFocusable = True
    CurrentIsContentElement = True
    CurrentIsControlElement = True
    CurrentIsOffscreen = False
    CurrentBoundingRectangle = (0.0, 0.0, 10.0, 10.0)

    def GetRuntimeId(self) -> tuple[int, ...]:
        return _FOCUS_RUNTIME_ID


def test_inspect_attaches_caret_probe_only_to_the_focused_element() -> None:
    scenario = _CaretScenario('Hello"', 6, 6)
    automation = _FakeAutomation()
    invoke = _ProviderInvoker(
        automation,
        1000,
        time.monotonic() + 30.0,
        time.monotonic,
    )
    definitions = ComtypesDefinitions(
        create_automation=lambda: automation,
        iui_automation_value_pattern=type("_Value", (), {"_iid_": "value"}),
        iui_automation_text_pattern=type("_Text", (), {"_iid_": "text"}),
        value_pattern_id=1,
        text_pattern_id=2,
    )
    owned: list[Any] = []
    inspector = _StubPatternInspector(
        invoke,
        owned,
        definitions,
        SimpleNamespace(
            UIA_TextPattern2Id=10024,
            IUIAutomationTextPattern2=object(),
        ),
        query=None,
        text_chars=512,
        stubs={
            "text_pattern": scenario.text_pattern,
            "text_pattern2": scenario.text2_pattern,
        },
    )

    focused = inspector.inspect(
        _FakeFocusedElement(),
        index=0,
        parent_index=None,
        depth=0,
        relation="focus_path",
        is_focused=True,
        probe_patterns=True,
    )
    unfocused = inspector.inspect(
        _FakeFocusedElement(),
        index=1,
        parent_index=0,
        depth=1,
        relation="focus_path",
        is_focused=False,
        probe_patterns=True,
    )

    assert focused.caret_probe is not None
    assert focused.caret_probe.caret_call_status == "success"
    assert focused.caret_probe.caret_before == 'Hello"'
    assert focused.caret_probe.focus_runtime_id == _FOCUS_RUNTIME_ID
    assert "Text2" in focused.patterns
    assert unfocused.caret_probe is None
    assert scenario.live_mutations == []
    assert scenario.select_calls == 0


def test_payload_and_console_output_expose_stable_caret_field_names(
    tmp_path: Path,
) -> None:
    probe = UiaCaretProbe(
        text2_available=True,
        caret_call_status="success",
        caret_active=True,
        caret_collapsed=True,
        caret_contained=True,
        caret_before='Hello"',
        caret_after="",
        focus_runtime_id=_FOCUS_RUNTIME_ID,
        caret_enclosing_runtime_id=_FOCUS_RUNTIME_ID,
        selection_enclosing_runtime_id=_FOCUS_RUNTIME_ID,
        selection_before='Hello"',
        selection_after="",
    )
    node = UiaNodeDiagnostic(
        index=0,
        parent_index=None,
        depth=0,
        relation="focus_path",
        is_focused=True,
        role="edit (50004)",
        caret_probe=probe,
    )
    report = UiaTreeDiagnostic(
        captured_at="2026-07-29T00:00:00+00:00",
        capture_duration_ms=1.0,
        query=None,
        focus_path=(node,),
        subtree=(replace(node, relation="subtree"),),
        max_nodes=1,
        max_depth=0,
    )

    payload = _payload(report)
    payload_probe = payload["focus_path"][0]["caret_probe"]
    assert _STABLE_CARET_FIELDS <= set(payload_probe)
    assert payload_probe["caret_before"] == 'Hello"'

    output = tmp_path / "caret.txt"
    with output.open("w", encoding="utf-8") as stream:
        console = Console(file=stream, force_terminal=False, width=200)
        _render_console(console, report, html_output=None)
    rendered = output.read_text(encoding="utf-8")
    for field in _STABLE_CARET_FIELDS:
        assert field in rendered

    html = _render_html(report)
    assert "caret probe: caret_call_status" in html
