# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import pytest

from voice_muffin.context.model import DocumentContext, DocumentRef, WindowRef
from voice_muffin.core.config import ContextConfig
from voice_muffin.platform.base import WindowRefComparison
from voice_muffin.platform.windows.uia import ComtypesDefinitions, ComtypesUiaCapture
from voice_muffin.platform.windows.window_catalog import make_window_ref, parse_window_ref


class ValueInterface:
    _iid_ = "value-interface"


class TextInterface:
    _iid_ = "text-interface"


_VALUE_PATTERN_POINTER = 0x3001
_TEXT_PATTERN_POINTER = 0x3002


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@dataclass
class Scenario:
    text: str
    selection_start: int = 0
    selection_end: int = 0
    title: str = "Document title"
    runtime_id: object = (42, 9)
    is_password: object = False
    text_pattern_available: bool = True
    fail_document_range: bool = False
    expire_on_document_text: bool = False

    def __post_init__(self) -> None:
        self.clock = Clock()
        self.pattern_calls: list[int] = []
        self.text_caps: list[int] = []
        self.text_pattern_wrappers = 0
        self.timeout_values: list[int] = []
        self.automation = FakeAutomation(self)
        self.element = FakeElement(self)


class FakeAutomation:
    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario

    @property
    def ConnectionTimeout(self) -> int:
        return 0

    @ConnectionTimeout.setter
    def ConnectionTimeout(self, value: int) -> None:
        self.scenario.timeout_values.append(value)

    @property
    def TransactionTimeout(self) -> int:
        return 0

    @TransactionTimeout.setter
    def TransactionTimeout(self, value: int) -> None:
        self.scenario.timeout_values.append(value)

    def GetFocusedElement(self) -> FakeElement:
        return self.scenario.element


class FakeElement:
    CurrentControlType = 50030
    CurrentNativeWindowHandle = 10
    CurrentProcessId = 20

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario

    @property
    def CurrentName(self) -> str:
        return self.scenario.title

    @property
    def CurrentIsPassword(self) -> object:
        return self.scenario.is_password

    def GetRuntimeId(self) -> object:
        return self.scenario.runtime_id

    def GetCurrentPatternAs(self, pattern_id: int, interface_id: object) -> int | None:
        del interface_id
        self.scenario.pattern_calls.append(pattern_id)
        if pattern_id == 1:
            return _VALUE_PATTERN_POINTER
        if pattern_id == 2 and self.scenario.text_pattern_available:
            return _TEXT_PATTERN_POINTER
        return None


class FakeValuePattern:
    CurrentIsReadOnly = False


class FakeTextPattern:
    def __init__(self, scenario: Scenario, ordinal: int) -> None:
        self.scenario = scenario
        self.ordinal = ordinal

    @property
    def DocumentRange(self) -> FakeTextRange:
        is_document_capture = self.ordinal > 1
        if is_document_capture and self.scenario.fail_document_range:
            raise OSError("document range unavailable")
        return FakeTextRange(
            self.scenario,
            0,
            len(self.scenario.text),
            is_document_capture=is_document_capture,
        )

    def GetSelection(self) -> FakeTextRangeArray:
        return FakeTextRangeArray(
            FakeTextRange(
                self.scenario,
                self.scenario.selection_start,
                self.scenario.selection_end,
            )
        )


class FakeTextRangeArray:
    def __init__(self, text_range: FakeTextRange) -> None:
        self.text_range = text_range

    @property
    def Length(self) -> int:
        return 1

    def GetElement(self, index: int) -> FakeTextRange:
        assert index == 0
        return self.text_range


class FakeTextRange:
    def __init__(
        self,
        scenario: Scenario,
        start: int,
        end: int,
        *,
        is_document_capture: bool = False,
    ) -> None:
        self.scenario = scenario
        self.start = start
        self.end = end
        self.is_document_capture = is_document_capture

    def Clone(self) -> FakeTextRange:
        return FakeTextRange(self.scenario, self.start, self.end)

    def CompareEndpoints(
        self,
        source_endpoint: int,
        target: FakeTextRange,
        target_endpoint: int,
    ) -> int:
        source_position = self.start if source_endpoint == 0 else self.end
        target_position = target.start if target_endpoint == 0 else target.end
        return source_position - target_position

    def MoveEndpointByRange(
        self,
        source_endpoint: int,
        target: FakeTextRange,
        target_endpoint: int,
    ) -> None:
        position = target.start if target_endpoint == 0 else target.end
        if source_endpoint == 0:
            self.start = position
            self.end = max(self.end, self.start)
        else:
            self.end = position
            self.start = min(self.start, self.end)

    def MoveEndpointByUnit(self, endpoint: int, unit: int, count: int) -> int:
        assert unit == 0
        if endpoint == 0:
            original = self.start
            self.start = min(max(0, self.start + count), len(self.scenario.text))
            self.end = max(self.end, self.start)
            return self.start - original
        original = self.end
        self.end = min(max(0, self.end + count), len(self.scenario.text))
        self.start = min(self.start, self.end)
        return self.end - original

    def GetText(self, maximum: int) -> str:
        self.scenario.text_caps.append(maximum)
        value = _utf16_prefix(self.scenario.text[self.start : self.end], maximum)
        if self.is_document_capture and self.scenario.expire_on_document_text:
            self.scenario.clock.now = 2.0
        return value


class FakeOle32:
    def co_initialize_mta(self) -> int:
        return 0

    def co_uninitialize(self) -> None:
        return None


class FakeOwnerResolver:
    def top_level_owner(self, hwnd: int, pid: int) -> tuple[int, int, int] | None:
        return hwnd, pid, 0


def _capture_document(
    scenario: Scenario,
    config: ContextConfig,
    *,
    include_surrounding: bool = False,
):  # type: ignore[no-untyped-def]
    def wrap_pattern(raw_pointer: object, interface: type[Any]) -> object:
        if raw_pointer == _VALUE_PATTERN_POINTER and interface is ValueInterface:
            return FakeValuePattern()
        if raw_pointer == _TEXT_PATTERN_POINTER and interface is TextInterface:
            scenario.text_pattern_wrappers += 1
            return FakeTextPattern(scenario, scenario.text_pattern_wrappers)
        raise TypeError("unexpected fake pattern pointer")

    definitions = ComtypesDefinitions(
        create_automation=lambda: scenario.automation,
        iui_automation_value_pattern=ValueInterface,
        iui_automation_text_pattern=TextInterface,
        value_pattern_id=1,
        text_pattern_id=2,
    )
    capture = ComtypesUiaCapture(
        config,
        definitions,
        FakeOle32(),
        FakeOwnerResolver(),
        monotonic=scenario.clock,
        pattern_wrapper=wrap_pattern,
    )
    return capture.capture_rich(
        1.0,
        make_window_ref(10, 20, 30),
        _compare_windows,
        include_selection=False,
        include_surrounding=include_surrounding,
        include_document=True,
    )


def _compare_windows(expected: WindowRef, current: WindowRef) -> WindowRefComparison:
    expected_parts = parse_window_ref(expected)
    current_parts = parse_window_ref(current)
    if expected_parts is None or current_parts is None:
        return WindowRefComparison(False, "none", details="malformed")
    if expected_parts[:2] != current_parts[:2]:
        return WindowRefComparison(False, "none", details="owner mismatch")
    strength: Literal["full", "weak"] = (
        "full" if expected_parts[2] and current_parts[2] else "weak"
    )
    return WindowRefComparison(True, strength, ("hwnd", "pid"), "owner match")


def _utf16_prefix(value: str, maximum_units: int) -> str:
    used = 0
    end = 0
    for index, character in enumerate(value):
        width = 2 if ord(character) > 0xFFFF else 1
        if used + width > maximum_units:
            break
        used += width
        end = index + 1
    return value[:end]


def _utf16_units(value: str) -> int:
    return len(value.encode("utf-16-le", errors="surrogatepass")) // 2


def test_complete_document_has_title_identity_and_proven_full_text() -> None:
    scenario = Scenario("short document", title="Notes")

    result = _capture_document(
        scenario,
        ContextConfig(full_document_max_chars=20, uia_call_timeout_ms=17),
    )

    assert result.focus is not None and result.focus.element_ref is not None
    assert result.document == DocumentContext(
        ref=DocumentRef("windows", result.focus.element_ref.opaque_id),
        title="Notes",
        full_text="short document",
        full_text_available=True,
    )
    assert result.text_obtained
    assert "document.full_text" not in result.approximate_fields
    assert scenario.text_caps[-1] == 21
    assert set(scenario.timeout_values) == {17}


@pytest.mark.parametrize(
    ("text", "maximum", "expected", "available"),
    [
        ("ab", 3, "ab", True),
        ("abc", 3, "abc", False),
        ("abcd", 3, "abc", False),
        ("A\U0001f600B", 3, "A\U0001f600", False),
        ("\U0001f600", 1, "", False),
        ("a\r\n", 3, "a\r\n", False),
        ("\ud800x", 1, "\ud800", False),
    ],
)
def test_document_uses_utf16_bounds_and_conservative_equality(
    text: str,
    maximum: int,
    expected: str,
    available: bool,
) -> None:
    scenario = Scenario(text)

    result = _capture_document(
        scenario,
        ContextConfig(full_document_max_chars=maximum),
    )

    assert result.document is not None
    assert result.document.full_text == expected
    assert result.document.full_text_available is available
    assert result.document.full_text_truncated is (not available)
    assert _utf16_units(expected) <= maximum
    assert ("document.full_text" in result.approximate_fields) is (not available)
    assert scenario.text_caps[-1] == maximum + 1


def test_unavailable_document_read_keeps_surrounding_text_fallback() -> None:
    scenario = Scenario(
        "abcdef",
        selection_start=3,
        selection_end=3,
        fail_document_range=True,
    )

    result = _capture_document(
        scenario,
        ContextConfig(
            selection_max_chars=4,
            surrounding_before_chars=2,
            surrounding_after_chars=2,
            full_document_max_chars=10,
        ),
        include_surrounding=True,
    )

    assert result.surrounding_text is not None
    assert result.surrounding_text.before == "bc"
    assert result.surrounding_text.after == "de"
    assert result.document is not None
    assert result.document.full_text is None
    assert not result.document.full_text_available
    assert "document.full_text" in result.unavailable_fields
    assert result.text_obtained


def test_deadline_expiry_after_document_read_clears_completeness() -> None:
    scenario = Scenario("short", expire_on_document_text=True)

    result = _capture_document(
        scenario,
        ContextConfig(full_document_max_chars=20),
    )

    assert result.document is not None
    assert result.document.full_text == "short"
    assert not result.document.full_text_available
    assert result.document.full_text_truncated
    assert "document.full_text" in result.approximate_fields
    assert any(
        error
        == "uia_optional_budget_exhausted_after_provider_call: document.full_text"
        for error in result.errors
    )


# Observe-only: password state never suppresses the document read
# (see AGENTS.md core design decision).
@pytest.mark.parametrize("classification", [True, 2])
def test_password_or_indeterminate_focus_still_reads_document(
    classification: object,
) -> None:
    scenario = Scenario("secret", is_password=classification)

    result = _capture_document(scenario, ContextConfig())

    assert result.document is not None
    assert result.document.full_text == "secret"
    assert result.text_obtained
    assert scenario.pattern_calls != []
    assert "document" not in result.unavailable_fields


def test_document_metadata_degrades_when_generic_identity_and_title_are_absent() -> None:
    scenario = Scenario("text", title="", runtime_id=None)

    result = _capture_document(
        scenario,
        ContextConfig(full_document_max_chars=10),
    )

    assert result.document is not None
    assert result.document.ref is None
    assert result.document.title is None
    assert result.document.full_text_available
    assert "document.ref" in result.unavailable_fields
    assert "document.title" in result.unavailable_fields
