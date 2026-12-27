# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Literal

import pytest

from voice_muffin.context.capture_progress import capture_progress_scope
from voice_muffin.context.model import SelectionContext, SurroundingTextContext, WindowRef
from voice_muffin.core.config import ContextConfig
from voice_muffin.platform.base import WindowRefComparison
from voice_muffin.platform.windows.uia import (
    _MAX_UIA_TEXT_REQUEST,
    ComtypesDefinitions,
    ComtypesUiaCapture,
)
from voice_muffin.platform.windows.window_catalog import make_window_ref, parse_window_ref


class ValueInterface:
    _iid_ = "value-interface"


class TextInterface:
    _iid_ = "text-interface"


_VALUE_PATTERN_POINTER = 0x2001
_TEXT_PATTERN_POINTER = 0x2002


@dataclass
class Scenario:
    text: str
    selection_start: int
    selection_end: int
    extra_ranges: tuple[tuple[int, int], ...] = ()
    is_password: object = False
    text_pattern_available: bool = True
    document_start: int = 0
    document_end: int | None = None

    def __post_init__(self) -> None:
        self.provider_calls: list[str] = []
        self.pattern_calls: list[int] = []
        self.text_caps: list[int] = []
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
        self.scenario.provider_calls.append("focused")
        return self.scenario.element


class FakeElement:
    CurrentControlType = 50004
    CurrentName = "Editor"
    CurrentNativeWindowHandle = 10
    CurrentProcessId = 20

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario

    @property
    def CurrentIsPassword(self) -> object:
        self.scenario.provider_calls.append("is_password")
        return self.scenario.is_password

    def GetRuntimeId(self) -> tuple[int, ...]:
        self.scenario.provider_calls.append("runtime_id")
        return (42, 8)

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
    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario

    @property
    def DocumentRange(self) -> FakeTextRange:
        return FakeTextRange(
            self.scenario,
            self.scenario.document_start,
            (
                len(self.scenario.text)
                if self.scenario.document_end is None
                else self.scenario.document_end
            ),
        )

    def GetSelection(self) -> FakeTextRangeArray:
        ranges = [
            FakeTextRange(
                self.scenario,
                self.scenario.selection_start,
                self.scenario.selection_end,
            ),
            *(
                FakeTextRange(self.scenario, start, end)
                for start, end in self.scenario.extra_ranges
            ),
        ]
        return FakeTextRangeArray(tuple(ranges))


class FakeTextRangeArray:
    def __init__(self, ranges: tuple[FakeTextRange, ...]) -> None:
        self.ranges = ranges

    @property
    def Length(self) -> int:
        return len(self.ranges)

    def GetElement(self, index: int) -> FakeTextRange:
        return self.ranges[index]


class FakeTextRange:
    def __init__(self, scenario: Scenario, start: int, end: int) -> None:
        self.scenario = scenario
        self.start = start
        self.end = end

    def Clone(self) -> FakeTextRange:
        self.scenario.provider_calls.append("clone")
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
        value = self.scenario.text[self.start : self.end]
        return _utf16_prefix(value, maximum)


class FakeOle32:
    def __init__(self) -> None:
        self.initialize_calls = 0
        self.uninitialize_calls = 0

    def co_initialize_mta(self) -> int:
        self.initialize_calls += 1
        return 0

    def co_uninitialize(self) -> None:
        self.uninitialize_calls += 1


class FakeOwnerResolver:
    def top_level_owner(self, hwnd: int, pid: int) -> tuple[int, int, int] | None:
        return (hwnd, pid, 0)


def _make_capture(
    scenario: Scenario,
    config: ContextConfig,
) -> tuple[ComtypesUiaCapture, FakeOle32]:
    def wrap_pattern(raw_pointer: object, interface: type[Any]) -> object:
        if raw_pointer == _VALUE_PATTERN_POINTER and interface is ValueInterface:
            return FakeValuePattern()
        if raw_pointer == _TEXT_PATTERN_POINTER and interface is TextInterface:
            return FakeTextPattern(scenario)
        raise TypeError("unexpected fake pattern pointer")

    definitions = ComtypesDefinitions(
        create_automation=lambda: scenario.automation,
        iui_automation_value_pattern=ValueInterface,
        iui_automation_text_pattern=TextInterface,
        value_pattern_id=1,
        text_pattern_id=2,
    )
    ole32 = FakeOle32()
    return (
        ComtypesUiaCapture(
            config,
            definitions,
            ole32,
            FakeOwnerResolver(),
            monotonic=lambda: 0.0,
            pattern_wrapper=wrap_pattern,
        ),
        ole32,
    )


def _capture_rich(
    scenario: Scenario,
    config: ContextConfig,
):  # type: ignore[no-untyped-def]
    capture, ole32 = _make_capture(scenario, config)
    result = capture.capture_rich(
        1.0,
        make_window_ref(10, 20, 30),
        _compare_windows,
        include_selection=True,
        include_surrounding=True,
    )
    return result, ole32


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
    units = 0
    end = 0
    for index, character in enumerate(value):
        width = 2 if ord(character) > 0xFFFF else 1
        if units + width > maximum_units:
            break
        units += width
        end = index + 1
    return value[:end]


def test_complete_selection_receives_hash_and_collapsed_caret_gets_surrounding() -> None:
    scenario = Scenario("abcde", 2, 2)
    result, ole32 = _capture_rich(
        scenario,
        ContextConfig(
            selection_max_chars=8,
            surrounding_before_chars=4,
            surrounding_after_chars=4,
            uia_call_timeout_ms=17,
        ),
    )

    assert result.selection == SelectionContext(
        text="",
        text_hash=hashlib.sha256(b"").hexdigest(),
        is_collapsed=True,
    )
    assert result.surrounding_text == SurroundingTextContext(
        before="ab",
        selected="",
        after="cde",
    )
    assert result.selection_obtained and result.text_obtained
    assert set(scenario.timeout_values) == {17}
    assert ole32.initialize_calls == ole32.uninitialize_calls == 1


def test_non_default_limits_keep_nearest_surrounding_text_and_flag_truncation() -> None:
    scenario = Scenario("0123456789", 4, 6)
    result, _ = _capture_rich(
        scenario,
        ContextConfig(
            selection_max_chars=5,
            surrounding_before_chars=3,
            surrounding_after_chars=2,
        ),
    )

    assert result.selection is not None
    assert result.selection.text == "45"
    assert result.selection.text_hash == hashlib.sha256(b"45").hexdigest()
    assert not result.selection.text_truncated
    assert result.surrounding_text == SurroundingTextContext(
        before="123",
        selected="45",
        after="67",
        before_truncated=True,
        after_truncated=True,
    )
    # Selection and after-caret reads keep the over-read cap; the before-caret
    # read takes the whole Character-bounded range so its caret side survives.
    assert {6, 3}.issubset(scenario.text_caps)
    assert _MAX_UIA_TEXT_REQUEST in scenario.text_caps
    assert 4 not in scenario.text_caps
    assert "surrounding_text.before" in result.approximate_fields
    assert "surrounding_text.after" in result.approximate_fields


def test_before_text_keeps_the_caret_side_when_graphemes_exceed_the_unit_cap() -> None:
    # Five Character units before the caret hold six UTF-16 units; the
    # caret-side "f" must survive, not the distant emoji.
    scenario = Scenario("ab😀cdef", 7, 7)

    result, _ = _capture_rich(
        scenario,
        ContextConfig(
            surrounding_before_chars=5,
            surrounding_after_chars=5,
        ),
    )

    assert result.surrounding_text is not None
    assert result.surrounding_text.before == "cdef"
    assert result.surrounding_text.before_truncated is True
    assert result.surrounding_text.before_edge == "contiguous"
    assert result.surrounding_text.after == ""
    assert result.surrounding_text.after_edge == "document_edge"
    assert "surrounding_text.before" not in result.unavailable_fields
    assert "surrounding_text.before" in result.approximate_fields


def test_empty_focused_document_does_not_leak_ancestor_text_to_the_left() -> None:
    prefix = "old conversation\n"
    composer = "\nDo anything"
    scenario = Scenario(
        prefix + composer + "\ntoolbar",
        len(prefix),
        len(prefix),
        document_start=len(prefix),
        document_end=len(prefix) + len(composer),
    )

    result, _ = _capture_rich(
        scenario,
        ContextConfig(
            surrounding_before_chars=40,
            surrounding_after_chars=40,
        ),
    )

    assert result.surrounding_text is not None
    assert result.surrounding_text.before == ""
    assert result.surrounding_text.before_edge == "document_edge"
    assert result.surrounding_text.after == composer
    assert result.surrounding_text.after_edge == "contiguous"


def test_surrounding_text_is_clamped_to_the_focused_document() -> None:
    prefix = "old conversation\n"
    composer = "alpha"
    scenario = Scenario(
        prefix + composer + "\ntoolbar",
        len(prefix) + 2,
        len(prefix) + 2,
        document_start=len(prefix),
        document_end=len(prefix) + len(composer),
    )

    result, _ = _capture_rich(
        scenario,
        ContextConfig(
            surrounding_before_chars=40,
            surrounding_after_chars=40,
        ),
    )

    assert result.surrounding_text is not None
    assert result.surrounding_text.before == "al"
    assert result.surrounding_text.before_edge == "contiguous"
    assert result.surrounding_text.after == "pha"
    assert result.surrounding_text.after_edge == "contiguous"


def test_collapsed_caret_after_focused_document_is_repaired_to_its_end() -> None:
    prefix = "old conversation\n"
    composer = "what's going on"
    scenario = Scenario(
        prefix + composer + "\ntoolbar",
        len(prefix) + len(composer) + 1,
        len(prefix) + len(composer) + 1,
        document_start=len(prefix),
        document_end=len(prefix) + len(composer),
    )

    stages: list[str] = []
    with capture_progress_scope(stages.append):
        result, _ = _capture_rich(
            scenario,
            ContextConfig(
                surrounding_before_chars=40,
                surrounding_after_chars=40,
            ),
        )

    assert result.surrounding_text is not None
    assert result.surrounding_text.before == composer
    assert result.surrounding_text.before_edge == "contiguous"
    assert result.surrounding_text.after == ""
    assert result.surrounding_text.after_edge == "document_edge"
    assert "uia.provider.surrounding_text.after.clone" not in stages
    assert "uia.provider.surrounding_text.after.collapse" not in stages
    assert "surrounding_text.before" not in result.unavailable_fields
    assert "surrounding_text.after" not in result.unavailable_fields
    repair_detail = next(
        error
        for error in result.errors
        if error.startswith(
            "surrounding_text.selection_clamped_to_document_boundary:"
        )
    )
    assert "range_count=1" in repair_detail
    assert "is_collapsed=True" in repair_detail
    assert "start_comparison=16" in repair_detail
    assert "end_comparison=1" in repair_detail
    assert "repair_kind=collapsed_caret" in repair_detail
    assert "reason=boundary_text_match" in repair_detail
    assert "document_length=15" in repair_detail
    assert "focused_length=15" in repair_detail
    assert "adjacent_length=" in repair_detail
    assert "normalized_adjacent_length=" in repair_detail
    assert "document_complete=True" in repair_detail
    assert "document_truncated=False" in repair_detail
    assert "adjacent_edge=contiguous" in repair_detail
    assert "document_text=" not in repair_detail
    assert "focused_text=" not in repair_detail
    assert "adjacent_text=" not in repair_detail
    assert "normalized_adjacent_text=" not in repair_detail
    assert "_preview_text=" not in repair_detail
    assert len(repair_detail) <= 512


def test_collapsed_caret_repair_survives_multi_unit_graphemes_before_the_caret() -> None:
    # Two emoji in the ancestor stream make the 20-unit window 22 UTF-16 units
    # long. Keeping the prefix used to drop the caret-side "n\n" and refuse
    # the repair with boundary_text_mismatch (Slack composer, 2026-11-16).
    prefix = "old conversation 😀😀\n"
    composer = "what's going on"
    scenario = Scenario(
        prefix + composer + "\ntoolbar",
        len(prefix) + len(composer) + 1,
        len(prefix) + len(composer) + 1,
        document_start=len(prefix),
        document_end=len(prefix) + len(composer),
    )

    result, _ = _capture_rich(
        scenario,
        ContextConfig(
            surrounding_before_chars=20,
            surrounding_after_chars=20,
        ),
    )

    assert result.surrounding_text is not None
    assert result.surrounding_text.before == composer
    assert result.surrounding_text.before_edge == "contiguous"
    assert result.surrounding_text.after == ""
    assert result.surrounding_text.after_edge == "document_edge"
    assert "surrounding_text.before" not in result.unavailable_fields
    assert not any(
        error.startswith("surrounding_text.document_range_failed")
        for error in result.errors
    )
    repair_detail = next(
        error
        for error in result.errors
        if error.startswith(
            "surrounding_text.selection_clamped_to_document_boundary:"
        )
    )
    assert "reason=boundary_text_match" in repair_detail
    assert "adjacent_truncated=True" in repair_detail


def test_boundary_match_diagnostic_does_not_repeat_host_text() -> None:
    prefix = "old conversation line\n" * 80
    composer = "what's going on"
    scenario = Scenario(
        prefix + composer + "\ntoolbar",
        len(prefix) + len(composer) + 1,
        len(prefix) + len(composer) + 1,
        document_start=len(prefix),
        document_end=len(prefix) + len(composer),
    )

    result, _ = _capture_rich(
        scenario,
        ContextConfig(
            surrounding_before_chars=2000,
            surrounding_after_chars=40,
        ),
    )

    repair_detail = next(
        error
        for error in result.errors
        if error.startswith(
            "surrounding_text.selection_clamped_to_document_boundary:"
        )
    )
    assert "reason=boundary_text_match" in repair_detail
    assert "document_length=15" in repair_detail
    assert "focused_length=15" in repair_detail
    assert "adjacent_length=" in repair_detail
    assert "normalized_adjacent_length=" in repair_detail
    assert prefix not in repair_detail
    assert composer not in repair_detail
    assert "document_text=" not in repair_detail
    assert "focused_text=" not in repair_detail
    assert "adjacent_text=" not in repair_detail
    assert "normalized_adjacent_text=" not in repair_detail
    assert "_preview_text=" not in repair_detail
    assert len(repair_detail) <= 512


def test_outside_caret_without_matching_boundary_text_stays_unavailable() -> None:
    prefix = "old conversation\n"
    composer = "what's going on"
    suffix = "\nunrelated toolbar"
    scenario = Scenario(
        prefix + composer + suffix,
        len(prefix) + len(composer) + len(suffix),
        len(prefix) + len(composer) + len(suffix),
        document_start=len(prefix),
        document_end=len(prefix) + len(composer),
    )

    result, _ = _capture_rich(
        scenario,
        ContextConfig(
            surrounding_before_chars=40,
            surrounding_after_chars=40,
        ),
    )

    assert result.surrounding_text is not None
    assert result.surrounding_text.before == ""
    assert result.surrounding_text.after == ""
    assert "surrounding_text.before" in result.unavailable_fields
    assert "surrounding_text.after" in result.unavailable_fields
    assert not any(
        error.startswith(
            "surrounding_text.selection_clamped_to_document_boundary"
        )
        for error in result.errors
    )
    failure_detail = next(
        error
        for error in result.errors
        if error.startswith("surrounding_text.document_range_failed:")
    )
    assert "range_count=1" in failure_detail
    assert "is_collapsed=True" in failure_detail
    assert "start_comparison=33" in failure_detail
    assert "end_comparison=18" in failure_detail
    assert "outside_start=False" in failure_detail
    assert "outside_end=True" in failure_detail
    assert "repair_kind=collapsed_caret" in failure_detail
    assert "reason=boundary_text_mismatch" in failure_detail
    assert "expected_length=15" in failure_detail
    assert "expected_omitted=0" in failure_detail
    assert "expected_preview=complete" in failure_detail
    assert "expected_preview_text=\"what's going on\"" in failure_detail
    assert "adjacent_preview=complete" in failure_detail
    assert "unrelated toolbar" in failure_detail
    assert len(failure_detail) <= 512


def test_boundary_mismatch_diagnostic_keeps_only_bounded_caret_side_text() -> None:
    prefix = "old conversation line\n" * 40
    composer = 'Hello"'
    suffix = "\nunrelated toolbar"
    scenario = Scenario(
        prefix + composer + suffix,
        len(prefix) + len(composer) + len(suffix),
        len(prefix) + len(composer) + len(suffix),
        document_start=len(prefix),
        document_end=len(prefix) + len(composer),
    )

    result, _ = _capture_rich(
        scenario,
        ContextConfig(
            surrounding_before_chars=512,
            surrounding_after_chars=40,
        ),
    )

    failure_detail = next(
        error
        for error in result.errors
        if error.startswith("surrounding_text.document_range_failed:")
    )
    assert "reason=boundary_text_mismatch" in failure_detail
    assert "expected_preview_text='Hello\"'" in failure_detail
    assert "adjacent_length=512" in failure_detail
    assert "adjacent_preview=suffix" in failure_detail
    assert "adjacent_omitted=" in failure_detail
    assert "unrelated toolbar" in failure_detail
    assert " adjacent_text=" not in failure_detail
    assert prefix not in failure_detail
    assert len(failure_detail) <= 512


def test_selection_across_focused_document_boundaries_is_repaired() -> None:
    composer = "what's going on"
    text = f"\n{composer}\n"
    scenario = Scenario(
        text,
        0,
        len(text),
        document_start=1,
        document_end=1 + len(composer),
    )

    result, _ = _capture_rich(
        scenario,
        ContextConfig(
            selection_max_chars=40,
            surrounding_before_chars=40,
            surrounding_after_chars=40,
        ),
    )

    assert result.surrounding_text is not None
    assert result.surrounding_text.selected == text
    assert result.surrounding_text.before == ""
    assert result.surrounding_text.before_edge == "document_edge"
    assert result.surrounding_text.after == ""
    assert result.surrounding_text.after_edge == "document_edge"
    assert "surrounding_text.before" not in result.unavailable_fields
    assert "surrounding_text.after" not in result.unavailable_fields
    repair_detail = next(
        error
        for error in result.errors
        if error.startswith(
            "surrounding_text.selection_clamped_to_document_boundary:"
        )
    )
    assert "is_collapsed=False" in repair_detail
    assert "repair_kind=selected_range" in repair_detail
    assert "reason=selected_text_match" in repair_detail
    assert "selected_length=17" in repair_detail
    assert "expected_length=15" in repair_detail
    assert "repaired_length=15" in repair_detail
    assert "selected_complete=True" in repair_detail
    assert "repaired_complete=True" in repair_detail
    assert "_preview_text=" not in repair_detail
    assert "what's going on" not in repair_detail
    assert len(repair_detail) <= 512


def test_selection_after_period_with_outside_end_keeps_left_context() -> None:
    composer = "Sentence. replace me"
    prefix = "old conversation\n"
    document_start = len(prefix)
    selected_start = document_start + len("Sentence. ")
    document_end = document_start + len(composer)
    scenario = Scenario(
        f"{prefix}{composer}\ntoolbar",
        selected_start,
        document_end + 1,
        document_start=document_start,
        document_end=document_end,
    )

    result, _ = _capture_rich(
        scenario,
        ContextConfig(
            selection_max_chars=40,
            surrounding_before_chars=40,
            surrounding_after_chars=40,
        ),
    )

    assert result.surrounding_text is not None
    assert result.surrounding_text.selected == "replace me\n"
    assert result.surrounding_text.before == "Sentence. "
    assert result.surrounding_text.before_edge == "contiguous"
    assert result.surrounding_text.after == ""
    assert result.surrounding_text.after_edge == "document_edge"
    assert "surrounding_text.before" not in result.unavailable_fields
    assert "surrounding_text.after" not in result.unavailable_fields


def test_outside_selection_with_mismatching_text_stays_unavailable() -> None:
    prefix = "old conversation\n"
    composer = "replace me"
    suffix = "\nunrelated toolbar"
    document_start = len(prefix)
    document_end = document_start + len(composer)
    scenario = Scenario(
        prefix + composer + suffix,
        document_start,
        len(prefix) + len(composer) + len(suffix),
        document_start=document_start,
        document_end=document_end,
    )

    result, _ = _capture_rich(
        scenario,
        ContextConfig(
            selection_max_chars=40,
            surrounding_before_chars=40,
            surrounding_after_chars=40,
        ),
    )

    assert result.surrounding_text is not None
    assert result.surrounding_text.before == ""
    assert result.surrounding_text.after == ""
    assert "surrounding_text.before" in result.unavailable_fields
    assert "surrounding_text.after" in result.unavailable_fields
    assert not any(
        error.startswith(
            "surrounding_text.selection_clamped_to_document_boundary"
        )
        for error in result.errors
    )
    failure_detail = next(
        error
        for error in result.errors
        if error.startswith("surrounding_text.document_range_failed:")
    )
    assert "is_collapsed=False" in failure_detail
    assert "start_comparison=0" in failure_detail
    assert "end_comparison=18" in failure_detail
    assert "repair_kind=selected_range" in failure_detail
    assert "reason=repaired_text_mismatch" in failure_detail
    assert "selected_length=28" in failure_detail
    assert "repaired_length=10" in failure_detail
    assert "first_mismatch_index=10" in failure_detail
    assert "expected_preview_text='replace me\\nunrelated toolbar'" in failure_detail
    assert "repaired_preview_text='replace me'" in failure_detail
    assert len(failure_detail) <= 512


def test_truncated_outside_selection_diagnostic_is_compact_and_escaped() -> None:
    selected = ("line'\\\\\n" * 30) + "tail"
    text = f"<{selected}>"
    scenario = Scenario(
        text,
        0,
        len(text),
        document_start=1,
        document_end=len(text) - 1,
    )

    result, _ = _capture_rich(
        scenario,
        ContextConfig(
            selection_max_chars=32,
            surrounding_before_chars=16,
            surrounding_after_chars=16,
        ),
    )

    failure_detail = next(
        error
        for error in result.errors
        if error.startswith("surrounding_text.document_range_failed:")
    )
    assert failure_detail.startswith(
        "surrounding_text.document_range_failed: "
        "repair_kind=not_attempted reason=selected_text_truncated"
    )
    assert "selected_text_length=" in failure_detail
    assert "selected_text_omitted=" in failure_detail
    assert "selected_text_preview=complete" in failure_detail
    assert "selected_text_preview_text=" in failure_detail
    assert len(failure_detail) <= 512


def test_truncated_document_repair_diagnostic_preserves_caret_side_metadata() -> None:
    document = "d" * 80
    scenario = Scenario(
        f"{document}\ntoolbar",
        len(document) + 1,
        len(document) + 1,
        document_start=0,
        document_end=len(document),
    )

    result, _ = _capture_rich(
        scenario,
        ContextConfig(
            surrounding_before_chars=16,
            surrounding_after_chars=16,
        ),
    )

    failure_detail = next(
        error
        for error in result.errors
        if error.startswith("surrounding_text.document_range_failed:")
    )
    assert failure_detail.startswith(
        "surrounding_text.document_range_failed: "
        "repair_kind=collapsed_caret reason=document_text_truncated"
    )
    assert "document_text_preview=complete" in failure_detail
    assert "document_text_length=16" in failure_detail
    assert "returned_uia_units=17" in failure_detail
    assert len(failure_detail) <= 512


def test_multiple_ranges_not_attempted_diagnostic_retains_bounded_preview() -> None:
    scenario = Scenario(
        "\nabcdef\n",
        0,
        8,
        extra_ranges=((2, 3),),
        document_start=1,
        document_end=7,
    )

    result, _ = _capture_rich(
        scenario,
        ContextConfig(
            selection_max_chars=16,
            surrounding_before_chars=16,
            surrounding_after_chars=16,
        ),
    )

    failure_detail = next(
        error
        for error in result.errors
        if error.startswith("surrounding_text.document_range_failed:")
    )
    assert failure_detail.startswith(
        "surrounding_text.document_range_failed: "
        "repair_kind=not_attempted reason=multiple_selection_ranges"
    )
    assert "selected_text_preview=complete" in failure_detail
    assert "selected_text_preview_text='\\nabcdef\\n'" in failure_detail
    assert len(failure_detail) <= 512


@pytest.mark.parametrize(
    ("text", "maximum", "expected"),
    [
        ("abc", 3, "abc"),
        ("\U0001f600", 2, "\U0001f600"),
        ("A\U0001f600B", 3, "A\U0001f600"),
        ("a\r\nb", 3, "a\r\n"),
        ("\ud800x", 1, "\ud800"),
    ],
)
def test_selection_equality_and_utf16_boundaries_are_incomplete(
    text: str,
    maximum: int,
    expected: str,
) -> None:
    scenario = Scenario(text, 0, len(text))
    result, _ = _capture_rich(
        scenario,
        ContextConfig(
            selection_max_chars=maximum,
            surrounding_before_chars=8,
            surrounding_after_chars=8,
        ),
    )

    assert result.selection is not None
    assert result.selection.text == expected
    assert result.selection.text_truncated
    assert result.selection.text_hash is None
    assert "selection.text" in result.approximate_fields


def test_multiple_selection_ranges_represent_first_and_clear_hash() -> None:
    scenario = Scenario("abcdef", 0, 2, extra_ranges=((4, 6),))
    result, _ = _capture_rich(scenario, ContextConfig(selection_max_chars=8))

    assert result.selection is not None
    assert result.selection.text == "ab"
    assert result.selection.text_hash is None
    assert "selection.ranges" in result.approximate_fields
    assert "surrounding_text.selection_range" in result.approximate_fields


def test_missing_text_pattern_preserves_focus_and_degrades_m8b_fields() -> None:
    scenario = Scenario("plain text", 0, 5, text_pattern_available=False)
    result, _ = _capture_rich(scenario, ContextConfig())

    assert result.obtained and result.focus is not None
    assert result.selection is None and result.surrounding_text is None
    assert not result.selection_obtained and not result.text_obtained
    assert "selection" in result.unavailable_fields
    assert "surrounding_text" in result.unavailable_fields
    assert "selection.text_pattern_unsupported: provider returned no pattern" in result.errors


# Observe-only regression for the Codex incident: a (possibly bogus)
# password classification must not suppress selection/surrounding capture
# (see AGENTS.md core design decision).
@pytest.mark.parametrize("classification", [True, 2])
def test_password_or_indeterminate_focus_still_reads_m8b_patterns(
    classification: object,
) -> None:
    scenario = Scenario("secret", 0, 6, is_password=classification)
    result, _ = _capture_rich(scenario, ContextConfig())

    assert result.obtained
    assert result.selection_obtained
    assert result.text_obtained
    assert result.selection is not None
    assert result.selection.text == "secret"
    assert result.surrounding_text is not None
    assert scenario.pattern_calls != []
    assert "selection" not in result.unavailable_fields
    assert "surrounding_text" not in result.unavailable_fields
    assert not result.dependent_groups_blocked
