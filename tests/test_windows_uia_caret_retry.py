# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import pytest

from voice_muffin.context.capture_progress import capture_progress_scope
from voice_muffin.context.model import WindowRef
from voice_muffin.core.config import ContextConfig
from voice_muffin.platform.base import WindowRefComparison
from voice_muffin.platform.windows.uia import ComtypesDefinitions, ComtypesUiaCapture
from voice_muffin.platform.windows.window_catalog import make_window_ref, parse_window_ref


class ValueInterface:
    _iid_ = "value-interface"


class TextInterface:
    _iid_ = "text-interface"


_VALUE_PATTERN_POINTER = 0x5001
_TEXT_PATTERN_POINTER = 0x5002

_PREFIX = "old conversation\n"
_COMPOSER = "what's going on"
_SUFFIX = "\nunrelated toolbar"


@dataclass
class Scenario:
    text: str
    selection_start: int
    selection_end: int
    document_start: int = 0
    document_end: int | None = None
    extra_ranges: tuple[tuple[int, int], ...] = ()
    document_range_available: bool = True
    heal_on_refocus: Callable[[Scenario], None] | None = None
    refocus_runtime_id: tuple[int, ...] | None = None
    events: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.provider_calls: list[str] = []
        self.pattern_calls: list[int] = []
        self.text_caps: list[int] = []
        self.timeout_values: list[int] = []
        self.focused_calls = 0
        self.selection_calls = 0
        self.live_ranges = 0
        self.live_ranges_at_refocus: int | None = None
        self.live_ranges_before_selection: int | None = None
        self.automation = FakeAutomation(self)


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
        scenario = self.scenario
        scenario.focused_calls += 1
        scenario.provider_calls.append("focused")
        scenario.events.append(f"focused:{scenario.focused_calls}")
        runtime_id: tuple[int, ...] = (42, 8)
        if scenario.focused_calls > 1:
            scenario.live_ranges_at_refocus = scenario.live_ranges
            if scenario.heal_on_refocus is not None:
                scenario.heal_on_refocus(scenario)
            if scenario.refocus_runtime_id is not None:
                runtime_id = scenario.refocus_runtime_id
        return FakeElement(scenario, runtime_id)


class FakeElement:
    CurrentControlType = 50004
    CurrentName = "Editor"
    CurrentNativeWindowHandle = 10
    CurrentProcessId = 20
    CurrentIsPassword = False

    def __init__(self, scenario: Scenario, runtime_id: tuple[int, ...]) -> None:
        self.scenario = scenario
        self.runtime_id = runtime_id

    def GetRuntimeId(self) -> tuple[int, ...]:
        return self.runtime_id

    def GetCurrentPatternAs(self, pattern_id: int, interface_id: object) -> int | None:
        del interface_id
        self.scenario.pattern_calls.append(pattern_id)
        if pattern_id == 1:
            return _VALUE_PATTERN_POINTER
        if pattern_id == 2:
            return _TEXT_PATTERN_POINTER
        return None


class FakeValuePattern:
    CurrentIsReadOnly = False


class FakeTextPattern:
    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario

    @property
    def DocumentRange(self) -> FakeTextRange | None:
        if not self.scenario.document_range_available:
            return None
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
        self.scenario.selection_calls += 1
        if self.scenario.selection_calls == 1:
            # Ranges alive before the text capture belong to the focus-scalar
            # phase (e.g. the editable read) and legitimately survive a retry.
            self.scenario.live_ranges_before_selection = self.scenario.live_ranges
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
        scenario.live_ranges += 1

    def __del__(self) -> None:
        self.scenario.live_ranges -= 1
        self.scenario.events.append("release:range")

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
        return self.scenario.text[self.start : self.end]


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
    *,
    monotonic: Callable[[], float] = lambda: 0.0,
    sleep_calls: list[float] | None = None,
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
    recorded = sleep_calls if sleep_calls is not None else []
    return (
        ComtypesUiaCapture(
            config,
            definitions,
            ole32,
            FakeOwnerResolver(),
            monotonic=monotonic,
            pattern_wrapper=wrap_pattern,
            sleep=recorded.append,
        ),
        ole32,
    )


def _capture_rich(
    scenario: Scenario,
    config: ContextConfig,
    *,
    monotonic: Callable[[], float] = lambda: 0.0,
    sleep_calls: list[float] | None = None,
    deadline: float = 1.0,
):  # type: ignore[no-untyped-def]
    capture, ole32 = _make_capture(
        scenario,
        config,
        monotonic=monotonic,
        sleep_calls=sleep_calls,
    )
    result = capture.capture_rich(
        deadline,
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


def _mismatch_scenario(
    *,
    heal_on_refocus: Callable[[Scenario], None] | None = None,
    refocus_runtime_id: tuple[int, ...] | None = None,
) -> Scenario:
    # Caret at the end of an ancestor-scoped stream whose tail ("unrelated
    # toolbar") does not match the focused composer -> boundary_text_mismatch.
    text = _PREFIX + _COMPOSER + _SUFFIX
    return Scenario(
        text,
        len(text),
        len(text),
        document_start=len(_PREFIX),
        document_end=len(_PREFIX) + len(_COMPOSER),
        heal_on_refocus=heal_on_refocus,
        refocus_runtime_id=refocus_runtime_id,
    )


def _heal_selection_to_document_end(scenario: Scenario) -> None:
    scenario.selection_start = len(_PREFIX) + len(_COMPOSER)
    scenario.selection_end = len(_PREFIX) + len(_COMPOSER)


def _config() -> ContextConfig:
    return ContextConfig(
        surrounding_before_chars=40,
        surrounding_after_chars=40,
    )


def test_retry_repairs_boundary_mismatch_with_fresh_provider_view() -> None:
    scenario = _mismatch_scenario(heal_on_refocus=_heal_selection_to_document_end)
    sleep_calls: list[float] = []

    result, ole32 = _capture_rich(scenario, _config(), sleep_calls=sleep_calls)

    assert result.caret.retry_disposition == "repaired"
    assert result.caret.retry_skip_reason == ""
    assert result.caret.retry_yield_applied_ms == 0
    assert result.caret.source == "legacy_selection"
    assert result.caret.contained is True
    assert result.caret.repair == "none"
    assert scenario.focused_calls == 2
    assert sleep_calls == []
    assert result.surrounding_text is not None
    assert result.surrounding_text.before.endswith(_COMPOSER)
    assert "surrounding_text.before" not in result.unavailable_fields
    assert "surrounding_text.after" not in result.unavailable_fields
    # Attempt 1's refusal string is retained as history.
    assert any(
        error.startswith("surrounding_text.document_range_failed:")
        for error in result.errors
    )
    assert ole32.initialize_calls == ole32.uninitialize_calls == 1


def test_retry_still_mismatched_appends_after_retry_evidence() -> None:
    scenario = _mismatch_scenario()

    result, _ = _capture_rich(scenario, _config())

    assert result.caret.retry_disposition == "still_mismatched"
    assert result.caret.repair == "boundary_text_mismatch"
    assert result.caret.contained is False
    assert scenario.focused_calls == 2
    assert "surrounding_text.before" in result.unavailable_fields
    assert "surrounding_text.after" in result.unavailable_fields
    first_attempt = [
        error
        for error in result.errors
        if error.startswith("surrounding_text.document_range_failed:")
    ]
    after_retry = [
        error
        for error in result.errors
        if error.startswith("surrounding_text.document_range_failed_after_retry:")
    ]
    assert len(first_attempt) == 1
    assert len(after_retry) == 1
    # The after-retry refusal carries both bounded edges so the stream's lag
    # distance remains measurable without repeating complete host text.
    assert "expected_length=" in after_retry[0]
    assert "expected_preview_text=" in after_retry[0]
    assert "adjacent_length=" in after_retry[0]
    assert "adjacent_preview_text=" in after_retry[0]
    assert len(after_retry[0]) <= 512
    summary = next(
        error
        for error in result.errors
        if error.startswith("caret_retry_still_mismatched:")
    )
    assert "yield_ms=0" in summary
    assert "trigger=boundary_text_mismatch" in summary
    assert "retry_trigger=boundary_text_mismatch" in summary


def test_clean_capture_never_retries() -> None:
    text = _PREFIX + _COMPOSER
    scenario = Scenario(
        text,
        len(text),
        len(text),
        document_start=len(_PREFIX),
    )

    result, _ = _capture_rich(scenario, _config())

    assert scenario.focused_calls == 1
    assert result.caret.source == "legacy_selection"
    assert result.caret.contained is True
    assert result.caret.repair == "none"
    assert result.caret.retry_disposition == "not_attempted"
    assert result.caret.retry_skip_reason == "no_trigger"


@pytest.mark.parametrize(
    ("scenario_builder", "expected_repair", "expected_contained"),
    [
        pytest.param(
            lambda: Scenario(
                _PREFIX + _COMPOSER + _SUFFIX,
                len(_PREFIX + _COMPOSER + _SUFFIX),
                len(_PREFIX + _COMPOSER + _SUFFIX),
                document_start=len(_PREFIX),
                document_end=len(_PREFIX) + len(_COMPOSER),
                document_range_available=False,
            ),
            "unknown",
            None,
            id="missing_document_range",
        ),
    ],
)
def test_non_trigger_failures_do_not_retry(
    scenario_builder: Callable[[], Scenario],
    expected_repair: str,
    expected_contained: bool | None,
) -> None:
    scenario = scenario_builder()

    result, _ = _capture_rich(scenario, _config())

    assert scenario.focused_calls == 1
    assert result.caret.repair == expected_repair
    assert result.caret.contained is expected_contained
    assert result.caret.retry_disposition == "not_attempted"
    assert result.caret.retry_skip_reason == "no_trigger"


def test_truncated_repair_evidence_does_not_retry() -> None:
    # A document text that exceeds the configured bound refuses the repair for
    # a configuration reason; fresh objects would not change configured caps.
    scenario = _mismatch_scenario()

    result, _ = _capture_rich(
        scenario,
        ContextConfig(
            surrounding_before_chars=5,
            surrounding_after_chars=5,
        ),
    )

    assert scenario.focused_calls == 1
    assert result.caret.repair == "repair_failed"
    assert result.caret.contained is False
    assert result.caret.retry_disposition == "not_attempted"
    assert result.caret.retry_skip_reason == "no_trigger"


def test_retry_skipped_when_focus_identity_changes() -> None:
    scenario = _mismatch_scenario(refocus_runtime_id=(42, 9))

    result, _ = _capture_rich(scenario, _config())

    assert scenario.focused_calls == 2
    assert scenario.selection_calls == 1
    assert result.caret.retry_disposition == "not_attempted"
    assert result.caret.retry_skip_reason == "identity_changed"
    assert result.caret.repair == "boundary_text_mismatch"
    assert "surrounding_text.before" in result.unavailable_fields


def test_nonzero_yield_losing_to_deadline_skips_and_flags() -> None:
    scenario = _mismatch_scenario(heal_on_refocus=_heal_selection_to_document_end)
    sleep_calls: list[float] = []

    # Optional deadline = 1.0s - 150ms = 850ms remaining; the yield needs
    # 800 + 150 = 950ms, so it loses to the deadline.
    result, _ = _capture_rich(
        scenario,
        ContextConfig(
            surrounding_before_chars=40,
            surrounding_after_chars=40,
            retry_yield_ms=800,
        ),
        sleep_calls=sleep_calls,
    )

    assert sleep_calls == []
    assert scenario.focused_calls == 1
    assert result.caret.retry_disposition == "not_attempted"
    assert result.caret.retry_skip_reason == "deadline_insufficient"
    assert any(
        error.startswith("caret_retry_yield_skipped_by_deadline:")
        for error in result.errors
    )


def test_yield_applied_when_budget_allows() -> None:
    scenario = _mismatch_scenario(heal_on_refocus=_heal_selection_to_document_end)
    sleep_calls: list[float] = []

    result, _ = _capture_rich(
        scenario,
        ContextConfig(
            surrounding_before_chars=40,
            surrounding_after_chars=40,
            retry_yield_ms=5,
        ),
        sleep_calls=sleep_calls,
    )

    assert sleep_calls == [0.005]
    assert result.caret.retry_disposition == "repaired"
    assert result.caret.retry_yield_applied_ms == 5


def test_retry_never_loops_on_persistent_mismatch() -> None:
    scenario = _mismatch_scenario()

    stages: list[str] = []
    with capture_progress_scope(stages.append):
        result, _ = _capture_rich(scenario, _config())

    assert result.caret.retry_disposition == "still_mismatched"
    assert scenario.focused_calls == 2
    assert scenario.selection_calls == 2
    assert stages.count("uia.provider.caret_retry.get_focused_element") == 1


def test_retry_releases_attempt_one_ranges_before_reacquisition() -> None:
    scenario = _mismatch_scenario(heal_on_refocus=_heal_selection_to_document_end)

    _, ole32 = _capture_rich(scenario, _config())

    # All of attempt 1's text-capture ranges were released before the fresh
    # acquisition; only focus-phase ranges from before the mark stay alive.
    assert scenario.live_ranges_before_selection is not None
    assert scenario.live_ranges_at_refocus == scenario.live_ranges_before_selection
    assert ole32.initialize_calls == ole32.uninitialize_calls == 1


def test_capture_focus_path_never_retries() -> None:
    scenario = _mismatch_scenario()
    capture, _ = _make_capture(scenario, _config())

    result = capture.capture_focus(
        1.0,
        make_window_ref(10, 20, 30),
        _compare_windows,
    )

    assert result.obtained
    assert scenario.focused_calls == 1
    assert result.caret.source == "none"
    assert result.caret.retry_disposition == "not_attempted"
    assert result.caret.retry_skip_reason == ""
