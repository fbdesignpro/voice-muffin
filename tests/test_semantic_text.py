# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from typing import Any

import pytest

from voice_muffin.commands.model import ResolvedTextTarget, TextTargetSignature
from voice_muffin.commands.slots import normalize_text_with_indices
from voice_muffin.context.model import ElementRef, WindowRef
from voice_muffin.core.config import ContextConfig
from voice_muffin.platform.base import (
    EffectEvidence,
    SemanticDisposition,
    SemanticEffectBoundary,
    WindowRefComparison,
)
from voice_muffin.platform.windows.semantic_text import (
    ComtypesSemanticText,
    SemanticCaretRequest,
    SemanticSelectionRequest,
)
from voice_muffin.platform.windows.uia import ComtypesDefinitions, encode_element_ref
from voice_muffin.platform.windows.window_catalog import make_window_ref, parse_window_ref


class ValueInterface:
    _iid_ = "value-interface"


class TextInterface:
    _iid_ = "text-interface"


_TEXT_PATTERN_POINTER = 0x4002
_WINDOW = make_window_ref(10, 20, 30)
_RUNTIME_ID = (42, 9)


@dataclass
class _Scenario:
    text: str
    is_password: object = False
    owner_available: bool = True
    text_pattern_available: bool = True
    supported_selection: object = 1
    supported_selection_error: BaseException | None = None
    initial_runtime_id: object = _RUNTIME_ID
    final_runtime_id: object = _RUNTIME_ID
    movement_drift: bool = False
    raise_after_select: bool = False
    canonicalize_clone_crlf: bool = False
    collapse_drift: bool = False

    def __post_init__(self) -> None:
        self.pattern_calls = 0
        self.password_reads = 0
        self.document_reads = 0
        self.range_clones = 0
        self.focus_calls = 0
        self.selected: tuple[int, int] | None = None
        self.text_caps: list[int] = []
        self.timeouts: list[int] = []
        self.automation_creations = 0
        self.endpoint_range_moves: list[tuple[int, int]] = []
        self.range_events: list[str] = []
        self.automation = _Automation(self)


class _Automation:
    def __init__(self, scenario: _Scenario) -> None:
        self.scenario = scenario

    @property
    def ConnectionTimeout(self) -> int:
        return 0

    @ConnectionTimeout.setter
    def ConnectionTimeout(self, value: int) -> None:
        self.scenario.timeouts.append(value)

    @property
    def TransactionTimeout(self) -> int:
        return 0

    @TransactionTimeout.setter
    def TransactionTimeout(self, value: int) -> None:
        self.scenario.timeouts.append(value)

    def GetFocusedElement(self) -> _Element:
        self.scenario.focus_calls += 1
        runtime_id = (
            self.scenario.initial_runtime_id
            if self.scenario.focus_calls == 1
            else self.scenario.final_runtime_id
        )
        return _Element(self.scenario, runtime_id)


class _Element:
    def __init__(self, scenario: _Scenario, runtime_id: object) -> None:
        self.scenario = scenario
        self.runtime_id = runtime_id

    @property
    def CurrentNativeWindowHandle(self) -> int:
        return 10 if self.scenario.owner_available else 0

    @property
    def CurrentProcessId(self) -> int:
        return 20 if self.scenario.owner_available else 0

    @property
    def CurrentIsPassword(self) -> object:
        self.scenario.password_reads += 1
        return self.scenario.is_password

    def GetRuntimeId(self) -> object:
        return self.runtime_id

    def GetCurrentPatternAs(self, pattern_id: int, interface_id: object) -> int | None:
        del pattern_id, interface_id
        self.scenario.pattern_calls += 1
        if self.scenario.text_pattern_available:
            return _TEXT_PATTERN_POINTER
        return None


class _TextPattern:
    def __init__(self, scenario: _Scenario) -> None:
        self.scenario = scenario

    @property
    def SupportedTextSelection(self) -> object:
        if self.scenario.supported_selection_error is not None:
            raise self.scenario.supported_selection_error
        return self.scenario.supported_selection

    @property
    def DocumentRange(self) -> _TextRange:
        return _TextRange(self.scenario, 0, len(self.scenario.text), document=True)


class _TextRange:
    def __init__(
        self,
        scenario: _Scenario,
        start: int,
        end: int,
        *,
        document: bool = False,
    ) -> None:
        self.scenario = scenario
        self.start = start
        self.end = end
        self.document = document

    def Clone(self) -> _TextRange:
        self.scenario.range_clones += 1
        return _TextRange(self.scenario, self.start, self.end)

    def MoveEndpointByUnit(self, endpoint: int, unit: int, count: int) -> int:
        assert unit == 0
        if endpoint == 0:
            original = self.start
            self.start = min(max(0, self.start + count), len(self.scenario.text))
            moved = self.start - original
        else:
            original = self.end
            self.end = min(max(0, self.end + count), len(self.scenario.text))
            moved = self.end - original
        if self.scenario.movement_drift and count:
            return moved - 1 if moved > 0 else moved + 1
        return moved

    def GetText(self, maximum: int) -> str:
        assert maximum >= 0
        self.scenario.text_caps.append(maximum)
        if self.document:
            self.scenario.document_reads += 1
        value = self.scenario.text[self.start : self.end]
        if not self.document and self.scenario.canonicalize_clone_crlf:
            value = value.replace("\r\n", "\n")
        return _utf16_prefix(value, maximum)

    def MoveEndpointByRange(
        self,
        endpoint: int,
        other: _TextRange,
        other_endpoint: int,
    ) -> None:
        target = other.start if other_endpoint == 0 else other.end
        self.scenario.endpoint_range_moves.append((endpoint, other_endpoint))
        self.scenario.range_events.append("move_endpoint_by_range")
        if endpoint == 0:
            self.start = target
            self.end = max(self.end, self.start)
        else:
            self.end = target
            self.start = min(self.start, self.end)
        if self.scenario.collapse_drift:
            self.start = min(len(self.scenario.text), self.start + 1)
            self.end = self.start

    def CompareEndpoints(
        self,
        endpoint: int,
        other: _TextRange,
        other_endpoint: int,
    ) -> int:
        self.scenario.range_events.append("compare")
        own_value = self.start if endpoint == 0 else self.end
        other_value = other.start if other_endpoint == 0 else other.end
        return own_value - other_value

    def Select(self) -> None:
        self.scenario.range_events.append("select")
        self.scenario.selected = (self.start, self.end)
        if self.scenario.raise_after_select:
            raise OSError("provider raised after changing selection")


class _Ole32:
    def __init__(self) -> None:
        self.initialize_calls = 0
        self.uninitialize_calls = 0

    def co_initialize_mta(self) -> int:
        self.initialize_calls += 1
        return 0

    def co_uninitialize(self) -> None:
        self.uninitialize_calls += 1


class _OwnerResolver:
    def top_level_owner(self, hwnd: int, pid: int) -> tuple[int, int, int] | None:
        return hwnd, pid, 0


class _TrackedPointer:
    def __init__(self, name: str, events: list[str]) -> None:
        self.name = name
        self.events = events

    def Release(self) -> None:
        raise AssertionError("manual COM Release must not be used")

    def __del__(self) -> None:
        self.events.append(f"release:{self.name}")


class _TrackedAutomation(_TrackedPointer):
    def __init__(self, events: list[str]) -> None:
        super().__init__("automation", events)

    @property
    def ConnectionTimeout(self) -> int:
        return 0

    @ConnectionTimeout.setter
    def ConnectionTimeout(self, value: int) -> None:
        del value

    @property
    def TransactionTimeout(self) -> int:
        return 0

    @TransactionTimeout.setter
    def TransactionTimeout(self, value: int) -> None:
        del value

    def GetFocusedElement(self) -> _TrackedElement:
        return _TrackedElement(self.events)


class _TrackedElement(_TrackedPointer):
    CurrentNativeWindowHandle = 10
    CurrentProcessId = 20
    CurrentIsPassword = True

    def __init__(self, events: list[str]) -> None:
        super().__init__("focused", events)

    def GetRuntimeId(self) -> tuple[int, ...]:
        return _RUNTIME_ID

    # Observe-only capture proceeds past the password flag; return no
    # pattern so the flow ends without creating tracked wrappers.
    def GetCurrentPatternAs(self, pattern_id: int, interface_id: object) -> None:
        del pattern_id, interface_id


class _TrackedOle32:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def co_initialize_mta(self) -> int:
        self.events.append("initialize")
        return 0

    def co_uninitialize(self) -> None:
        self.events.append("uninitialize")


@pytest.mark.parametrize("phonetic", [False, True])
def test_unique_live_signature_relocates_and_selects_exact_range(phonetic: bool) -> None:
    captured = "alpha target omega"
    live = "prefix ALPHA   TARGET \t OMEGA suffix"
    target = _target(captured, "target", context_chars=20)
    if phonetic:
        target = replace(target, match_strategy="phonetic")
    scenario = _Scenario(live)

    result, boundaries, _ = _select(scenario, target)

    assert result.status == "success"
    assert result.executed_ops == result.total_ops == 1
    assert result.effect_evidence is EffectEvidence.PROVIDER_ACKNOWLEDGED
    assert result.semantic_disposition is SemanticDisposition.SELECTED
    assert result.semantic_effect_boundary is SemanticEffectBoundary.INVOKED
    assert boundaries == [True]
    assert scenario.selected is not None
    start, end = scenario.selected
    assert live[start:end] == "TARGET"
    assert scenario.range_clones == 2
    assert scenario.focus_calls == 2
    assert scenario.timeouts and min(scenario.timeouts) > 0


@pytest.mark.parametrize(
    ("edge", "expected_boundary", "expected_endpoint_move"),
    [("before", 5, (1, 0)), ("after", 11, (0, 1))],
)
def test_caret_collapses_verified_target_to_exact_requested_edge(
    edge: str,
    expected_boundary: int,
    expected_endpoint_move: tuple[int, int],
) -> None:
    text = "left target right"
    scenario = _Scenario(text)

    result, boundaries, _ = _move_caret(
        scenario,
        _target(text, "target"),
        edge,
    )

    assert result.status == "success"
    assert result.executed_ops == result.total_ops == 1
    assert result.effect_evidence is EffectEvidence.PROVIDER_ACKNOWLEDGED
    assert scenario.selected == (expected_boundary, expected_boundary)
    assert scenario.endpoint_range_moves == [expected_endpoint_move]
    assert scenario.range_clones == 3
    assert scenario.range_events[-1] == "select"
    assert scenario.range_events.count("compare") == 2
    assert boundaries == [True]


def test_caret_collapse_drift_fails_before_effect_boundary() -> None:
    scenario = _Scenario("left target right", collapse_drift=True)

    result, boundaries, _ = _move_caret(
        scenario,
        _target(scenario.text, "target"),
        "before",
    )

    assert result.status == "precondition_failed"
    assert result.details == "caret_collapse_mismatch"
    assert result.executed_ops == 0
    assert scenario.selected is None
    assert boundaries == []


def test_post_caret_select_provider_error_is_one_indeterminate_effect() -> None:
    scenario = _Scenario("left target right", raise_after_select=True)

    result, boundaries, _ = _move_caret(
        scenario,
        _target(scenario.text, "target"),
        "after",
    )

    assert result.status == "error"
    assert result.details.startswith("semantic_select_indeterminate")
    assert result.executed_ops == 1
    assert result.effect_evidence is EffectEvidence.INDETERMINATE
    assert result.semantic_effect_boundary is SemanticEffectBoundary.INVOKED
    assert scenario.selected == (11, 11)
    assert boundaries == [True]


def test_wrappers_drop_once_in_reverse_order_before_worker_uninitialize() -> None:
    events: list[str] = []
    service = ComtypesSemanticText(
        ContextConfig(),
        ComtypesDefinitions(
            lambda: _TrackedAutomation(events),
            ValueInterface,
            TextInterface,
            1,
            2,
        ),
        _TrackedOle32(events),
        _OwnerResolver(),
        monotonic=lambda: 0.0,
    )

    result = service.select(
        SemanticSelectionRequest(
            _target("left target right", "target"),
            _WINDOW,
            _compare_windows,
            lambda: _WINDOW,
        ),
        1.0,
        threading.Event(),
        lambda: None,
    )

    assert result.status == "unsupported"
    assert events == [
        "initialize",
        "release:focused",
        "release:automation",
        "uninitialize",
    ]


def test_surrounding_target_stops_before_any_provider_call() -> None:
    target = replace(
        _target("left target right", "target"),
        source="surrounding",
        source_segment="before",
    )
    scenario = _Scenario("left target right")

    result, boundaries, apartment = _select(scenario, target)

    assert result.status == "unsupported"
    assert result.details == "surrounding_target_unsupported"
    assert result.executed_ops == 0
    assert result.semantic_disposition is SemanticDisposition.SURROUNDING_TARGET
    assert result.semantic_effect_boundary is SemanticEffectBoundary.PROVEN_PRE_EFFECT
    assert scenario.automation_creations == 0
    assert boundaries == []
    assert apartment.initialize_calls == apartment.uninitialize_calls == 1


# Observe-only: password classification never gates the semantic text read,
# and the provider property is not even consulted
# (see AGENTS.md core design decision).
@pytest.mark.parametrize("password_value", [True, None, 7])
def test_password_true_or_indeterminate_still_selects(
    password_value: object,
) -> None:
    scenario = _Scenario("left target right", is_password=password_value)

    result, boundaries, _ = _select(
        scenario,
        _target(scenario.text, "target"),
    )

    assert result.status == "success"
    assert result.executed_ops == result.total_ops == 1
    assert result.semantic_disposition is SemanticDisposition.SELECTED
    assert scenario.selected is not None
    start, end = scenario.selected
    assert scenario.text[start:end] == "target"
    assert scenario.password_reads == 0
    assert boundaries == [True]


def test_missing_focused_owner_stops_before_pattern_reads() -> None:
    scenario = _Scenario("left target right", owner_available=False)

    result, boundaries, _ = _select(scenario, _target(scenario.text, "target"))

    assert result.status == "precondition_failed"
    assert result.details == "focus_owner_unavailable"
    assert scenario.pattern_calls == 0
    assert scenario.document_reads == 0
    assert boundaries == []


def test_missing_live_element_refs_use_stable_context_assumption() -> None:
    scenario = _Scenario(
        "left target right",
        initial_runtime_id=None,
        final_runtime_id=None,
    )

    result, boundaries, _ = _select(scenario, _target(scenario.text, "target"))

    assert result.status == "success"
    assert result.effect_evidence is EffectEvidence.PROVIDER_ACKNOWLEDGED
    assert boundaries == [True]


@pytest.mark.parametrize(
    ("available", "selection_support", "detail"),
    [
        (False, 1, "text_pattern_unavailable"),
        (True, 0, "text_selection_unsupported"),
    ],
)
def test_missing_pattern_or_selection_support_is_typed_unsupported(
    available: bool,
    selection_support: object,
    detail: str,
) -> None:
    scenario = _Scenario(
        "left target right",
        text_pattern_available=available,
        supported_selection=selection_support,
    )

    result, boundaries, _ = _select(scenario, _target(scenario.text, "target"))

    assert result.status == "unsupported"
    assert result.details == detail
    assert result.executed_ops == 0
    expected_disposition = (
        SemanticDisposition.TEXT_PATTERN_UNAVAILABLE
        if detail == "text_pattern_unavailable"
        else SemanticDisposition.TEXT_SELECTION_UNSUPPORTED
    )
    assert result.semantic_disposition is expected_disposition
    assert result.semantic_effect_boundary is SemanticEffectBoundary.PROVEN_PRE_EFFECT
    assert scenario.selected is None
    assert boundaries == []


def test_document_exactly_at_utf16_cap_is_rejected_before_range_clones() -> None:
    text = "a\U0001f600 target"
    scenario = _Scenario(text)
    cap = len(text.encode("utf-16-le")) // 2

    result, boundaries, _ = _select(
        scenario,
        _target(text, "target"),
        config=ContextConfig(full_document_max_chars=cap),
    )

    assert result.status == "unsupported"
    assert result.details == "live_document_truncated"
    assert result.executed_ops == 0
    assert scenario.document_reads == 1
    assert scenario.range_clones == 0
    assert boundaries == []


@pytest.mark.parametrize(
    ("live", "status", "detail"),
    [
        ("the target vanished", "target_disappeared", "target_disappeared"),
        (
            "left target right / left target right",
            "precondition_failed",
            "target_ambiguous",
        ),
    ],
)
@pytest.mark.parametrize("phonetic", [False, True])
def test_vanished_or_repeated_signature_has_zero_effect(
    live: str,
    status: str,
    detail: str,
    phonetic: bool,
) -> None:
    target = _target("left target right", "target", context_chars=20)
    if phonetic:
        target = replace(target, match_strategy="phonetic")
    scenario = _Scenario(live)

    result, boundaries, _ = _select(scenario, target)

    assert result.status == status
    assert result.details == detail
    assert result.executed_ops == 0
    assert scenario.selected is None
    assert boundaries == []


def test_provider_endpoint_drift_fails_before_select() -> None:
    scenario = _Scenario("left target right", movement_drift=True)

    result, boundaries, _ = _select(scenario, _target(scenario.text, "target"))

    assert result.status == "precondition_failed"
    assert result.details == "target_range_movement_mismatch"
    assert result.executed_ops == 0
    assert scenario.selected is None
    assert boundaries == []


def test_crlf_readback_drift_fails_before_select() -> None:
    text = "left\r\ntarget\r\nright"
    scenario = _Scenario(text, canonicalize_clone_crlf=True)

    result, boundaries, _ = _select(
        scenario,
        _target(text, "target", context_chars=20),
    )

    assert result.status == "precondition_failed"
    assert result.details == "target_readback_mismatch"
    assert result.executed_ops == 0
    assert scenario.selected is None
    assert boundaries == []


def test_final_focus_change_prevents_select() -> None:
    scenario = _Scenario("left target right", final_runtime_id=(99, 1))

    result, boundaries, _ = _select(scenario, _target(scenario.text, "target"))

    assert result.status == "precondition_failed"
    assert result.details == "focus_changed"
    assert result.executed_ops == 0
    assert scenario.selected is None
    assert boundaries == []


def test_final_foreground_change_prevents_select() -> None:
    scenario = _Scenario("left target right")

    result, boundaries, _ = _select(
        scenario,
        _target(scenario.text, "target"),
        foreground=make_window_ref(11, 20, 30),
    )

    assert result.status == "precondition_failed"
    assert result.details == "final_foreground_mismatch"
    assert result.executed_ops == 0
    assert scenario.selected is None
    assert boundaries == []


def test_post_select_provider_error_is_one_indeterminate_effect_without_poison() -> None:
    scenario = _Scenario("left target right", raise_after_select=True)

    result, boundaries, _ = _select(scenario, _target(scenario.text, "target"))

    assert result.status == "error"
    assert result.details.startswith("semantic_select_indeterminate")
    assert result.executed_ops == 1
    assert result.effect_evidence is EffectEvidence.INDETERMINATE
    assert result.semantic_disposition is SemanticDisposition.EFFECT_INVOKED
    assert result.semantic_effect_boundary is SemanticEffectBoundary.INVOKED
    assert scenario.selected is not None
    assert boundaries == [True]


def test_pre_select_provider_error_preserves_operation_and_hresult() -> None:
    error = OSError(-2147467259, "provider failed")
    scenario = _Scenario(
        "left target right",
        supported_selection_error=error,
    )

    result, boundaries, _ = _select(scenario, _target(scenario.text, "target"))

    assert result.status == "error"
    assert result.details == (
        "selection.supported_text_selection_failed:"
        "OSError:hresult=0x80004005"
    )
    assert result.executed_ops == 0
    assert result.effect_evidence is EffectEvidence.NOT_APPLICABLE
    assert scenario.selected is None
    assert boundaries == []


def _select(
    scenario: _Scenario,
    target: ResolvedTextTarget,
    *,
    config: ContextConfig = ContextConfig(),
    foreground: WindowRef | None = _WINDOW,
):  # type: ignore[no-untyped-def]
    apartment = _Ole32()

    def create_automation() -> _Automation:
        scenario.automation_creations += 1
        return scenario.automation

    def wrap_pattern(raw_pointer: object, interface: type[Any]) -> object:
        assert raw_pointer == _TEXT_PATTERN_POINTER
        assert interface is TextInterface
        return _TextPattern(scenario)

    definitions = ComtypesDefinitions(
        create_automation,
        ValueInterface,
        TextInterface,
        1,
        2,
    )
    service = ComtypesSemanticText(
        config,
        definitions,
        apartment,
        _OwnerResolver(),
        monotonic=lambda: 0.0,
        pattern_wrapper=wrap_pattern,
    )
    boundaries: list[bool] = []
    result = service.select(
        SemanticSelectionRequest(
            target,
            _WINDOW,
            _compare_windows,
            lambda: foreground,
        ),
        1.0,
        threading.Event(),
        lambda: boundaries.append(True),
    )
    return result, boundaries, apartment


def _move_caret(
    scenario: _Scenario,
    target: ResolvedTextTarget,
    edge: str,
    *,
    config: ContextConfig = ContextConfig(),
    foreground: WindowRef | None = _WINDOW,
):  # type: ignore[no-untyped-def]
    apartment = _Ole32()

    def create_automation() -> _Automation:
        scenario.automation_creations += 1
        return scenario.automation

    def wrap_pattern(raw_pointer: object, interface: type[Any]) -> object:
        assert raw_pointer == _TEXT_PATTERN_POINTER
        assert interface is TextInterface
        return _TextPattern(scenario)

    service = ComtypesSemanticText(
        config,
        ComtypesDefinitions(
            create_automation,
            ValueInterface,
            TextInterface,
            1,
            2,
        ),
        apartment,
        _OwnerResolver(),
        monotonic=lambda: 0.0,
        pattern_wrapper=wrap_pattern,
    )
    boundaries: list[bool] = []
    result = service.move_caret(
        SemanticCaretRequest(
            target,
            edge,  # type: ignore[arg-type]
            _WINDOW,
            _compare_windows,
            lambda: foreground,
        ),
        1.0,
        threading.Event(),
        lambda: boundaries.append(True),
    )
    return result, boundaries, apartment


def _target(
    document: str,
    phrase: str,
    *,
    context_chars: int = 4,
) -> ResolvedTextTarget:
    start = document.index(phrase)
    end = start + len(phrase)
    before = document[max(0, start - context_chars) : start]
    after = document[end : min(len(document), end + context_chars)]
    raw_signature = before + document[start:end] + after
    indexed = normalize_text_with_indices(raw_signature)
    raw_target_start = len(before)
    raw_target_end = raw_target_start + len(phrase)
    normalized_start = indexed.normalized_boundary(raw_target_start)
    normalized_end = indexed.normalized_boundary(raw_target_end)
    assert normalized_start is not None and normalized_end is not None
    opaque_id = encode_element_ref(_WINDOW.opaque_id, _RUNTIME_ID)
    assert opaque_id is not None
    return ResolvedTextTarget(
        phrase,
        "document",
        start,
        end,
        before,
        after,
        0,
        1,
        ElementRef("windows", opaque_id),
        source_segment="document",
        source_text_length=len(document),
        signature=TextTargetSignature(
            raw_signature,
            indexed.normalized,
            normalized_start,
            normalized_end,
        ),
    )


def _compare_windows(expected: WindowRef, current: WindowRef) -> WindowRefComparison:
    expected_parts = parse_window_ref(expected)
    current_parts = parse_window_ref(current)
    matches = (
        expected_parts is not None
        and current_parts is not None
        and expected_parts[:2] == current_parts[:2]
    )
    return WindowRefComparison(
        matches=matches,
        strength="weak" if matches else "none",
        compared_components=("hwnd", "pid"),
    )


def _utf16_prefix(value: str, maximum: int) -> str:
    used = 0
    chars: list[str] = []
    for character in value:
        units = 2 if ord(character) > 0xFFFF else 1
        if used + units > maximum:
            break
        chars.append(character)
        used += units
    return "".join(chars)
