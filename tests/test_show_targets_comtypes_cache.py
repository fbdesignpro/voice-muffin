# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import time
from typing import Any

from voice_muffin.context.model import Rect
from voice_muffin.platform.show_targets import PhysicalPoint
from voice_muffin.platform.windows.show_targets import _ComtypesShowUiaSession
from voice_muffin.platform.windows.uia import ComtypesDefinitions, ProviderInvoker

_CACHED_VALUES: dict[int, object] = {
    30000: (7, 11),
    30001: Rect(10, 20, 30, 40),
    30003: 50000,
    30009: True,
    30010: True,
    30014: PhysicalPoint(15, 25),
    30016: True,
    30022: False,
    30028: False,
    30031: False,
    30033: False,
    30035: False,
    30036: False,
    30041: False,
}


class _CacheRequest:
    def __init__(self) -> None:
        self.TreeScope = 0
        self.TreeFilter: object | None = None
        self.properties: list[int] = []

    def AddProperty(self, property_id: int) -> None:
        self.properties.append(property_id)


class _Element:
    CurrentControlType = 50000
    CurrentBoundingRectangle = Rect(10, 20, 30, 40)
    CurrentIsEnabled = True
    CurrentIsOffscreen = False
    CurrentIsControlElement = True
    CurrentIsKeyboardFocusable = True

    def __init__(self) -> None:
        self.cached_reads: list[int] = []

    def GetCachedPropertyValue(self, property_id: int) -> object:
        self.cached_reads.append(property_id)
        return _CACHED_VALUES[property_id]

    def GetRuntimeId(self) -> tuple[int, ...]:
        return (7, 11)

    def GetCurrentPropertyValue(self, property_id: int) -> bool:
        assert property_id in _CACHED_VALUES
        return False


class _ElementArray:
    def __init__(self, elements: tuple[_Element, ...]) -> None:
        self._elements = elements

    @property
    def Length(self) -> int:
        return len(self._elements)

    def GetElement(self, index: int) -> _Element:
        return self._elements[index]


class _Root:
    def __init__(
        self,
        element: _Element,
        *,
        reject_cache: bool = False,
        cache_error: BaseException | None = None,
    ) -> None:
        self.element = element
        self.reject_cache = reject_cache
        self.cache_error = cache_error
        self.bulk_calls: list[tuple[int, object, _CacheRequest]] = []

    def FindAllBuildCache(
        self,
        scope: int,
        condition: object,
        request: _CacheRequest,
    ) -> _ElementArray:
        self.bulk_calls.append((scope, condition, request))
        if self.cache_error is not None:
            raise self.cache_error
        if self.reject_cache:
            raise RuntimeError("provider rejected bulk cache")
        return _ElementArray((self.element,))


class _Walker:
    def __init__(self, root: _Root) -> None:
        self.root = root
        self.first_child_calls = 0

    def GetFirstChildElement(self, element: object) -> _Element | None:
        self.first_child_calls += 1
        return self.root.element if element is self.root else None

    def GetNextSiblingElement(self, element: object) -> None:
        del element

class _Automation:
    def __init__(self, root: _Root) -> None:
        self.ConnectionTimeout = 0
        self.TransactionTimeout = 0
        self.ControlViewCondition = object()
        self.ControlViewWalker = _Walker(root)
        self.cache_request = _CacheRequest()
        self.root = root

    def CreateCacheRequest(self) -> _CacheRequest:
        return self.cache_request

    def ElementFromHandle(self, hwnd: int) -> _Root:
        assert hwnd == 10
        return self.root


def _session(
    *,
    reject_cache: bool = False,
    cache_error: BaseException | None = None,
) -> tuple[
    _ComtypesShowUiaSession,
    _Automation,
    _Element,
]:
    element = _Element()
    automation = _Automation(
        _Root(
            element,
            reject_cache=reject_cache,
            cache_error=cache_error,
        )
    )
    definitions = ComtypesDefinitions(
        create_automation=lambda: automation,
        iui_automation_value_pattern=Any,
        iui_automation_text_pattern=Any,
        value_pattern_id=10002,
        text_pattern_id=10014,
    )
    return (
        _ComtypesShowUiaSession(
            definitions,
            100,
            time.monotonic() + 1.0,
            monotonic=time.monotonic,
        ),
        automation,
        element,
    )


def test_bulk_cache_detaches_all_candidate_fields_in_one_tree_request() -> None:
    session, automation, element = _session()
    try:
        candidates = tuple(session.iter_candidates(10, time.monotonic() + 1.0))
    finally:
        session.close()

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.runtime_id == (7, 11)
    assert candidate.control_type_id == 50000
    assert candidate.rect == Rect(10, 20, 30, 40)
    assert candidate.is_enabled is True
    assert candidate.is_offscreen is False
    assert candidate.is_control_element is True
    assert candidate.is_keyboard_focusable is True
    assert candidate.clickable_point == PhysicalPoint(15, 25)
    assert automation.cache_request.TreeScope == 1
    assert set(automation.cache_request.properties) == set(_CACHED_VALUES)
    assert automation.root.bulk_calls == [
        (4, automation.ControlViewCondition, automation.cache_request)
    ]
    assert element.cached_reads == [
        30000,
        30003,
        30001,
        30014,
        30010,
        30022,
        30016,
        30009,
    ]


def test_provider_rejecting_bulk_cache_falls_back_to_complete_tree_walk() -> None:
    session, automation, element = _session(reject_cache=True)
    try:
        candidates = tuple(session.iter_candidates(10, time.monotonic() + 1.0))
        diagnostics = session.diagnostics
    finally:
        session.close()

    assert [candidate.runtime_id for candidate in candidates] == [(7, 11)]
    assert element.cached_reads == []
    assert automation.ControlViewWalker.first_child_calls > 0
    assert any("show.window_10.bulk_cache_failed" in value for value in diagnostics)


def test_bulk_cache_timeout_truncates_without_retrying_or_walking() -> None:
    class _ComErrorLike(RuntimeError):
        hresult = -2146233083  # Signed representation of UIA_E_TIMEOUT.

    session, automation, _element = _session(cache_error=_ComErrorLike("timed out"))
    try:
        candidates = tuple(session.iter_candidates(10, time.monotonic() + 1.0))
        diagnostics = session.diagnostics
        truncated = session.truncated
    finally:
        session.close()

    assert candidates == ()
    assert truncated
    assert automation.ControlViewWalker.first_child_calls == 0
    assert "show_uia_bulk_fetch_timeout:hwnd=10:timeout_ms=3000" in diagnostics


def test_provider_invoker_override_is_clipped_only_by_remaining_deadline() -> None:
    automation = _Automation(_Root(_Element()))
    invoker = ProviderInvoker(
        automation,
        250,
        12.5,
        lambda: 10.0,
    )

    assert invoker.call("bulk", lambda: "done", timeout_ms=3000) == "done"
    assert automation.ConnectionTimeout == 2500
    assert automation.TransactionTimeout == 2500


def test_rejected_provider_filter_retries_broad_cache_in_fresh_session() -> None:
    class _ConditionalRoot(_Root):
        reject_condition: object | None = None

        def FindAllBuildCache(
            self,
            scope: int,
            condition: object,
            request: _CacheRequest,
        ) -> _ElementArray:
            self.bulk_calls.append((scope, condition, request))
            if condition is self.reject_condition:
                raise RuntimeError("provider rejected filtered query")
            return _ElementArray((self.element,))

    class _FilteredAutomation(_Automation):
        def __init__(self, root: _ConditionalRoot) -> None:
            super().__init__(root)
            self.onscreen_condition = object()
            self.candidate_condition = object()
            root.reject_condition = self.candidate_condition

        def CreatePropertyCondition(
            self,
            property_id: int,
            value: object,
        ) -> object:
            assert (property_id, value) == (30022, False)
            return self.onscreen_condition

        def CreateAndCondition(
            self,
            first: object,
            second: object,
        ) -> object:
            assert first is self.ControlViewCondition
            assert second is self.onscreen_condition
            return self.candidate_condition

    first_element = _Element()
    first_root = _ConditionalRoot(first_element)
    first = _FilteredAutomation(first_root)
    fallback_element = _Element()
    fallback_root = _Root(fallback_element)
    fallback = _Automation(fallback_root)
    automations = iter((first, fallback))
    definitions = ComtypesDefinitions(
        create_automation=lambda: next(automations),
        iui_automation_value_pattern=Any,
        iui_automation_text_pattern=Any,
        value_pattern_id=10002,
        text_pattern_id=10014,
    )
    session = _ComtypesShowUiaSession(
        definitions,
        100,
        time.monotonic() + 1.0,
        monotonic=time.monotonic,
    )
    try:
        candidates = tuple(session.iter_candidates(10, time.monotonic() + 1.0))
        diagnostics = session.diagnostics
    finally:
        session.close()

    assert [candidate.runtime_id for candidate in candidates] == [(7, 11)]
    assert first_root.bulk_calls == [
        (4, first.candidate_condition, first.cache_request)
    ]
    assert fallback_root.bulk_calls == [
        (4, fallback.ControlViewCondition, fallback.cache_request)
    ]
    assert any("fresh_session=true" in value for value in diagnostics)


def test_repeated_deepest_hit_reuses_complete_ancestor_path() -> None:
    class _HitElement:
        def __init__(
            self,
            runtime_id: tuple[int, ...],
            parent: _HitElement | None,
        ) -> None:
            self.runtime_id = runtime_id
            self.parent = parent

        def GetRuntimeId(self) -> tuple[int, ...]:
            return self.runtime_id

    root_element = _HitElement((2,), None)
    leaf = _HitElement((1,), root_element)

    class _HitWalker:
        def __init__(self) -> None:
            self.parent_calls = 0

        def GetParentElement(self, element: _HitElement) -> _HitElement | None:
            self.parent_calls += 1
            return element.parent

    class _HitAutomation:
        def __init__(self) -> None:
            self.ConnectionTimeout = 0
            self.TransactionTimeout = 0
            self.ControlViewCondition = object()
            self.ControlViewWalker = _HitWalker()
            self.cache_request = _CacheRequest()
            self.hit_calls = 0

        def CreateCacheRequest(self) -> _CacheRequest:
            return self.cache_request

        def ElementFromPoint(self, point: object) -> _HitElement:
            del point
            self.hit_calls += 1
            return leaf

    automation = _HitAutomation()
    definitions = ComtypesDefinitions(
        create_automation=lambda: automation,
        iui_automation_value_pattern=Any,
        iui_automation_text_pattern=Any,
        value_pattern_id=10002,
        text_pattern_id=10014,
    )
    session = _ComtypesShowUiaSession(
        definitions,
        100,
        time.monotonic() + 1.0,
        monotonic=time.monotonic,
    )
    try:
        first = session.element_matches_point(
            (99,),
            PhysicalPoint(15, 25),
            time.monotonic() + 1.0,
        )
        second = session.element_matches_point(
            (99,),
            PhysicalPoint(16, 26),
            time.monotonic() + 1.0,
        )
        diagnostics = session.diagnostics
    finally:
        session.close()

    assert first is second is False
    assert automation.hit_calls == 2
    assert automation.ControlViewWalker.parent_calls == 2
    assert any("ancestor_cache_hits=1" in value for value in diagnostics)
