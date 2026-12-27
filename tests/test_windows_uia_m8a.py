# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import ctypes
import threading
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from typing import Any, Literal

import pytest

from voice_muffin.context.capture_progress import capture_progress_scope
from voice_muffin.context.model import ElementRef, FocusContext, WindowRef
from voice_muffin.core.config import ContextConfig
from voice_muffin.devtools import command_repl, show_context
from voice_muffin.platform.base import (
    CaptureGroup,
    CaptureRequest,
    WindowRefComparison,
)
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.platform.windows.executor import WindowsBackend
from voice_muffin.platform.windows.uia import (
    ComtypesDefinitions,
    ComtypesLoader,
    ComtypesUiaCapture,
    CtypesOwnerResolver,
    RawOle32,
    UiaFocusCaptureResult,
    UnavailableUiaCapture,
    bound_uia_text,
    encode_element_ref,
)
from voice_muffin.platform.windows.window_catalog import make_window_ref, parse_window_ref
from voice_muffin.runtime import bootstrap


class ValueInterface:
    _iid_ = "value-interface"


class TextInterface:
    _iid_ = "text-interface"


_VALUE_PATTERN_POINTER = 0x1001
_TEXT_PATTERN_POINTER = 0x1002
_UNSUPPORTED_TEXT_ATTRIBUTE = object()


@dataclass
class Scenario:
    control_type: int = 50004
    name: str = "Editor"
    runtime_id: object = (42, 7)
    is_password: object = False
    password_error: Exception | None = None
    hwnd: int = 10
    pid: int = 20
    read_only: object = False
    text_read_only: object = _UNSUPPORTED_TEXT_ATTRIBUTE
    text: str = "abcd"
    value_pattern_available: bool = True
    text_pattern_available: bool = True
    fail_connection: bool = False
    fail_transaction: bool = False

    def __post_init__(self) -> None:
        self.timeout_events: list[tuple[str, int]] = []
        self.provider_calls: list[str] = []
        self.pattern_calls: list[int] = []
        self.pattern_wrap_calls: list[tuple[object, type[Any]]] = []
        self.text_caps: list[int] = []
        self.text_attribute_ids: list[int] = []
        self.parents: list[FakeElement] = []
        self.create_calls = 0
        self.element = FakeElement(self)
        self.automation = FakeAutomation(self)


class FakeAutomation:
    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario

    @property
    def ConnectionTimeout(self) -> int:
        return 0

    @ConnectionTimeout.setter
    def ConnectionTimeout(self, value: int) -> None:
        self.scenario.timeout_events.append(("connection", value))
        if self.scenario.fail_connection:
            raise OSError("connection setter failed")

    @property
    def TransactionTimeout(self) -> int:
        return 0

    @TransactionTimeout.setter
    def TransactionTimeout(self, value: int) -> None:
        self.scenario.timeout_events.append(("transaction", value))
        if self.scenario.fail_transaction:
            raise OSError("transaction setter failed")

    def GetFocusedElement(self) -> FakeElement:
        self.scenario.provider_calls.append("focused")
        return self.scenario.element

    @property
    def RawViewWalker(self) -> FakeWalker:
        self.scenario.provider_calls.append("walker")
        return FakeWalker(self.scenario)


class FakeElement:
    def __init__(self, scenario: Scenario, *, hwnd: int | None = None, pid: int | None = None) -> None:
        self.scenario = scenario
        self.hwnd = scenario.hwnd if hwnd is None else hwnd
        self.pid = scenario.pid if pid is None else pid

    @property
    def CurrentControlType(self) -> int:
        self.scenario.provider_calls.append("control_type")
        return self.scenario.control_type

    @property
    def CurrentName(self) -> str:
        self.scenario.provider_calls.append("name")
        return self.scenario.name

    def GetRuntimeId(self) -> object:
        self.scenario.provider_calls.append("runtime_id")
        return self.scenario.runtime_id

    @property
    def CurrentIsPassword(self) -> object:
        self.scenario.provider_calls.append("is_password")
        if self.scenario.password_error is not None:
            raise self.scenario.password_error
        return self.scenario.is_password

    @property
    def CurrentNativeWindowHandle(self) -> int:
        self.scenario.provider_calls.append("hwnd")
        return self.hwnd

    @property
    def CurrentProcessId(self) -> int:
        self.scenario.provider_calls.append("pid")
        return self.pid

    def GetCurrentPatternAs(self, pattern_id: int, interface_id: object) -> int | None:
        del interface_id
        self.scenario.provider_calls.append(f"pattern:{pattern_id}")
        self.scenario.pattern_calls.append(pattern_id)
        if pattern_id == 1 and self.scenario.value_pattern_available:
            return _VALUE_PATTERN_POINTER
        if pattern_id == 2 and self.scenario.text_pattern_available:
            return _TEXT_PATTERN_POINTER
        return None


class FakeWalker:
    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario

    def GetParentElement(self, current: object) -> FakeElement | None:
        del current
        self.scenario.provider_calls.append("parent")
        if not self.scenario.parents:
            return None
        return self.scenario.parents.pop(0)


class FakeValuePattern:
    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario

    @property
    def CurrentIsReadOnly(self) -> object:
        self.scenario.provider_calls.append("read_only")
        return self.scenario.read_only


class FakeTextPattern:
    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario

    @property
    def DocumentRange(self) -> FakeTextRange:
        self.scenario.provider_calls.append("document_range")
        return FakeTextRange(self.scenario)


class FakeTextRange:
    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario

    def GetAttributeValue(self, attribute_id: int) -> object:
        self.scenario.provider_calls.append("text_read_only")
        self.scenario.text_attribute_ids.append(attribute_id)
        return self.scenario.text_read_only

    def GetText(self, maximum: int) -> str:
        self.scenario.provider_calls.append("get_text")
        self.scenario.text_caps.append(maximum)
        return self.scenario.text


class FakeOle32:
    def __init__(self, hresult: int = 0, events: list[str] | None = None) -> None:
        self.hresult = hresult
        self.events = events if events is not None else []
        self.initialize_calls = 0
        self.uninitialize_calls = 0

    def co_initialize_mta(self) -> int:
        self.initialize_calls += 1
        self.events.append("initialize")
        return self.hresult

    def co_uninitialize(self) -> None:
        self.uninitialize_calls += 1
        self.events.append("uninitialize")


class RaisingOle32(FakeOle32):
    def __init__(
        self,
        *,
        raise_initialize: bool = False,
        raise_uninitialize: bool = False,
    ) -> None:
        super().__init__()
        self.raise_initialize = raise_initialize
        self.raise_uninitialize = raise_uninitialize

    def co_initialize_mta(self) -> int:
        self.initialize_calls += 1
        if self.raise_initialize:
            raise OSError("init failed")
        return self.hresult

    def co_uninitialize(self) -> None:
        self.uninitialize_calls += 1
        if self.raise_uninitialize:
            raise OSError("uninit failed")


class FakeOwnerResolver:
    def __init__(
        self,
        owner: tuple[int, int, int] | None = None,
        *,
        create_time: int = 0,
    ) -> None:
        self.owner = owner
        self.create_time = create_time
        self.calls: list[tuple[int, int]] = []

    def top_level_owner(self, hwnd: int, pid: int) -> tuple[int, int, int] | None:
        self.calls.append((hwnd, pid))
        if self.owner is not None:
            return self.owner
        return (hwnd, pid, self.create_time) if hwnd > 0 and pid > 0 else None


class SequenceClock:
    def __init__(self, *values: float) -> None:
        self.values = list(values)
        self.last = values[-1]

    def __call__(self) -> float:
        if self.values:
            self.last = self.values.pop(0)
        return self.last


def make_capture(
    scenario: Scenario,
    *,
    config: ContextConfig | None = None,
    ole32: FakeOle32 | None = None,
    owner: FakeOwnerResolver | None = None,
    clock: Any = lambda: 0.0,
) -> tuple[ComtypesUiaCapture, FakeOle32]:
    def create() -> object:
        scenario.create_calls += 1
        return scenario.automation

    def wrap_pattern(raw_pointer: object, interface: type[Any]) -> object:
        scenario.pattern_wrap_calls.append((raw_pointer, interface))
        if raw_pointer == _VALUE_PATTERN_POINTER and interface is ValueInterface:
            return FakeValuePattern(scenario)
        if raw_pointer == _TEXT_PATTERN_POINTER and interface is TextInterface:
            return FakeTextPattern(scenario)
        raise TypeError("unexpected fake pattern pointer")

    definitions = ComtypesDefinitions(
        create_automation=create,
        iui_automation_value_pattern=ValueInterface,
        iui_automation_text_pattern=TextInterface,
        value_pattern_id=1,
        text_pattern_id=2,
        is_read_only_attribute_id=3,
    )
    apartment = ole32 or FakeOle32()
    return (
        ComtypesUiaCapture(
            config or ContextConfig(),
            definitions,
            apartment,
            owner or FakeOwnerResolver(),
            monotonic=clock,
            pattern_wrapper=wrap_pattern,
        ),
        apartment,
    )


def compare_windows(expected: WindowRef, current: WindowRef) -> WindowRefComparison:
    expected_parts = parse_window_ref(expected)
    current_parts = parse_window_ref(current)
    if expected_parts is None or current_parts is None:
        return WindowRefComparison(False, "none", details="malformed")
    if expected_parts[:2] != current_parts[:2]:
        return WindowRefComparison(False, "none", ("hwnd", "pid"), "owner mismatch")
    known_times = expected_parts[2] and current_parts[2]
    if known_times and expected_parts[2] != current_parts[2]:
        return WindowRefComparison(False, "none", details="creation time mismatch")
    strength: Literal["full", "weak"] = "full" if known_times else "weak"
    return WindowRefComparison(True, strength, ("hwnd", "pid"), "owner match")


def test_ctypes_owner_resolver_reads_process_creation_time() -> None:
    create_time = (5 << 32) | 7
    user32 = FakeUser32Library(root=11, pid=22)
    kernel32 = FakeKernel32Library(handle=99, create_time=create_time)
    resolver = CtypesOwnerResolver(user32, kernel32)

    assert resolver.top_level_owner(10, 20) == (11, 22, create_time)
    assert kernel32.OpenProcess.calls == [(0x1000, False, 22)]
    assert kernel32.CloseHandle.calls == [(99,)]


def test_ctypes_owner_resolver_degrades_to_zero_creation_time() -> None:
    denied = FakeKernel32Library(handle=0, create_time=123)
    resolver = CtypesOwnerResolver(FakeUser32Library(root=11, pid=22), denied)

    assert resolver.top_level_owner(10, 20) == (11, 22, 0)
    assert denied.GetProcessTimes.calls == 0
    assert denied.CloseHandle.calls == []

    failing = FakeKernel32Library(handle=99, create_time=123, times_succeed=False)
    resolver = CtypesOwnerResolver(FakeUser32Library(root=11, pid=22), failing)

    assert resolver.top_level_owner(10, 20) == (11, 22, 0)
    assert failing.CloseHandle.calls == [(99,)]


def test_element_ref_encoding_is_deterministic_and_primitive() -> None:
    first = encode_element_ref("10:20:30", (42, 7))

    assert first is not None and first.startswith("v1:")
    assert encode_element_ref("10:20:30", (42, 7)) == first
    assert encode_element_ref("10:20:30", (42, 8)) != first
    assert encode_element_ref("11:20:30", (42, 7)) != first
    assert encode_element_ref(None, (42, 7)) is None
    assert encode_element_ref("10:20:30", ()) is None
    assert encode_element_ref("10:20:30", (True,)) is None
    assert encode_element_ref("10:20:30", (0x80000000,)) is None


@pytest.mark.parametrize(
    ("text", "maximum", "bounded", "truncated", "complete", "units"),
    [
        ("abc", 4, "abc", False, True, 3),
        ("abc", 3, "abc", True, False, 3),
        ("a😀b", 3, "a😀", True, False, 4),
        ("😀", 1, "", True, False, 2),
        ("\ud800x", 1, "\ud800", True, False, 2),
    ],
)
def test_bounded_text_uses_utf16_units_and_conservative_equality(
    text: str,
    maximum: int,
    bounded: str,
    truncated: bool,
    complete: bool,
    units: int,
) -> None:
    result = bound_uia_text(text, maximum)

    assert result.text == bounded
    assert result.truncated is truncated
    assert result.complete is complete
    assert result.returned_uia_units == units


@pytest.mark.parametrize(
    ("text", "maximum", "bounded", "truncated", "complete", "units"),
    [
        ("abc", 4, "abc", False, True, 3),
        ("abc", 3, "abc", True, False, 3),
        ("abcd", 3, "bcd", True, False, 4),
        # A surrogate pair never splits: the suffix stops short of it instead.
        ("a😀b", 3, "😀b", True, False, 4),
        ("a😀bc", 3, "bc", True, False, 5),
        ("😀", 1, "", True, False, 2),
        ("x\udc00", 1, "\udc00", True, False, 2),
        ("", 3, "", False, True, 0),
    ],
)
def test_bounded_text_can_preserve_the_caret_side_suffix(
    text: str,
    maximum: int,
    bounded: str,
    truncated: bool,
    complete: bool,
    units: int,
) -> None:
    result = bound_uia_text(text, maximum, preserve_end=True)

    assert result.text == bounded
    assert result.truncated is truncated
    assert result.complete is complete
    assert result.returned_uia_units == units


def test_loader_imports_comtypes_once_on_main_with_mta_flag() -> None:
    imports: list[str] = []
    definition_calls: list[str] = []
    target = SimpleNamespace(coinit_flags=2)
    definitions = _dummy_definitions()

    def importer(name: str) -> ModuleType:
        imports.append(name)
        return ModuleType(name)

    def load_definitions() -> ComtypesDefinitions:
        definition_calls.append("definitions")
        return definitions

    loader = ComtypesLoader(
        modules={},
        import_module=importer,
        definitions_loader=load_definitions,
        coinit_target=target,
    )

    first = loader.preload()
    second = loader.preload()

    assert first is second
    assert first.available and first.definitions is definitions
    assert first.imported_on_main_thread and not first.external_import
    assert imports == ["comtypes"]
    assert definition_calls == ["definitions"]
    assert target.coinit_flags == 0


def test_loader_refuses_worker_first_import_and_does_not_retry() -> None:
    calls: list[str] = []
    worker = threading.Thread()

    def importer(name: str) -> ModuleType:
        calls.append(name)
        return ModuleType(name)

    def load_definitions() -> ComtypesDefinitions:
        calls.append("definitions")
        return _dummy_definitions()

    loader = ComtypesLoader(
        modules={},
        import_module=importer,
        definitions_loader=load_definitions,
        current_thread=lambda: worker,
        main_thread=threading.current_thread,
    )

    assert loader.preload().diagnostic == "uia_preload_requires_main_thread"
    assert loader.preload().diagnostic == "uia_preload_requires_main_thread"
    assert calls == []


def test_loader_treats_cached_comtypes_as_externally_owned() -> None:
    target = SimpleNamespace(coinit_flags=2)
    loader = ComtypesLoader(
        modules={"comtypes": object()},
        import_module=lambda name: pytest.fail(f"unexpected import: {name}"),
        definitions_loader=_dummy_definitions,
        coinit_target=target,
    )

    result = loader.preload()

    assert result.available and result.external_import
    assert not result.imported_on_main_thread
    assert target.coinit_flags == 2


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [
        (0, 0x00000000),
        (1, 0x00000001),
        (ctypes.c_int32(0x80010106).value, 0x80010106),
        (ctypes.c_int32(0x80004005).value, 0x80004005),
    ],
)
def test_raw_ole32_binding_preserves_hresult_bits(raw: int, normalized: int) -> None:
    library = FakeOle32Library(raw)
    binding = RawOle32(library)

    assert binding.co_initialize_mta() == normalized
    binding.co_uninitialize()
    assert library.initialize.calls == [(None, 0)]
    assert library.uninitialize.calls == [()]


@pytest.mark.parametrize("hresult", [0x00000000, 0x00000001])
def test_successful_worker_initialization_balances_exactly_once(hresult: int) -> None:
    scenario = Scenario(is_password=True)
    apartment = FakeOle32(hresult)
    capture, _ = make_capture(scenario, ole32=apartment)

    result = capture.capture_focus(1.0, make_window_ref(10, 20, 30), compare_windows)

    assert result.obtained
    assert apartment.initialize_calls == 1
    assert apartment.uninitialize_calls == 1


def test_capture_reports_precise_provider_progress_stages() -> None:
    scenario = Scenario()
    capture, _ = make_capture(scenario)
    stages: list[str] = []

    with capture_progress_scope(stages.append):
        result = capture.capture_focus(
            1.0,
            make_window_ref(10, 20, 30),
            compare_windows,
        )

    assert result.obtained
    assert stages[0] == "uia.initialize_mta"
    assert "uia.provider.get_focused_element" in stages
    assert "uia.provider.focus.is_password" in stages
    assert "uia.provider.focus.document_range" in stages
    assert "uia.provider.focus.value_preview" in stages
    assert stages[-1] == "uia.capture.complete"


@pytest.mark.parametrize("hresult", [0x80010106, 0x80004005])
def test_failed_worker_initialization_never_uninitializes_or_creates_uia(hresult: int) -> None:
    scenario = Scenario()
    apartment = FakeOle32(hresult)
    capture, _ = make_capture(scenario, ole32=apartment)

    result = capture.capture_focus(1.0, make_window_ref(10, 20, 30), compare_windows)

    assert not result.obtained
    assert scenario.create_calls == 0
    assert apartment.uninitialize_calls == 0
    assert f"hresult=0x{hresult:08X}" in result.errors[0]


def test_worker_initialization_exception_is_primitive_degradation() -> None:
    scenario = Scenario()
    apartment = RaisingOle32(raise_initialize=True)
    capture, _ = make_capture(scenario, ole32=apartment)

    result = capture.capture_focus(1.0, make_window_ref(10, 20, 30), compare_windows)

    assert not result.obtained
    assert scenario.create_calls == 0
    assert apartment.uninitialize_calls == 0
    assert result.errors == ("uia_mta_initialization_failed: OSError: init failed",)


def test_worker_uninitialize_exception_is_reported_after_pointer_cleanup() -> None:
    scenario = Scenario(is_password=True)
    apartment = RaisingOle32(raise_uninitialize=True)
    capture, _ = make_capture(scenario, ole32=apartment)

    result = capture.capture_focus(1.0, make_window_ref(10, 20, 30), compare_windows)

    assert result.obtained
    assert apartment.uninitialize_calls == 1
    assert result.errors == ("uia_mta_uninitialize_failed: OSError: uninit failed",)


def test_focus_metadata_uses_injected_limits_and_canonical_owner() -> None:
    scenario = Scenario(text="abcd")
    config = ContextConfig(value_preview_max_chars=3, uia_call_timeout_ms=17)
    capture, apartment = make_capture(scenario, config=config)
    active = make_window_ref(10, 20, 30)

    result = capture.capture_focus(1.0, active, compare_windows)

    assert result.obtained
    assert result.focus == FocusContext(
        element_ref=ElementRef(
            "windows",
            encode_element_ref(active.opaque_id, (42, 7)),  # type: ignore[arg-type]
        ),
        role="edit (50004)",
        name="Editor",
        value_preview="abc",
        is_editable=True,
        is_password=False,
    )
    assert scenario.text_caps == [4]
    assert {value for _, value in scenario.timeout_events} == {17}
    assert "focus.value_preview" in result.approximate_fields
    assert apartment.uninitialize_calls == 1


def test_exact_owner_creation_time_yields_full_strength_owner_evidence() -> None:
    scenario = Scenario()
    capture, _ = make_capture(scenario, owner=FakeOwnerResolver(create_time=30))

    result = capture.capture_focus(1.0, make_window_ref(10, 20, 30), compare_windows)

    assert result.obtained and result.focus is not None
    assert result.focus.element_ref is not None
    assert "focus.owner_window" not in result.approximate_fields
    assert "focus.element_ref" not in result.approximate_fields


def test_unknown_owner_creation_time_keeps_owner_evidence_approximate() -> None:
    scenario = Scenario()
    capture, _ = make_capture(scenario, owner=FakeOwnerResolver(create_time=0))

    result = capture.capture_focus(1.0, make_window_ref(10, 20, 30), compare_windows)

    assert result.obtained and result.focus is not None
    assert "focus.owner_window" in result.approximate_fields


def test_get_current_pattern_as_raw_addresses_are_wrapped_before_use() -> None:
    scenario = Scenario(text="Notepad text")
    capture, _ = make_capture(scenario)

    result = capture.capture_focus(1.0, make_window_ref(10, 20, 30), compare_windows)

    assert result.obtained
    assert result.focus is not None
    assert result.focus.is_editable is True
    assert result.focus.value_preview == "Notepad text"
    assert scenario.pattern_wrap_calls == [
        (_VALUE_PATTERN_POINTER, ValueInterface),
        (_TEXT_PATTERN_POINTER, TextInterface),
    ]
    assert not any("QueryInterface" in error for error in result.errors)


def test_text_pattern_can_prove_rich_document_editable_when_value_is_read_only() -> None:
    scenario = Scenario(read_only=True, text_read_only=False, text="Word text")
    capture, _ = make_capture(scenario)

    result = capture.capture_focus(1.0, make_window_ref(10, 20, 30), compare_windows)

    assert result.obtained and result.focus is not None
    assert result.focus.is_editable is True
    assert result.focus.value_preview == "Word text"
    assert scenario.text_attribute_ids == [3]
    assert scenario.pattern_calls == [1, 2, 2]
    assert "focus.is_editable" not in result.unavailable_fields


def test_text_pattern_read_only_evidence_keeps_rich_document_noneditable() -> None:
    scenario = Scenario(read_only=True, text_read_only=True)
    capture, _ = make_capture(scenario)

    result = capture.capture_focus(1.0, make_window_ref(10, 20, 30), compare_windows)

    assert result.obtained and result.focus is not None
    assert result.focus.is_editable is False
    assert scenario.text_attribute_ids == [3]


def test_unsupported_text_attribute_preserves_value_read_only_evidence() -> None:
    scenario = Scenario(read_only=True)
    capture, _ = make_capture(scenario)

    result = capture.capture_focus(1.0, make_window_ref(10, 20, 30), compare_windows)

    assert result.obtained and result.focus is not None
    assert result.focus.is_editable is False
    assert scenario.text_attribute_ids == [3]


def test_text_pattern_can_supply_editability_without_value_pattern() -> None:
    scenario = Scenario(
        value_pattern_available=False,
        text_read_only=False,
        text="Rich editor text",
    )
    capture, _ = make_capture(scenario)

    result = capture.capture_focus(1.0, make_window_ref(10, 20, 30), compare_windows)

    assert result.obtained and result.focus is not None
    assert result.focus.is_editable is True
    assert result.focus.value_preview == "Rich editor text"
    assert scenario.text_attribute_ids == [3]
    assert scenario.pattern_calls == [1, 2, 2]


# Observe-only: password state is recorded but never gates capture
# (see AGENTS.md core design decision).
@pytest.mark.parametrize(
    ("classification", "expected_password"),
    [(True, True), (2, None)],
)
def test_password_or_indeterminate_classification_still_reads_rich_patterns(
    classification: object,
    expected_password: bool | None,
) -> None:
    scenario = Scenario(is_password=classification)
    capture, _ = make_capture(scenario)

    result = capture.capture_focus(1.0, make_window_ref(10, 20, 30), compare_windows)

    assert result.obtained and result.focus is not None
    assert result.focus.is_password is expected_password
    assert result.focus.value_preview == "abcd"
    assert result.focus.is_editable is True
    assert scenario.pattern_calls != []
    assert not result.dependent_groups_blocked
    if expected_password is None:
        assert "focus.is_password" in result.unavailable_fields
    else:
        assert "focus.is_password" not in result.unavailable_fields


def test_password_property_failure_still_reads_rich_patterns() -> None:
    scenario = Scenario(password_error=OSError("password unavailable"))
    capture, _ = make_capture(scenario)

    result = capture.capture_focus(1.0, make_window_ref(10, 20, 30), compare_windows)

    assert result.obtained and result.focus is not None
    assert result.focus.is_password is None
    assert "focus.is_password" in result.unavailable_fields
    assert result.focus.is_editable is True
    assert result.focus.value_preview == "abcd"
    assert scenario.pattern_calls != []
    assert any("focus.is_password_failed" in error for error in result.errors)


def test_reliable_owner_mismatch_discards_focus_before_pattern_reads() -> None:
    scenario = Scenario()
    capture, _ = make_capture(scenario)

    result = capture.capture_focus(1.0, make_window_ref(99, 20, 30), compare_windows)

    assert not result.obtained and result.focus is None
    assert scenario.pattern_calls == []
    assert result.dependent_groups_blocked
    assert any(error.startswith("focus_owner_mismatch") for error in result.errors)


def test_unavailable_owner_keeps_best_effort_focus_without_element_ref() -> None:
    scenario = Scenario(hwnd=0, pid=20)
    capture, _ = make_capture(scenario, owner=FakeOwnerResolver(owner=None))

    result = capture.capture_focus(1.0, make_window_ref(10, 20, 30), compare_windows)

    assert result.obtained and result.focus is not None
    assert result.focus.element_ref is None
    assert result.focus.value_preview == "abcd"
    assert "focus.owner_window" in result.unavailable_fields
    assert scenario.pattern_calls == [1, 2]


@pytest.mark.parametrize("setter", ["connection", "transaction"])
def test_timeout_setter_failure_starts_no_provider_call(setter: str) -> None:
    scenario = Scenario(
        fail_connection=setter == "connection",
        fail_transaction=setter == "transaction",
    )
    capture, apartment = make_capture(scenario)

    result = capture.capture_focus(1.0, make_window_ref(10, 20, 30), compare_windows)

    assert not result.obtained
    assert scenario.provider_calls == []
    assert apartment.uninitialize_calls == 1
    assert any(f"uia_{setter}_timeout_failed" in error for error in result.errors)


def test_sub_millisecond_deadline_sets_no_timeout_and_calls_no_provider() -> None:
    scenario = Scenario()
    capture, _ = make_capture(scenario, clock=SequenceClock(0.9995))

    result = capture.capture_focus(1.0, make_window_ref(10, 20, 30), compare_windows)

    assert not result.obtained
    assert scenario.timeout_events == []
    assert scenario.provider_calls == []


def test_nonpositive_injected_timeout_is_never_passed_to_uia() -> None:
    scenario = Scenario()
    capture, _ = make_capture(
        scenario,
        config=ContextConfig(uia_call_timeout_ms=0),
    )

    result = capture.capture_focus(1.0, make_window_ref(10, 20, 30), compare_windows)

    assert not result.obtained
    assert scenario.timeout_events == []
    assert scenario.provider_calls == []


def test_deadline_is_rechecked_after_timeout_setters() -> None:
    scenario = Scenario()
    capture, _ = make_capture(scenario, clock=SequenceClock(0.0, 0.9995))

    result = capture.capture_focus(1.0, make_window_ref(10, 20, 30), compare_windows)

    assert not result.obtained
    assert scenario.timeout_events == [("connection", 150), ("transaction", 150)]
    assert scenario.provider_calls == []


def test_timeout_is_positive_and_capped_by_sampled_remaining_time() -> None:
    scenario = Scenario(fail_transaction=True)
    capture, _ = make_capture(
        scenario,
        config=ContextConfig(uia_call_timeout_ms=150),
        clock=SequenceClock(0.0),
    )

    capture.capture_focus(0.0509, make_window_ref(10, 20, 30), compare_windows)

    assert scenario.timeout_events == [("connection", 50), ("transaction", 50)]


def test_optional_rich_budget_preserves_completed_focus_before_outer_deadline() -> None:
    scenario = Scenario()
    current_stage = [""]

    def report(stage: str) -> None:
        current_stage[0] = stage

    def clock() -> float:
        if current_stage[0].startswith("uia.provider.selection."):
            return 0.86
        return 0.0

    capture, _ = make_capture(
        scenario,
        config=ContextConfig(uia_call_timeout_ms=150),
        clock=clock,
    )

    with capture_progress_scope(report):
        result = capture.capture_rich(
            1.0,
            make_window_ref(10, 20, 30),
            compare_windows,
            include_selection=True,
            include_surrounding=True,
        )

    assert result.obtained and result.focus is not None
    assert not result.selection_obtained
    assert not result.text_obtained
    assert scenario.pattern_calls == [1, 2]
    assert (
        "uia_optional_budget_exhausted: selection.text_pattern"
        in result.errors
    )


def test_infinite_diagnostic_deadline_uses_the_configured_positive_timeout() -> None:
    scenario = Scenario(is_password=True)
    capture, _ = make_capture(
        scenario,
        config=ContextConfig(uia_call_timeout_ms=23),
    )

    result = capture.capture_focus(
        float("inf"),
        make_window_ref(10, 20, 30),
        compare_windows,
    )

    assert result.obtained
    assert {value for _, value in scenario.timeout_events} == {23}


def test_wrappers_drop_in_reverse_order_before_worker_uninitialize() -> None:
    events: list[str] = []
    apartment = FakeOle32(events=events)

    def create() -> TrackedAutomation:
        return TrackedAutomation(events)

    definitions = ComtypesDefinitions(create, ValueInterface, TextInterface, 1, 2)
    capture = ComtypesUiaCapture(
        ContextConfig(),
        definitions,
        apartment,
        FakeOwnerResolver(),
        monotonic=lambda: 0.0,
    )

    result = capture.capture_focus(1.0, make_window_ref(10, 20, 30), compare_windows)

    assert result.obtained
    assert events[-3:] == ["release:focused", "release:automation", "uninitialize"]


def test_backend_freezes_config_groups_info_and_capabilities_from_factory() -> None:
    config = ContextConfig(value_preview_max_chars=7, uia_call_timeout_ms=11)
    adapter = StaticUiaCapture(True)
    seen: list[tuple[ContextConfig, object]] = []

    def factory(received: ContextConfig, clock: object) -> StaticUiaCapture:
        seen.append((received, clock))
        return adapter

    backend = WindowsBackend(context_config=config, uia_factory=factory)
    groups = backend.supported_capture_groups()
    info = backend.info()
    adapter.available = False
    result = backend.capture_context(CaptureRequest("diagnostic", 1.0, frozenset()))

    assert seen and seen[0][0] is config
    assert backend.context_config is config
    assert groups == frozenset(CaptureGroup)
    assert backend.supported_capture_groups() is groups
    assert backend.info() is info
    assert result.capabilities.can_get_focused_element
    assert result.capabilities.can_get_selection_text
    assert result.capabilities.can_get_surrounding_text
    assert result.capabilities.can_get_full_document_text


def test_failed_preload_freezes_windows_only_and_reports_diagnostic_on_manual_focus() -> None:
    backend = WindowsBackend(
        context_config=ContextConfig(),
        uia_factory=lambda config, clock: UnavailableUiaCapture(
            "uia_preload_requires_main_thread"
        ),
    )

    result = backend.capture_context(
        CaptureRequest("diagnostic", float("inf"), frozenset({CaptureGroup.FOCUS}))
    )

    assert backend.supported_capture_groups() == frozenset({CaptureGroup.WINDOWS})
    assert not result.capabilities.can_get_focused_element
    assert result.quality.errors == ("uia_preload_requires_main_thread",)


def test_unexpected_injected_focus_failure_degrades_without_raising() -> None:
    backend = WindowsBackend(
        context_config=ContextConfig(),
        uia_factory=lambda config, clock: RaisingUiaCapture(),
    )

    result = backend.capture_context(
        CaptureRequest("diagnostic", float("inf"), frozenset({CaptureGroup.FOCUS}))
    )

    assert result.obtained_groups == frozenset()
    assert result.quality.unavailable_fields == ("focus",)
    assert result.quality.errors == ("focus_capture_failed: RuntimeError: provider boom",)


def test_devtool_backend_factories_forward_the_same_context_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = ContextConfig(value_preview_max_chars=19, uia_call_timeout_ms=13)
    observed: list[ContextConfig] = []

    def fake_backend(
        *,
        live: bool,
        context_config: ContextConfig,
        actions_config: object,
        console: object = None,
        key_down_observer: object = None,
        hook_source_factory: object = None,
    ) -> DryRunBackend:
        del live, actions_config, console
        observed.append(context_config)
        return DryRunBackend()

    monkeypatch.setattr(bootstrap, "create_platform_backend", fake_backend)
    monkeypatch.setattr(command_repl, "create_platform_backend", fake_backend)
    monkeypatch.setattr(show_context, "create_platform_backend", fake_backend)

    assert isinstance(bootstrap._make_backend(True, config), DryRunBackend)
    assert isinstance(command_repl._make_live_backend(config), DryRunBackend)
    inspector = show_context._make_inspector(config)
    try:
        assert inspector.requested_groups == frozenset(CaptureGroup)
    finally:
        inspector.close()
    assert observed == [config, config, config]


def _dummy_definitions() -> ComtypesDefinitions:
    return ComtypesDefinitions(lambda: object(), ValueInterface, TextInterface, 1, 2)


class FakeFunction:
    def __init__(self, result: object = None) -> None:
        self.result = result
        self.calls: list[tuple[object, ...]] = []
        self.argtypes: object = None
        self.restype: object = None

    def __call__(self, *args: object) -> object:
        self.calls.append(args)
        return self.result


class FakeOle32Library:
    def __init__(self, result: int) -> None:
        self.initialize = FakeFunction(result)
        self.uninitialize = FakeFunction()
        self.CoInitializeEx = self.initialize
        self.CoUninitialize = self.uninitialize


class PidWritingFunction:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.calls: list[object] = []
        self.argtypes: object = None
        self.restype: object = None

    def __call__(self, hwnd: object, pid_ref: Any) -> int:
        self.calls.append(hwnd)
        pid_ref._obj.value = self.pid
        return 1


class ProcessTimesFunction:
    def __init__(self, create_time: int, *, succeed: bool = True) -> None:
        self.create_time = create_time
        self.succeed = succeed
        self.calls = 0
        self.argtypes: object = None
        self.restype: object = None

    def __call__(self, handle: object, creation: Any, *rest: Any) -> bool:
        self.calls += 1
        if not self.succeed:
            return False
        creation._obj.dwLowDateTime = self.create_time & 0xFFFFFFFF
        creation._obj.dwHighDateTime = self.create_time >> 32
        return True


class FakeUser32Library:
    def __init__(self, root: int, pid: int) -> None:
        self.GetAncestor = FakeFunction(root)
        self.GetWindowThreadProcessId = PidWritingFunction(pid)


class FakeKernel32Library:
    def __init__(
        self,
        *,
        handle: int,
        create_time: int,
        times_succeed: bool = True,
    ) -> None:
        self.OpenProcess = FakeFunction(handle)
        self.GetProcessTimes = ProcessTimesFunction(create_time, succeed=times_succeed)
        self.CloseHandle = FakeFunction(True)


class TrackedPointer:
    def __init__(self, name: str, events: list[str]) -> None:
        self.name = name
        self.events = events

    def Release(self) -> None:
        raise AssertionError("manual Release must never be called")

    def __del__(self) -> None:
        self.events.append(f"release:{self.name}")


class TrackedAutomation(TrackedPointer):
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

    def GetFocusedElement(self) -> TrackedElement:
        return TrackedElement(self.events)


class TrackedElement(TrackedPointer):
    def __init__(self, events: list[str]) -> None:
        super().__init__("focused", events)

    CurrentControlType = 50004
    CurrentName = "Editor"
    CurrentIsPassword = True
    CurrentNativeWindowHandle = 10
    CurrentProcessId = 20

    def GetRuntimeId(self) -> tuple[int, ...]:
        return (42, 7)

    # Observe-only capture proceeds past the password flag; return no
    # pattern so rich reads degrade without creating tracked wrappers.
    def GetCurrentPatternAs(self, pattern_id: int, interface_id: object) -> None:
        del pattern_id, interface_id


class StaticUiaCapture:
    def __init__(self, available: bool) -> None:
        self.available = available

    @property
    def preload_diagnostic(self) -> str:
        return ""

    def capture_focus(
        self,
        deadline_monotonic: float,
        active_window: WindowRef | None,
        compare_window_refs: object,
    ) -> UiaFocusCaptureResult:
        del deadline_monotonic, active_window, compare_window_refs
        return UiaFocusCaptureResult(
            focus=FocusContext(role="edit (50004)"),
            obtained=True,
        )


class RaisingUiaCapture:
    available = True
    preload_diagnostic = ""

    def capture_focus(
        self,
        deadline_monotonic: float,
        active_window: WindowRef | None,
        compare_window_refs: object,
    ) -> UiaFocusCaptureResult:
        del deadline_monotonic, active_window, compare_window_refs
        raise RuntimeError("provider boom")
