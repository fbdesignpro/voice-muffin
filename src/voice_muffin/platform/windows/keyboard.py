# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Windows SendInput keyboard backend.

Known limitation: SendInput cannot reach elevated windows from a non-elevated
process, and some games or remote clients that use raw input may ignore it.
"""

from __future__ import annotations

import ctypes
import threading
import time
from collections.abc import Callable, Iterable
from ctypes import wintypes
from dataclasses import dataclass
from typing import Literal, Protocol, TypeAlias, cast

from voice_muffin.commands.model import (
    MAX_MOUSE_WHEEL_NOTCHES,
    Chord,
    ModifierName,
    MouseButton,
    MouseWheelDirection,
)
from voice_muffin.platform.base import ExecutionInterrupted, UnsupportedOperationError
from voice_muffin.platform.windows.input_marker import generate_input_marker

ULONG_PTR = ctypes.c_ulonglong if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000
WHEEL_DELTA = 120

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79
PER_MONITOR_AWARE_V2 = -4

VK_BACK = 0x08
VK_TAB = 0x09
VK_RETURN = 0x0D
VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12
VK_ESCAPE = 0x1B
VK_SPACE = 0x20
VK_PRIOR = 0x21
VK_NEXT = 0x22
VK_END = 0x23
VK_HOME = 0x24
VK_LEFT = 0x25
VK_UP = 0x26
VK_RIGHT = 0x27
VK_DOWN = 0x28
VK_DELETE = 0x2E
VK_LWIN = 0x5B
VK_NUMPAD0 = 0x60
VK_ADD = 0x6B
VK_SUBTRACT = 0x6D
VK_F1 = 0x70
VK_OEM_1 = 0xBA
VK_OEM_PLUS = 0xBB
VK_OEM_COMMA = 0xBC
VK_OEM_MINUS = 0xBD
VK_OEM_PERIOD = 0xBE
VK_OEM_2 = 0xBF
VK_OEM_4 = 0xDB
VK_OEM_6 = 0xDD
VK_OEM_7 = 0xDE

_MODIFIER_ORDER: tuple[ModifierName, ...] = ("ctrl", "shift", "alt", "win")
_MODIFIER_VKS: dict[ModifierName, int] = {
    "ctrl": VK_CONTROL,
    "shift": VK_SHIFT,
    "alt": VK_MENU,
    "win": VK_LWIN,
}

_SPECIAL_KEY_VKS: dict[str, int] = {
    "backspace": VK_BACK,
    "tab": VK_TAB,
    "enter": VK_RETURN,
    "escape": VK_ESCAPE,
    "space": VK_SPACE,
    "pgup": VK_PRIOR,
    "pgdown": VK_NEXT,
    "end": VK_END,
    "home": VK_HOME,
    "left": VK_LEFT,
    "up": VK_UP,
    "right": VK_RIGHT,
    "down": VK_DOWN,
    "del": VK_DELETE,
    "ctrl": VK_CONTROL,
    "shift": VK_SHIFT,
    "alt": VK_MENU,
    "win": VK_LWIN,
    "npadd": VK_ADD,
    "npsub": VK_SUBTRACT,
    "quote": VK_OEM_7,
    "lbracket": VK_OEM_4,
    "rbracket": VK_OEM_6,
    "comma": VK_OEM_COMMA,
    "period": VK_OEM_PERIOD,
    "slash": VK_OEM_2,
    "minus": VK_OEM_MINUS,
    "equal": VK_OEM_PLUS,
}

_EXTENDED_KEYS = frozenset(
    {
        VK_PRIOR,
        VK_NEXT,
        VK_END,
        VK_HOME,
        VK_LEFT,
        VK_UP,
        VK_RIGHT,
        VK_DOWN,
        VK_DELETE,
        VK_LWIN,
    }
)

_MOUSE_FLAGS: dict[MouseButton, tuple[int, int]] = {
    "left": (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
    "right": (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
    "middle": (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
}


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_ulong),
        ("wParamL", ctypes.c_ushort),
        ("wParamH", ctypes.c_ushort),
    ]


class INPUTUNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_ulong),
        ("union", INPUTUNION),
    ]


_win_dll = getattr(ctypes, "WinDLL", None)
_get_last_error: Callable[[], int] = getattr(ctypes, "get_last_error", lambda: 0)
_user32 = None
if _win_dll is None:
    SendInput = None
else:
    _user32 = _win_dll("user32", use_last_error=True)
    SendInput = _user32.SendInput
    SendInput.argtypes = (ctypes.c_uint, ctypes.POINTER(INPUT), ctypes.c_int)
    SendInput.restype = ctypes.c_uint
    _user32.GetSystemMetrics.argtypes = (ctypes.c_int,)
    _user32.GetSystemMetrics.restype = ctypes.c_int
    _user32.GetForegroundWindow.argtypes = ()
    _user32.GetForegroundWindow.restype = wintypes.HWND
    _user32.GetWindowRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
    _user32.GetWindowRect.restype = wintypes.BOOL


SendInputCallable = Callable[[int, object, int], int]
VirtualScreenReader = Callable[[], tuple[int, int, int, int]]
ForegroundWindowBoundsReader = Callable[[], tuple[int, int, int, int] | None]
SemanticKey: TypeAlias = Literal["left", "right", "shift"]
KeyEventDirection: TypeAlias = Literal["down", "up"]


class ThreadDpiAwareness(Protocol):
    def enter_per_monitor_v2(self) -> object: ...

    def restore(self, previous: object) -> None: ...

INPUT_CLEANUP_RECOVERY_GUIDANCE = (
    "Voice Muffin stopped platform effects because neutral input cleanup could "
    "not be confirmed. Restore or verify neutral keyboard and mouse state "
    "manually (for ALT, physically press and release ALT is one option), then "
    "fully exit Voice Muffin and start a new process. Restart alone does not "
    "prove the OS input state is neutral."
)


@dataclass(frozen=True)
class SendInputResult:
    requested: int
    inserted: int
    error_code: int = 0

    def __post_init__(self) -> None:
        if self.requested < 0:
            raise ValueError("requested must be non-negative")
        if not 0 <= self.inserted <= self.requested:
            raise ValueError("inserted must be between zero and requested")

    @property
    def complete(self) -> bool:
        return self.inserted == self.requested


@dataclass(frozen=True)
class MouseWheelTargeting:
    """Observed pointer targeting for one admitted foreground-centered wheel batch."""

    pointer_moved: bool
    x: int | None = None
    y: int | None = None
    fallback_reason: str | None = None

    def __post_init__(self) -> None:
        if type(self.pointer_moved) is not bool:
            raise TypeError("wheel targeting pointer_moved must be a boolean")
        if self.pointer_moved:
            if type(self.x) is not int or type(self.y) is not int:
                raise ValueError("moved wheel targeting requires integer coordinates")
            if self.fallback_reason is not None:
                raise ValueError("moved wheel targeting cannot carry a fallback reason")
            return
        if self.x is not None or self.y is not None:
            raise ValueError("wheel fallback cannot claim pointer coordinates")
        if not isinstance(self.fallback_reason, str) or not self.fallback_reason:
            raise ValueError("wheel fallback requires a reason")


@dataclass(frozen=True)
class KeyboardTextDelivery:
    status: Literal[
        "complete",
        "partial",
        "indeterminate",
        "failed",
        "cancelled",
        "timeout",
    ]
    termination: Literal[
        "none",
        "cancelled",
        "timeout",
        "os_error",
        "short_submission",
        "internal_error",
    ]
    utf16_units_total: int
    utf16_units_confirmed: int
    submission_batches: int
    cleanup_confirmed: bool = True
    details: str = ""

    def __post_init__(self) -> None:
        if self.status not in {
            "complete",
            "partial",
            "indeterminate",
            "failed",
            "cancelled",
            "timeout",
        }:
            raise ValueError("keyboard text status is invalid")
        if self.termination not in {
            "none",
            "cancelled",
            "timeout",
            "os_error",
            "short_submission",
            "internal_error",
        }:
            raise ValueError("keyboard text termination is invalid")
        for name in (
            "utf16_units_total",
            "utf16_units_confirmed",
            "submission_batches",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(
                    f"keyboard text {name} must be non-negative"
                )
        if type(self.cleanup_confirmed) is not bool:
            raise TypeError(
                "keyboard text cleanup confirmation must be a boolean"
            )
        if not (
            0
            <= self.utf16_units_confirmed
            <= self.utf16_units_total
        ):
            raise ValueError("keyboard text UTF-16 progress is invalid")
        if self.status == "complete" and (
            self.termination != "none"
            or self.utf16_units_confirmed != self.utf16_units_total
        ):
            raise ValueError("complete keyboard text delivery is inconsistent")
        if self.status != "complete" and self.termination == "none":
            raise ValueError(
                "noncomplete keyboard text delivery requires a termination"
            )
        if self.status == "partial" and self.utf16_units_confirmed <= 0:
            raise ValueError(
                "partial keyboard text delivery requires progress"
            )
        if self.status in {"failed", "cancelled", "timeout"} and (
            self.utf16_units_confirmed != 0
        ):
            raise ValueError(
                f"{self.status} keyboard text delivery cannot claim progress"
            )
        if (
            self.status == "cancelled"
            and self.termination != "cancelled"
        ) or (
            self.status == "timeout"
            and self.termination != "timeout"
        ):
            raise ValueError(
                "keyboard cancellation/timeout termination is inconsistent"
            )


@dataclass(frozen=True)
class MarkedKeyEvent:
    key: SemanticKey
    direction: KeyEventDirection


class SendInputError(OSError):
    """A typed partial-insertion failure with neutralization diagnostics."""

    def __init__(
        self,
        result: SendInputResult,
        requested_roles: tuple[str, ...],
        *,
        cleanup_roles: tuple[str, ...] = (),
        cleanup_result: SendInputResult | None = None,
    ) -> None:
        self.result = result
        self.requested_roles = requested_roles
        self.inserted_roles = requested_roles[: result.inserted]
        self.cleanup_roles = cleanup_roles
        self.cleanup_result = cleanup_result
        detail = (
            f"SendInput inserted {result.inserted} of {result.requested} records "
            f"(error={result.error_code})"
        )
        if cleanup_roles:
            if cleanup_result is None:
                detail = f"{detail}; cleanup not attempted"
            else:
                detail = (
                    f"{detail}; cleanup inserted {cleanup_result.inserted} of "
                    f"{cleanup_result.requested} records"
                )
        super().__init__(result.error_code, detail)

    @property
    def cleanup_confirmed(self) -> bool:
        if not self.cleanup_roles:
            return True
        return self.cleanup_result is not None and self.cleanup_result.complete

    def with_cleanup(
        self,
        cleanup_roles: tuple[str, ...],
        cleanup_result: SendInputResult,
    ) -> SendInputError:
        return SendInputError(
            self.result,
            self.requested_roles,
            cleanup_roles=cleanup_roles,
            cleanup_result=cleanup_result,
        )


def format_send_input_error(error: SendInputError) -> str:
    inserted_roles = ",".join(error.inserted_roles) or "none"
    cleanup_roles = ",".join(error.cleanup_roles) or "none"
    cleanup_result = error.cleanup_result
    cleanup_requested = cleanup_result.requested if cleanup_result is not None else 0
    cleanup_inserted = cleanup_result.inserted if cleanup_result is not None else 0
    cleanup_error = cleanup_result.error_code if cleanup_result is not None else 0
    return (
        f"requested_records={error.result.requested}; "
        f"inserted_records={error.result.inserted}; "
        f"send_error={error.result.error_code}; "
        f"inserted_roles={inserted_roles}; "
        f"cleanup_required={str(bool(error.cleanup_roles)).lower()}; "
        f"cleanup_roles={cleanup_roles}; "
        f"cleanup_attempted={str(cleanup_result is not None).lower()}; "
        f"cleanup_requested_records={cleanup_requested}; "
        f"cleanup_inserted_records={cleanup_inserted}; "
        f"cleanup_error={cleanup_error}; "
        f"cleanup_confirmed={str(error.cleanup_confirmed).lower()}"
    )


class KeyboardController:
    def __init__(
        self,
        marker: int | None = None,
        *,
        send_input: SendInputCallable | None = None,
        get_last_error: Callable[[], int] = _get_last_error,
        virtual_screen_reader: VirtualScreenReader | None = None,
        foreground_window_bounds_reader: ForegroundWindowBoundsReader | None = None,
        dpi_awareness: ThreadDpiAwareness | None = None,
        key_state_reader: Callable[[int], int] | None = None,
        key_down_observer: Callable[[int], None] | None = None,
    ) -> None:
        self._marker = marker if marker is not None else generate_input_marker()
        _validate_marker(self._marker)
        self._send_input_api = (
            send_input if send_input is not None else cast(SendInputCallable | None, SendInput)
        )
        self._get_last_error = get_last_error
        self._virtual_screen_reader = virtual_screen_reader or _read_virtual_screen
        self._foreground_window_bounds_reader = (
            foreground_window_bounds_reader or _read_foreground_window_bounds
        )
        self._dpi_awareness = dpi_awareness or _default_thread_dpi_awareness()
        self._key_state_reader = key_state_reader or _read_key_state
        self._key_down_observer = key_down_observer
        self._input_started = False
        self._held_modifiers: set[ModifierName] = set()

    @property
    def input_marker(self) -> int:
        return self._marker

    @property
    def held_modifiers(self) -> frozenset[ModifierName]:
        return frozenset(self._held_modifiers)

    @property
    def available(self) -> bool:
        return self._send_input_api is not None

    def bind_input_marker(self, marker: int) -> None:
        """Bind this controller to its backend before any input is attempted."""

        _validate_marker(marker)
        if self._input_started or self._held_modifiers:
            raise RuntimeError("cannot replace an input marker after input has started")
        self._marker = marker

    def tap_chord(
        self,
        chord: Chord,
        repeat: int = 1,
        interval_ms: int = 0,
        cancel: threading.Event | None = None,
    ) -> None:
        if repeat < 1:
            return

        vk = _virtual_key(chord.key)
        # Modifiers held before this chord (a persistent hold step) must survive it.
        held_before = frozenset(self._held_modifiers)
        try:
            self._press_chord_modifiers(chord.mods)
            for index in range(repeat):
                if index and cancel is not None and cancel.is_set():
                    raise ExecutionInterrupted(f"interrupted at repeat {index} of {repeat}")
                self._tap_vk(vk)
                if interval_ms and index < repeat - 1:
                    if cancel is None:
                        time.sleep(interval_ms / 1000)
                    elif cancel.wait(interval_ms / 1000):
                        raise ExecutionInterrupted(
                            f"interrupted at repeat {index + 1} of {repeat}"
                        )
        finally:
            # Release every modifier this chord pressed, even when a later press
            # in the same chord failed; a stale held entry blocks all later text.
            self._release_chord_modifiers(
                mod
                for mod in _MODIFIER_ORDER
                if mod in self._held_modifiers and mod not in held_before
            )

    def type_text(self, text: str) -> None:
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        for char in normalized:
            if char == "\n":
                self.tap_chord(Chord(key="enter"))
                continue
            for code_unit in _utf16_code_units(char):
                self._send_unicode_code_unit(code_unit)

    def deliver_text(
        self,
        text: str,
        *,
        cancel: threading.Event | None,
        deadline_monotonic: float,
        chunk_utf16_units: int,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> KeyboardTextDelivery:
        """Submit bounded scalar-safe batches with one absolute deadline."""

        if not isinstance(text, str) or not text:
            raise ValueError("interruptible text delivery requires nonempty text")
        if (
            not isinstance(chunk_utf16_units, int)
            or isinstance(chunk_utf16_units, bool)
            or chunk_utf16_units <= 0
        ):
            raise ValueError("text delivery chunk size must be positive")
        segments = _text_delivery_segments(text, self._marker)
        total_units = sum(segment[0] for segment in segments)
        confirmed_units = 0
        batches = 0
        cursor = 0
        while cursor < len(segments):
            if cancel is not None and cancel.is_set():
                return KeyboardTextDelivery(
                    "partial" if confirmed_units else "cancelled",
                    "cancelled",
                    total_units,
                    confirmed_units,
                    batches,
                    details="cancelled before the next text submission",
                )
            if monotonic() >= deadline_monotonic:
                return KeyboardTextDelivery(
                    "partial" if confirmed_units else "timeout",
                    "timeout",
                    total_units,
                    confirmed_units,
                    batches,
                    details="text effect deadline reached before submission",
                )

            batch: list[tuple[int, tuple[INPUT, ...]]] = []
            batch_units = 0
            while cursor < len(segments):
                segment = segments[cursor]
                units = segment[0]
                if batch and batch_units + units > chunk_utf16_units:
                    break
                batch.append(segment)
                batch_units += units
                cursor += 1
                if batch_units >= chunk_utf16_units:
                    break
            records = tuple(
                record
                for _, segment_records in batch
                for record in segment_records
            )
            record_boundaries: dict[int, int] = {}
            record_count = 0
            unit_count = 0
            for units, segment_records in batch:
                record_count += len(segment_records)
                unit_count += units
                record_boundaries[record_count] = unit_count

            self._input_started = True
            result = self._call_send_input(records)
            batches += 1
            if result.complete:
                confirmed_units += batch_units
                continue

            cleanup_records = _neutralizers_for_prefix(
                records[: result.inserted]
            )
            cleanup_result = (
                self._call_send_input(cleanup_records)
                if cleanup_records
                else None
            )
            cleanup_confirmed = (
                cleanup_result is None or cleanup_result.complete
            )
            aligned_units = record_boundaries.get(result.inserted)
            if aligned_units is None:
                status: Literal[
                    "partial",
                    "indeterminate",
                    "failed",
                ] = "indeterminate"
            elif aligned_units == 0:
                status = "failed"
            else:
                confirmed_units += aligned_units
                status = "partial"
            if result.inserted == 0:
                status = "partial" if confirmed_units else "failed"
            termination: Literal["os_error", "short_submission"] = (
                "os_error" if result.error_code else "short_submission"
            )
            return KeyboardTextDelivery(
                status,
                termination,
                total_units,
                confirmed_units,
                batches,
                cleanup_confirmed=cleanup_confirmed,
                details=(
                    f"SendInput inserted {result.inserted} of "
                    f"{result.requested} text records "
                    f"(error={result.error_code})"
                ),
            )

        return KeyboardTextDelivery(
            "complete",
            "none",
            total_units,
            confirmed_units,
            batches,
            details=(
                f"confirmed {confirmed_units} UTF-16 units in "
                f"{batches} submission batches"
            ),
        )

    def modifier_down(self, mod: ModifierName) -> None:
        if mod in self._held_modifiers:
            return
        self._key_down(_MODIFIER_VKS[mod])
        self._held_modifiers.add(mod)

    def modifier_up(self, mod: ModifierName) -> None:
        if mod not in self._held_modifiers:
            return
        record = _keyboard_input(_MODIFIER_VKS[mod], KEYEVENTF_KEYUP, self._marker)
        try:
            self._send_input([record])
        except SendInputError as error:
            if error.result.inserted != 0:
                raise
            cleanup_result = self._call_send_input((record,))
            enriched = error.with_cleanup((f"{mod}_up",), cleanup_result)
            if enriched.cleanup_confirmed:
                self._held_modifiers.remove(mod)
            raise enriched from error
        else:
            self._held_modifiers.remove(mod)

    def click_mouse(self, button: MouseButton, *, click_count: int = 1) -> None:
        """Click in place; a double click submits both pairs in one marked batch."""

        try:
            down_flag, up_flag = _MOUSE_FLAGS[button]
        except KeyError as exc:
            raise UnsupportedOperationError(f"Unsupported mouse button: {button!r}") from exc
        if type(click_count) is not int or click_count not in {1, 2}:
            raise ValueError("mouse click count must be one or two")

        records: list[INPUT] = []
        for _ in range(click_count):
            records.extend((_mouse_input(down_flag, self._marker), _mouse_input(up_flag, self._marker)))
        self._send_input(records)

    def wheel_mouse(
        self,
        direction: MouseWheelDirection,
        notches: int = 1,
        *,
        interval_ms: int = 0,
        cancel: threading.Event | None = None,
    ) -> None:
        """Submit paced one-notch records without moving the pointer or changing modifiers."""
        notch_records = _wheel_inputs(direction, notches, self._marker)
        self._send_wheel_notches(notch_records, interval_ms, cancel)

    def wheel_mouse_at_foreground_center(
        self,
        direction: MouseWheelDirection,
        notches: int = 1,
        *,
        interval_ms: int = 0,
        cancel: threading.Event | None = None,
    ) -> MouseWheelTargeting:
        """Move to the live foreground window center with the first notch, then pace the rest."""

        wheel_inputs = _wheel_inputs(direction, notches, self._marker)
        try:
            previous_dpi = self._dpi_awareness.enter_per_monitor_v2()
        except (OSError, RuntimeError):
            # Geometry is optional for scroll commands; wheel in place before any input.
            self._send_wheel_notches(wheel_inputs, interval_ms, cancel)
            return MouseWheelTargeting(False, fallback_reason="dpi_awareness_unavailable")

        targeting = MouseWheelTargeting(False, fallback_reason="window_bounds_unavailable")
        records: list[INPUT] = [wheel_inputs[0]]
        try:
            try:
                bounds = self._foreground_window_bounds_reader()
            except _PointerTargetUnavailable as error:
                targeting = MouseWheelTargeting(False, fallback_reason=error.reason)
            except (OSError, RuntimeError, TypeError, ValueError):
                targeting = MouseWheelTargeting(False, fallback_reason="window_bounds_error")
            else:
                point, reason = self._foreground_center_point(bounds)
                if point is None:
                    targeting = MouseWheelTargeting(False, fallback_reason=reason)
                else:
                    x, y, absolute_x, absolute_y = point
                    records.insert(
                        0,
                        _mouse_input(
                            MOUSEEVENTF_MOVE
                            | MOUSEEVENTF_ABSOLUTE
                            | MOUSEEVENTF_VIRTUALDESK,
                            self._marker,
                            dx=absolute_x,
                            dy=absolute_y,
                        ),
                    )
                    targeting = MouseWheelTargeting(True, x=x, y=y)

            # Geometry failures send the first notch without a move before submission;
            # SendInput failures must propagate without a duplicate fallback batch.
            self._send_input(records)
        finally:
            self._dpi_awareness.restore(previous_dpi)
        # Later notches carry no coordinates, so they need no DPI scope.
        self._send_wheel_notches(wheel_inputs[1:], interval_ms, cancel, already_sent=1)
        return targeting

    def _send_wheel_notches(
        self,
        notch_records: list[INPUT],
        interval_ms: int,
        cancel: threading.Event | None,
        *,
        already_sent: int = 0,
    ) -> None:
        """Submit one notch per SendInput call, with a cancellable pause before each later one."""

        total = already_sent + len(notch_records)
        for index, record in enumerate(notch_records, start=already_sent):
            if index:
                if cancel is None:
                    time.sleep(interval_ms / 1000)
                elif cancel.wait(interval_ms / 1000):
                    raise ExecutionInterrupted(f"interrupted at notch {index} of {total}")
            self._send_input((record,))

    def _foreground_center_point(
        self,
        bounds: tuple[int, int, int, int] | None,
    ) -> tuple[tuple[int, int, int, int] | None, str]:
        """Resolve one physical center and its normalized absolute coordinates."""

        if bounds is None:
            return None, "window_bounds_unavailable"
        if not isinstance(bounds, tuple) or len(bounds) != 4 or any(
            type(value) is not int for value in bounds
        ):
            return None, "window_bounds_invalid"
        left, top, right, bottom = bounds
        if right <= left or bottom <= top:
            return None, "window_bounds_invalid"

        center_x = left + (right - left) // 2
        center_y = top + (bottom - top) // 2
        try:
            virtual_left, virtual_top, width, height = self._virtual_screen_reader()
            target_x = min(max(center_x, virtual_left), virtual_left + width - 1)
            target_y = min(max(center_y, virtual_top), virtual_top + height - 1)
            absolute_x, absolute_y = normalize_virtual_screen_point(
                target_x,
                target_y,
                left=virtual_left,
                top=virtual_top,
                width=width,
                height=height,
            )
        except (OSError, RuntimeError, TypeError, ValueError):
            return None, "virtual_screen_unavailable"
        return (target_x, target_y, absolute_x, absolute_y), ""

    def click_mouse_at(
        self, x: int, y: int, button: MouseButton = "left", *,
        click_count: int = 1, modifiers: tuple[ModifierName, ...] = (),
    ) -> None:
        """Move to one physical virtual-screen pixel and click in one batch."""

        try:
            down_flag, up_flag = _MOUSE_FLAGS[button]
        except KeyError as exc:
            raise UnsupportedOperationError(
                f"Unsupported mouse button: {button!r}"
            ) from exc
        if type(click_count) is not int or click_count not in {1, 2}:
            raise ValueError("coordinate click count must be one or two")
        if len(set(modifiers)) != len(modifiers) or any(
            mod not in {"ctrl", "shift", "alt"} for mod in modifiers
        ):
            raise ValueError("unsupported or repeated coordinate modifier")
        # Do not release modifiers already held by the user or a prior voice command.
        pressed = tuple(
            mod for mod in modifiers if mod not in self._held_modifiers
            and not self._key_state_reader(_MODIFIER_VKS[mod]) & 0x8000
        )
        tail = [_keyboard_input(_MODIFIER_VKS[mod], 0, self._marker) for mod in pressed]
        for _ in range(click_count):
            tail.extend((_mouse_input(down_flag, self._marker), _mouse_input(up_flag, self._marker)))
        tail.extend(_keyboard_input(_MODIFIER_VKS[mod], KEYEVENTF_KEYUP, self._marker)
                    for mod in reversed(pressed))
        self._mouse_at(x, y, tail)

    def move_mouse_at(self, x: int, y: int) -> None:
        self._mouse_at(x, y, [])

    def _mouse_at(self, x: int, y: int, tail: list[INPUT]) -> None:
        """Keep move, optional modifiers and all click pairs in one marked batch."""
        # SendInput maps absolute coordinates using the calling thread's DPI
        # context, so physical bounds and injection must share the same PMv2 scope.
        previous_dpi = self._dpi_awareness.enter_per_monitor_v2()
        try:
            left, top, width, height = self._virtual_screen_reader()
            absolute_x, absolute_y = normalize_virtual_screen_point(
                x,
                y,
                left=left,
                top=top,
                width=width,
                height=height,
            )
            self._send_input(
                [
                    _mouse_input(
                        MOUSEEVENTF_MOVE
                        | MOUSEEVENTF_ABSOLUTE
                        | MOUSEEVENTF_VIRTUALDESK,
                        self._marker,
                        dx=absolute_x,
                        dy=absolute_y,
                    ),
                    *tail,
                ]
            )
        finally:
            self._dpi_awareness.restore(previous_dpi)

    def send_marked_key_events(
        self,
        events: Iterable[MarkedKeyEvent],
    ) -> SendInputResult:
        """Send one validated semantic Left/Right/Shift batch with this marker."""

        records: list[INPUT] = []
        for event in events:
            if not isinstance(event, MarkedKeyEvent):
                raise TypeError("semantic key events must be MarkedKeyEvent values")
            if event.key not in {"left", "right", "shift"}:
                raise ValueError(f"unsupported semantic key: {event.key!r}")
            if event.direction not in {"down", "up"}:
                raise ValueError(
                    f"unsupported semantic key direction: {event.direction!r}"
                )
            flags = KEYEVENTF_KEYUP if event.direction == "up" else 0
            records.append(_keyboard_input(_virtual_key(event.key), flags, self._marker))
        if not records:
            raise ValueError("semantic key event sequence must not be empty")
        return self._send_input(records)

    def _press_chord_modifiers(self, mods: Iterable[ModifierName]) -> tuple[ModifierName, ...]:
        pressed: list[ModifierName] = []
        requested = set(mods)
        for mod in _MODIFIER_ORDER:
            if mod in requested and mod not in self._held_modifiers:
                self.modifier_down(mod)
                pressed.append(mod)
        return tuple(pressed)

    def _release_chord_modifiers(self, mods: Iterable[ModifierName]) -> None:
        # Keep releasing after one failure so a single bad key-up cannot strand
        # the remaining modifiers; the first error is re-raised afterwards.
        first_error: Exception | None = None
        for mod in reversed(tuple(mods)):
            try:
                self.modifier_up(mod)
            except Exception as exc:  # noqa: BLE001 - every modifier must be attempted
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def _tap_vk(self, vk: int) -> None:
        self._send_input(
            [
                _keyboard_input(vk, 0, self._marker),
                _keyboard_input(vk, KEYEVENTF_KEYUP, self._marker),
            ]
        )

    def _key_down(self, vk: int) -> None:
        self._send_input([_keyboard_input(vk, 0, self._marker)])

    def _key_up(self, vk: int) -> None:
        self._send_input([_keyboard_input(vk, KEYEVENTF_KEYUP, self._marker)])

    def _send_unicode_code_unit(self, code_unit: int) -> None:
        self._send_input(
            [
                _unicode_input(code_unit, 0, self._marker),
                _unicode_input(code_unit, KEYEVENTF_KEYUP, self._marker),
            ]
        )

    def _send_input(self, inputs: Iterable[INPUT]) -> SendInputResult:
        records = tuple(inputs)
        self._input_started = True
        result = self._call_send_input(records)
        if result.complete:
            return result

        cleanup_records = _neutralizers_for_prefix(records[: result.inserted])
        cleanup_roles = tuple(_input_role(record) for record in cleanup_records)
        cleanup_result = (
            self._call_send_input(cleanup_records) if cleanup_records else None
        )
        raise SendInputError(
            result,
            tuple(_input_role(record) for record in records),
            cleanup_roles=cleanup_roles,
            cleanup_result=cleanup_result,
        )

    def _call_send_input(self, records: tuple[INPUT, ...]) -> SendInputResult:
        if self._send_input_api is None:
            raise UnsupportedOperationError("Windows SendInput is unavailable on this platform")

        if not records:
            return SendInputResult(0, 0)
        array_type = INPUT * len(records)
        inserted = int(
            self._send_input_api(len(records), array_type(*records), ctypes.sizeof(INPUT))
        )
        error = self._get_last_error() if inserted != len(records) else 0
        result = SendInputResult(len(records), inserted, error)
        # A failed operation may still have inserted a prefix; count those downs too.
        count = sum(
            record.type == INPUT_KEYBOARD
            and not record.union.ki.dwFlags & KEYEVENTF_KEYUP
            for record in records[:inserted]
        )
        if count and self._key_down_observer is not None:
            try:
                self._key_down_observer(count)
            except Exception:  # noqa: BLE001, S110 -- reporting cannot break input cleanup.
                pass
        return result


class _PointerTargetUnavailable(RuntimeError):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def _read_foreground_window_bounds() -> tuple[int, int, int, int]:
    """Read the live foreground window's outer bounds in the caller's DPI scope."""

    if _user32 is None:
        raise _PointerTargetUnavailable("foreground_api_unavailable")
    hwnd = _user32.GetForegroundWindow()
    raw_hwnd = getattr(hwnd, "value", hwnd)
    if not int(raw_hwnd or 0):
        raise _PointerTargetUnavailable("foreground_unavailable")
    rect = wintypes.RECT()
    if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        raise _PointerTargetUnavailable("window_bounds_unavailable")
    return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)


def _wheel_inputs(
    direction: MouseWheelDirection,
    notches: int,
    marker: int,
) -> list[INPUT]:
    """Validate and construct one marked vertical-wheel record per notch."""

    if direction not in {"up", "down"}:
        raise UnsupportedOperationError(f"Unsupported mouse wheel direction: {direction!r}")
    if type(notches) is not int:
        raise TypeError("mouse wheel notches must be an integer")
    if not 1 <= notches <= MAX_MOUSE_WHEEL_NOTCHES:
        raise ValueError(
            f"mouse wheel notches must be between 1 and {MAX_MOUSE_WHEEL_NOTCHES}"
        )
    delta = WHEEL_DELTA if direction == "up" else -WHEEL_DELTA
    # Callers pace these one per SendInput call. A single batch of ~20+ overflows
    # Windows' mouse input buffer (notches silently dropped, system beep), and one
    # summed-delta record scrolls Chromium-based apps such as Claude far less.
    return [
        _mouse_input(MOUSEEVENTF_WHEEL, marker, mouse_data=delta)
        for _ in range(notches)
    ]


def _read_key_state(vk: int) -> int:
    if _user32 is None:
        return 0
    return int(_user32.GetAsyncKeyState(vk))


def _virtual_key(key: str) -> int:
    if len(key) == 1 and ("a" <= key <= "z" or "0" <= key <= "9"):
        return ord(key.upper())
    if key.startswith("f") and key[1:].isdecimal():
        number = int(key[1:])
        if 1 <= number <= 24:
            return VK_F1 + number - 1
    if key.startswith("np") and key[2:].isdecimal():
        number = int(key[2:])
        if 0 <= number <= 9:
            return VK_NUMPAD0 + number

    vk = _SPECIAL_KEY_VKS.get(key)
    if vk is None:
        raise UnsupportedOperationError(f"Unsupported key: {key!r}")
    return vk


def _keyboard_input(vk: int, flags: int, marker: int) -> INPUT:
    if vk in _EXTENDED_KEYS:
        flags |= KEYEVENTF_EXTENDEDKEY
    return INPUT(
        type=INPUT_KEYBOARD,
        union=INPUTUNION(
            ki=KEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags, time=0, dwExtraInfo=marker)
        ),
    )


def _unicode_input(code_unit: int, flags: int, marker: int) -> INPUT:
    return INPUT(
        type=INPUT_KEYBOARD,
        union=INPUTUNION(
            ki=KEYBDINPUT(
                wVk=0,
                wScan=code_unit,
                dwFlags=KEYEVENTF_UNICODE | flags,
                time=0,
                dwExtraInfo=marker,
            )
        ),
    )


def _mouse_input(
    flags: int, marker: int, *, dx: int = 0, dy: int = 0, mouse_data: int = 0
) -> INPUT:
    return INPUT(
        type=INPUT_MOUSE,
        union=INPUTUNION(
            mi=MOUSEINPUT(
                dx=dx,
                dy=dy,
                # Wheel deltas are signed, but Win32 stores them in a 32-bit DWORD.
                mouseData=mouse_data & 0xFFFFFFFF,
                dwFlags=flags,
                time=0,
                dwExtraInfo=marker,
            )
        ),
    )


def _text_delivery_segments(
    text: str,
    marker: int,
) -> tuple[tuple[int, tuple[INPUT, ...]], ...]:
    """Return scalar-safe UTF-16 progress segments and their input records."""

    segments: list[tuple[int, tuple[INPUT, ...]]] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\r":
            units = 2 if index + 1 < len(text) and text[index + 1] == "\n" else 1
            if units == 2:
                index += 1
            segments.append(
                (
                    units,
                    (
                        _keyboard_input(VK_RETURN, 0, marker),
                        _keyboard_input(VK_RETURN, KEYEVENTF_KEYUP, marker),
                    ),
                )
            )
        elif char == "\n":
            segments.append(
                (
                    1,
                    (
                        _keyboard_input(VK_RETURN, 0, marker),
                        _keyboard_input(VK_RETURN, KEYEVENTF_KEYUP, marker),
                    ),
                )
            )
        else:
            code_units = _utf16_code_units(char)
            records = tuple(
                record
                for code_unit in code_units
                for record in (
                    _unicode_input(code_unit, 0, marker),
                    _unicode_input(code_unit, KEYEVENTF_KEYUP, marker),
                )
            )
            segments.append((len(code_units), records))
        index += 1
    return tuple(segments)


def _neutralizers_for_prefix(records: tuple[INPUT, ...]) -> tuple[INPUT, ...]:
    held: list[tuple[tuple[int, int, int], INPUT]] = []
    for record in records:
        transition = _input_transition(record)
        if transition is None:
            continue
        identity, is_down = transition
        if is_down:
            held.append((identity, record))
            continue
        for index in range(len(held) - 1, -1, -1):
            if held[index][0] == identity:
                held.pop(index)
                break

    return tuple(_neutralizer(record) for _, record in reversed(held))


def _input_transition(record: INPUT) -> tuple[tuple[int, int, int], bool] | None:
    if record.type == INPUT_KEYBOARD:
        keyboard = record.union.ki
        identity = (INPUT_KEYBOARD, int(keyboard.wVk), int(keyboard.wScan))
        return identity, not bool(keyboard.dwFlags & KEYEVENTF_KEYUP)
    if record.type != INPUT_MOUSE:
        return None

    flags = int(record.union.mi.dwFlags)
    pairs = (
        (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, 1),
        (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP, 2),
        (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP, 3),
    )
    for down_flag, up_flag, button in pairs:
        if flags & down_flag:
            return (INPUT_MOUSE, button, 0), True
        if flags & up_flag:
            return (INPUT_MOUSE, button, 0), False
    return None


def _neutralizer(record: INPUT) -> INPUT:
    if record.type == INPUT_KEYBOARD:
        keyboard = record.union.ki
        return INPUT(
            type=INPUT_KEYBOARD,
            union=INPUTUNION(
                ki=KEYBDINPUT(
                    wVk=keyboard.wVk,
                    wScan=keyboard.wScan,
                    dwFlags=keyboard.dwFlags | KEYEVENTF_KEYUP,
                    time=0,
                    dwExtraInfo=keyboard.dwExtraInfo,
                )
            ),
        )

    mouse = record.union.mi
    up_flags = {
        MOUSEEVENTF_LEFTDOWN: MOUSEEVENTF_LEFTUP,
        MOUSEEVENTF_RIGHTDOWN: MOUSEEVENTF_RIGHTUP,
        MOUSEEVENTF_MIDDLEDOWN: MOUSEEVENTF_MIDDLEUP,
    }
    for down_flag, up_flag in up_flags.items():
        if mouse.dwFlags & down_flag:
            return _mouse_input(up_flag, int(mouse.dwExtraInfo))
    raise ValueError("input record has no neutralizing release")


def _input_role(record: INPUT) -> str:
    if record.type == INPUT_KEYBOARD:
        keyboard = record.union.ki
        prefix = "unicode" if keyboard.dwFlags & KEYEVENTF_UNICODE else "keyboard"
        suffix = "up" if keyboard.dwFlags & KEYEVENTF_KEYUP else "down"
        return f"{prefix}_{suffix}"
    if record.type == INPUT_MOUSE:
        flags = int(record.union.mi.dwFlags)
        if flags & MOUSEEVENTF_WHEEL:
            return "mouse_wheel"
        if flags & MOUSEEVENTF_MOVE:
            return "mouse_move"
        if flags & (MOUSEEVENTF_LEFTDOWN | MOUSEEVENTF_RIGHTDOWN | MOUSEEVENTF_MIDDLEDOWN):
            return "mouse_down"
        if flags & (MOUSEEVENTF_LEFTUP | MOUSEEVENTF_RIGHTUP | MOUSEEVENTF_MIDDLEUP):
            return "mouse_up"
    return "input"


def normalize_virtual_screen_point(
    x: int,
    y: int,
    *,
    left: int,
    top: int,
    width: int,
    height: int,
) -> tuple[int, int]:
    """Map a physical pixel to SendInput's inclusive absolute coordinate domain."""

    for name, value in (("x", x), ("y", y), ("left", left), ("top", top)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"virtual-screen {name} must be an integer")
    for name, value in (("width", width), ("height", height)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"virtual-screen {name} must be an integer")
        if value <= 0:
            raise ValueError(f"virtual-screen {name} must be positive")
    return (
        _normalize_absolute_axis(x, left, width),
        _normalize_absolute_axis(y, top, height),
    )


def _normalize_absolute_axis(pixel: int, origin: int, size: int) -> int:
    relative = min(max(pixel - origin, 0), size - 1)
    if size == 1:
        return 0
    # Integer half-up rounding keeps both physical edges exactly at 0 and 65535.
    return (relative * 65535 + (size - 1) // 2) // (size - 1)


def _read_virtual_screen() -> tuple[int, int, int, int]:
    if _user32 is None:
        raise UnsupportedOperationError("Windows virtual-screen metrics are unavailable")
    bounds = (
        int(_user32.GetSystemMetrics(SM_XVIRTUALSCREEN)),
        int(_user32.GetSystemMetrics(SM_YVIRTUALSCREEN)),
        int(_user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)),
        int(_user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)),
    )
    if bounds[2] <= 0 or bounds[3] <= 0:
        raise OSError("virtual screen bounds are unavailable")
    return bounds


def _read_physical_virtual_screen() -> tuple[int, int, int, int]:
    """Read physical bounds while temporarily opting this thread into PMv2 DPI."""

    dpi_awareness = _default_thread_dpi_awareness()
    previous = dpi_awareness.enter_per_monitor_v2()
    try:
        return _read_virtual_screen()
    finally:
        dpi_awareness.restore(previous)


class _CtypesThreadDpiAwareness:
    def __init__(self, user32: object) -> None:
        setter = getattr(user32, "SetThreadDpiAwarenessContext", None)
        if setter is None:
            raise UnsupportedOperationError(
                "Windows per-monitor-v2 DPI awareness is unavailable"
            )
        setter.argtypes = (ctypes.c_void_p,)
        setter.restype = ctypes.c_void_p
        self._setter = setter

    def enter_per_monitor_v2(self) -> object:
        previous = self._setter(ctypes.c_void_p(PER_MONITOR_AWARE_V2))
        if not previous:
            raise OSError("SetThreadDpiAwarenessContext(PER_MONITOR_AWARE_V2) failed")
        return previous

    def restore(self, previous: object) -> None:
        raw = getattr(previous, "value", previous)
        if not isinstance(raw, int) or not raw:
            raise OSError("invalid previous thread DPI awareness context")
        if not self._setter(ctypes.c_void_p(raw)):
            raise OSError("SetThreadDpiAwarenessContext restore failed")


class _NoopThreadDpiAwareness:
    def enter_per_monitor_v2(self) -> object:
        return self

    def restore(self, previous: object) -> None:
        if previous is not self:
            raise OSError("invalid no-op thread DPI awareness context")


def _default_thread_dpi_awareness() -> ThreadDpiAwareness:
    if _user32 is None:
        return _NoopThreadDpiAwareness()
    return _CtypesThreadDpiAwareness(_user32)


def _validate_marker(marker: int) -> None:
    maximum = (1 << (ctypes.sizeof(ctypes.c_void_p) * 8)) - 1
    if not 0 < marker <= maximum:
        raise ValueError("input marker must be a nonzero pointer-sized integer")


def _utf16_code_units(char: str) -> tuple[int, ...]:
    encoded = char.encode("utf-16-le", errors="surrogatepass")
    return tuple(
        int.from_bytes(encoded[index : index + 2], "little")
        for index in range(0, len(encoded), 2)
    )
