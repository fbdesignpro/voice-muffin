# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol, TypeAlias

from voice_muffin.core.config import HotkeyBinding

HotkeyStatus: TypeAlias = Literal[
    "stopped",
    "registered",
    "unavailable",
    "registration_failed",
    "start_failed",
    "message_loop_failed",
]


@dataclass(frozen=True)
class HotkeyDiagnostics:
    status: HotkeyStatus
    binding: HotkeyBinding
    detail: str | None = None


class HotkeyListener(Protocol):
    def start(self) -> None: ...

    def stop(self) -> None: ...

    def diagnostics(self) -> HotkeyDiagnostics: ...


class UnavailableHotkeyListener:
    """Non-Windows listener preserving an explicit unavailability reason."""

    def __init__(self, binding: HotkeyBinding, reason: str) -> None:
        self._diagnostics = HotkeyDiagnostics(
            status="unavailable",
            binding=binding,
            detail=reason,
        )

    def start(self) -> None:
        return

    def stop(self) -> None:
        return

    def diagnostics(self) -> HotkeyDiagnostics:
        return self._diagnostics


def create_hotkey_listener(
    binding: HotkeyBinding,
    callback: Callable[[], None],
    *,
    platform_name: str | None = None,
) -> HotkeyListener:
    """Create the frontend-owned global-hotkey seam for this platform."""

    selected_platform = sys.platform if platform_name is None else platform_name
    if selected_platform != "win32":
        return UnavailableHotkeyListener(
            binding,
            f"global hotkeys are unavailable on platform {selected_platform}",
        )

    # Import lazily so config and headless tooling remain Windows-API-free.
    from voice_muffin.platform.windows.hotkey import WindowsHotkeyListener

    return WindowsHotkeyListener(binding, callback)


__all__ = [
    "HotkeyDiagnostics",
    "HotkeyListener",
    "HotkeyStatus",
    "UnavailableHotkeyListener",
    "create_hotkey_listener",
]
