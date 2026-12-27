# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal, Protocol, TypeAlias


class TrayState(StrEnum):
    OFF = "off"
    AWAKE = "awake"
    ASLEEP = "asleep"


class TrayIntent(StrEnum):
    SHOW_WINDOW = "show_window"
    MIC_TOGGLE = "mic_toggle"
    QUIT = "quit"


# Mirrors runtime.context_status.TrayDotState without importing the runtime
# package, so the tray seam stays importable on its own.
DotState: TypeAlias = Literal["smart_select", "smart_no_select", "exact", "unknown"]
_DOT_STATES: frozenset[str] = frozenset(
    {"smart_select", "smart_no_select", "exact", "unknown"}
)


@dataclass(frozen=True)
class TrayPresentation:
    """Microphone and target status for the speech bubble and its tooltip."""

    mic: TrayState
    target_blocked: bool = False
    dot: DotState | None = None
    stale: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.mic, TrayState):
            raise TypeError("tray presentation mic must be a TrayState")
        if type(self.target_blocked) is not bool:
            raise TypeError("tray presentation target_blocked must be a boolean")
        if self.dot is not None and self.dot not in _DOT_STATES:
            raise ValueError(f"unsupported tray dot state: {self.dot!r}")
        if type(self.stale) is not bool:
            raise TypeError("tray presentation stale must be a boolean")


@dataclass(frozen=True)
class TrayIntentMsg:
    intent: TrayIntent


@dataclass(frozen=True)
class TrayUnavailableMsg:
    reason: str


class TrayIcon(Protocol):
    def start(self, menu_intents: Callable[[TrayIntent], None]) -> bool: ...

    def set_state(self, presentation: TrayPresentation) -> None: ...

    def set_tooltip(self, text: str) -> None: ...

    def stop(self) -> None: ...


_DOT_WORDS: dict[str, str] = {
    "smart_select": "smart insertion, selection available",
    "smart_no_select": "smart insertion, no selection",
    "exact": "exact insertion",
    "unknown": "context unknown",
}


def tray_tooltip(presentation: TrayPresentation) -> str:
    text = f"Voice Muffin - {presentation.mic.value}"
    if presentation.mic is TrayState.ASLEEP:
        return text
    # The tooltip is the tray's only sign of a read-only field; the fill shows the mic.
    if presentation.target_blocked and presentation.mic is TrayState.AWAKE:
        text += " - field not editable"
    elif presentation.dot is not None:
        text += f" - {_DOT_WORDS[presentation.dot]}"
    else:
        return text
    if presentation.stale:
        text += " (stale)"
    return text


class TrayStatusPublisher:
    """Start one tray seam and publish only changed presentation values."""

    def __init__(self, icon: TrayIcon) -> None:
        self._icon = icon
        self._started = False
        self._published: TrayPresentation | None = None
        self._published_tooltip: str | None = None
        self._unavailable_reason: str | None = None

    @property
    def started(self) -> bool:
        return self._started

    @property
    def unavailable_reason(self) -> str | None:
        return self._unavailable_reason

    def start(self, menu_intents: Callable[[TrayIntent], None]) -> bool:
        if self._started:
            return True
        try:
            available = self._icon.start(menu_intents)
        except Exception as exc:  # noqa: BLE001
            # A provider failure is a GUI degradation, never an app startup failure.
            self._unavailable_reason = _exception_text(exc)
            return False
        if not available:
            provider_reason = getattr(self._icon, "unavailable_reason", None)
            self._unavailable_reason = (
                provider_reason
                if isinstance(provider_reason, str) and provider_reason
                else "tray backend reported unavailable"
            )
            return False
        self._started = True
        self._unavailable_reason = None
        self._published = None
        self._published_tooltip = None
        return True

    def publish(self, presentation: TrayPresentation) -> None:
        if not self._started:
            return
        tooltip = tray_tooltip(presentation)
        if presentation != self._published:
            self._icon.set_state(presentation)
            self._published = presentation
        if tooltip != self._published_tooltip:
            self._icon.set_tooltip(tooltip)
            self._published_tooltip = tooltip

    def stop(self) -> None:
        if not self._started:
            return
        self._icon.stop()
        self._started = False


# Vivid but lighter than signal colours, so they read bright rather than harsh at 16 px.
_STATE_COLORS = {
    TrayState.OFF: "#808080",
    TrayState.AWAKE: "#54d483",
    TrayState.ASLEEP: "#facf42",
}
_OUTLINE_COLOR = "#100b08"
# pystray serializes this through Pillow's ICO writer, which includes both
# 16 px and 32 px frames when the source is 32 px.
_WINDOWS_ICON_SIZE = 32


def create_tray_image(
    presentation: TrayPresentation,
    *,
    size: int = _WINDOWS_ICON_SIZE,
) -> Any:
    """Draw the speech bubble filled with the microphone state's color."""
    if size <= 0:
        raise ValueError("tray icon size must be positive")
    # Keep presenter imports headless-safe.
    from PIL import Image, ImageDraw

    # Simplify the pale artwork's bubble on a 128 px grid. Overlap the tail
    # and body within each layer so no horizontal stroke cuts across the tail.
    image = Image.new("RGBA", (128, 128))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((2, 6, 125, 92), radius=19, fill=_OUTLINE_COLOR)
    draw.polygon([(20, 82), (10, 122), (61, 82)], fill=_OUTLINE_COLOR)
    # Context never changes the fill: a warning color for a read-only field
    # was mistaken for a microphone state.
    fill = _STATE_COLORS[presentation.mic]
    draw.rounded_rectangle((10, 14, 117, 84), radius=11, fill=fill)
    draw.polygon([(29, 79), (23, 102), (52, 79)], fill=fill)
    return image.resize((size, size), Image.Resampling.BOX)


class PystrayTrayIcon:
    """pystray/Pillow implementation of the M104 tray seam."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._presentation = TrayPresentation(TrayState.OFF)
        self._tooltip = tray_tooltip(self._presentation)
        self._icon: Any | None = None
        self._images: dict[TrayState, Any] = {}
        self._unavailable_reason: str | None = None

    @property
    def unavailable_reason(self) -> str | None:
        with self._lock:
            return self._unavailable_reason

    def start(self, menu_intents: Callable[[TrayIntent], None]) -> bool:
        with self._lock:
            if self._icon is not None:
                return True
        icon: Any | None = None
        cleanup_error: str | None = None
        try:
            # pystray selects its OS backend at import time; keeping that import
            # here lets a missing display/backend degrade through this seam.
            import pystray

            menu = pystray.Menu(
                pystray.MenuItem(
                    "Show window",
                    self._menu_callback(menu_intents, TrayIntent.SHOW_WINDOW),
                    default=True,
                ),
                pystray.MenuItem(
                    "Mic toggle",
                    self._menu_callback(menu_intents, TrayIntent.MIC_TOGGLE),
                    enabled=self._mic_toggle_enabled,
                ),
                pystray.MenuItem(
                    "Exit",
                    self._menu_callback(menu_intents, TrayIntent.QUIT),
                ),
            )
            with self._lock:
                presentation = self._presentation
                tooltip = self._tooltip
            image = create_tray_image(presentation)
            icon = pystray.Icon(
                "voice_muffin",
                image,
                tooltip,
                menu,
            )
            with self._lock:
                self._images = {presentation.mic: image}
                self._icon = icon
                self._unavailable_reason = None
            icon.run_detached()
            return True
        except Exception as exc:  # noqa: BLE001
            if icon is not None:
                try:
                    icon.stop()
                except Exception as stop_exc:  # noqa: BLE001
                    cleanup_error = _exception_text(stop_exc)
            unavailable_reason = _exception_text(exc)
            if cleanup_error is not None:
                unavailable_reason += f"; cleanup failed: {cleanup_error}"
            with self._lock:
                self._icon = None
                self._images = {}
                self._unavailable_reason = unavailable_reason
            return False

    def set_state(self, presentation: TrayPresentation) -> None:
        with self._lock:
            mic = presentation.mic
            previous = self._presentation.mic
            self._presentation = presentation
            icon = self._icon
            # Context status changes only the tooltip.
            if icon is None or mic is previous:
                return
            image = self._images.get(mic)
            if image is None:
                image = create_tray_image(presentation)
                self._images[mic] = image
        icon.icon = image
        # The Mic item has a dynamic enabled callback and must be rebuilt when
        # presenter state changes outside a menu callback.
        icon.update_menu()

    def set_tooltip(self, text: str) -> None:
        with self._lock:
            self._tooltip = text
            icon = self._icon
        if icon is not None:
            icon.title = text

    def stop(self) -> None:
        with self._lock:
            icon = self._icon
        if icon is not None:
            icon.stop()
        with self._lock:
            if self._icon is icon:
                self._icon = None
                self._images = {}

    def _mic_toggle_enabled(self, _item: Any) -> bool:
        with self._lock:
            return self._presentation.mic in {TrayState.AWAKE, TrayState.ASLEEP}

    @staticmethod
    def _menu_callback(
        menu_intents: Callable[[TrayIntent], None],
        intent: TrayIntent,
    ) -> Callable[[Any, Any], None]:
        def callback(_icon: Any, _item: Any) -> None:
            # pystray owns this callback thread; the supplied sink only enqueues.
            menu_intents(intent)

        return callback


def _exception_text(exc: BaseException) -> str:
    detail = " ".join(str(exc).split())
    return f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__


__all__ = [
    "DotState",
    "PystrayTrayIcon",
    "TrayIcon",
    "TrayIntent",
    "TrayIntentMsg",
    "TrayPresentation",
    "TrayState",
    "TrayStatusPublisher",
    "TrayUnavailableMsg",
    "create_tray_image",
    "tray_tooltip",
]
