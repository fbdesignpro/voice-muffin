# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Home settings for Grid, Show and the global sleep/wake shortcut."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any

import customtkinter as ctk
from PIL import Image, ImageFont

from voice_muffin.core.config import AppConfig, HotkeyBinding, HotkeysConfig, parse_hotkey_binding
from voice_muffin.core.overlay_colors import LABEL_COLORS
from voice_muffin.platform.grid import GridStyle
from voice_muffin.platform.grid_text import GridTextRasterizer, locate_grid_font
from voice_muffin.platform.windows.show_hints import (
    _center_badge_digits,
    load_badge_background,
    render_badge_background,
)

from .buttons import PillButton
from .dialogs import PAD, QuestionDialog
from .model_config import MoreSettings
from .plain_widgets import PlainLabel
from .theme import ACCENT_SOFT, CONTROL_EDGE, DIM, FIELD, FIELD_RADIUS, INK, display_font
from .workers import shortcut_label


def label_previews(config: AppConfig) -> dict[tuple[str, str], Image.Image]:
    """Use the overlay rasters so the preview includes custom art and transparency."""
    grid = GridTextRasterizer()
    style = GridStyle(
        foreground=config.grid.label_text_color, background=config.grid.label_background_color,
        background_alpha=config.grid.label_background_alpha,
    )
    try:
        source = load_badge_background(config.show.badge_background_path, config.show.badge_hotspot)
    except (OSError, ValueError):
        # A missing custom PNG must not block the shortcut or Grid controls.
        source = None
    font = ImageFont.truetype(str(locate_grid_font()), 32, layout_engine=ImageFont.Layout.BASIC)
    digits = font.getmask("272", "1")
    previews = {}
    for key in LABEL_COLORS:
        tiles = grid.prepare(192, replace(style, label_style=key))
        previews["grid", key] = Image.frombytes(
            "RGBA", tiles.extent, b"".join(tiles.rows("F7K")), "raw", "BGRa"
        )
        if source is None:
            continue
        # Use the same arrow and stretchable center as the three-digit overlay.
        badge = render_badge_background(replace(source, label_style=key), 72, 42, base_width=56)
        mask = Image.new("L", (badge.width, badge.height))
        mask.paste(Image.frombytes("L", digits.size, bytes(digits)), (0, 0))
        tile = _center_badge_digits(badge, mask.tobytes())
        previews["show", key] = Image.frombytes(
            "RGBA", mask.size, tile.premultiplied_bgra, "raw", "BGRa"
        )
    return previews


def captured_shortcut(keysym: str, state: int, *, win: bool = False) -> HotkeyBinding | None:
    """Translate Tk modifier flags into the same grammar the global listener accepts."""
    key = keysym.lower()
    if key.startswith(("control_", "shift_", "alt_", "win_", "super_", "meta_")):
        return None
    # Windows sends Alt in the high word. Tk on X11 uses Mod1.
    held = (("ctrl", state & 4), ("alt", state & 0x20008), ("shift", state & 1), ("win", win))
    return parse_hotkey_binding("+".join([name for name, active in held if active] + [key]))


class MoreSettingsDialog(QuestionDialog):
    """Keep all choices local until Save. Key capture is limited to this dialog."""

    def __init__(
        self, master: Any, config: AppConfig, *, recording: Callable[[bool], None],
    ) -> None:
        samples = label_previews(config)
        super().__init__(master, title="More settings")
        self.transient(master)
        self.open_over(master, 556, 440)
        self.choices = MoreSettings.from_config(config)
        self._recording = recording
        self._listening = False
        self._win = False
        self._buttons: dict[tuple[str, str], Any] = {}
        for index, (kind, title) in enumerate((("grid", "Grid labels"), ("show", "Show badges"))):
            if (kind, "default") not in samples:
                title += " (preview unavailable)"
            self._heading(title, index * 2)
            row = ctk.CTkFrame(self.card, fg_color="transparent")
            row.grid(row=index * 2 + 1, column=0, padx=18, sticky="ew")
            for column, (key, colors) in enumerate(LABEL_COLORS.items()):
                row.grid_columnconfigure(column, weight=1, uniform="swatch")
                icon = None
                if (image := samples.get((kind, key))) is not None:
                    # Center the visible artwork, excluding the overlay's transparent margins.
                    image = image.crop(image.getbbox())
                    icon = ctk.CTkImage(light_image=image, dark_image=image, size=image.size)
                button = ctk.CTkButton(
                    row, text=colors.title, image=icon, compound="top", height=72, width=1,
                    corner_radius=FIELD_RADIUS, border_width=2, text_color=INK, hover_color=ACCENT_SOFT,
                    command=partial(self._select, kind, key),
                )
                button.grid(row=0, column=column, padx=3, sticky="ew")
                button._canvas.configure(takefocus=1)
                button.bind("<Return>", lambda _e, b=button: b.invoke(), add="+")
                button.bind("<space>", lambda _e, b=button: b.invoke(), add="+")
                self._buttons[kind, key] = button
        self._first = self._buttons["grid", self.choices.grid_style]._canvas
        self._heading("Sleep / wake shortcut", 4)
        controls = ctk.CTkFrame(self.card, fg_color="transparent")
        controls.grid(row=5, column=0, padx=21, sticky="ew")
        controls.grid_columnconfigure(0, weight=1)
        self._field = PillButton(
            controls, text="", command=self._listen, outlined=True, height=34,
        )
        self._field.grid(row=0, column=0, sticky="ew")
        self._field.bind("<KeyPress>", self._key)
        self._field.bind("<KeyRelease>", self._release)
        self._field.bind("<FocusOut>", lambda _e: self._finish(), add="+")
        PillButton(
            controls, text="Reset to default", command=self._reset, outlined=True, height=34,
        ).grid(row=0, column=1, padx=(10, 0))
        self._hint = PlainLabel(self.card, text="", text_color=DIM, anchor="w", justify="left")
        self._hint.grid(row=6, column=0, padx=21, pady=(2, 0), sticky="ew")
        self.card.grid_rowconfigure(7, weight=1)
        footer = ctk.CTkFrame(self.card, fg_color="transparent")
        footer.grid(row=8, column=0, padx=21, pady=(8, PAD), sticky="e")
        PillButton(footer, text="Cancel", command=self.destroy, outlined=True, width=92,
                   height=32).grid(row=0, column=0, padx=8)
        PillButton(footer, text="Save", command=self._save, role="primary", width=100,
                   height=32).grid(row=0, column=1)
        self.bind("<Escape>", lambda _e: self.destroy())
        self._refresh()

    def _heading(self, title: str, row: int) -> None:
        PlainLabel(self.card, text=title, text_color=INK, anchor="w", font=display_font(14)).grid(
            row=row, column=0, padx=21, pady=(12, 4), sticky="ew"
        )

    def _select(self, kind: str, key: str) -> None:
        self._finish()
        if kind == "grid":
            self.choices = replace(self.choices, grid_style=key)
        else:
            self.choices = replace(self.choices, show_style=key)
        self._refresh()

    def _refresh(self) -> None:
        for (kind, key), button in self._buttons.items():
            active = key == (self.choices.grid_style if kind == "grid" else self.choices.show_style)
            button.configure(fg_color=ACCENT_SOFT if active else FIELD,
                             border_color=CONTROL_EDGE if active else FIELD)
        shortcut = self.choices.shortcut
        self._field.configure(text=shortcut_label(shortcut) if shortcut else "No shortcut")
        self._hint.configure(text="Click the shortcut, then press a new key combination.")

    def _listen(self) -> None:
        self._field.focus_set()
        self._listening = True
        self._recording(True)
        self._field.configure(text="Press shortcut…")
        self._hint.configure(text="Use a modifier with a letter, digit or F1–F24. Esc cancels.")

    def _finish(self) -> None:
        if self._listening:
            self._listening = self._win = False
            self._recording(False)
            self._refresh()

    def _release(self, event: Any) -> None:
        if event.keysym.lower().startswith(("win_", "super_")):
            self._win = False

    def _key(self, event: Any) -> str | None:
        if not self._listening or event.keysym == "Tab":
            return None
        if event.keysym == "Escape":
            self._finish()
            return "break"
        key = event.keysym
        if key.lower().startswith(("win_", "super_")):
            self._win = True
        # Windows keycodes preserve the physical digit when Shift changes the symbol.
        if sys.platform == "win32" and 48 <= event.keycode <= 57:
            key = chr(event.keycode)
        try:
            binding = captured_shortcut(key, event.state, win=self._win)
        except ValueError:
            self._hint.configure(text="Try Ctrl, Alt, Shift or Win with a letter, digit or F1–F24.")
        else:
            if binding is not None:
                self.choices = replace(self.choices, shortcut=binding)
                self._finish()
        return "break"

    def _reset(self) -> None:
        self._finish()
        self.choices = replace(self.choices, shortcut=HotkeysConfig().mic_toggle)
        self._refresh()

    def _save(self) -> None:
        self.result = "save"
        self.destroy()

    def destroy(self) -> None:
        self._finish()
        super().destroy()
