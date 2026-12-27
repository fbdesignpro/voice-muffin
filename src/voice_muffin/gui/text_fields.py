# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Text entries and boxes with one smooth rounded outline."""

from __future__ import annotations

from typing import Any

import customtkinter as ctk
from PIL import ImageTk

from .cards import rounded_face


class _SmoothOutline:
    """Paints a CTk text widget's face as one antialiased image.

    CTk assembles the outline from glyphs and lines, which break apart where
    they meet once a thin outline is scaled by a fraction.
    """

    _face_key: tuple[object, ...] | None = None

    def _draw(self: Any, no_color_updates: bool = False) -> None:
        super()._draw(no_color_updates)  # type: ignore[misc]
        canvas, scale, color = self._canvas, self._apply_widget_scaling, self._apply_appearance_mode
        size = round(scale(self._current_width)), round(scale(self._current_height))
        fill = self._bg_color if self._fg_color == "transparent" else self._fg_color
        key = (
            size, color(fill), color(self._border_color), round(scale(self._corner_radius)),
            max(1, round(scale(self._border_width))),
        )
        if key != self._face_key and min(size) >= 4:
            face = rounded_face(*key[:3], radius=key[3], stroke=key[4])
            self._face = ImageTk.PhotoImage(face, master=canvas)
            canvas.delete("face")
            canvas.create_image(0, 0, image=self._face, anchor="nw", tags=("face",))
            self._face_key = key
        for part in ("inner_parts", "border_parts"):
            canvas.itemconfigure(part, state="hidden")


class TextEntry(_SmoothOutline, ctk.CTkEntry):
    """A one-line entry."""


class TextBox(_SmoothOutline, ctk.CTkTextbox):
    """A box of several lines."""


__all__ = ["TextBox", "TextEntry"]
