# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Rounded cards with an offset shadow, an outline and an optional title band."""

from __future__ import annotations

import tkinter as tk
from typing import Any, Literal

from PIL import Image, ImageDraw, ImageTk

from . import theme
from .plain_widgets import Color, PlainLabel, _CtkPlumbing, master_color

Icon = Literal["status", "model", "audio", "settings", "context", "logs", "book", "discord"]
# A title band's height in a card; one that also carries buttons is taller.
BAND_HEIGHT = 29
TOOL_BAND_HEIGHT = 42


def rounded_face(
    size: tuple[int, int], fill: str, edge: str, *, radius: int, stroke: int, shadow: int = 0,
    centered: bool = False, band: str | None = None, band_height: int = 0,
) -> Image.Image:
    """Antialias only a small rounded template, stretching the flat parts on resize."""
    width, height = size
    # A transiently narrow widget during layout still needs a nonempty face.
    if centered:
        shadow = min(shadow, (min(size) - 1) // 2)
    # Tk centres compound text over the whole image. Balance the shadow with
    # transparent space above and to the left so the face shares that centre.
    inset = shadow if centered else 0
    radius = min(radius, (min(size) - shadow - inset) // 2)
    margin = max(radius, stroke) + shadow + 1
    w = min(width, 2 * margin + 1)
    h = min(height, max(margin, band_height + 4) + margin + 1)
    scale = 3
    face = Image.new("RGBA", (w * scale, h * scale))
    draw = ImageDraw.Draw(face)
    offset = shadow * scale
    start = inset * scale
    right, bottom = face.width - offset - 1, face.height - offset - 1
    if shadow:
        draw.rounded_rectangle((start + offset, start + offset, right + offset, bottom + offset),
                               radius * scale, fill=edge)
    bounds = (start, start, right, bottom)
    draw.rounded_rectangle(bounds, radius * scale, fill=fill, outline=edge, width=stroke * scale)
    if band:
        # Clip the coloured strip to the same contour as the card.
        top = face.copy()
        ImageDraw.Draw(top).rounded_rectangle(
            bounds, radius * scale, fill=band, outline=edge, width=stroke * scale,
        )
        face.paste(top.crop((0, 0, face.width, band_height * scale)))
        draw.rectangle((0, (band_height - stroke) * scale, right, band_height * scale - 1), fill=edge)
    face = face.resize((w, h), Image.Resampling.LANCZOS)
    # A single row and column supply all the straight spans, including the shadow.
    if h < height:
        tall = Image.new("RGBA", (w, height))
        y = h - margin
        tall.paste(face)
        tall.paste(face.crop((0, y - 1, w, y)).resize((w, height - h)), (0, y))
        tall.paste(face.crop((0, y, w, h)), (0, height - margin))
        face = tall
    if w < width:
        wide = Image.new("RGBA", size)
        wide.paste(face)
        wide.paste(face.crop((margin, 0, margin + 1, height)).resize((width - w, height)), (margin, 0))
        wide.paste(face.crop((margin, 0, w, height)), (width - w + margin, 0))
        face = wide
    return face


def draw_icon(name: Icon, pixels: int, color: str) -> Image.Image:
    """Small monochrome icons for section headings and buttons."""
    image = Image.new("RGBA", (96, 96))
    pen = ImageDraw.Draw(image)
    if name == "status":
        for x, half in zip((12, 30, 48, 66, 84), (10, 24, 38, 20, 10), strict=True):
            pen.rounded_rectangle((x - 5, 48 - half, x + 5, 48 + half), 5, fill=color)
    elif name == "audio":
        pen.rounded_rectangle((32, 6, 64, 60), 16, outline=color, width=9)
        pen.arc((14, 11, 82, 76), 0, 180, fill=color, width=9)
        pen.line((48, 74, 48, 88), fill=color, width=9)
        pen.line((30, 88, 66, 88), fill=color, width=9)
    elif name == "model":
        pen.line((6, 28, 48, 7, 90, 28, 48, 49, 6, 28), fill=color, width=9, joint="curve")
        for y in (47, 67):
            pen.line((6, y, 48, y + 21, 90, y), fill=color, width=9, joint="curve")
    elif name == "context":
        # A caret between the corners of the text around it.
        for x, y, dx, dy in ((10, 14, 22, 20), (86, 14, -22, 20), (10, 82, 22, -20), (86, 82, -22, -20)):
            pen.line((x + dx, y, x, y, x, y + dy), fill=color, width=9, joint="curve")
        pen.line((48, 28, 48, 68), fill=color, width=9)
    elif name == "book":
        # The site's open book, with a shared spine between the curved pages.
        for side in (-1, 1):
            page = [(48 + side * x, y) for x, y in ((0, 24), (10, 19), (20, 16), (30, 16), (40, 20))]
            pen.line([*page, *((x, y + 56) for x, y in reversed(page)), page[0]],
                     fill=color, width=8, joint="curve")
    elif name == "discord":
        # Simplified at button size from the site's Simple Icons Discord mark.
        left = [(48, 15), (37, 16), (35, 11), (24, 14), (15, 18), (8, 30), (3, 44),
                (0, 60), (1, 72), (12, 79), (25, 84), (30, 76), (21, 72), (23, 70),
                (34, 74), (48, 76)]
        pen.polygon(left + [(95 - x, y) for x, y in reversed(left)], fill=color)
        for x in (32, 64):
            pen.ellipse((x - 9, 42, x + 8, 61), fill=(0, 0, 0, 0))
    elif name == "logs":
        for y in (18, 48, 78):
            pen.ellipse((4, y - 7, 18, y + 7), fill=color)
            pen.line((32, y, 90, y), fill=color, width=9)
    else:
        for x, y in ((32, 18), (66, 48), (40, 78)):
            pen.line((6, y, x - 10, y), fill=color, width=8)
            pen.line((x + 10, y, 90, y), fill=color, width=8)
            pen.ellipse((x - 12, y - 12, x + 12, y + 12), outline=color, width=8)
    return image.resize((pixels, pixels), Image.Resampling.LANCZOS)


class Card(_CtkPlumbing, tk.Frame):
    """A cream card: one native frame whose rounded face is painted behind its children.

    ``backdrop`` is the colour around the rounded corners. Children keep an
    ordinary grid inset; one that fills the card needs ``theme.CARD_INSET``.
    """

    surface_color = theme.SURFACE
    edge_color: Color = theme.PANEL_EDGE
    radius: float = theme.CARD_RADIUS
    stroke: float = theme.CARD_STROKE
    shadow: float = theme.CARD_SHADOW

    def __init__(self, master: Any, *, backdrop: Color = theme.PAPER) -> None:
        tk.Frame.__init__(self, master, highlightthickness=0, takefocus=0)
        self._init_plumbing()
        self._backdrop = backdrop
        self._heading: CardHeading | None = None
        self._painted: tuple[object, ...] | None = None
        # Placed decoration never participates in grid measurements or focus order.
        self._face = tk.Label(self, borderwidth=0, highlightthickness=0, takefocus=0)
        self._face.place(x=0, y=0, relwidth=1, relheight=1, bordermode="outside")
        self._face.bind("<Configure>", self._paint)
        self._refresh_scaling()
        self._refresh_colors()

    def cget(self, key: str) -> Any:
        # CTk children ask a plain Tk master for its colour once, when they are
        # made. The pair, not today's colour, lets them follow light and dark.
        return self.surface_color if key == "bg" else tk.Frame.cget(self, key)

    def _refresh_scaling(self) -> None:
        self.configure(borderwidth=max(1, round(self._apply_widget_scaling(theme.BORDER))))
        self._paint()

    def _refresh_colors(self) -> None:
        self.configure(bg=self._apply_appearance_mode(self.surface_color))
        self._face.configure(bg=self._apply_appearance_mode(self._backdrop))
        self._paint()

    def _paint(self, _event: object = None) -> None:
        size = self._face.winfo_width(), self._face.winfo_height()
        scale = self._apply_widget_scaling
        if min(size) < scale(24):
            return
        color = self._apply_appearance_mode
        heading = self._heading
        surface, edge = color(self.surface_color), color(self.edge_color)
        band, band_height = self._band()
        ink = color(heading.cget("text_color")) if heading else None
        # Configure also fires on moves while the size and colours stay fixed.
        key = (size, self._get_widget_scaling(), surface, band, band_height, ink)
        if key == self._painted:
            return
        face = rounded_face(
            size, surface, edge, radius=round(scale(self.radius)),
            stroke=max(1, round(scale(self.stroke))), shadow=round(scale(self.shadow)),
            band=band, band_height=band_height,
        )
        if heading and ink:
            pixels = round(scale(16))
            top = round(scale((heading.band_height - 17) / 2))
            face.alpha_composite(draw_icon(heading.icon, pixels, ink), (round(scale(13)), top))
        self._photo = ImageTk.PhotoImage(face, master=self)
        self._face.configure(image=self._photo)
        self._painted = key

    def _band(self) -> tuple[str | None, int]:
        """The colour and height in pixels of the filled strip along the top."""

        heading = self._heading
        if heading is None:
            return None, 0
        return (self._apply_appearance_mode(heading.cget("bg_color")),
                round(self._apply_widget_scaling(heading.band_height)))


class CardHeading(PlainLabel):
    """Keep native text and let the card extend its fill through both rounded corners.

    ``tools`` makes room in the band for a row of small buttons beside the title.
    """

    def __init__(
        self, master: Card, text: str, icon: Icon, bg_color: Color,
        text_color: Color = theme.INK, *, tools: bool = False,
    ) -> None:
        self.icon = icon
        self.band_height = TOOL_BAND_HEIGHT if tools else BAND_HEIGHT
        self._card = master
        super().__init__(master, text=text, font=theme.display_font(14), text_color=text_color,
                         bg_color=bg_color, anchor="w", height=self.band_height - 7)
        master._heading = self
        self.grid(row=0, column=0, sticky="w", padx=(35, 14), pady=(2, 6))

    def _refresh_colors(self) -> None:
        super()._refresh_colors()
        # The status strip changes colour on failure and recovery.
        self._card._paint()


class ListFrame(Card):
    """The thin rounded outline that makes a native list, tree or table one box.

    ``hold`` grids the native widget inside it. A table's column headings meet
    the outline through a band in their colour (see ``set_heading``).
    """

    edge_color = theme.LIST_EDGE
    radius = theme.FIELD_RADIUS
    stroke = 1
    shadow = 0
    # Keeps a rectangular widget clear of the rounded corners.
    INSET = 3

    def __init__(self, master: Any) -> None:
        self._held: Any = None
        self._heading_pixels = 0
        super().__init__(master, backdrop=master_color(master))
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

    def hold(self, native: Any) -> None:
        self._held = native
        self._refresh_scaling()

    def set_heading(self, pixels: int) -> None:
        """Fill the top down to the end of the held widget's column headings."""

        if pixels != self._heading_pixels:
            self._heading_pixels = pixels
            self._paint()

    def _refresh_scaling(self) -> None:
        super()._refresh_scaling()
        if self._held is not None:
            inset = round(self._apply_widget_scaling(self.INSET))
            self._held.grid(row=0, column=0, padx=inset, pady=inset, sticky="nsew")

    def _band(self) -> tuple[str | None, int]:
        if not self._heading_pixels or self._held is None:
            return None, 0
        return self._apply_appearance_mode(theme.TAN), self._held.winfo_y() + self._heading_pixels
