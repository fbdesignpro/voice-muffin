# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Chooser-owned font metadata and Unicode boundary mapping."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Literal, TypeAlias

import regex

# The chooser draws badges and sentences in one face, independent of Show and
# Grid, whose pixel font only renders cleanly at its native size. Prompt
# panels add the GUI's heading face for their titles, labels and tiles.
ChooserFontRole: TypeAlias = Literal["prose", "heading"]
CHOOSER_PROSE_FONT_FILE = "fonts/NotoSansVM-Regular.ttf"
CHOOSER_PROSE_FONT_FAMILY = "Noto Sans VM"
CHOOSER_HEADING_FONT_FILE = "fonts/InterVM-SemiBold.ttf"
CHOOSER_HEADING_FONT_FAMILY = "Inter VM SemiBold"


@dataclass(frozen=True)
class ChooserFontResource:
    role: ChooserFontRole
    filename: str
    family: str
    antialiased: bool


CHOOSER_FONT_RESOURCES: dict[ChooserFontRole, ChooserFontResource] = {
    "prose": ChooserFontResource(
        "prose",
        CHOOSER_PROSE_FONT_FILE,
        CHOOSER_PROSE_FONT_FAMILY,
        True,
    ),
    "heading": ChooserFontResource(
        "heading",
        CHOOSER_HEADING_FONT_FILE,
        CHOOSER_HEADING_FONT_FAMILY,
        True,
    ),
}


@dataclass(frozen=True)
class Utf16IndexMap:
    """Exact boundary map between Python code points and UTF-16 code units."""

    text: str
    python_to_utf16: tuple[int, ...]
    utf16_to_python: tuple[int | None, ...]

    def to_utf16(self, python_offset: int) -> int:
        if type(python_offset) is not int or not 0 <= python_offset <= len(self.text):
            raise ValueError("Python text offset is outside the string")
        return self.python_to_utf16[python_offset]

    def to_python(self, utf16_offset: int) -> int:
        if type(utf16_offset) is not int or not 0 <= utf16_offset < len(
            self.utf16_to_python
        ):
            raise ValueError("UTF-16 text offset is outside the string")
        value = self.utf16_to_python[utf16_offset]
        if value is None:
            raise ValueError("UTF-16 offset splits a surrogate pair")
        return value


def build_utf16_index_map(text: str) -> Utf16IndexMap:
    """Map boundaries without normalizing or replacing the retained row text."""

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    python_to_utf16 = [0]
    utf16_length = 0
    for character in text:
        utf16_length += len(character.encode("utf-16-le", errors="surrogatepass")) // 2
        python_to_utf16.append(utf16_length)
    utf16_to_python: list[int | None] = [None] * (utf16_length + 1)
    for python_offset, utf16_offset in enumerate(python_to_utf16):
        utf16_to_python[utf16_offset] = python_offset
    return Utf16IndexMap(
        text,
        tuple(python_to_utf16),
        tuple(utf16_to_python),
    )


def grapheme_boundaries(text: str) -> tuple[int, ...]:
    """Return Python offsets around every extended grapheme cluster."""

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    boundaries = [0]
    boundaries.extend(match.end() for match in regex.finditer(r"\X", text))
    if boundaries[-1] != len(text):
        boundaries.append(len(text))
    return tuple(dict.fromkeys(boundaries))


def expand_span_to_graphemes(
    text: str,
    span: tuple[int, int],
) -> tuple[int, int]:
    """Expand an emphasis span outwards; deletion positions stay zero-width."""

    start, end = _validate_span(text, span)
    boundaries = grapheme_boundaries(text)
    if start == end:
        if start in boundaries:
            return start, end
        # A deletion inside a cluster is displayed at its leading legal boundary.
        leading = max(boundary for boundary in boundaries if boundary < start)
        return leading, leading
    display_start = max(boundary for boundary in boundaries if boundary <= start)
    display_end = min(boundary for boundary in boundaries if boundary >= end)
    return display_start, display_end


def locate_chooser_font(role: ChooserFontRole) -> Path:
    """Locate a chooser font in a checkout, wheel, or frozen distribution."""

    try:
        resource = CHOOSER_FONT_RESOURCES[role]
    except KeyError as error:
        raise ValueError(f"unsupported chooser font role: {role!r}") from error
    return locate_packaged_resource(resource.filename)


def locate_packaged_resource(filename: str) -> Path:
    """Resolve one file-backed resource without depending on the working directory."""

    relative = Path(filename)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("packaged resource path must be relative and contained")
    candidates: tuple[Path, ...]
    if getattr(sys, "frozen", False):
        candidates = (Path(sys.executable).resolve().parent / relative,)
    else:
        module_path = Path(__file__).resolve()
        # Wheels put top-level data beside the package; source checkouts add a src/ level.
        candidates = (
            module_path.parents[2] / relative,
            module_path.parents[3] / relative,
            relative,
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    if not getattr(sys, "frozen", False):
        try:
            installed = distribution("voice-muffin")
        except PackageNotFoundError:
            installed = None
        if installed is not None:
            for entry in installed.files or ():
                if entry.parts[-len(relative.parts) :] != relative.parts:
                    continue
                candidate = Path(str(installed.locate_file(entry)))
                if candidate.is_file():
                    return candidate.resolve()
    raise FileNotFoundError(f"chooser_resource_not_found: {relative.as_posix()}")


def _validate_span(text: str, span: tuple[int, int]) -> tuple[int, int]:
    if (
        not isinstance(span, tuple)
        or len(span) != 2
        or any(type(value) is not int for value in span)
    ):
        raise TypeError("text span must be a pair of integer Python offsets")
    start, end = span
    if not 0 <= start <= end <= len(text):
        raise ValueError("text span is outside the string")
    return start, end


__all__ = [
    "CHOOSER_FONT_RESOURCES",
    "CHOOSER_HEADING_FONT_FAMILY",
    "CHOOSER_HEADING_FONT_FILE",
    "CHOOSER_PROSE_FONT_FAMILY",
    "CHOOSER_PROSE_FONT_FILE",
    "ChooserFontResource",
    "ChooserFontRole",
    "Utf16IndexMap",
    "build_utf16_index_map",
    "expand_span_to_graphemes",
    "grapheme_boundaries",
    "locate_chooser_font",
    "locate_packaged_resource",
]
