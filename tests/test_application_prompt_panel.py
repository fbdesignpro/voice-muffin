# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The application prompt as a centred panel: its model, layout, clicks and adapter."""

from __future__ import annotations

import ctypes
from collections import deque
from dataclasses import replace

import pytest

from voice_muffin.context.model import Rect
from voice_muffin.platform.application_prompt import (
    ApplicationChooserPrompt,
    ApplicationPrompt,
    ApplicationPromptAction,
    application_panel,
)
from voice_muffin.platform.caret_geometry import CaretAnchor
from voice_muffin.platform.correction_chooser import (
    ChooserPanel,
    ChooserPanelSection,
    CorrectionChooserAck,
    CorrectionChooserChoice,
    CorrectionChooserColumn,
    CorrectionChooserColumnView,
    CorrectionChooserDiagnostics,
    CorrectionChooserInputObservation,
    CorrectionChooserRow,
    CorrectionChooserSnapshot,
    PanelTextRole,
    layout_chooser_panel,
)
from voice_muffin.platform.windows.correction_chooser import (
    ChooserPaintResult,
    CtypesCorrectionChooserBindings,
    _fill_premultiplied_black,
    _NativeFrame,
    force_opaque_alpha,
)

ANCHOR = CaretAnchor(Rect(400, 140, 1, 1), "explicit")
CHAR, LINE = 10, 20  # the fake measure: ten units per character, twenty per line


def panel(**changes: object) -> ChooserPanel:
    values: dict[str, object] = {
        "heading": "Name this application",
        "sections": (
            ChooserPanelSection("Application in focus", (("strong", "Fat G"), ("dim", r"C:\fat.exe"))),
            ChooserPanelSection("What this does", (("body", "Adds a command."),)),
        ),
        "actions_label": "Please say",
        "notes": ("followed by your name for it", "close without saving"),
        "clickable": (False, True),
        "footer": "Listening.",
    }
    values.update(changes)
    return ChooserPanel(**values)  # type: ignore[arg-type]


def rows(*texts: str) -> tuple[CorrectionChooserRow, ...]:
    return tuple(
        CorrectionChooserRow(index, str(index + 1), text, (0, 0), "undo")
        for index, text in enumerate(texts)
    )


def measure(role: PanelTextRole, text: str, width: int | None) -> tuple[int, int]:
    length = CHAR * len(text)
    if width is None:
        return length, LINE
    return min(length, width), LINE * max(1, -(-length // width))


def layout(value: ChooserPanel | None = None, tiles: tuple[str, ...] = ('"switch to …"', '"cancel"'),
           *, width: int = 600):
    return layout_chooser_panel(value or panel(), tiles, measure, width=width, scale=lambda unit: unit)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def test_a_panel_snapshot_needs_one_note_per_row_and_no_column_view() -> None:
    CorrectionChooserSnapshot(1, ANCHOR, rows("a", "b"), panel=panel())
    with pytest.raises(ValueError, match="one note per row"):
        CorrectionChooserSnapshot(1, ANCHOR, rows("a"), panel=panel())
    view = CorrectionChooserColumnView("a b", (CorrectionChooserColumn((0, 1), (0, 1)),))
    column_rows = (
        CorrectionChooserRow(0, "A", "c b", (0, 1), "homophone"),
        CorrectionChooserRow(1, "C", "d b", (0, 1), "homophone"),
    )
    with pytest.raises(ValueError, match="column view"):
        CorrectionChooserSnapshot(1, ANCHOR, column_rows, column_view=view, panel=panel())
    with pytest.raises(ValueError, match="pair up"):
        panel(clickable=(True,))


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def test_a_panel_stacks_heading_sections_tiles_and_footer_within_its_width() -> None:
    result = layout(width=700)
    assert result.heading_band.y == 0 and result.heading_band.width == 700
    assert result.footer_band.y + result.footer_band.height == result.height
    assert result.footer_band.width == 700
    texts = {(text.role, text.text): text for text in result.texts}
    assert ("label", "APPLICATION IN FOCUS") in texts and ("label", "PLEASE SAY") in texts
    order = [text.rect.y for text in result.texts if text.role in {"heading", "label", "strong", "body"}]
    assert order == sorted(order)
    # A rule between the sections and one before the actions.
    assert len(result.rules) == 2
    assert texts[("footer", "Listening.")].centered
    for text in result.texts:
        assert 0 <= text.rect.x and text.rect.x + text.rect.width <= 700
        assert result.heading_band.y <= text.rect.y < result.height
    (first, say), (second, cancel) = result.tiles
    assert (first, second) == (0, 1)
    assert say.y == cancel.y and say.height == cancel.height and say.x + say.width < cancel.x
    assert result.heading_band.height <= say.y < result.footer_band.y


def test_tiles_too_wide_for_one_row_wrap_onto_the_next() -> None:
    wide = panel(notes=("x" * 30, "y" * 30), clickable=(True, True))
    (_first, top), (_second, below) = layout(wide, ('"confirm"', '"cancel"'), width=500).tiles
    assert below.x == top.x and below.y > top.y + top.height


def test_long_text_wraps_and_pushes_everything_below_it_down() -> None:
    short = layout()
    long = layout(panel(sections=(
        ChooserPanelSection("What this does", (("body", "word " * 60),)),
    )))
    body = next(text for text in long.texts if text.role == "body")
    assert body.wrapped and body.rect.height > LINE
    assert long.tiles[0][1].y > body.rect.y + body.rect.height
    assert long.height > short.height - 100


# ---------------------------------------------------------------------------
# Native clicks (no window: the message handler and hit-testing)
# ---------------------------------------------------------------------------


class _User32:
    def GetMessageTime(self) -> int:
        return 500


def _bindings() -> tuple[CtypesCorrectionChooserBindings, Rect, Rect]:
    value = CorrectionChooserSnapshot(3, ANCHOR, rows('"switch to …"', '"cancel"'), panel=panel())
    panel_layout = layout()
    origin = (200, 100)
    bindings = object.__new__(CtypesCorrectionChooserBindings)
    bindings._user32 = _User32()
    bindings._events = deque(maxlen=128)
    bindings._presented_input_timestamp_ms = 0
    bindings._notice_visible = False
    bindings._scroll_up_rect = bindings._scroll_down_rect = None
    bindings._press = None
    bindings._pointer = None
    bindings._snapshot = value
    bindings._panel = panel_layout
    bindings._panel_origin = origin
    tiles = [Rect(origin[0] + tile.x, origin[1] + tile.y, tile.width, tile.height)
             for _index, tile in panel_layout.tiles]
    bindings._paint_result = ChooserPaintResult(
        Rect(0, 0, 1920, 1040), Rect(0, 0, 1920, 1040), 96, "centered", 0,
        ((1, tiles[1]),), (), 1, 14,
    )
    return bindings, tiles[0], tiles[1]


def _click(bindings: CtypesCorrectionChooserBindings, point: tuple[int, int]) -> list[object]:
    x, y = point
    for message in (0x0201, 0x0202):
        assert bindings._handle_input_message(812, message, 0, (y << 16) | x) == 0
    return [event.observation.kind if event.observation is not None else event.choice
            for event in bindings.drain_events()]


def _centre(rect: Rect) -> tuple[int, int]:
    return rect.x + rect.width // 2, rect.y + rect.height // 2


def test_a_clickable_tile_chooses_its_row_and_the_backdrop_cancels() -> None:
    bindings, say, cancel = _bindings()
    events = _click(bindings, _centre(cancel))
    assert events[:2] == ["down", "accepted_up"]
    choice = events[2]
    assert isinstance(choice, CorrectionChooserChoice)
    assert (choice.epoch, choice.choice_index, choice.label) == (3, 1, "2")
    # A spoken-only tile and the panel's own text are inert; only the backdrop closes it.
    assert _click(bindings, _centre(say)) == ["down", "ignored_up"]
    assert _click(bindings, (210, 110)) == ["down", "ignored_up"]
    assert _click(bindings, (20, 20)) == ["down", "cancelled"]


# ---------------------------------------------------------------------------
# Pixels
# ---------------------------------------------------------------------------


def test_the_backdrop_is_premultiplied_black_and_the_panel_opaque() -> None:
    width, height = 4, 2
    values = bytearray(b"\x11\x22\x33\x44" * (width * height))
    buffer = (ctypes.c_ubyte * len(values)).from_buffer(values)
    frame = _NativeFrame(0, 0, 0, ctypes.addressof(buffer), width, height, width * 4)
    _fill_premultiplied_black(frame, 115)
    assert bytes(values) == bytes((0, 0, 0, 115)) * (width * height)
    values[4:8] = b"\x10\x20\x30\x00"  # GDI paints RGB and leaves alpha at zero
    force_opaque_alpha(ctypes.c_void_p(frame.bits), width, height, rect=Rect(1, 0, 1, 1))
    assert bytes(values[4:8]) == b"\x10\x20\x30\xff"
    assert bytes(values[8:12]) == bytes((0, 0, 0, 115))
    with pytest.raises(ValueError, match="alpha"):
        force_opaque_alpha(ctypes.c_void_p(frame.bits), width, height, alpha=256)


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class _Renderer:
    def __init__(self) -> None:
        self.snapshots: list[CorrectionChooserSnapshot] = []
        self.choices: list[CorrectionChooserChoice] = []
        self.observations: list[CorrectionChooserInputObservation] = []

    def start(self) -> CorrectionChooserDiagnostics:
        return CorrectionChooserDiagnostics(True)

    def show(self, snapshot: CorrectionChooserSnapshot) -> CorrectionChooserAck:
        self.snapshots.append(snapshot)
        return CorrectionChooserAck("show", "shown", snapshot.epoch, snapshot.epoch)

    def drain_choices(self) -> tuple[CorrectionChooserChoice, ...]:
        values, self.choices = tuple(self.choices), []
        return values

    def drain_input_observations(self) -> tuple[CorrectionChooserInputObservation, ...]:
        values, self.observations = tuple(self.observations), []
        return values


def prompt(epoch: int = 4) -> ApplicationPrompt:
    return ApplicationPrompt(
        epoch, Rect(100, 100, 600, 400), '"switch to fat g" will now select this window',
        "Fat G", "Fat G Main", r"C:\Apps\fat.exe", "Nothing is saved yet.",
        (
            ApplicationPromptAction('"confirm"', "save this name", "confirm"),
            ApplicationPromptAction('"switch to …"', "say a different name"),
            ApplicationPromptAction('"cancel"', "close without saving", "cancel"),
        ),
        "Listening.",
    )


def test_the_prompt_becomes_a_panel_naming_the_window_it_will_select() -> None:
    value = application_panel(prompt())
    assert value.heading == '"switch to fat g" will now select this window'
    focus, what = value.sections
    assert (focus.label, focus.lines) == ("Application in focus", (
        ("strong", "Fat G"), ("body", "Window title: Fat G Main"), ("dim", r"C:\Apps\fat.exe"),
    ))
    assert what.lines == (("body", "Nothing is saved yet."),)
    assert value.notes == ("save this name", "say a different name", "close without saving")
    assert value.clickable == (True, False, True)
    assert not value.alert
    assert application_panel(replace(prompt(), footer="Heard x.", feedback=True)).alert
    untitled = application_panel(ApplicationPrompt(
        1, Rect(0, 0, 1, 1), "Name this application", "", "", r"C:\Apps\fat.exe", "x", (), "y",
    ))
    assert untitled.sections[0].lines == (("strong", "fat.exe"), ("dim", r"C:\Apps\fat.exe"))


def test_the_adapter_maps_clicks_to_actions_and_a_backdrop_click_to_cancel() -> None:
    renderer = _Renderer()
    adapter = ApplicationChooserPrompt(renderer)  # type: ignore[arg-type]
    assert adapter.show(prompt(4))
    snapshot = renderer.snapshots[-1]
    assert snapshot.panel is not None and not snapshot.show_sources
    assert [row.text for row in snapshot.rows] == ['"confirm"', '"switch to …"', '"cancel"']
    renderer.choices = [
        CorrectionChooserChoice(4, 0, "1", 812, (1, 1), 10),
        CorrectionChooserChoice(4, 1, "2", 812, (1, 1), 11),  # spoken-only: no click form
        CorrectionChooserChoice(3, 2, "3", 812, (1, 1), 12),  # an older prompt
    ]
    assert adapter.choices() == ((4, "confirm"),)
    renderer.observations = [
        CorrectionChooserInputObservation("cancelled", 3, 812, (1, 1), 13),
        CorrectionChooserInputObservation("cancelled", 4, 812, (1, 1), 14),
        CorrectionChooserInputObservation("cancelled", 4, 812, (1, 1), 15),
    ]
    assert adapter.choices() == ((4, "cancel"),)
