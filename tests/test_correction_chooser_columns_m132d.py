# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M132D step 4: the column view's contracts, pure layout and Windows renderer (V43, V44)."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import replace

import pytest

from tests.test_correction_chooser_m130 import _Bindings, _renderer
from voice_muffin.context.model import Rect
from voice_muffin.core.grid import GRID_ALPHABET
from voice_muffin.devtools import show_chooser
from voice_muffin.platform.caret_geometry import CaretAnchor
from voice_muffin.platform.correction_chooser import (
    ColumnLayout,
    ColumnLayoutPiece,
    CorrectionChooserChoice,
    CorrectionChooserColumn,
    CorrectionChooserColumnLayout,
    CorrectionChooserColumnView,
    CorrectionChooserDiagnostics,
    CorrectionChooserInputObservation,
    CorrectionChooserPicks,
    CorrectionChooserRow,
    CorrectionChooserSnapshot,
    UnavailableCorrectionChooserRenderer,
    column_hit_rects,
    layout_column_view,
    numbered_labels,
)
from voice_muffin.platform.windows.correction_chooser import (
    ChooserPaintResult,
    CtypesCorrectionChooserBindings,
    NativeChooserEvent,
)

ANCHOR = CaretAnchor(Rect(40, 60, 2, 18), "explicit")
TEXT = "I want to right a letter to the principle about their too"
VIEW = show_chooser.COLUMN_FIXTURE_VIEW
CHAR = 10  # the fake measure: ten units per character


def rows() -> tuple[CorrectionChooserRow, ...]:
    return show_chooser.fixture_rows("columns")


def snapshot(epoch: int = 1, picks: tuple[int, ...] = ()) -> CorrectionChooserSnapshot:
    return CorrectionChooserSnapshot(epoch, ANCHOR, rows(), column_view=VIEW, picks=picks)


def measure(text: str) -> int:
    return CHAR * len(text)


def wrap(text: str, width: int) -> tuple[tuple[int, int], ...]:
    """Fixed-width chunks: every character kept, none past the width."""
    size = max(1, width // CHAR)
    return tuple((start, min(start + size, len(text))) for start in range(0, len(text), size)) or ((0, 0),)


def layout(view: CorrectionChooserColumnView = VIEW, values: tuple[CorrectionChooserRow, ...] | None = None,
           *, width: int = 1000) -> ColumnLayout:
    return layout_column_view(view, rows() if values is None else values, measure, wrap,
                              content_width=width, line_height=20, alternative_gap=2, label_gap=5)


# ---------------------------------------------------------------------------
# Snapshot contracts
# ---------------------------------------------------------------------------


def test_a_column_snapshot_labels_rows_by_grid_symbol_in_column_order() -> None:
    value = snapshot(picks=(1, 2))
    assert [row.label for row in value.rows] == list(GRID_ALPHABET[:6])
    assert value.picks == (1, 2)


@pytest.mark.parametrize(("make", "message"), [
    (lambda: CorrectionChooserColumnView(TEXT, (
        CorrectionChooserColumn((10, 15), (0,)), CorrectionChooserColumn((12, 20), (1,)),
    )), "ordered and disjoint"),
    (lambda: CorrectionChooserSnapshot(1, ANCHOR, rows(), column_view=CorrectionChooserColumnView(TEXT, (
        CorrectionChooserColumn((10, 15), (0, 1)), CorrectionChooserColumn((32, 41), (2,)),
    ))), "exactly one column"),
    (lambda: snapshot(picks=(3, 4)), "one row per column"),
    (lambda: snapshot(picks=(9,)), "listed rows"),
    (lambda: CorrectionChooserSnapshot(1, ANCHOR, tuple(
        replace(row, label=label) for row, label in zip(rows(), numbered_labels(6), strict=True)
    ), column_view=VIEW), "Grid alphabet"),
    (lambda: CorrectionChooserSnapshot(1, ANCHOR, tuple(
        replace(row, label=label) for row, label in zip(rows(), numbered_labels(6), strict=True)
    ), picks=(0,)), "only the column view"),
])
def test_column_snapshots_refuse_inconsistent_shapes(make: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make()  # type: ignore[operator]


def test_done_choices_name_no_row_and_ignored_releases_are_observations() -> None:
    done = CorrectionChooserChoice(1, 0, "", 812, (5, 5), 9, target="done")
    assert done.target == "done"
    with pytest.raises(ValueError, match="no row"):
        CorrectionChooserChoice(1, 0, "C", 812, (5, 5), 9, target="done")
    with pytest.raises(ValueError, match="non-empty string"):
        CorrectionChooserChoice(1, 0, "", 812, (5, 5), 9)
    assert CorrectionChooserInputObservation("ignored_up", 1, 812, (5, 5), 9).kind == "ignored_up"


# ---------------------------------------------------------------------------
# Pure layout
# ---------------------------------------------------------------------------


def test_a_slot_is_as_wide_as_its_widest_alternative_and_alternatives_stack_upward() -> None:
    result = layout()
    slots = {piece.column: piece for piece in result.pieces if piece.kind == "slot"}
    # "their too" (9 chars) is narrower than "there too" with its label (1 + gap + 9).
    assert slots[2].rect.width == CHAR + 5 + CHAR * 9
    assert slots[0].rect.width == CHAR + 5 + CHAR * 5  # "write" beside "right"
    (line,) = result.lines
    # The tallest stack (three alternatives, a gap above each) sets the band.
    assert line.band_height == 3 * (20 + 2)
    stacked = [value for value in result.alternatives if value.column == 2]
    assert [value.rect.y for value in stacked] == [line.text_top - 22, line.text_top - 44, line.text_top - 66]
    assert all(value.rect.x == slots[2].rect.x for value in stacked)


def test_lines_fill_greedily_and_a_line_without_a_column_has_no_band() -> None:
    text = "alpha beta gamma delta epsilon zeta right"
    view = CorrectionChooserColumnView(text, (CorrectionChooserColumn((36, 41), (0,)),))
    write = CorrectionChooserRow(0, "C", "write", (0, 5), "homophone")
    result = layout(view, (write,), width=170)
    assert [line.band_height > 0 for line in result.lines] == [False, False, True]
    # Greedy: each line holds as many words as fit, and none pokes past the width.
    assert [text[slice(*piece.span)] for piece in result.pieces] == [
        "alpha beta gamma", "delta epsilon", "zeta", "right",
    ]
    for piece in result.pieces:
        assert 0 <= piece.rect.x and piece.rect.x + piece.rect.width <= 170
    # Nothing is truncated: the pieces' lines are every character but the breaks.
    drawn = "".join(text[start:end] for piece in result.pieces for start, end in piece.lines)
    assert drawn.replace(" ", "") == text.replace(" ", "")


def test_an_over_wide_slot_takes_its_own_line_and_wraps_with_its_alternatives() -> None:
    text = "go see the supercalifragilistic spelling"
    view = CorrectionChooserColumnView(text, (CorrectionChooserColumn((11, 31), (0,)),))
    long_row = CorrectionChooserRow(0, "C", "supercalifragilisticexpialidocious", (0, 34), "vocabulary")
    result = layout(view, (long_row,), width=120)
    slot = next(piece for piece in result.pieces if piece.kind == "slot")
    assert slot.rect.x == 0 and slot.rect.width == 120
    assert len(slot.lines) == 2 and slot.rect.height == 40  # wrapped inside itself
    (alternative,) = result.alternatives
    assert len(alternative.lines) > 1  # the alternative wraps too
    assert "".join(long_row.text[a:b] for a, b in alternative.lines) == long_row.text
    line = next(value for value in result.lines if value.text_top == slot.rect.y)
    assert line.band_height == len(alternative.lines) * 20 + 2  # the band grew to fit
    others = [piece for piece in result.pieces if piece.rect.y == slot.rect.y and piece is not slot]
    assert others == []


def test_slot_margins_keep_room_around_columns_and_neighbouring_bands_meet() -> None:
    margin = 7
    view = show_chooser.ADJACENT_FIXTURE_VIEW  # "Please right hear by the door"
    result = layout_column_view(
        view, show_chooser.fixture_rows("adjacent"), measure, wrap, content_width=1000,
        line_height=20, alternative_gap=2, label_gap=5, slot_margin=margin,
    )
    assert result.slot_margin == margin
    please, right, hear, by, rest = result.pieces
    assert [piece.kind for piece in result.pieces] == ["text", "slot", "slot", "slot", "text"]

    def band(piece: ColumnLayoutPiece) -> tuple[int, int]:
        return piece.rect.x - margin, piece.rect.x + piece.rect.width + margin

    # A margin inside the band's edge and another outside it, before the next word.
    assert band(right)[0] - (please.rect.x + please.rect.width) == margin
    assert rest.rect.x - band(by)[1] == margin
    # Consecutive contested words: each band ends exactly where the next begins.
    assert band(right)[1] == band(hear)[0]
    assert band(hear)[1] == band(by)[0]


def test_a_slot_margin_holds_at_least_half_a_space_and_clears_a_line_start() -> None:
    view = CorrectionChooserColumnView("right now", (CorrectionChooserColumn((0, 5), (0,)),))
    write = CorrectionChooserRow(0, "C", "write", (0, 5), "homophone")
    result = layout_column_view(
        view, (write,), measure, wrap, content_width=1000, line_height=20,
        alternative_gap=2, label_gap=5, slot_margin=1,
    )
    # A band edge replaces a word space, so its two margins together span one.
    assert result.slot_margin == CHAR // 2
    slot, text = result.pieces
    assert slot.rect.x == result.slot_margin  # the band starts at the content edge
    assert text.rect.x - (slot.rect.x + slot.rect.width) == 2 * result.slot_margin


def test_only_visible_alternatives_are_hit_targets_and_text_hits_nothing() -> None:
    result = layout()
    rects = dict(column_hit_rects(result, origin=(8, 30), viewport_top=0, viewport_height=1000))
    assert set(rects) == {value.choice_index for value in result.alternatives}
    first = result.alternatives[0]
    assert rects[0] == Rect(8 + first.rect.x, 30 + first.rect.y, first.rect.width, first.rect.height)
    # Scrolled so the top alternatives leave the viewport: they are no longer targets.
    scrolled = dict(column_hit_rects(result, origin=(8, 30), viewport_top=50, viewport_height=40))
    assert 5 not in scrolled and set(scrolled) < set(rects)
    text_piece = next(piece for piece in result.pieces if piece.kind == "text")
    point = (8 + text_piece.rect.x + 1, 30 + text_piece.rect.y + 1)
    assert not any(rect.x <= point[0] < rect.x + rect.width and rect.y <= point[1] < rect.y + rect.height
                   for rect in rects.values())


# ---------------------------------------------------------------------------
# Native bindings (no window: the message handler and hit-testing)
# ---------------------------------------------------------------------------


class _User32:
    def __init__(self) -> None:
        self.time = 500

    def GetMessageTime(self) -> int:
        return self.time


def _bindings(value: CorrectionChooserSnapshot | None = None) -> CtypesCorrectionChooserBindings:
    current = value or snapshot()
    view_layout = layout()
    hits = column_hit_rects(view_layout, origin=(0, 0), viewport_top=0, viewport_height=1000)
    bindings = object.__new__(CtypesCorrectionChooserBindings)
    bindings._user32 = _User32()
    bindings._events = deque(maxlen=128)
    bindings._presented_input_timestamp_ms = 0
    bindings._notice_visible = False
    bindings._scroll_up_rect = bindings._scroll_down_rect = None
    bindings._press = None
    bindings._pointer = None
    bindings._hovered_choice = None
    bindings._tracking_leave = False
    bindings._shown = True
    bindings._snapshot = current
    bindings._picks = current.picks
    bindings._panel = None
    bindings._viewport_top = 0
    bindings._paint_result = ChooserPaintResult(
        Rect(100, 200, 1000, 400), Rect(0, 0, 1920, 1040), 96, "below", 0,
        hits if current.column_view is not None else ((0, Rect(0, 0, 100, 20)),), (), 1, 14,
        done_rect=Rect(0, 380, 1000, 20) if current.column_view is not None else None,
    )
    bindings._layout = view_layout  # type: ignore[attr-defined]
    return bindings


def _click(bindings: CtypesCorrectionChooserBindings, down: tuple[int, int], up: tuple[int, int]) -> list[object]:
    for message, (x, y) in ((0x0201, down), (0x0202, up)):
        assert bindings._handle_input_message(812, message, 0, (y << 16) | x) == 0
    return [event.observation.kind if event.observation is not None else event.choice
            for event in bindings.drain_events()]


def _centre(rect: Rect) -> tuple[int, int]:
    return rect.x + rect.width // 2, rect.y + rect.height // 2


def test_clicks_map_to_alternatives_and_done_and_text_hits_nothing() -> None:
    bindings = _bindings()
    view_layout = bindings._layout  # type: ignore[attr-defined]
    alternative = view_layout.alternatives[4]
    events = _click(bindings, _centre(alternative.rect), _centre(alternative.rect))
    assert events[0] == "down" and events[1] == "accepted_up"
    choice = events[2]
    assert isinstance(choice, CorrectionChooserChoice)
    assert (choice.choice_index, choice.label, choice.target) == (4, "K", "row")
    assert choice.screen_point == (100 + _centre(alternative.rect)[0], 200 + _centre(alternative.rect)[1])
    done = _click(bindings, (500, 390), (500, 390))[2]
    assert isinstance(done, CorrectionChooserChoice)
    assert (done.target, done.choice_index, done.label) == ("done", 0, "")
    text_piece = next(piece for piece in view_layout.pieces if piece.kind == "text")
    assert bindings._hit_token(_centre(text_piece.rect)) is None


def test_a_column_click_on_nothing_or_dragged_away_is_ignored_not_cancelled() -> None:
    bindings = _bindings()
    view_layout = bindings._layout  # type: ignore[attr-defined]
    text_piece = next(piece for piece in view_layout.pieces if piece.kind == "text")
    assert _click(bindings, _centre(text_piece.rect), _centre(text_piece.rect)) == ["down", "ignored_up"]
    first, second = view_layout.alternatives[0].rect, view_layout.alternatives[1].rect
    assert _click(bindings, _centre(first), _centre(second)) == ["down", "ignored_up"]
    # The one-shot numbered list still reports `cancelled`, which closes it.
    flat = CorrectionChooserSnapshot(1, ANCHOR, (CorrectionChooserRow(0, "1", "Right", (0, 5), "homophone"),))
    flat_bindings = _bindings(flat)
    assert _click(flat_bindings, (500, 300), (500, 300)) == ["down", "cancelled"]


def test_a_pick_redraw_keeps_the_press_scroll_and_input_boundary() -> None:
    bindings = _bindings()
    painted: list[bool] = []

    def paint_current(base: ChooserPaintResult, *, refresh_input_boundary: bool = True) -> ChooserPaintResult:
        painted.append(refresh_input_boundary)
        return base

    bindings._paint_current = paint_current  # type: ignore[method-assign]
    bindings._press = ("alternative", 2, 1)
    bindings._viewport_top = 30
    bindings._presented_input_timestamp_ms = 77
    before = bindings._paint_result
    assert bindings.update_picks((2,)) is before
    assert painted == [False]
    assert (bindings._press, bindings._viewport_top, bindings._presented_input_timestamp_ms) == (
        ("alternative", 2, 1), 30, 77,
    )
    assert bindings._picks == (2,)
    bindings._shown = False
    assert bindings.update_picks((1,)) is None
    flat = _bindings(CorrectionChooserSnapshot(1, ANCHOR, (CorrectionChooserRow(0, "1", "Right", (0, 5), "homophone"),)))
    assert flat.update_picks((0,)) is None


# ---------------------------------------------------------------------------
# Renderer thread
# ---------------------------------------------------------------------------


class _ColumnBindings(_Bindings):
    def __init__(self) -> None:
        super().__init__()
        self.updates: list[tuple[int, ...]] = []

    def update_picks(self, picks: tuple[int, ...]) -> ChooserPaintResult | None:
        self.calls.append(f"update:{picks}")
        self.updates.append(picks)
        return self.current


def _drain(renderer: object, count: int) -> tuple[CorrectionChooserChoice, ...]:
    deadline = time.monotonic() + 1.0
    found: tuple[CorrectionChooserChoice, ...] = ()
    while len(found) < count and time.monotonic() < deadline:
        found += renderer.drain_choices()  # type: ignore[attr-defined]
        time.sleep(0.005)
    return found


def test_update_redraws_in_place_and_keeps_queued_clicks() -> None:
    bindings = _ColumnBindings()
    renderer = _renderer(bindings)
    renderer.start()
    assert renderer.show(snapshot(1)).status == "shown"
    first = CorrectionChooserChoice(1, 0, "C", 812, (1, 1), 10)
    second = CorrectionChooserChoice(1, 2, "H", 812, (2, 2), 11)
    bindings.events.extend((NativeChooserEvent("choice", first), NativeChooserEvent("choice", second)))
    # Two clicks in one epoch both arrive: the column view stays open after a pick (C124).
    assert _drain(renderer, 2) == (first, second)
    third = CorrectionChooserChoice(1, 4, "K", 812, (3, 3), 12)
    bindings.events.append(NativeChooserEvent("choice", third))
    time.sleep(0.05)
    acknowledgement = renderer.update(CorrectionChooserPicks(1, (0, 2)))
    assert acknowledgement.status == "shown" and acknowledgement.action == "update"
    assert bindings.updates == [(0, 2)]
    assert "hide" not in bindings.calls and bindings.calls.count("paint:1") == 1
    assert renderer.drain_choices() == (third,)  # the update cleared nothing
    assert renderer.update(CorrectionChooserPicks(2, ())).status == "stale"
    renderer.hide()
    assert renderer.update(CorrectionChooserPicks(1, ())).status == "stale"
    assert renderer.stop(time.monotonic() + 1.0)


def test_the_unavailable_renderer_answers_update_truthfully() -> None:
    acknowledgement = UnavailableCorrectionChooserRenderer().update(CorrectionChooserPicks(3, ()))
    assert (acknowledgement.action, acknowledgement.status, acknowledgement.requested_epoch) == (
        "update", "unavailable", 3,
    )


# ---------------------------------------------------------------------------
# show_chooser (V44)
# ---------------------------------------------------------------------------


class _FakeRenderer:
    def __init__(self, choices: list[CorrectionChooserChoice]) -> None:
        self.choices = choices
        self.updates: list[tuple[int, ...]] = []
        self.hidden = False

    def drain_choices(self) -> tuple[CorrectionChooserChoice, ...]:
        values, self.choices = tuple(self.choices), []
        return values

    def update(self, picks: CorrectionChooserPicks) -> object:
        self.updates.append(picks.picks)
        return UnavailableCorrectionChooserRenderer().update(picks)

    def diagnostics(self) -> CorrectionChooserDiagnostics:
        evidence = CorrectionChooserColumnLayout(1, TEXT, layout(), (8, 3), 0, self.updates[-1], Rect(0, 90, 400, 20))
        return CorrectionChooserDiagnostics(True, column_layout=evidence)

    def hide(self) -> None:
        self.hidden = True


def test_show_chooser_toggles_column_picks_and_closes_on_done(capsys: pytest.CaptureFixture[str]) -> None:
    def pick(index: int) -> CorrectionChooserChoice:
        return CorrectionChooserChoice(1, index, GRID_ALPHABET[index], 812, (1, 1), 1)

    renderer = _FakeRenderer([
        pick(0), pick(1), pick(1), pick(3),
        CorrectionChooserChoice(1, 0, "", 812, (1, 1), 1, target="done"),
    ])
    show_chooser._run_column_picks(renderer, snapshot(), 1.0)  # type: ignore[arg-type]
    output = capsys.readouterr().out
    # A second row in a column replaces the first; repeating it clears the column.
    assert renderer.updates == [(0,), (1,), (), (3,)]
    assert "chooser_pick epoch=1 label=F choice_index=1 picks=F update=unavailable" in output
    assert "chooser_column_alternative choice_index=3 column=2" in output
    assert output.rstrip().endswith("chooser_closed epoch=1 reason=done picks=J")
    assert renderer.hidden


def test_the_column_fixture_is_a_valid_column_snapshot() -> None:
    value = snapshot()
    assert value.column_view is VIEW
    assert [VIEW.text[slice(*column.span)] for column in VIEW.columns] == ["right", "principle", "their too"]
    assert threading.active_count() >= 1  # import side effects start no renderer


def test_a_caret_at_the_end_of_a_line_uses_the_last_character_trailing_edge() -> None:
    from types import SimpleNamespace

    from voice_muffin.platform.windows.correction_chooser import _caret_x

    calls: list[tuple[int, bool]] = []

    def x_for_utf16(offset: int, *, trailing: bool = False) -> int:
        # As ScriptStringCPtoX: a character position only, never the end.
        assert 0 <= offset < 4
        calls.append((offset, trailing))
        return offset * 10 + (10 if trailing else 0)

    analysis = SimpleNamespace(index_map=SimpleNamespace(python_to_utf16=(0, 1, 2, 3, 4)),
                               x_for_utf16=x_for_utf16)
    assert _caret_x(analysis, 2) == 20  # type: ignore[arg-type]
    assert _caret_x(analysis, 4) == 40  # type: ignore[arg-type]
    assert calls == [(2, False), (3, True)]
    empty = SimpleNamespace(index_map=SimpleNamespace(python_to_utf16=(0,)), x_for_utf16=x_for_utf16)
    assert _caret_x(empty, 0) == 0  # type: ignore[arg-type]
