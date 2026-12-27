# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M200 step 6: a narrow target's deep column lays out, sizes and places like any other."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.test_correction_devtools_m130 import _Renderer
from voice_muffin.context.model import Rect
from voice_muffin.core.config import LexiconChooserConfig
from voice_muffin.core.grid import GRID_ALPHABET
from voice_muffin.devtools import show_chooser
from voice_muffin.platform.caret_geometry import CaretAnchor
from voice_muffin.platform.correction_chooser import (
    ColumnLayout,
    CorrectionChooserSnapshot,
    column_hit_rects,
    layout_column_view,
    place_correction_chooser,
    size_column_popup,
)

VIEW = show_chooser.DEEP_COLUMN_FIXTURE_VIEW
ROWS = show_chooser.fixture_rows("deep-column")
DEPTH = len(ROWS)
CHAR = 10  # the fake measure: ten units per character
LINE = 20
GAP = 3
LABEL_GAP = 4
POPUP_WIDTH = 560
MAX_HEIGHT = 420
# Isolated chrome in the renderer's 100 % proportions: margins, scroll controls, Done footer.
CHROME = {"vertical_margin": 2, "scroll_height": 24, "footer_height": 28}
WORK = Rect(0, 0, 1920, 1040)


def measure(text: str) -> int:
    return CHAR * len(text)


def wrap(text: str, width: int) -> tuple[tuple[int, int], ...]:
    size = max(1, width // CHAR)
    return tuple((start, min(start + size, len(text))) for start in range(0, len(text), size)) or ((0, 0),)


def layout() -> ColumnLayout:
    return layout_column_view(VIEW, ROWS, measure, wrap, content_width=POPUP_WIDTH - 16, line_height=LINE,
                              alternative_gap=GAP, label_gap=LABEL_GAP)


def test_the_fixture_is_one_word_with_eight_stacked_alternatives() -> None:
    snapshot = CorrectionChooserSnapshot(1, CaretAnchor(Rect(40, 60, 2, 18), "explicit"), ROWS, column_view=VIEW)
    assert DEPTH == 8
    assert [row.label for row in snapshot.rows] == list(GRID_ALPHABET[:DEPTH])
    assert [row.source for row in ROWS] == ["homophone"] + ["sound-alike"] * (DEPTH - 1)
    # Each row's text is the whole column after its edit.
    assert all(row.text[slice(*row.changed_span)] == row.text for row in ROWS)
    assert [VIEW.text[slice(*column.span)] for column in VIEW.columns] == ["beach"]


def test_eight_alternatives_stack_upward_in_one_band_and_all_are_targets() -> None:
    result = layout()
    (line,) = result.lines
    assert line.band_height == DEPTH * (LINE + GAP)
    assert result.content_height == line.band_height + LINE
    (slot,) = [piece for piece in result.pieces if piece.kind == "slot"]
    assert slot.rect.width == CHAR + LABEL_GAP + CHAR * len("beaches")  # the widest alternative
    stacked = sorted(result.alternatives, key=lambda value: value.choice_index)
    assert [value.rect.y for value in stacked] == [line.text_top - (index + 1) * (LINE + GAP) for index in range(DEPTH)]
    assert {value.rect.x for value in stacked} == {slot.rect.x}
    rects = column_hit_rects(result, origin=(8, 2), viewport_top=0, viewport_height=result.content_height)
    assert [index for index, _ in rects] == list(range(DEPTH))


def test_the_deep_popup_fits_without_scrolling_and_places_below_above_or_clamped() -> None:
    content = layout().content_height
    size = size_column_popup(content, max_height=MAX_HEIGHT, **CHROME)
    assert not size.overflow and size.viewport_height == content
    assert size.height == content + 2 * CHROME["vertical_margin"] + CHROME["footer_height"]
    below = place_correction_chooser(Rect(40, 100, 2, 18), (POPUP_WIDTH, size.height), WORK)
    assert (below.placement, below.popup_rect.y) == ("below", 100 + 18 + 6)
    above = place_correction_chooser(Rect(40, 950, 2, 18), (POPUP_WIDTH, size.height), WORK)
    assert (above.placement, above.popup_rect.y + above.popup_rect.height) == ("above", 950 - 6)
    # A short work area holds the whole popup, but on neither side of the caret.
    short = Rect(0, 0, 1366, size.height + 40)
    clamped = place_correction_chooser(Rect(40, short.height // 2, 2, 18), (POPUP_WIDTH, size.height), short)
    assert clamped.placement == "clamped"
    assert clamped.popup_rect.height == size.height
    assert short.y <= clamped.popup_rect.y and clamped.popup_rect.y + size.height <= short.y + short.height


def test_a_work_area_shorter_than_the_stack_scrolls_and_every_alternative_stays_reachable() -> None:
    result = layout()
    work = Rect(0, 0, 1366, 200)
    size = size_column_popup(result.content_height, max_height=min(work.height, MAX_HEIGHT), **CHROME)
    assert size.overflow and size.height == work.height
    assert size.viewport_height < result.content_height
    placement = place_correction_chooser(Rect(40, 90, 2, 18), (POPUP_WIDTH, size.height), work)
    assert placement.placement == "clamped" and placement.popup_rect == Rect(40, 0, POPUP_WIDTH, 200)
    viewport_bottom = size.content_origin_y + size.viewport_height
    whole: set[int] = set()
    for top in range(result.content_height - size.viewport_height + 1):
        for index, rect in column_hit_rects(result, origin=(8, size.content_origin_y), viewport_top=top,
                                            viewport_height=size.viewport_height):
            # A target never reaches the scroll controls or the Done footer.
            assert size.content_origin_y <= rect.y and rect.y + rect.height <= viewport_bottom
            if rect.height == LINE:
                whole.add(index)
    assert whole == set(range(DEPTH))
    first = column_hit_rects(result, origin=(8, size.content_origin_y), viewport_top=0,
                             viewport_height=size.viewport_height)
    assert len(first) < DEPTH  # scrolling is what reaches the rest


@pytest.mark.parametrize(("content", "settings", "message"), [
    (0, {}, "content_height"),
    (100, {"max_height": 0}, "max_height"),
    (100, {"footer_height": -1}, "footer_height"),
])
def test_popup_sizing_refuses_impossible_values(content: int, settings: dict[str, int], message: str) -> None:
    values = {"max_height": MAX_HEIGHT, **CHROME, **settings}
    with pytest.raises(ValueError, match=message):
        size_column_popup(content, **values)


def test_show_chooser_shows_the_deep_fixture_as_a_column_view(monkeypatch: pytest.MonkeyPatch) -> None:
    renderer = _Renderer(choose=False)
    configs: list[LexiconChooserConfig] = []
    shown: list[CorrectionChooserSnapshot] = []
    config = SimpleNamespace(
        context=SimpleNamespace(uia_call_timeout_ms=37),
        lexicon=SimpleNamespace(chooser=LexiconChooserConfig(max_choices=15, column_view=False, timeout_s=0.05)),
    )
    monkeypatch.setattr(show_chooser, "load_config", lambda _path: config)

    def create(chooser: LexiconChooserConfig, **_kwargs: object) -> _Renderer:
        configs.append(chooser)
        return renderer

    monkeypatch.setattr(show_chooser, "create_correction_chooser_renderer", create)
    monkeypatch.setattr(show_chooser, "_foreground_window", lambda: 55)
    monkeypatch.setattr(show_chooser, "_run_column_picks", lambda _renderer, value, _timeout: shown.append(value))
    show_chooser.main(
        config_path="unused",  # type: ignore[arg-type]
        focus_delay=0.0, fixture="deep-column", timeout=0.1, max_choices=None, anchor="400,300,2,18",
        benchmark=False, iterations=3,
    )
    assert [value.column_view for value in configs] == [True]
    (snapshot,) = shown
    assert snapshot.column_view is VIEW and snapshot.rows == ROWS
