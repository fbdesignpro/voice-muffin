# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

import tomllib
from dataclasses import replace
from itertools import pairwise, product

import pytest

from voice_muffin.context.model import Rect, VoiceMuffinContext
from voice_muffin.core.config import (
    GridConfig,
    OverlayFontConfig,
    load_config,
    locate_default_config,
)
from voice_muffin.core.grid import (
    GRID_ALPHABET,
    GRID_CAPACITY,
    GRID_EXCLUDED_LABELS,
    GridDisplay,
    GridSnapshot,
    build_grid_layout,
    grid_label,
    grid_label_index,
    pixel_font_scale,
)
from voice_muffin.recognition.grid import (
    GridAction,
    GridCodeParser,
    parse_grid_direction,
    parse_grid_directions,
    resolve_grid_utterance,
)
from voice_muffin.recognition.overlay_actions import PointerAction


@pytest.fixture(scope="module")
def parser():
    return GridCodeParser()


def test_all_addresses_are_unique_fixed_width_and_round_trip(parser):
    labels = [grid_label(i) for i in range(GRID_CAPACITY)]
    assert GRID_ALPHABET == "CFHJKLTUXY1234579"
    # KKK is a deliberately unavailable address, so capacity is one below base-17 cubed.
    assert GRID_EXCLUDED_LABELS == {"KKK"}
    assert GRID_CAPACITY == 17 ** 3 - 1 == 4912
    assert len(set(labels)) == GRID_CAPACITY
    assert labels == [
        label
        for chars in product(GRID_ALPHABET, repeat=3)
        if (label := "".join(chars)) not in GRID_EXCLUDED_LABELS
    ]
    assert grid_label_index("KKK") is None
    assert (labels[0], labels[-1]) == ("CCC", "999")
    for index, label in enumerate(labels):
        assert grid_label_index(label) == index
        assert parser.parse(" ".join(label)).action == GridAction(label)


def test_all_numeric_aliases_have_one_semantic_reading(parser):
    for words, digits in parser.numeric.items():
        label = "C" * (3 - len(digits)) + digits
        phrase = " ".join([*("c" for _ in range(3 - len(digits))), *words])
        assert parser.parse(phrase).action == GridAction(label), phrase


@pytest.mark.parametrize("phrase,label", [
    ("see twelve", "C12"), ("see one two", "C12"), ("C12", "C12"),
    ("12C", "12C"), ("twelve see", "12C"), ("one two see", "12C"),
    ("one two three", "123"), ("twelve three", "123"),
    ("one twenty three", "123"), ("one hundred twenty three", "123"),
    ("one hundred and twenty three", "123"), ("c seventy-nine", "C79"),
    ("see won for", "C14"), ("why ell tee", "YLT"), ("ewe one two", "U12"),
    ("aitch one two", "H12"), ("h one two", "H12"), ("see aitch nine", "CH9"),
])
def test_spoken_forms(parser, phrase, label):
    assert parser.parse(phrase).action == GridAction(label)


@pytest.mark.parametrize("phrase", [
    "box", "job", "bee one two", "em one two", "cue one two", "queue one two",
    "ee one two", "e one two",
    "are one two", "ar one two", "bee oh ex", "oh one two", "zero one two",
    "a one two", "ay one two", "c eighty-eight", "see won ate", "c ate one",
    "six two three", "c sixty one", "z one two", "w one two", "c twelve please",
    "c one two three", "c one", "c", "", "[unk]", "c 100", "ctrl c12",
    "shift move c12", "shift shift click c12", "please click c12", "c12 click",
    "c one and two", "c12 c12", "k k k", "kay kay kay",
])
def test_rejects_incomplete_excluded_and_extra_speech(parser, phrase):
    assert parser.parse(phrase).action is None


@pytest.mark.parametrize("phrase,kind,button,count,mods", [
    ("click c12", "click", "left", 1, ()),
    ("double c12", "click", "left", 2, ()),
    ("double click c12", "click", "left", 2, ()),
    ("right c12", "click", "right", 1, ()),
    ("middle click c12", "click", "middle", 1, ()),
    ("move c12", "move", "left", 1, ()),
    ("shift control alt double click c12", "click", "left", 2, ("ctrl", "alt", "shift")),
])
def test_actions(parser, phrase, kind, button, count, mods):
    assert parser.parse(phrase).action == GridAction("C12", kind, button, count, mods)


@pytest.mark.parametrize("sticky,expected", [(False, "dismiss"), (True, "reject")])
def test_both_grid_lifetimes_ignore_general_fallback(parser, sticky, expected):
    for general in (
        "double see twelve",
        "control click see twelve",
        "press a",
        "for example",
        "ordinary dictation",
    ):
        resolved = resolve_grid_utterance(
            parser,
            sticky=sticky,
            general_text=general,
            constrained_text="[unk]",
        )
        assert resolved.disposition == expected
        assert resolved.reason == "unknown_or_unbounded"
    assert resolve_grid_utterance(
        parser,
        sticky=sticky,
        general_text="[unk]",
        constrained_text="grid off",
        controls=frozenset({"grid off"}),
    ).control == "grid off"


@pytest.mark.parametrize("general", [None, "", "uc nine", "u c eight", "ordinary dictation"])
def test_sticky_complete_restricted_code_does_not_require_general_agreement(parser, general):
    resolved = resolve_grid_utterance(
        parser, sticky=True, general_text=general, constrained_text="u c nine",
    )
    assert resolved.action == GridAction("UC9")
    assert (resolved.disposition, resolved.reason) == ("action", "complete_code")


@pytest.mark.parametrize("general", [None, "", "kc nine", "c two three", "ordinary dictation", "grid off"])
def test_one_shot_grid_uses_only_the_constrained_code(parser, general):
    resolved = resolve_grid_utterance(
        parser, sticky=False, general_text=general, constrained_text="k c nine",
    )
    assert resolved.action == GridAction("KC9")
    assert (resolved.disposition, resolved.reason) == ("action", "complete_code")


@pytest.mark.parametrize("sticky", [False, True])
@pytest.mark.parametrize("constrained,label", [
    ("k c won", "KC1"), ("k c on", "KC1"),
    ("k c to", "KC2"), ("k c too", "KC2"),
    ("k c tree", "KC3"), ("k c for", "KC4"), ("k c fore", "KC4"),
    ("aitch one two", "H12"),
    ("see one two", "C12"), ("eff one two", "F12"),
    ("jay one two", "J12"), ("kay one two", "K12"), ("ell one two", "L12"),
    ("el one two", "L12"), ("tee one two", "T12"), ("tea one two", "T12"),
    ("you one two", "U12"), ("ewe one two", "U12"), ("ex one two", "X12"),
    ("why one two", "Y12"), ("kay see to", "KC2"),
    ("see twenty to", "C22"), ("won hundred and twenty too", "122"),
])
def test_constrained_grid_homophones_resolve_complete_codes(parser, sticky, constrained, label):
    resolved = resolve_grid_utterance(
        parser, sticky=sticky, constrained_text=constrained,
        general_text=" ".join(label.lower()) if sticky else None,
    )
    assert resolved.action == GridAction(label)
    assert (resolved.disposition, resolved.reason) == ("action", "complete_code")


@pytest.mark.parametrize("sticky", [False, True])
def test_repaired_grid_code_preserves_click_modifiers(parser, sticky):
    resolved = resolve_grid_utterance(
        parser, sticky=sticky, constrained_text="shift control double click kay see to",
        general_text="control shift double click k c two" if sticky else None,
    )
    assert resolved.action == GridAction("KC2", click_count=2, modifiers=("ctrl", "shift"))


@pytest.mark.parametrize("general", [
    "k c three", "double k c two", "shift click k c two", "k c two please",
    "for example", None,
])
def test_repaired_grid_code_is_authoritative_in_sticky_mode(parser, general):
    resolved = resolve_grid_utterance(
        parser, sticky=True, general_text=general, constrained_text="k c to",
    )
    assert (resolved.disposition, resolved.reason) == ("action", "complete_code")
    assert resolved.action == GridAction("KC2")


@pytest.mark.parametrize("constrained", [
    None, "", "[unk]", "c one", "c one two please", "box", "kc to", "k to",
    "k c to please", "k c to [unk]", "c to six", "c zero to", "c one to three",
])
def test_one_shot_grid_never_accepts_partial_codes_or_falls_back_to_general(parser, constrained):
    resolved = resolve_grid_utterance(
        parser, sticky=False, general_text="c one two", constrained_text=constrained,
    )
    assert resolved.disposition == "dismiss"
    assert resolved.action is None
    assert resolved.reason != "recognition_disagreement"


@pytest.mark.parametrize("control", ["grid", "grid on", "grid off", "show", "show on", "show off"])
def test_one_shot_grid_controls_come_from_the_constrained_lane(parser, control):
    resolved = resolve_grid_utterance(
        parser, sticky=False, general_text=None, constrained_text=control,
        controls=frozenset({control}),
    )
    assert (resolved.disposition, resolved.control) == ("control", control)


def test_default_grid_full_monitor_including_trailing_row():
    layout = build_grid_layout(1920, 1080, 96, 32)
    assert (layout.columns, layout.rows, layout.cell_size_px) == (60, 34, 32)
    assert layout.cells[0].bounds == Rect(0, 0, 32, 32)
    assert layout.cells[-1].bounds == Rect(1888, 1056, 32, 24)
    snapshot = GridSnapshot(1, GridDisplay("monitor", Rect(-1920, -100, 1920, 1080), 96), layout)
    assert snapshot.point("CCC") == (-1904, -84)
    assert snapshot.point("999") is None


@pytest.mark.parametrize("width,height,dpi,dip", [
    (1920, 1080, 144, 32), (3840, 2160, 96, 32), (7680, 4320, 96, 16),
    (1080, 1920, 120, 32), (1921, 1081, 192, 32), (102, 101, 96, 32),
    (2560, 1440, 96, 1), (32, 16, 96, 999),
])
def test_geometry_covers_every_pixel_without_overlaps(width, height, dpi, dip):
    layout = build_grid_layout(width, height, dpi, dip)
    assert len(layout.cells) <= GRID_CAPACITY
    assert sum(cell.bounds.width * cell.bounds.height for cell in layout.cells) == width * height
    assert layout.cells[-1].bounds.x + layout.cells[-1].bounds.width == width
    assert layout.cells[-1].bounds.y + layout.cells[-1].bounds.height == height
    for row in range(layout.rows):
        cells = layout.cells[row * layout.columns:(row + 1) * layout.columns]
        assert cells[0].bounds.x == 0
        for left, right in pairwise(cells):
            assert left.bounds.x + left.bounds.width == right.bounds.x
        for cell in cells:
            x, y = cell.center
            assert cell.bounds.x <= x < cell.bounds.x + cell.bounds.width
            assert cell.bounds.y <= y < cell.bounds.y + cell.bounds.height
    if dpi == 144:
        assert layout.cell_size_px == 48


def test_narrow_edge_strips_merge_and_capacity_enlargement_is_minimal():
    layout = build_grid_layout(102, 101, 96, 32)
    assert layout.cells[-1].bounds == Rect(64, 64, 38, 37)
    large = build_grid_layout(7680, 4320, 96, 32)
    smaller = large.cell_size_px - 1
    assert (1 + (7680 - 24) // smaller) * (1 + (4320 - 16) // smaller) > GRID_CAPACITY


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "32"])
def test_invalid_density(value):
    with pytest.raises((ValueError, TypeError)):
        GridConfig(cell_size_dip=value)


@pytest.mark.parametrize("value", [0, -1, 1.5, True, False, "6", None])
def test_invalid_font_size(value):
    with pytest.raises(ValueError, match="grid.font_size_px must be a positive integer"):
        GridConfig(font_size_px=value)


@pytest.mark.parametrize("body", ["", "[grid]\ncell_size_dip = 48\n"])
def test_font_size_defaults_when_config_section_or_setting_is_omitted(tmp_path, body):
    path = tmp_path / "grid.toml"
    path.write_text(body, encoding="utf-8")
    assert load_config(path).grid.font_size_px == GridConfig().font_size_px


def test_label_colors_and_background_alpha_load_from_grid_config(tmp_path):
    path = tmp_path / "grid.toml"
    path.write_text(
        "[grid]\n"
        "label_text_color = 0xFEDCBA\n"
        "label_background_color = 0x123ABC\n"
        "label_background_alpha = 87\n",
        encoding="utf-8",
    )

    configured = load_config(path).grid

    assert configured.label_text_color == 0xFEDCBA
    assert configured.label_background_color == 0x123ABC
    assert configured.label_background_alpha == 87


@pytest.mark.parametrize("value", [-1, 0x1000000, 1.5, True, "#FFFFFF", None])
def test_invalid_label_text_color(value):
    with pytest.raises(ValueError, match="grid.label_text_color"):
        GridConfig(label_text_color=value)


@pytest.mark.parametrize("value", [-1, 0x1000000, 1.5, True, "#B00000", None])
def test_invalid_label_background_color(value):
    with pytest.raises(ValueError, match="grid.label_background_color"):
        GridConfig(label_background_color=value)


@pytest.mark.parametrize("value", [-1, 256, 1.5, True, "180", None])
def test_invalid_label_background_alpha(value):
    with pytest.raises(ValueError, match="grid.label_background_alpha"):
        GridConfig(label_background_alpha=value)


def test_overlay_font_thresholds_load_independently_and_accept_decimals(tmp_path):
    path = tmp_path / "font-scale.toml"
    path.write_text(
        "[overlay_font]\n"
        "grid_scale_multipliers = { 100 = 1, 150 = 1.5, 175 = 2, 250 = 3 }\n"
        "show_scale_multipliers = { 100 = 0.75, 150 = 1, 200 = 1.5 }\n",
        encoding="utf-8",
    )
    configured = load_config(path).overlay_font

    assert configured.grid_scale_multipliers == (
        (100, 1), (150, 1.5), (175, 2), (250, 3),
    )
    assert configured.show_scale_multipliers == (
        (100, 0.75), (150, 1), (200, 1.5),
    )
    assert [
        pixel_font_scale(dpi, configured.grid_scale_multipliers)
        for dpi in (96, 144, 167, 168, 240)
    ] == [1, 1.5, 1.5, 2, 3]
    assert pixel_font_scale(144, configured.show_scale_multipliers) == 1


def test_legacy_shared_overlay_font_thresholds_apply_to_both_renderers(tmp_path):
    path = tmp_path / "legacy-font-scale.toml"
    path.write_text(
        "[overlay_font]\nscale_multipliers = { 100 = 1, 150 = 1.25 }\n",
        encoding="utf-8",
    )

    configured = load_config(path).overlay_font

    assert configured.grid_scale_multipliers == ((100, 1), (150, 1.25))
    assert configured.show_scale_multipliers == configured.grid_scale_multipliers


@pytest.mark.parametrize("value", [
    {}, {0: 1}, {100: 0}, {"invalid": 1}, {100: True},
    {100: float("inf")}, {100: float("nan")},
    [(100, 1), (100, 2)], [(100,)], None,
])
@pytest.mark.parametrize(
    "field", ("grid_scale_multipliers", "show_scale_multipliers"),
)
def test_overlay_font_thresholds_reject_invalid_tables(value, field):
    with pytest.raises((TypeError, ValueError), match=rf"overlay_font\.{field}"):
        OverlayFontConfig(**{field: value})


def test_shipped_grid_config_honors_authored_preferences():
    # Shipped preferences can override the fallback used when settings are omitted.
    with locate_default_config().open("rb") as handle:
        authored_grid = tomllib.load(handle).get("grid", {})
    assert load_config().grid == GridConfig(**authored_grid)


def test_shipped_overlay_font_config_honors_authored_preferences():
    # Shipped preferences can override the fallback used when settings are omitted.
    with locate_default_config().open("rb") as handle:
        authored = tomllib.load(handle).get("overlay_font", {})
    assert load_config().overlay_font == OverlayFontConfig(**authored)


@pytest.mark.parametrize("font_size_px", [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 18])
def test_font_size_config_accepts_custom_pixels_without_changing_density(tmp_path, font_size_px):
    path = tmp_path / "grid.toml"
    path.write_text(f"[grid]\nfont_size_px = {font_size_px}\n", encoding="utf-8")
    assert load_config(path).grid == GridConfig(font_size_px=font_size_px)


@pytest.mark.parametrize("value", ["0", "-1", "6.5", "true", '"6"'])
def test_invalid_font_size_is_rejected_when_loading_config(tmp_path, value):
    path = tmp_path / "grid.toml"
    path.write_text(f"[grid]\nfont_size_px = {value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="grid.font_size_px must be a positive integer"):
        load_config(path)


def test_mutually_exclusive_public_modes():
    with pytest.raises(ValueError, match="mutually exclusive"):
        VoiceMuffinContext(show_mode="sticky", grid_mode="sticky")


@pytest.mark.parametrize("sticky", [False, True])
@pytest.mark.parametrize("direction", ["up", "down", "left", "right"])
def test_grid_directions_are_modal_whole_utterance_resolutions(parser, sticky, direction):
    text = "  " + direction.upper() + "  "
    resolved = resolve_grid_utterance(
        parser, sticky=sticky, constrained_text=text,
        general_text="ordinary dictation" if sticky else "ignored general transcript",
    )
    assert parse_grid_direction(text) == direction
    assert resolved.disposition == "shift"
    assert resolved.reason == "complete_directions"
    assert resolved.direction == direction
    assert resolved.directions == (direction,)
    assert resolved.action is None
    assert resolved.control is None


@pytest.mark.parametrize("sticky", [False, True])
@pytest.mark.parametrize(
    "phrase,directions",
    [
        ("left up", ("left", "up")),
        ("left right", ("left", "right")),
        ("up up down", ("up", "up", "down")),
        ("write left", ("right", "left")),
    ],
)
def test_grid_accepts_ordered_direction_sequences(parser, sticky, phrase, directions):
    resolved = resolve_grid_utterance(
        parser,
        sticky=sticky,
        constrained_text=phrase,
        general_text="ordinary dictation",
    )
    assert parse_grid_directions(phrase) == directions
    assert (resolved.disposition, resolved.reason) == ("shift", "complete_directions")
    assert resolved.directions == directions
    assert resolved.direction is None
    assert resolved.action is None


@pytest.mark.parametrize("sticky", [False, True])
@pytest.mark.parametrize("phrase", ["up two", "left down please", "please move right", "up!"])
def test_grid_shifts_reject_incomplete_targets_and_extra_words_before_execution(parser, sticky, phrase):
    assert parse_grid_direction(phrase) is None
    resolved = resolve_grid_utterance(
        parser, sticky=sticky, general_text=phrase if sticky else None, constrained_text=phrase,
    )
    assert resolved.disposition == ("reject" if sticky else "dismiss")
    assert resolved.directions == ()
    assert resolved.direction is None
    assert resolved.action is None


@pytest.mark.parametrize("sticky", [False, True])
@pytest.mark.parametrize(
    "phrase,directions,action",
    [
        ("left up c one two", ("left", "up"), GridAction("C12")),
        ("right c one two", ("right",), GridAction("C12")),
        ("write c one two", ("right",), GridAction("C12")),
        ("right click c one two", (), GridAction("C12", button="right")),
        ("left up right click c one two", ("left", "up"), GridAction("C12", button="right")),
        ("left up move c one two", ("left", "up"), GridAction("C12", kind="move")),
    ],
)
def test_directions_may_end_in_an_implicit_or_explicit_target(
    parser, sticky, phrase, directions, action,
):
    resolved = resolve_grid_utterance(
        parser,
        sticky=sticky,
        general_text="ignored general text",
        constrained_text=phrase,
    )
    assert (resolved.disposition, resolved.reason) == ("action", "complete_code")
    assert resolved.directions == directions
    assert resolved.action == action


@pytest.mark.parametrize("sticky", [False, True])
@pytest.mark.parametrize(
    "phrase,action",
    [
        ("click", PointerAction()),
        ("left click", PointerAction()),
        ("double click", PointerAction(click_count=2)),
        ("right click", PointerAction(button="right")),
        ("write click", PointerAction(button="right")),
        ("middle click", PointerAction(button="middle")),
    ],
)
def test_grid_accepts_only_explicit_standalone_click_forms(parser, sticky, phrase, action):
    resolved = resolve_grid_utterance(
        parser,
        sticky=sticky,
        general_text=None,
        constrained_text=phrase,
    )
    assert resolved.disposition == "pointer"
    assert resolved.pointer_action == action
    assert resolved.action is None


@pytest.mark.parametrize("sticky", [False, True])
@pytest.mark.parametrize(
    "phrase,directions,action",
    [
        ("left up click", ("left", "up"), PointerAction()),
        ("left up right click", ("left", "up"), PointerAction(button="right")),
    ],
)
def test_directions_may_end_in_a_current_pointer_click(
    parser, sticky, phrase, directions, action,
):
    resolved = resolve_grid_utterance(
        parser,
        sticky=sticky,
        general_text=None,
        constrained_text=phrase,
    )
    assert (resolved.disposition, resolved.reason) == (
        "pointer",
        "complete_pointer_action",
    )
    assert resolved.directions == directions
    assert resolved.pointer_action == action


@pytest.mark.parametrize("phrase", ["right", "double", "move", "control click"])
def test_incomplete_standalone_pointer_forms_are_not_clicks(parser, phrase):
    resolved = resolve_grid_utterance(
        parser,
        sticky=True,
        general_text=None,
        constrained_text=phrase,
    )
    if phrase == "right":
        assert resolved.disposition == "shift"
    else:
        assert resolved.disposition == "reject"
        assert resolved.pointer_action is None


@pytest.mark.parametrize("dx,dy", [(0, 0), (16, 0), (20, 16), (-17, -17), (100, 100), (1000, -1000)])
@pytest.mark.parametrize("dpi", [96, 144, 192])
def test_shifted_geometry_keeps_canonical_addresses_and_clips_by_center(dx, dy, dpi):
    base = build_grid_layout(102, 101, dpi, 32)
    layout = replace(base, offset_x_px=dx, offset_y_px=dy)
    display = GridDisplay("negative-origin", Rect(-200, -100, 102, 101), dpi)
    snapshot = GridSnapshot(3, display, layout)
    assert layout.cells is base.cells
    expected_labels = []
    for original in base.cells:
        x, y = original.center
        if 0 <= x + dx < layout.width and 0 <= y + dy < layout.height:
            expected_labels.append(original.label)
            assert layout.cell(original.label).center == (x + dx, y + dy)
            assert snapshot.point(original.label) == (x + dx - 200, y + dy - 100)
        else:
            assert layout.cell(original.label) is None
            assert snapshot.point(original.label) is None
    assert [cell.label for cell in layout.visible_cells] == expected_labels
    for cell in layout.visible_cells:
        assert layout.cell(cell.label) == cell
    assert snapshot.point("999") is None
    assert replace(layout, offset_x_px=0, offset_y_px=0).visible_cells == base.cells


@pytest.mark.parametrize("value", [True, False, 1.5, "1", None])
@pytest.mark.parametrize("axis", ["offset_x_px", "offset_y_px"])
def test_offsets_require_integer_physical_pixels(value, axis):
    with pytest.raises(ValueError, match="grid offsets"):
        replace(build_grid_layout(96, 96, 96, 32), **{axis: value})
