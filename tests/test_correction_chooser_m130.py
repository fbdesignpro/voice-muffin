# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import ctypes
import hashlib
import threading
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import pytest

from voice_muffin.context.model import Rect
from voice_muffin.core.config import LexiconChooserConfig, load_config_text
from voice_muffin.devtools import build_release
from voice_muffin.platform import correction_text
from voice_muffin.platform.caret_geometry import CaretAnchor
from voice_muffin.platform.correction_chooser import (
    CorrectionChooserChoice,
    CorrectionChooserRow,
    CorrectionChooserSnapshot,
    UnavailableCorrectionChooserRenderer,
    chooser_text_layout_evidence,
    create_correction_chooser_renderer,
    effective_chooser_font_px,
    hit_test_chooser_rows,
    numbered_labels,
    place_correction_chooser,
)
from voice_muffin.platform.correction_text import (
    CHOOSER_FONT_RESOURCES,
    CHOOSER_PROSE_FONT_FAMILY,
    build_utf16_index_map,
    expand_span_to_graphemes,
    grapheme_boundaries,
    locate_chooser_font,
)
from voice_muffin.platform.windows.correction_chooser import (
    CORRECTION_CHOOSER_WINDOW_EX_STYLE,
    ChooserPaintResult,
    CtypesCorrectionChooserBindings,
    NativeChooserEvent,
    WindowsCorrectionChooserRenderer,
    _NativeFrame,
    _RowLayout,
    _timestamp_precedes,
    force_opaque_alpha,
)
from voice_muffin.platform.windows.layered_window import (
    SHOW_HINT_WINDOW_EX_STYLE,
    LayeredWindowHost,
    RendererSurface,
)
from voice_muffin.platform.windows.uniscribe import (
    SSA_BREAK,
    SSA_FALLBACK,
    SSA_GLYPHS,
    UNISCRIBE_CHOOSER_FLAGS,
    ScriptSize,
    ShapedLine,
    ShapedParagraph,
)


def _snapshot(epoch: int = 1, count: int = 3) -> CorrectionChooserSnapshot:
    labels = numbered_labels(count)
    rows = tuple(
        CorrectionChooserRow(
            index,
            labels[index],
            f"Candidate sentence {index}",
            (0, len("Candidate")),
            ("undo", "vocabulary", "learned")[index % 3],  # type: ignore[arg-type]
        )
        for index in range(count)
    )
    return CorrectionChooserSnapshot(
        epoch,
        CaretAnchor(Rect(40, 60, 2, 18), "explicit"),
        rows,
    )


def test_chooser_draw_analyses_use_visible_frame_device_context() -> None:
    class Analysis:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class Shaper:
        def __init__(self) -> None:
            self.calls: list[tuple[int, str]] = []

        def analyse(self, dc: int, value: str) -> Analysis:
            self.calls.append((dc, value))
            return Analysis()

    class Gdi:
        def SelectObject(self, dc: int, font: int) -> int:
            assert dc == 22
            return 99

    old_line = Analysis()
    old_tag = Analysis()
    old_caption = Analysis()
    row = _RowLayout(
        0, 1, "I right a note", "homophone", (2, 7), (2, 7), 0, 32,
        ShapedParagraph("I right a note", (
            ShapedLine((0, 14), (0, 14), old_line, ScriptSize(90, 20)),
        )),
        old_tag,
        ScriptSize(70, 20),
    )
    bindings = object.__new__(CtypesCorrectionChooserBindings)
    bindings._frame = _NativeFrame(22, 0, 0, 0, 100, 40, 400)
    bindings._gdi32 = Gdi()
    bindings._shaper = Shaper()
    bindings._rows = [row]
    bindings._scroll_captions = {"▲": old_caption}
    bindings._column = None

    bindings._bind_draw_analyses_to_frame(7)

    assert bindings._shaper.calls == [
        (22, "I right a note"), (22, "homophone"), (22, "▲"),
    ]
    assert old_line.closed and old_tag.closed and old_caption.closed
    assert bindings._rows[0].paragraph.lines[0].analysis is not old_line


class _Bindings:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.events: deque[NativeChooserEvent] = deque()
        self.paint_entered = threading.Event()
        self.paint_release: threading.Event | None = None
        self.current: ChooserPaintResult | None = None

    def initialize(self, font_size_px: int, multipliers: object) -> RendererSurface:
        self.calls.append(f"initialize:{font_size_px}:{multipliers}")
        return RendererSurface(812, Rect(-1920, 0, 3840, 1080))

    def font_diagnostics(self) -> tuple[str, str, bool, str]:
        return CHOOSER_PROSE_FONT_FAMILY, CHOOSER_PROSE_FONT_FAMILY, False, ""

    def paint(self, snapshot: CorrectionChooserSnapshot) -> ChooserPaintResult:
        self.calls.append(f"paint:{snapshot.epoch}")
        self.paint_entered.set()
        if self.paint_release is not None:
            self.paint_release.wait(1.0)
        layouts = tuple(
            chooser_text_layout_evidence(snapshot, row, ((0, len(row.text)),))
            for row in snapshot.rows
        )
        self.current = ChooserPaintResult(
            Rect(40, 84, 500, 180),
            Rect(0, 0, 1920, 1040),
            144,
            "below",
            0,
            tuple((row.choice_index, Rect(8, 8 + index * 40, 484, 36)) for index, row in enumerate(snapshot.rows)),
            layouts,
            1.5,
            24,
            2.0,
            3.0,
            1.0,
        )
        return self.current

    def paint_notice(self, anchor: CaretAnchor, text: str) -> ChooserPaintResult:
        self.calls.append(f"notice:{text}")
        self.current = None
        return ChooserPaintResult(
            Rect(anchor.rect.x, anchor.rect.y + 24, 300, 28), Rect(0, 0, 1920, 1040),
            144, "below", 0, (), (), 1.5, 24,
        )

    def scroll(self, delta: int) -> ChooserPaintResult | None:
        self.calls.append(f"scroll:{delta}")
        if self.current is None or delta < 0:
            return None
        self.current = replace(
            self.current,
            scroll_position=self.current.scroll_position + delta,
        )
        return self.current

    def refresh_hover(self) -> ChooserPaintResult | None:
        self.calls.append("refresh_hover")
        return self.current

    def hide(self) -> None:
        self.calls.append("hide")

    def pump_messages(self) -> bool:
        return True

    def drain_events(self) -> tuple[NativeChooserEvent, ...]:
        values = tuple(self.events)
        self.events.clear()
        return values

    def request_stop(self) -> None:
        self.calls.append("request_stop")

    def destroy(self) -> None:
        self.calls.append("destroy")


def _renderer(bindings: _Bindings, *, timeout_ms: int = 300) -> WindowsCorrectionChooserRenderer:
    return WindowsCorrectionChooserRenderer(
        font_size_px=16,
        font_scale_multipliers=((100, 1), (150, 1.5)),
        max_choices=99,
        acknowledgement_timeout_ms=timeout_ms,
        bindings=bindings,
    )


def test_snapshot_preserves_explicit_show_mapping_and_rejects_invalid_rows() -> None:
    snapshot = _snapshot(count=10)
    assert snapshot.rows[9].choice_index == 9
    assert snapshot.rows[9].label == "11"
    with pytest.raises(ValueError, match="stable Show number"):
        CorrectionChooserSnapshot(
            2,
            snapshot.anchor,
            (CorrectionChooserRow(0, "2", "text", (0, 1), "undo"),),
        )
    with pytest.raises(ValueError, match="outside row text"):
        CorrectionChooserRow(0, "1", "text", (0, 5), "undo")


def test_utf16_and_grapheme_evidence_keeps_exact_immutable_text() -> None:
    text = "A😀 cafe\u0301 👍🏽 🇨🇦 👩‍💻"
    mapping = build_utf16_index_map(text)
    emoji = text.index("😀")
    assert mapping.to_utf16(emoji) == emoji
    assert mapping.to_utf16(emoji + 1) == emoji + 2
    with pytest.raises(ValueError, match="surrogate"):
        mapping.to_python(emoji + 1)
    combining = text.index("e\u0301")
    assert expand_span_to_graphemes(text, (combining + 1, combining + 2)) == (
        combining,
        combining + 2,
    )
    modifier = text.index("👍")
    boundaries = grapheme_boundaries(text)
    assert modifier in boundaries
    assert modifier + 1 not in boundaries
    snapshot = CorrectionChooserSnapshot(
        1,
        CaretAnchor(Rect(0, 0, 1, 10), "explicit"),
        (CorrectionChooserRow(0, "1", text, (emoji, emoji + 1), "learned"),),
    )
    evidence = chooser_text_layout_evidence(
        snapshot,
        snapshot.rows[0],
        ((0, modifier), (modifier, len(text))),
    )
    assert evidence.text == text
    assert evidence.line_spans[-1][1] == len(text)
    assert evidence.line_spans[-1][3] == mapping.to_utf16(len(text))


def test_placement_flips_and_clamps_with_negative_monitor_coordinates() -> None:
    work = Rect(-1600, 40, 800, 900)
    below = place_correction_chooser(Rect(-1500, 100, 2, 18), (500, 200), work)
    above = place_correction_chooser(Rect(-1500, 850, 2, 18), (500, 300), work)
    clamped = place_correction_chooser(Rect(-2000, 400, 2, 18), (1200, 1200), work)
    assert below.placement == "below"
    assert above.placement == "above"
    assert clamped.popup_rect == work
    assert hit_test_chooser_rows((-1490, 130), ((7, Rect(-1500, 120, 100, 30)),)) == 7
    assert hit_test_chooser_rows((-1500, 150), ((7, Rect(-1500, 120, 100, 30)),)) is None


def test_chooser_font_scale_is_independent_from_show_and_grid_configuration() -> None:
    first = load_config_text(
        """
[overlay_font]
grid_scale_multipliers = { 100 = 4 }
show_scale_multipliers = { 100 = 5 }
[lexicon.chooser]
font_size_px = 11
font_scale_multipliers = { 100 = 1, 150 = 1.25 }
"""
    )
    second = load_config_text(
        """
[overlay_font]
grid_scale_multipliers = { 100 = 7 }
show_scale_multipliers = { 100 = 8 }
[lexicon.chooser]
font_size_px = 11
font_scale_multipliers = { 100 = 1, 150 = 1.25 }
"""
    )
    assert effective_chooser_font_px(
        first.lexicon.chooser.font_size_px,
        144,
        first.lexicon.chooser.font_scale_multipliers,
    ) == effective_chooser_font_px(
        second.lexicon.chooser.font_size_px,
        144,
        second.lexicon.chooser.font_scale_multipliers,
    ) == (1.25, 14)
    assert effective_chooser_font_px(11, 143, ((100, 1), (150, 2))) == (1, 11)
    omitted = load_config_text("[lexicon.chooser]\nfont_size_px = 13\n")
    assert (
        omitted.lexicon.chooser.font_scale_multipliers
        == LexiconChooserConfig().font_scale_multipliers
    )
    with pytest.raises((TypeError, ValueError)):
        LexiconChooserConfig(font_scale_multipliers=((100, 1), (100, 2)))


def test_chooser_window_is_interactive_without_changing_show_click_through_style() -> None:
    required = (0x00080000, 0x08000000, 0x00000008, 0x00000080)
    assert all(CORRECTION_CHOOSER_WINDOW_EX_STYLE & bit for bit in required)
    assert CORRECTION_CHOOSER_WINDOW_EX_STYLE & 0x00000020 == 0
    assert SHOW_HINT_WINDOW_EX_STYLE & 0x00000020
    assert UNISCRIBE_CHOOSER_FLAGS == SSA_GLYPHS | SSA_FALLBACK | SSA_BREAK
    # Badges share the sentence face; Show and Grid keep their own pixel font.
    assert set(CHOOSER_FONT_RESOURCES) == {"prose", "heading"}
    assert CHOOSER_FONT_RESOURCES["prose"].antialiased
    assert _timestamp_precedes(99, 100)
    assert not _timestamp_precedes(2, 0xFFFFFFFE)

    host = object.__new__(LayeredWindowHost)
    host._interactive = False
    host._message_handler = None
    assert host._window_proc(1, 0x0084, 0, 0) == -1  # HTTRANSPARENT
    host._interactive = True
    assert host._window_proc(1, 0x0084, 0, 0) == 1  # HTCLIENT
    assert host._window_proc(1, 0x0021, 0, 0) == 3  # MA_NOACTIVATE
    host._message_handler = lambda *_args: 42
    assert host._window_proc(1, 0x0201, 0, 0) == 42


def test_bulk_alpha_assignment_preserves_rgb_and_respects_stride_and_bounds() -> None:
    width, height, stride = 3, 2, 16
    values = bytearray(range(stride * height))
    buffer = (ctypes.c_ubyte * len(values)).from_buffer(values)
    pointer = ctypes.cast(buffer, ctypes.c_void_p)
    before = bytes(values)

    force_opaque_alpha(pointer, width, height, stride=stride, rect=Rect(1, 0, 2, 2))

    changed = {7, 11, 23, 27}
    assert all(values[index] == (255 if index in changed else before[index]) for index in range(len(values)))
    with pytest.raises(ValueError, match="outside"):
        force_opaque_alpha(pointer, width, height, stride=stride, rect=Rect(2, 0, 2, 1))


def test_renderer_replaces_epochs_and_delivers_every_current_click() -> None:
    bindings = _Bindings()
    renderer = _renderer(bindings)
    assert renderer.start().running
    first = renderer.show(_snapshot(1))
    second = renderer.show(_snapshot(2))
    stale = renderer.show(_snapshot(1))
    choice = CorrectionChooserChoice(2, 1, "2", 812, (120, 140), 123)
    bindings.events.extend(
        (
            NativeChooserEvent("choice", choice),
            NativeChooserEvent("choice", choice),
            NativeChooserEvent(
                "choice",
                CorrectionChooserChoice(1, 0, "1", 812, (100, 100), 122),
            ),
        )
    )
    deadline = time.monotonic() + 1.0
    accepted: tuple[CorrectionChooserChoice, ...] = ()
    while len(accepted) < 2 and time.monotonic() < deadline:
        accepted += renderer.drain_choices()
        time.sleep(0.005)
    hidden = renderer.hide()
    assert renderer.stop(time.monotonic() + 1.0)

    assert (first.status, second.status, stale.status) == ("shown", "shown", "stale")
    # Every click on the current frame is delivered, several per epoch (M132D
    # C124); only the click on the replaced frame is stale.
    assert accepted == (choice, choice)
    assert hidden.status == "hidden"
    assert renderer.diagnostics().rejected_stale_clicks == 1
    assert bindings.calls[-2:] == ["hide", "destroy"]


def test_renderer_repaints_on_hover_and_scroll_repaint_subsumes_it() -> None:
    bindings = _Bindings()
    renderer = _renderer(bindings)
    renderer.start()
    renderer.show(_snapshot(1))

    def settle(expected: str) -> None:
        deadline = time.monotonic() + 1.0
        while expected not in bindings.calls and time.monotonic() < deadline:
            time.sleep(0.005)

    bindings.events.extend((NativeChooserEvent("hover"), NativeChooserEvent("hover")))
    settle("refresh_hover")
    assert bindings.calls.count("refresh_hover") == 1
    bindings.calls.clear()
    bindings.events.extend(
        (NativeChooserEvent("hover"), NativeChooserEvent("scroll", scroll_delta=40))
    )
    settle("scroll:40")
    renderer.hide()
    assert renderer.stop(time.monotonic() + 1.0)
    assert "refresh_hover" not in bindings.calls


def _hover_bindings(
    row_rects: tuple[tuple[int, Rect], ...],
) -> tuple[CtypesCorrectionChooserBindings, list[int]]:
    tracked: list[int] = []

    class User32:
        def TrackMouseEvent(self, request: object) -> int:
            tracked.append(1)
            return 1

    bindings = object.__new__(CtypesCorrectionChooserBindings)
    bindings._user32 = User32()
    bindings._events = deque(maxlen=128)
    bindings._pointer = None
    bindings._hovered_choice = None
    bindings._tracking_leave = False
    bindings._shown = True
    bindings._snapshot = _snapshot(1)
    bindings._paint_result = ChooserPaintResult(
        Rect(0, 0, 500, 100), Rect(0, 0, 1920, 1040), 96, "below", 0,
        row_rects, (), 1, 14,
    )
    return bindings, tracked


def test_pointer_motion_requests_hover_only_when_the_hit_row_changes() -> None:
    rows = ((0, Rect(8, 0, 400, 20)), (1, Rect(8, 20, 400, 20)))
    bindings, tracked = _hover_bindings(rows)

    def move(x: int, y: int) -> None:
        assert bindings._handle_input_message(812, 0x0200, 0, (y << 16) | x) == 0

    move(50, 5)
    assert [event.kind for event in bindings.drain_events()] == ["hover"]
    bindings._hovered_choice = 0  # the host's repaint records the painted row
    move(60, 10)
    assert bindings.drain_events() == ()
    move(60, 30)
    assert [event.kind for event in bindings.drain_events()] == ["hover"]
    assert tracked == [1]  # leave tracking is armed once, not on every move
    assert bindings._handle_input_message(812, 0x02A3, 0, 0) == 0
    assert bindings._pointer is None
    assert [event.kind for event in bindings.drain_events()] == ["hover"]
    move(50, 5)
    assert tracked == [1, 1]


def test_hover_repaint_keeps_click_boundary_and_never_reshows_hidden_popup() -> None:
    rows = ((0, Rect(8, 0, 400, 20)),)
    bindings, _tracked = _hover_bindings(rows)
    painted: list[bool] = []

    def paint_current(
        base: ChooserPaintResult, *, refresh_input_boundary: bool = True,
    ) -> ChooserPaintResult:
        painted.append(refresh_input_boundary)
        bindings._hovered_choice = bindings._pointer_choice(base.row_rects)
        return base

    bindings._paint_current = paint_current  # type: ignore[method-assign]
    bindings._pointer = (50, 5)
    assert bindings.refresh_hover() is not None
    assert bindings.refresh_hover() is None  # unchanged row: no repaint
    assert painted == [False]
    bindings._shown = False
    bindings._pointer = None
    assert bindings.refresh_hover() is None
    assert painted == [False]


def test_timed_out_paint_cannot_reactivate_the_popup() -> None:
    bindings = _Bindings()
    bindings.paint_release = threading.Event()
    renderer = _renderer(bindings, timeout_ms=20)
    renderer.start()

    acknowledgement = renderer.show(_snapshot(1))
    assert acknowledgement.status == "timeout"
    assert bindings.paint_entered.is_set()
    bindings.paint_release.set()
    deadline = time.monotonic() + 1.0
    while bindings.calls.count("hide") == 0 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert "hide" in bindings.calls
    assert not renderer.diagnostics().visible
    assert renderer.stop(time.monotonic() + 1.0)


def test_unavailable_renderer_and_factory_are_import_safe_and_idempotent() -> None:
    renderer = UnavailableCorrectionChooserRenderer("fixture", max_choices=3)
    assert renderer.show(_snapshot()).status == "unavailable"
    assert renderer.hide().status == "unavailable"
    assert renderer.stop(time.monotonic() + 1.0)
    assert renderer.stop(time.monotonic() + 1.0)
    assert not create_correction_chooser_renderer(live=False).diagnostics().available


def test_chooser_font_carries_no_truetype_hinting() -> None:
    # GDI follows Noto Sans's hinting by rounding capitals up (21 px text got
    # 16 px capitals instead of 15), which made the chooser's text look stretched.
    data = locate_chooser_font("prose").read_bytes()
    count = int.from_bytes(data[4:6], "big")
    tables = {data[12 + 16 * index:16 + 16 * index] for index in range(count)}
    assert tables.isdisjoint({b"fpgm", b"prep", b"cvt "})


def test_chooser_text_uses_the_windows_smoothing_setting() -> None:
    # Forced greyscale (4) left the unhinted face's thin stems faint and uneven
    # at 100% scaling, so the choice belongs to Windows (0), as in the GUI.
    created: list[tuple[object, ...]] = []

    class Gdi32:
        def CreateFontW(self, *args: object) -> int:
            created.append(args)
            return 7

    bindings = object.__new__(CtypesCorrectionChooserBindings)
    bindings._gdi32 = Gdi32()
    assert bindings._create_font("Noto Sans VM", 14, 400) == 7
    assert created[0][11] == 0


def test_noto_asset_metadata_and_distribution_inputs_match_the_bundled_file() -> None:
    font = locate_chooser_font("prose")
    source = font.with_name("NotoSans-SOURCE.txt").read_text(encoding="utf-8")
    digest = hashlib.sha256(font.read_bytes()).hexdigest()
    assert font.name == "NotoSansVM-Regular.ttf"
    assert f"SHA-256: {digest}" in source
    assert f"Imported byte size: {font.stat().st_size}" in source
    assert font.with_name("NotoSans-LICENSE.txt").is_file()
    required = {
        Path("fonts/NotoSansVM-Regular.ttf"),
        Path("fonts/NotoSans-LICENSE.txt"),
        Path("fonts/NotoSans-SOURCE.txt"),
    }
    assert required.issubset(set(build_release._FONT_FILES))


def test_resource_locator_supports_an_installed_wheel_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_root = tmp_path / "installed"
    module_file = install_root / "voice_muffin/platform/correction_text.py"
    font = install_root / "fonts/NotoSansVM-Regular.ttf"
    font.parent.mkdir(parents=True)
    font.write_bytes(b"wheel-font-fixture")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setattr(correction_text, "__file__", str(module_file))
    monkeypatch.chdir(elsewhere)

    assert correction_text.locate_chooser_font("prose") == font.resolve()
