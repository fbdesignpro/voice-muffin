# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import ctypes
import time
from dataclasses import replace

import pytest

from voice_muffin.context.model import ElementRef, Rect, WindowRef
from voice_muffin.core.grid import GRID_FONT_FAMILY
from voice_muffin.platform.show_targets import PhysicalPoint, ShowTarget
from voice_muffin.platform.windows import show_hints as native_show_hints
from voice_muffin.platform.windows.show_hints import (
    SHOW_HINT_WINDOW_EX_STYLE,
    BadgeBackground,
    RendererSurface,
    WindowsShowHintRenderer,
    badge_has_nearby_neighbor,
    badge_metrics,
    place_badge,
    render_badge_background,
    virtual_point_to_local,
)
from voice_muffin.runtime.show_controller import ShowTargetSnapshot


class _FontCalls:
    def __init__(self, *, add_result: int = 1, selected_family: str = GRID_FONT_FAMILY) -> None:
        self.add_result = add_result
        self.selected_family = selected_family
        self.added: list[tuple[object, ...]] = []
        self.removed: list[tuple[object, ...]] = []
        self.created: list[tuple[object, ...]] = []
        self.deleted_objects: list[int] = []

    def AddFontResourceExW(self, *args: object) -> int:
        self.added.append(args)
        return self.add_result

    def RemoveFontResourceExW(self, *args: object) -> int:
        self.removed.append(args)
        return 1

    def CreateFontW(self, *args: object) -> int:
        self.created.append(args)
        return 404

    def CreateCompatibleDC(self, _device: int) -> int:
        return 405

    def SelectObject(self, _dc: int, selected: int) -> int:
        return 406 if selected == 404 else 404

    def GetTextFaceW(self, _dc: int, _size: int, buffer: object) -> int:
        buffer.value = self.selected_family  # type: ignore[attr-defined]
        return len(self.selected_family)

    def DeleteDC(self, _dc: int) -> int:
        return 1

    def DeleteObject(self, selected: int) -> int:
        self.deleted_objects.append(selected)
        return 1


def test_renderer_is_replace_only_click_through_and_stops_bounded() -> None:
    clock = _Clock()
    bindings = _Bindings(clock)
    renderer = WindowsShowHintRenderer(
        font_size_px=16,
        badge_background_path="config/show-badge.png",
        badge_hotspot=(0, 0),
        badge_overlap_threshold_x_px=21,
        badge_overlap_threshold_y_px=21,
        acknowledgement_timeout_ms=500,
        bindings=bindings,
        monotonic=clock,
    )
    first = _snapshot(1)
    second = _snapshot(2)

    assert renderer.start().window_handle == 812
    first_ack = renderer.show(first)
    second_ack = renderer.show(second)
    stale_ack = renderer.show(first)
    hidden = renderer.hide()
    stopped = renderer.stop(time.monotonic() + 1)

    assert (first_ack.status, second_ack.status) == ("shown", "shown")
    assert first_ack.paint_ms == pytest.approx(12.5)
    assert second_ack.paint_ms == pytest.approx(12.5)
    assert (stale_ack.status, stale_ack.rendered_epoch) == ("stale", 2)
    assert hidden.status == "hidden"
    assert stopped
    assert bindings.calls == ["initialize:16", "paint:1", "paint:2", "hide", "hide", "destroy"]
    diagnostics = renderer.diagnostics()
    assert not diagnostics.running
    assert diagnostics.stale_commands == 1
    assert diagnostics.paint_ms == pytest.approx(12.5)


def test_renderer_accepts_only_next_revision_of_the_current_epoch() -> None:
    bindings = _Bindings()
    renderer = WindowsShowHintRenderer(
        font_size_px=16,
        badge_background_path="config/show-badge.png",
        badge_hotspot=(0, 0),
        badge_overlap_threshold_x_px=21,
        badge_overlap_threshold_y_px=21,
        acknowledgement_timeout_ms=500,
        bindings=bindings,
    )
    renderer.start()

    first = renderer.show(_snapshot(4, revision=1))
    skipped = renderer.show(_snapshot(4, revision=3))
    duplicate = renderer.show(_snapshot(4, revision=1))
    extended = renderer.show(_snapshot(4, revision=2))
    backward_epoch = renderer.show(_snapshot(3, revision=1))
    renderer.stop(time.monotonic() + 1)

    assert (first.status, first.revision) == ("shown", 1)
    assert (skipped.status, duplicate.status, backward_epoch.status) == (
        "stale",
        "stale",
        "stale",
    )
    assert (
        extended.status,
        extended.rendered_epoch,
        extended.rendered_revision,
    ) == ("shown", 4, 2)
    assert bindings.painted_addresses == [(4, 1), (4, 2)]
    assert renderer.diagnostics().submitted_revision == 2


def test_renderer_retains_configured_decimal_font_scale_thresholds() -> None:
    multipliers = ((100, 1), (150, 1.25), (175, 2))
    renderer = WindowsShowHintRenderer(
        font_size_px=16,
        font_scale_multipliers=multipliers,
        badge_background_path="config/show-badge.png",
        badge_hotspot=(0, 0),
        badge_overlap_threshold_x_px=21,
        badge_overlap_threshold_y_px=21,
        acknowledgement_timeout_ms=500,
        bindings=_Bindings(),
    )

    assert renderer._font_scale_multipliers == multipliers


def test_window_style_contains_every_nonactivating_click_through_contract_bit() -> None:
    for required in (
        0x00080000,  # WS_EX_LAYERED
        0x00000020,  # WS_EX_TRANSPARENT
        0x08000000,  # WS_EX_NOACTIVATE
        0x00000008,  # WS_EX_TOPMOST
        0x00000080,  # WS_EX_TOOLWINDOW
    ):
        assert SHOW_HINT_WINDOW_EX_STYLE & required == required


def test_badge_font_uses_integer_scale_while_geometry_tracks_monitor_dpi() -> None:
    metrics = [badge_metrics(10, dpi) for dpi in (96, 120, 144, 168, 192)]
    assert [value.font_px for value in metrics] == [10, 10, 20, 20, 20]
    assert [(value.padding_x, value.padding_y) for value in metrics] == [
        (2, 1),
        (2, 1),
        (3, 2),
        (4, 2),
        (4, 2),
    ]


def test_badge_font_respects_configured_150_percent_one_x_threshold() -> None:
    multipliers = ((100, 1), (175, 2))

    assert badge_metrics(16, 144, multipliers).font_px == 16
    assert badge_metrics(16, 168, multipliers).font_px == 32


def test_badge_font_rounds_a_configured_decimal_multiplier_to_physical_pixels() -> None:
    multipliers = ((100, 1), (150, 1.25))

    assert badge_metrics(16, 144, multipliers).font_px == 20


def test_negative_origin_translates_at_paint() -> None:
    virtual = Rect(-1920, -200, 3840, 1280)
    assert virtual_point_to_local(PhysicalPoint(-1800, -100), virtual) == (
        PhysicalPoint(120, 100)
    )


def test_show_loads_and_selects_the_bundled_proggy_font_privately(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    font_path = (tmp_path / "font folder" / "ProggyTiny.ttf").resolve()
    calls = _FontCalls()
    bindings = object.__new__(native_show_hints.CtypesShowHintBindings)
    bindings._gdi32 = calls
    bindings._font_resource_path = None
    bindings._fonts_by_dpi = {}
    monkeypatch.setattr(native_show_hints, "locate_grid_font", lambda: font_path)

    bindings._load_private_font()
    first = bindings._font_for_dpi(96, 16)
    assert bindings._font_for_dpi(96, 16) == first
    for font in bindings._fonts_by_dpi.values():
        calls.DeleteObject(font)
    bindings._fonts_by_dpi.clear()
    bindings._unload_private_font()

    assert calls.added == [(str(font_path), native_show_hints._FR_PRIVATE, None)]
    assert len(calls.created) == 1
    assert calls.created[0][0] == -16
    assert calls.created[0][11] == native_show_hints._NONANTIALIASED_QUALITY
    assert calls.created[0][12] == (
        native_show_hints._FIXED_PITCH | native_show_hints._FF_MODERN
    )
    assert calls.created[0][13] == GRID_FONT_FAMILY
    assert calls.deleted_objects == [first]
    assert calls.removed == calls.added


def test_show_smooths_only_fractional_pixel_font_sizes_per_monitor() -> None:
    calls = _FontCalls()
    bindings = object.__new__(native_show_hints.CtypesShowHintBindings)
    bindings._gdi32 = calls
    bindings._font_resource_path = "ProggyTiny.ttf"
    bindings._fonts_by_dpi = {}
    # Use an explicit policy so 125% display scaling still draws a 1x font.
    policy = ((100, 1), (150, 1.5), (175, 2))
    for dpi in (120, 144, 168, 144):
        size = badge_metrics(16, dpi, policy).font_px
        bindings._font_for_dpi(dpi, size)

    assert [(args[0], args[11]) for args in calls.created] == [
        (-16, native_show_hints._NONANTIALIASED_QUALITY),
        (-24, native_show_hints._ANTIALIASED_QUALITY),
        (-32, native_show_hints._NONANTIALIASED_QUALITY),
    ]


def test_show_refuses_font_fallback_when_private_font_loading_fails(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _FontCalls(add_result=0)
    bindings = object.__new__(native_show_hints.CtypesShowHintBindings)
    bindings._gdi32 = calls
    bindings._font_resource_path = None
    bindings._fonts_by_dpi = {}
    monkeypatch.setattr(
        native_show_hints,
        "locate_grid_font",
        lambda: tmp_path / "ProggyTiny.ttf",
    )

    with pytest.raises(OSError, match="show_font_load_failed"):
        bindings._load_private_font()
    with pytest.raises(RuntimeError, match="font resource is not loaded"):
        bindings._font_for_dpi(96, 16)


def test_show_rejects_a_gdi_font_mapper_substitution(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _FontCalls(selected_family="Arial")
    bindings = object.__new__(native_show_hints.CtypesShowHintBindings)
    bindings._gdi32 = calls
    bindings._font_resource_path = None
    bindings._fonts_by_dpi = {}
    monkeypatch.setattr(
        native_show_hints,
        "locate_grid_font",
        lambda: tmp_path / "ProggyTiny.ttf",
    )

    bindings._load_private_font()
    with pytest.raises(ValueError, match="show_font_mismatch"):
        bindings._font_for_dpi(96, 16)
    assert calls.deleted_objects == [404]
    bindings._unload_private_font()


def test_badge_preserves_size_when_target_is_narrow_and_clamps_to_screen() -> None:
    target = _target(
        click=PhysicalPoint(-95, 5),
        visible=Rect(-100, 0, 20, 20),
    )

    badge = place_badge(target, Rect(-100, 0, 200, 100), 30, 30)

    assert badge == Rect(-100, 0, 30, 30)


def test_badge_hotspot_is_aligned_to_target_point() -> None:
    badge = place_badge(
        _target(),
        Rect(0, 0, 100, 100),
        20,
        10,
        PhysicalPoint(3, 7),
    )

    assert badge == Rect(22, 18, 20, 10)


def test_badge_png_pixels_are_converted_to_premultiplied_bgra() -> None:
    background = BadgeBackground(
        1,
        1,
        bytes((200, 100, 50, 128)),
        PhysicalPoint(0, 0),
    )

    raster = render_badge_background(background, 1, 1)

    assert raster.premultiplied_bgra == bytes((25, 50, 100, 128))


@pytest.mark.parametrize("dpi", [None, 192, 384])
def test_badge_png_density_keeps_hotspot_in_source_pixels(tmp_path, dpi) -> None:
    from PIL import Image

    path = tmp_path / "badge.png"
    image = Image.new("RGBA", (80, 48))
    image.save(path, **({} if dpi is None else {"dpi": (dpi, dpi)}))

    background = native_show_hints.load_badge_background(path, (8, 4))

    # PNGs without physical dimensions use Windows' 96 DPI logical pixel.
    assert background.dpi == (dpi or 96)
    assert background.hotspot == PhysicalPoint(8, 4)
    scaled = render_badge_background(background, 40, 24)
    assert scaled.hotspot == PhysicalPoint(4, 2)


def test_translucent_background_and_gdi_text_keep_independent_alpha() -> None:
    pixels = (ctypes.c_ubyte * 8)()
    bits = ctypes.c_void_p(ctypes.addressof(pixels))
    rect = Rect(0, 0, 1, 1)
    raster = render_badge_background(
        BadgeBackground(
            1,
            1,
            bytes((200, 100, 50, 128)),
            PhysicalPoint(0, 0),
        ),
        1,
        1,
    )

    native_show_hints._blend_badge_raster(bits, 2, 1, rect, raster)
    before = native_show_hints._capture_bgra_region(bits, 2, 1, rect)
    assert before == raster.premultiplied_bgra
    assert tuple(pixels) == (25, 50, 100, 128, 0, 0, 0, 0)

    tile = native_show_hints._center_badge_digits(raster, bytes([255]))
    native_show_hints._blend_badge_raster(bits, 2, 1, rect, tile)

    assert tuple(pixels) == (255, 255, 255, 255, 0, 0, 0, 0)


def test_center_badge_digits_ignores_asymmetric_font_bearings() -> None:
    backing = bytes((25, 50, 100, 128))
    raster = native_show_hints.BadgeRaster(7, 5, backing * 35, PhysicalPoint(0, 0))
    # Simulate a line box with all the extra space below and to the right.
    coverage = bytearray(35)
    coverage[0:3] = bytes([255, 0, 128])
    coverage[14] = 255

    tile = native_show_hints._center_badge_digits(raster, bytes(coverage))

    expected = bytearray(backing * 35)
    expected[9 * 4:10 * 4] = bytes([255] * 4)
    expected[11 * 4:12 * 4] = bytes([140, 153, 178, 192])
    expected[23 * 4:24 * 4] = bytes([255] * 4)
    assert tile.premultiplied_bgra == expected
    assert tile.hotspot == raster.hotspot


@pytest.mark.parametrize(("hotspot", "expected"), [(0, 0), (2, 4), (4, 8)])
def test_long_labels_extend_only_the_badge_center(hotspot: int, expected: int) -> None:
    rgba = b"".join(bytes((red, 0, 0, 255)) for red in range(5))
    background = BadgeBackground(5, 1, rgba, PhysicalPoint(hotspot, 0))

    raster = render_badge_background(background, 9, 1, base_width=5)

    assert raster.premultiplied_bgra[2::4] == bytes([0, 1, 2, 2, 2, 2, 2, 3, 4])
    assert raster.hotspot == PhysicalPoint(expected, 0)


def test_cached_tiles_blit_exactly_and_reuse_text_across_paints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _PaintUser32:
        def __init__(self) -> None:
            self.drawn: list[str] = []

        def GetDC(self, hwnd: int) -> int:
            assert hwnd == 0
            return 101

        def ReleaseDC(self, hwnd: int, dc: int) -> int:
            assert (hwnd, dc) == (0, 101)
            return 1

        def DrawTextW(
            self,
            dc: int,
            text: str,
            length: int,
            rect: object,
            flags: int,
        ) -> int:
            del dc, rect, flags
            self.drawn.append(text[:length])
            return length

        def UpdateLayeredWindow(self, *args: object) -> int:
            del args
            return 1

        def SetWindowPos(self, *args: object) -> int:
            del args
            return 1

    class _PaintGdi:
        def SelectObject(self, dc: int, selected: int) -> int:
            del dc, selected
            return 909

        def GetTextExtentPoint32W(
            self,
            dc: int,
            text: str,
            length: int,
            extent: object,
        ) -> int:
            del dc, text, length
            size = ctypes.cast(
                extent,
                ctypes.POINTER(native_show_hints._SIZE),
            ).contents
            size.cx = 1
            size.cy = 1
            return 1

        def SetBkMode(self, dc: int, mode: int) -> int:
            del dc, mode
            return 1

        def SetTextColor(self, dc: int, color: int) -> int:
            del dc, color
            return 1

    canvas_pixels = (ctypes.c_ubyte * (20 * 10 * 4))()
    scratch_pixels = (ctypes.c_ubyte * (5 * 3 * 4))()
    user32 = _PaintUser32()
    bindings = object.__new__(native_show_hints.CtypesShowHintBindings)
    bindings._user32 = user32
    bindings._gdi32 = _PaintGdi()
    bindings._surface = RendererSurface(812, Rect(0, 0, 20, 10))
    bindings._resident_canvas = native_show_hints._NativeFrame(
        201,
        202,
        203,
        ctypes.addressof(canvas_pixels),
        20,
        10,
    )
    bindings._tile_scratch = {
        (5, 3): native_show_hints._NativeFrame(
            301,
            302,
            303,
            ctypes.addressof(scratch_pixels),
            5,
            3,
        )
    }
    bindings._tiles = {}
    bindings._badge_rasters = {}
    bindings._badge_background = BadgeBackground(
        1,
        1,
        bytes((255, 0, 0, 255)),
        PhysicalPoint(0, 0),
    )
    bindings._font_size_px = 1
    bindings._font_scale_multipliers = ((100, 1),)
    bindings._badge_overlap_threshold_x_px = 1
    bindings._badge_overlap_threshold_y_px = 1
    bindings._font_for_dpi = lambda dpi, font_px: 404
    bindings._dpi_for_point = lambda point, cache: 96

    blend_calls: list[Rect] = []
    blend = native_show_hints._blend_badge_raster

    def record_blend(
        bits: ctypes.c_void_p,
        width: int,
        height: int,
        rect: Rect,
        raster: native_show_hints.BadgeRaster,
    ) -> None:
        blend_calls.append(rect)
        blend(bits, width, height, rect, raster)

    monkeypatch.setattr(native_show_hints, "_blend_badge_raster", record_blend)
    snapshot = replace(
        _snapshot(1),
        targets=(
            _target(number=1, click=PhysicalPoint(2, 2)),
            _target(number=2, click=PhysicalPoint(5, 2)),
        ),
    )

    bindings.paint(snapshot)
    bindings.paint(replace(snapshot, epoch=2))

    assert user32.drawn == ["1", "2"]
    assert len(blend_calls) == 2

    destination = (ctypes.c_ubyte * (4 * 3 * 4))()
    tile = native_show_hints.BadgeRaster(
        2,
        2,
        bytes(range(16)),
        PhysicalPoint(0, 0),
    )
    native_show_hints._blit_badge_raster(
        ctypes.c_void_p(ctypes.addressof(destination)),
        4,
        3,
        Rect(1, 1, 2, 2),
        tile,
    )
    assert native_show_hints._capture_bgra_region(
        ctypes.c_void_p(ctypes.addressof(destination)),
        4,
        3,
        Rect(1, 1, 2, 2),
    ) == tile.premultiplied_bgra


def test_badge_crowding_uses_independent_center_thresholds_for_both_axes() -> None:
    painted = (Rect(10, 10, 42, 24),)

    assert badge_has_nearby_neighbor(
        Rect(30, 10, 42, 24), painted, threshold_x_px=21, threshold_y_px=21
    )
    assert not badge_has_nearby_neighbor(
        Rect(31, 10, 42, 24), painted, threshold_x_px=21, threshold_y_px=21
    )
    assert badge_has_nearby_neighbor(
        Rect(10, 30, 42, 24), painted, threshold_x_px=21, threshold_y_px=21
    )
    assert not badge_has_nearby_neighbor(
        Rect(10, 31, 42, 24), painted, threshold_x_px=21, threshold_y_px=21
    )


def test_badge_crowding_does_not_expand_with_scaled_badge_bounds() -> None:
    painted = (Rect(0, 0, 84, 48),)

    assert badge_has_nearby_neighbor(
        Rect(0, 20, 84, 48), painted, threshold_x_px=21, threshold_y_px=21
    )
    assert not badge_has_nearby_neighbor(
        Rect(0, 21, 84, 48), painted, threshold_x_px=21, threshold_y_px=21
    )


class _Bindings:
    def __init__(self, clock: _Clock | None = None) -> None:
        self.calls: list[str] = []
        self.painted_addresses: list[tuple[int, int]] = []
        self.clock = clock

    def initialize(self, font_size_px: int) -> RendererSurface:
        self.calls.append(f"initialize:{font_size_px}")
        return RendererSurface(812, Rect(-100, 0, 300, 200))

    def paint(self, snapshot: object) -> None:
        self.calls.append(f"paint:{snapshot.epoch}")  # type: ignore[attr-defined]
        self.painted_addresses.append(  # type: ignore[attr-defined]
            (snapshot.epoch, snapshot.revision)
        )
        if self.clock is not None:
            self.clock.advance(0.0125)

    def hide(self) -> None:
        self.calls.append("hide")

    def pump_messages(self) -> bool:
        return True

    def request_stop(self) -> None:
        self.calls.append("request_stop")

    def destroy(self) -> None:
        self.calls.append("destroy")


class _Clock:
    def __init__(self) -> None:
        self.value = 10.0

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


def _snapshot(epoch: int, *, revision: int = 1) -> ShowTargetSnapshot:
    return ShowTargetSnapshot(
        epoch=epoch,
        targets=(_target(),),
        foreground_window=WindowRef("windows", "101:20:30"),
        captured_at_monotonic=1.0,
        capture_environment_generation=2,
        capture_input_observation_status="ready",
        capture_input_counts=(("keyboard", 1),),
        rendered_at_monotonic=2.0,
        revision=revision,
    )


def _target(
    *,
    number: int = 1,
    click: PhysicalPoint | None = None,
    visible: Rect | None = None,
) -> ShowTarget:
    selected_visible = visible or Rect(0, 0, 50, 50)
    return ShowTarget(
        number=number,
        window_ref=WindowRef("windows", "101:20:30"),
        element_ref=ElementRef("windows", "element:1"),
        control_type_id=50000,
        control_type_name="button",
        rect=selected_visible,
        visible_rect=selected_visible,
        click_point=click or PhysicalPoint(25, 25),
        window_rank=0,
        uia_preorder_index=1,
    )
