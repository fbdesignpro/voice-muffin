# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest
import typer

from voice_muffin.context.model import Rect
from voice_muffin.core.config import LexiconChooserConfig
from voice_muffin.devtools import inspect_caret_anchor, show_chooser
from voice_muffin.platform.caret_geometry import (
    AnchorAttempt,
    CaretAnchor,
    CaretAnchorDiagnostics,
    CaretAnchorObservation,
)
from voice_muffin.platform.correction_chooser import (
    CORRECTION_SOURCES,
    CorrectionChooserAck,
    CorrectionChooserChoice,
    CorrectionChooserDiagnostics,
    chooser_text_layout_evidence,
)


class _Renderer:
    def __init__(self, *, choose: bool = True) -> None:
        self.choose = choose
        self.snapshot = None
        self.hidden = 0
        self.stopped = 0
        self._choice_delivered = False
        self._diagnostics = CorrectionChooserDiagnostics(
            True,
            running=True,
            window_handle=812,
            requested_prose_face="Noto Sans VM",
            resolved_prose_face="Noto Sans VM",
            font_size_px=17,
        )

    def start(self) -> CorrectionChooserDiagnostics:
        return self._diagnostics

    def show(self, snapshot):
        self.snapshot = snapshot
        layouts = tuple(
            chooser_text_layout_evidence(snapshot, row, ((0, len(row.text)),))
            for row in snapshot.rows
        )
        self._diagnostics = CorrectionChooserDiagnostics(
            True,
            running=True,
            visible=True,
            window_handle=812,
            current_epoch=snapshot.epoch,
            popup_rect=Rect(400, 324, 500, 180),
            work_area=Rect(0, 0, 1920, 1040),
            dpi=144,
            requested_prose_face="Noto Sans VM",
            resolved_prose_face="Noto Sans VM",
            font_size_px=17,
            selected_multiplier=1.5,
            effective_font_px=26,
            layouts=layouts,
        )
        return CorrectionChooserAck(
            "show",
            "shown",
            requested_epoch=snapshot.epoch,
            rendered_epoch=snapshot.epoch,
            window_handle=812,
            completed_at_monotonic=time.monotonic(),
            elapsed_ms=4.0,
            popup_rect=Rect(400, 324, 500, 180),
            work_area=Rect(0, 0, 1920, 1040),
            dpi=144,
            placement="below",
            layout_ms=2.0,
            paint_ms=1.0,
            present_ms=1.0,
        )

    def hide(self) -> CorrectionChooserAck:
        self.hidden += 1
        return CorrectionChooserAck("hide", "hidden")

    def drain_choices(self) -> tuple[CorrectionChooserChoice, ...]:
        if not self.choose or self._choice_delivered or self.snapshot is None:
            return ()
        self._choice_delivered = True
        return (CorrectionChooserChoice(1, 1, "2", 812, (440, 370), 123),)

    def diagnostics(self) -> CorrectionChooserDiagnostics:
        return self._diagnostics

    def stop(self, _deadline_monotonic: float) -> bool:
        self.stopped += 1
        return True


class _Provider:
    def __init__(self, observation: CaretAnchorObservation) -> None:
        self.observation = observation
        self.stopped = 0

    def observe(self, _expected_window=None) -> CaretAnchorObservation:
        return self.observation

    def diagnostics(self) -> CaretAnchorDiagnostics:
        return CaretAnchorDiagnostics(True, worker_generation=1, observations=1)

    def stop(self, _deadline_monotonic: float) -> bool:
        self.stopped += 1
        return True


def _config() -> SimpleNamespace:
    return SimpleNamespace(
        context=SimpleNamespace(uia_call_timeout_ms=37),
        lexicon=SimpleNamespace(
            chooser=LexiconChooserConfig(
                # The numbered list's own limit; the column view refuses
                # more than the Grid alphabet, so it is pinned off here.
                max_choices=99,
                column_view=False,
                timeout_s=0.05,
                font_size_px=17,
                font_scale_multipliers=((100, 1), (150, 1.5)),
            )
        ),
    )


def test_explicit_anchor_bypasses_provider_and_prints_ordered_exact_evidence(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    renderer = _Renderer()
    monkeypatch.setattr(show_chooser, "load_config", lambda _path: _config())
    monkeypatch.setattr(
        show_chooser,
        "create_caret_anchor_provider",
        lambda *_args, **_kwargs: pytest.fail("explicit anchor started a provider"),
    )
    monkeypatch.setattr(
        show_chooser,
        "create_correction_chooser_renderer",
        lambda *_args, **_kwargs: renderer,
    )
    monkeypatch.setattr(show_chooser, "_foreground_window", lambda: 55)

    show_chooser.main(
        config_path="unused",  # type: ignore[arg-type]
        focus_delay=99.0,
        fixture="basic",
        timeout=0.1,
        max_choices=None,
        anchor="400,300,2,18",
        benchmark=False,
        iterations=3,
    )

    output = capsys.readouterr().out
    anchor_at = output.index("caret_anchor status=available source=explicit")
    row_at = output.index("chooser_row epoch=1 choice_index=0")
    layout_at = output.index("chooser_text_layout epoch=1 choice_index=0")
    shown_at = output.index("chooser_shown epoch=1")
    choice_at = output.index("chooser_choice epoch=1 label=2 choice_index=1")
    closed_at = output.index("chooser_closed epoch=1 reason=chosen")
    assert anchor_at < row_at < layout_at < shown_at < choice_at < closed_at
    assert "focus_delay_skipped=True" in output
    assert "text='Write to the principal.'" in output
    assert "selected_multiplier=1.5 effective_font_px=26" in output
    assert "font_settings_source=lexicon.chooser" in output
    assert "foreground_unchanged=True" in output
    assert renderer.hidden == renderer.stopped == 1


@pytest.mark.parametrize(
    ("status", "close_reason"),
    (("unavailable", "anchor_unavailable"), ("target_changed", "target_changed")),
)
def test_missing_anchor_exits_nonzero_without_starting_renderer(
    status: str,
    close_reason: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    attempts = (
        AnchorAttempt("text_pattern2", "unavailable", "pattern_unavailable", budget_ms=37),
    )
    provider = _Provider(
        CaretAnchorObservation(
            status,  # type: ignore[arg-type]
            None,
            None,
            None,
            attempts,
            2.0,
            3.0,
        )
    )
    monkeypatch.setattr(show_chooser, "load_config", lambda _path: _config())
    monkeypatch.setattr(
        show_chooser,
        "create_caret_anchor_provider",
        lambda *_args, **_kwargs: provider,
    )
    monkeypatch.setattr(
        show_chooser,
        "create_correction_chooser_renderer",
        lambda *_args, **_kwargs: pytest.fail("renderer started without an anchor"),
    )

    with pytest.raises(typer.Exit) as raised:
        show_chooser.main(
            config_path="unused",  # type: ignore[arg-type]
            focus_delay=0.0,
            fixture="basic",
            timeout=0.1,
            max_choices=None,
            anchor=None,
            benchmark=False,
            iterations=3,
        )
    assert raised.value.exit_code == 1
    output = capsys.readouterr().out
    assert "caret_anchor_attempt source=text_pattern2" in output
    assert f"chooser_closed epoch=None reason={close_reason}" in output
    assert "chooser_shown" not in output
    assert provider.stopped == 1


def test_anchor_inspector_json_includes_attempt_and_recovery_evidence(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    observation = CaretAnchorObservation(
        "available",
        CaretAnchor(Rect(10, 20, 1, 15), "gui_thread"),
        None,
        None,
        (AnchorAttempt("text_pattern2", "timeout", "provider_call_in_flight", 37.1, 37, worker_generation=1),),
        5.0,
        38.0,
    )
    provider = _Provider(observation)
    monkeypatch.setattr(inspect_caret_anchor, "load_config", lambda _path: _config())
    monkeypatch.setattr(
        inspect_caret_anchor,
        "create_caret_anchor_provider",
        lambda *_args, **_kwargs: provider,
    )

    inspect_caret_anchor.main(
        config_path="unused",  # type: ignore[arg-type]
        focus_delay=0.0,
        json_output=True,
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["effective_uia_call_timeout_ms"] == 37
    assert payload["observation"]["anchor"]["source"] == "gui_thread"
    assert payload["observation"]["attempts"][0]["worker_generation"] == 1
    assert payload["diagnostics"]["observations"] == 1
    assert provider.stopped == 1


def test_fixture_contracts_cover_overflow_unicode_and_show_label_mapping() -> None:
    basic = show_chooser.fixture_rows("basic")
    overflow = show_chooser.fixture_rows("overflow")
    assert tuple(row.text for row in basic) == (
        "Right to the principle.",
        "Write to the principal.",
        "Write to the principle.",
    )
    assert basic[1].changed_span == (13, 22)
    assert len(overflow) == 99
    assert overflow[9].label == "11"
    combined = " ".join(row.text for row in overflow)
    assert all(value in combined for value in ("café", "café", "😀", "👍🏽", "🇨🇦", "👩‍💻"))
    for row in overflow[:7]:
        start, end = row.changed_span
        assert row.text[start:end] or start == end
    # Every reason tag is drawn at least once, the M132B `spelling` tag included.
    for name in ("wrapped", "overflow"):
        assert CORRECTION_SOURCES - {"undo"} <= {
            row.source for row in show_chooser.fixture_rows(name)  # type: ignore[arg-type]
        }


@pytest.mark.parametrize(
    "value",
    ("1,2,3", "1,2,0,4", "1,2,-3,4", "a,2,3,4", "2147483647,0,1,1"),
)
def test_invalid_explicit_anchor_is_rejected_before_config_or_native_start(
    value: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        show_chooser,
        "load_config",
        lambda _path: pytest.fail("invalid anchor reached configuration loading"),
    )
    with pytest.raises(typer.BadParameter):
        show_chooser.main(
            config_path="unused",  # type: ignore[arg-type]
            focus_delay=0.0,
            fixture="basic",
            timeout=0.1,
            max_choices=None,
            anchor=value,
            benchmark=False,
            iterations=3,
        )


def test_explicit_anchor_accepts_signed_coordinates() -> None:
    assert show_chooser.parse_explicit_anchor("-800,-40,2,18") == Rect(-800, -40, 2, 18)
    assert show_chooser._percentiles([1.0, 2.0, 3.0, 100.0]) == (2.5, 100.0, 100.0)
