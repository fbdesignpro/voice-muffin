# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from rich.console import Console

from voice_muffin.core.config import ContextConfig
from voice_muffin.devtools._ia2 import (
    Ia2NodeSnapshot,
    Ia2SelectionAttempt,
    Ia2SelectionRange,
    Ia2SelectionTest,
    Ia2Snapshot,
    Ia2TextSnapshot,
    _best_text_node,
    _find_utf16_ranges,
    _restoration_matches,
)
from voice_muffin.devtools.inspect_accessibility import (
    AccessibilityComparisonReport,
    ProviderObservation,
    _caret_context,
    _observe_ia2,
    _recommend,
    _render_console,
    _render_html,
    capture_accessibility_comparison,
    rate_provider,
)
from voice_muffin.devtools.inspect_uia import UiaNodeDiagnostic, UiaTreeDiagnostic


def test_utf16_query_ranges_preserve_ia2_offsets_after_astral_text() -> None:
    assert _find_utf16_ranges("x😀HELLO y", "hello") == ((3, 8),)


def test_best_ia2_node_prefers_query_then_document_content_fallback() -> None:
    address = Ia2NodeSnapshot(
        depth=1,
        name="Address and search bar",
        ia2_states=("editable", "selectable_text", "single_line"),
        text=Ia2TextSnapshot(n_characters=80, text="https://example.test"),
    )
    document = Ia2NodeSnapshot(
        depth=4,
        name="Document content",
        ia2_states=("editable", "multi_line", "selectable_text"),
        text=Ia2TextSnapshot(n_characters=0, text=""),
    )

    assert _best_text_node([address, document]) == 1

    matching = replace(
        address,
        name="paragraph",
        text=Ia2TextSnapshot(
            n_characters=11,
            text="hello there",
            query_ranges=((0, 5),),
        ),
    )
    assert _best_text_node([document, matching]) == 1

    caret_target = replace(address, caret_via_container=3)
    assert _best_text_node([document, caret_target]) == 1


def test_rating_prefers_ia2_when_only_ia2_exposes_the_target() -> None:
    uia = tuple(
        ProviderObservation(
            provider="UIA",
            sample=index,
            captured_at=f"t{index}",
            duration_ms=20,
            window_id="window",
            focus_id="uia-focus",
            text="Document content",
            text_length=16,
            text_sha256="uia-hash",
            query_found=False,
            text_capable=True,
            selection_observable=True,
            selection_control_hint=True,
        )
        for index in (1, 2)
    )
    ia2 = tuple(
        ProviderObservation(
            provider="IA2",
            sample=index,
            captured_at=f"t{index}",
            duration_ms=25,
            window_id="window",
            focus_id="ia2:42",
            text="alpha hello omega",
            text_length=17,
            text_sha256="ia2-hash",
            caret_offset=6,
            selection_count=0,
            query_found=True,
            text_capable=True,
            selection_observable=True,
            selection_control_hint=True,
            stale=False,
        )
        for index in (1, 2)
    )

    ratings = (
        rate_provider("UIA", uia, query="hello"),
        rate_provider("IA2", ia2, query="hello"),
    )

    assert ratings[0].score <= 54
    assert ratings[1].score > ratings[0].score
    assert _recommend(ratings, query="hello").startswith("Prefer IA2")


def test_verified_selection_roundtrip_is_scored_and_requires_restore() -> None:
    observation = ProviderObservation(
        provider="IA2",
        sample=1,
        captured_at="t1",
        duration_ms=10,
        window_id="window",
        focus_id="ia2:7",
        text="hello",
        text_length=5,
        text_sha256="hash",
        caret_offset=5,
        selection_count=0,
        query_found=True,
        text_capable=True,
        selection_observable=True,
        selection_control_hint=True,
        stale=False,
    )
    attempt = Ia2SelectionAttempt(
        occurrence=1,
        requested_start=0,
        requested_end=5,
        requested_text="hello",
        set_succeeded=True,
        observed_start=0,
        observed_end=5,
        observed_text="hello",
        same_accessible=True,
    )
    selection_test = Ia2SelectionTest(
        query="hello",
        original_caret=5,
        attempts=(attempt,),
        restored=True,
        restore_observed_caret=5,
    )

    rating = rate_provider(
        "IA2",
        (observation,),
        query="hello",
        selection_test=selection_test,
    )

    assert rating.direct_selection == "verified"
    assert next(
        check for check in rating.checks if check.name == "selection round-trip"
    ).status == "pass"
    failed = rate_provider(
        "IA2",
        (observation,),
        query="hello",
        selection_test=replace(selection_test, restored=False),
    )
    assert failed.direct_selection == "failed"
    assert failed.score <= 49


def test_restoration_comparison_preserves_directional_ranges() -> None:
    backwards = Ia2SelectionRange(index=0, start=8, end=3, text="hello")

    assert _restoration_matches(8, (backwards,), 8, (backwards,))
    assert not _restoration_matches(
        8,
        (backwards,),
        8,
        (replace(backwards, start=3, end=8),),
    )
    assert _restoration_matches(4, (), 4, ())


def test_ia2_caret_context_requires_container_or_focused_caret_evidence() -> None:
    text = Ia2TextSnapshot(
        n_characters=8,
        caret_offset=0,
        n_selections=0,
        text="A\U0001f600hello",
    )
    snapshot = Ia2Snapshot(
        captured_at="t",
        capture_duration_ms=1,
        query=None,
        hwnd=1,
        focus_path=(Ia2NodeSnapshot(depth=0, unique_id=1, text=text),),
        best_text_node=0,
    )

    unconfirmed = _observe_ia2(snapshot, 1)
    assert unconfirmed.caret_offset is None
    assert unconfirmed.caret_context_before is None

    confirmed = _observe_ia2(
        replace(
            snapshot,
            focus_path=(
                replace(snapshot.focus_path[0], caret_via_container=3),
            ),
        ),
        1,
    )
    assert confirmed.caret_offset == 3
    assert confirmed.caret_context_before == "A\U0001f600"
    assert confirmed.caret_context_after == "hello"
    assert _caret_context("abc", 4) == (None, None)


def test_comparison_sampling_and_html_are_bounded_and_escaped(tmp_path: Path) -> None:
    calls: list[str] = []

    def ia2_capture(**kwargs: Any) -> Ia2Snapshot:
        calls.append(f"ia2:{kwargs['max_scan_nodes']}")
        text = Ia2TextSnapshot(
            n_characters=13,
            caret_offset=2,
            n_selections=1,
            selections=(Ia2SelectionRange(0, 0, 5, "<hello>"),),
            text="<hello> world",
            text_sha256="hash",
            query_ranges=((1, 6),),
        )
        return Ia2Snapshot(
            captured_at="2026-07-22T00:00:00+00:00",
            capture_duration_ms=5,
            query="hello",
            hwnd=1,
            process_id=2,
            focus_path=(
                Ia2NodeSnapshot(
                    depth=0,
                    name="<Document>",
                    msaa_states=("focused",),
                    ia2_states=("editable", "selectable_text"),
                    unique_id=9,
                    text=text,
                ),
            ),
            best_text_node=0,
        )

    def uia_capture(config: ContextConfig, **kwargs: Any) -> UiaTreeDiagnostic:
        del config
        calls.append(f"uia:{kwargs['max_nodes']}")
        node = UiaNodeDiagnostic(
            index=0,
            parent_index=None,
            depth=0,
            relation="focus_path",
            is_focused=True,
            runtime_id=(1, 2, 3),
            role="document",
            name="shell",
            process_id=2,
            patterns=("Text",),
            document_text="shell",
            selection_text="",
        )
        return UiaTreeDiagnostic(
            captured_at="2026-07-22T00:00:00+00:00",
            capture_duration_ms=4,
            query="hello",
            focus_path=(node,),
            subtree=(node,),
            max_nodes=1,
            max_depth=0,
        )

    report = capture_accessibility_comparison(
        ContextConfig(),
        query="hello",
        samples=2,
        interval_seconds=0,
        ia2_max_nodes=77,
        ia2_capture=ia2_capture,
        uia_capture=uia_capture,
    )
    rendered = _render_html(report)

    assert calls == ["ia2:77", "uia:1", "ia2:77", "uia:1"]
    assert "&lt;Document&gt;" in rendered
    assert "&lt;hello&gt; world" in rendered
    assert "Prefer IA2" in rendered

    output = tmp_path / "console.txt"
    with output.open("w", encoding="cp1252") as stream:
        _render_console(
            Console(file=stream, force_terminal=False, width=160),
            report,
            html_output=None,
        )
    assert "\\ufffc" not in output.read_text(encoding="cp1252")


def test_html_marks_unverified_restore_as_report_error() -> None:
    rating = ProviderRatingFixture.make()
    report = AccessibilityComparisonReport(
        captured_at="now",
        query="hello",
        sample_count=0,
        interval_seconds=0,
        uia=(),
        ia2=(),
        ratings=(rating,),
        recommendation="diagnostic",
        errors=("selection_test_restore_not_verified",),
    )

    assert "selection_test_restore_not_verified" in _render_html(report)


class ProviderRatingFixture:
    @staticmethod
    def make() -> Any:
        return rate_provider("IA2", (), query="hello")
