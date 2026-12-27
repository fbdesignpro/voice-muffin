# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import hashlib
import threading
from dataclasses import replace

import pytest

from voice_muffin.commands.model import (
    DictationContinuityLease,
    ResolvedTextTarget,
    TextTargetSignature,
)
from voice_muffin.commands.slots import normalize_text_with_indices
from voice_muffin.commands.text_navigation import (
    estimated_caret_positions,
    estimated_caret_units,
)
from voice_muffin.context.model import (
    ContextQuality,
    DocumentContext,
    ElementRef,
    FocusContext,
    SelectionContext,
    SurroundingTextContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.platform.base import (
    PlatformContextSnapshot,
    SemanticDisposition,
    WindowRefComparison,
)
from voice_muffin.platform.windows.semantic_keyboard import (
    KeyboardRecipeError,
    MovementBasis,
    ReadOnlySemanticRunner,
    SelectionDirection,
    SemanticReadObservation,
    TextUnitPositions,
    assess_keyboard_caret_observation,
    assess_keyboard_caret_preparation,
    assess_keyboard_observation,
    assess_keyboard_preparation,
    build_adjacent_space_selection_recipe,
    build_backward_selection_recipe,
    build_keyboard_caret_recipe,
    build_keyboard_selection_recipe,
)
from voice_muffin.transcription.model import (
    BoundarySpaceAdjustment,
    BoundarySpaceSideAdjustment,
)

WINDOW = WindowRef("test", "window")
FOCUS = ElementRef("test", "editor")


def test_typed_direct_dispositions_define_the_complete_fallback_set() -> None:
    expected = {
        SemanticDisposition.DIRECT_UNAVAILABLE,
        SemanticDisposition.SURROUNDING_TARGET,
        SemanticDisposition.TEXT_PATTERN_UNAVAILABLE,
        SemanticDisposition.TEXT_SELECTION_UNSUPPORTED,
        SemanticDisposition.LIVE_DOCUMENT_UNAVAILABLE,
        SemanticDisposition.RANGE_UNAVAILABLE,
        SemanticDisposition.REPEATED_SIGNATURE,
        SemanticDisposition.PROVIDER_UNAVAILABLE,
    }

    assert {
        disposition
        for disposition in SemanticDisposition
        if disposition.keyboard_fallback_eligible
    } == expected


def test_adjacent_space_recipe_widens_a_caret_on_both_sides() -> None:
    adjustment = _space_adjustment(2, 1)

    recipe = build_adjacent_space_selection_recipe(adjustment, 10)

    assert recipe.direction is SelectionDirection.BACKWARD
    assert recipe.collapse_key is None
    assert recipe.navigation_key == "right"
    assert recipe.navigation_taps == 1
    assert recipe.selection_key == "left"
    assert recipe.selection_taps == 3
    assert recipe.movement_taps == 4


def test_adjacent_space_recipe_rebuilds_an_existing_selection() -> None:
    adjustment = _space_adjustment(1, 0, selected="foo")

    recipe = build_adjacent_space_selection_recipe(adjustment, 10)

    assert recipe.collapse_key == "right"
    assert recipe.navigation_key is None
    assert recipe.selection_taps == 4
    assert recipe.movement_taps == 5


def test_adjacent_space_recipe_honors_the_shared_movement_cap() -> None:
    adjustment = _space_adjustment(1, 0, selected="long selection")

    with pytest.raises(KeyboardRecipeError, match="keyboard_target_out_of_range"):
        build_adjacent_space_selection_recipe(adjustment, 3)


def test_continuity_preparation_uses_equivalent_fresh_captured_target() -> None:
    endpoint = _continuity_target("target retained suffix|", "target")
    live_text = "outside target retained suffix after"
    caret = live_text.index(" after")

    preparation = assess_keyboard_preparation(
        endpoint,
        WINDOW,
        _platform_snapshot(live_text, selection=(caret, caret)),
        _compare,
    )

    assert preparation.kind == "live"
    assert preparation.target_basis == "live"
    assert preparation.detail == "keyboard_continuity_fresh_captured_match"
    assert preparation.target.source == "dictation_continuity"
    assert preparation.target.continuity_lease is endpoint.continuity_lease
    assert preparation.target.signature is endpoint.signature


def test_continuity_preparation_retains_incomplete_or_unavailable_endpoint() -> None:
    endpoint = _continuity_target("older target suffix|", "target")
    incomplete_snapshot = replace(
        _platform_snapshot("suffix", selection=(6, 6)).snapshot,
        document=None,
        surrounding_text=SurroundingTextContext(
            before="suffix",
            before_truncated=True,
            before_edge="contiguous",
        ),
    )
    unavailable_snapshot = replace(
        incomplete_snapshot,
        surrounding_text=None,
    )
    permission_snapshot = replace(
        incomplete_snapshot,
        quality=ContextQuality(
            permission_denied_fields=("surrounding_text.before",),
        ),
    )

    incomplete = assess_keyboard_preparation(
        endpoint,
        WINDOW,
        SemanticReadObservation(incomplete_snapshot),
        _compare,
    )
    unavailable = assess_keyboard_preparation(
        endpoint,
        WINDOW,
        SemanticReadObservation(unavailable_snapshot),
        _compare,
    )
    permission_denied_text = assess_keyboard_preparation(
        endpoint,
        WINDOW,
        SemanticReadObservation(permission_snapshot),
        _compare,
    )

    assert (incomplete.kind, incomplete.target_basis) == ("endpoint", "endpoint")
    assert "fresh_incomplete_left_miss_retained" in incomplete.detail
    assert (unavailable.kind, unavailable.target_basis) == ("endpoint", "endpoint")
    assert "fresh_context_unavailable_retained" in unavailable.detail
    assert permission_denied_text.kind == "endpoint"
    assert "fresh_context_unavailable_retained" in permission_denied_text.detail


def test_continuity_preparation_requires_reliable_fresh_selection() -> None:
    endpoint = _continuity_target("older target suffix|", "target")
    snapshot = replace(
        _platform_snapshot("suffix", selection=(6, 6)).snapshot,
        document=None,
        surrounding_text=None,
        quality=ContextQuality(
            permission_denied_fields=("selection.is_collapsed",),
        ),
    )

    preparation = assess_keyboard_preparation(
        endpoint,
        WINDOW,
        SemanticReadObservation(snapshot),
        _compare,
    )

    assert (preparation.kind, preparation.status) == (
        "blocked",
        "precondition_failed",
    )
    assert preparation.detail == "keyboard_continuity_selection_unavailable"


def test_continuity_preparation_blocks_complete_miss_and_overlap_contradiction() -> None:
    endpoint = _continuity_target("older target suffix|", "target")
    complete = _platform_snapshot("complete miss", selection=(13, 13))
    contradiction_snapshot = replace(
        complete.snapshot,
        document=None,
        surrounding_text=SurroundingTextContext(
            before="changed suffix",
            before_truncated=True,
            before_edge="contiguous",
        ),
    )

    missing = assess_keyboard_preparation(endpoint, WINDOW, complete, _compare)
    contradiction = assess_keyboard_preparation(
        endpoint,
        WINDOW,
        SemanticReadObservation(contradiction_snapshot),
        _compare,
    )

    assert (missing.kind, missing.status) == ("blocked", "target_disappeared")
    assert missing.detail == "keyboard_continuity_complete_miss"
    assert (contradiction.kind, contradiction.status) == (
        "blocked",
        "precondition_failed",
    )
    assert contradiction.detail == "keyboard_continuity_overlap_contradiction"


@pytest.mark.parametrize("phonetic", [False, True])
def test_recipe_chooses_shorter_direction_and_stable_forward_tie(phonetic: bool) -> None:
    after = _target("|ab target", "target", caret=0)
    before = _target("target ab|", "target", caret=9)
    tie = _target("target", "target", caret=3)
    if phonetic:
        after, before, tie = (replace(target, match_strategy="phonetic")
                              for target in (after, before, tie))

    after_recipe = build_keyboard_selection_recipe(after, 512)
    before_recipe = build_keyboard_selection_recipe(before, 512)
    tie_recipe = build_keyboard_selection_recipe(tie, 512)

    assert after_recipe.direction is SelectionDirection.FORWARD
    assert after_recipe.navigation_key == "right"
    assert before_recipe.direction is SelectionDirection.BACKWARD
    assert before_recipe.navigation_key == "left"
    assert tie_recipe.direction is SelectionDirection.FORWARD
    assert len(after_recipe.key_events()) == after_recipe.requested_records


@pytest.mark.parametrize(
    ("edge", "movement_taps", "navigation_key"),
    [("before", 6, "right"), ("after", 12, "right")],
)
def test_caret_recipe_moves_to_requested_edge_with_plain_arrows(
    edge: str,
    movement_taps: int,
    navigation_key: str,
) -> None:
    target = _target("|alpha target omega", "target", caret=0)

    recipe = build_keyboard_caret_recipe(
        target,
        edge,  # type: ignore[arg-type]
        512,
    )

    assert recipe.movement_taps == movement_taps
    assert recipe.navigation_key == navigation_key
    assert recipe.requested_records == movement_taps * 2
    assert {event.key for event in recipe.key_events()} <= {"left", "right"}


def test_caret_selection_collapse_uses_shorter_route_and_forward_tie() -> None:
    shorter = _target(
        "aa target bb selection cc",
        "target",
        selection=(13, 22),
    )
    tie = _target(
        "aaaa target omega",
        "target",
        selection=(3, 7),
    )

    shorter_recipe = build_keyboard_caret_recipe(shorter, "before", 512)
    tie_recipe = build_keyboard_caret_recipe(tie, "before", 512)

    assert shorter_recipe.collapse_key == "left"
    assert shorter_recipe.movement_taps == 11
    assert tie_recipe.direction is SelectionDirection.FORWARD
    assert tie_recipe.collapse_key == "left"
    assert tie_recipe.navigation_key == "right"


def test_caret_movement_cap_is_inclusive() -> None:
    target = _target("|alpha target omega", "target", caret=0)
    recipe = build_keyboard_caret_recipe(target, "after", 512)

    assert build_keyboard_caret_recipe(
        target,
        "after",
        recipe.movement_taps,
    ) == recipe
    with pytest.raises(KeyboardRecipeError, match="keyboard_target_out_of_range"):
        build_keyboard_caret_recipe(target, "after", recipe.movement_taps - 1)


def test_caret_recipe_handles_target_before_overlap_and_provider_units() -> None:
    before = _target("target omega|", "target", caret=12)
    overlap = _target("target", "target", caret=3)
    provider_target = _target("|abc target", "target", caret=0)

    before_recipe = build_keyboard_caret_recipe(before, "after", 512)
    overlap_before = build_keyboard_caret_recipe(overlap, "before", 512)
    overlap_after = build_keyboard_caret_recipe(overlap, "after", 512)
    provider = build_keyboard_caret_recipe(
        provider_target,
        "after",
        512,
        provider_positions=TextUnitPositions(2, 3, 0, 0),
    )

    assert before_recipe.navigation_key == "left"
    assert overlap_before.direction is SelectionDirection.BACKWARD
    assert overlap_before.navigation_key == "left"
    assert overlap_after.direction is SelectionDirection.FORWARD
    assert overlap_after.navigation_key == "right"
    assert provider.movement_basis is MovementBasis.PROVIDER
    assert provider.movement_taps == 3


def test_existing_selection_collapse_is_counted_and_gap_edges_are_respected() -> None:
    selected = _target(
        "aa target bb selection cc",
        "target",
        selection=(13, 22),
    )
    before_gap = replace(
        _target("aa target", "target", selection=(9, 9)),
        anchor_collapsed=False,
        anchor_edge="selection_start",
        gap_after=True,
    )
    after_gap = replace(
        _target("target aa", "target", selection=(0, 0)),
        anchor_collapsed=False,
        anchor_edge="selection_end",
        gap_before=True,
    )

    recipe = build_keyboard_selection_recipe(selected, 512)
    before_recipe = build_keyboard_selection_recipe(before_gap, 512)
    after_recipe = build_keyboard_selection_recipe(after_gap, 512)

    assert recipe.collapse_key in {"left", "right"}
    assert recipe.movement_taps == 1 + recipe.navigation_taps + recipe.selection_taps
    assert before_recipe.collapse_key == "left"
    assert after_recipe.collapse_key == "right"


def test_movement_cap_is_inclusive_and_rejects_before_event_construction() -> None:
    target = _target("|abc target", "target", caret=0)
    recipe = build_keyboard_selection_recipe(target, 512)

    assert build_keyboard_selection_recipe(target, recipe.movement_taps) == recipe
    with pytest.raises(KeyboardRecipeError, match="keyboard_target_out_of_range"):
        build_keyboard_selection_recipe(target, recipe.movement_taps - 1)


def test_known_backward_selection_recipe_is_bounded_and_selection_only() -> None:
    recipe = build_backward_selection_recipe(5, 5)

    assert recipe.direction is SelectionDirection.BACKWARD
    assert recipe.collapse_key is None
    assert recipe.navigation_key is None
    assert recipe.selection_key == "left"
    assert recipe.selection_taps == recipe.movement_taps == 5
    assert tuple(
        (event.key, event.direction) for event in recipe.key_events()
    ) == (
        ("shift", "down"),
        ("left", "down"),
        ("left", "up"),
        ("left", "down"),
        ("left", "up"),
        ("left", "down"),
        ("left", "up"),
        ("left", "down"),
        ("left", "up"),
        ("left", "down"),
        ("left", "up"),
        ("shift", "up"),
    )
    with pytest.raises(
        KeyboardRecipeError,
        match="keyboard_target_out_of_range",
    ):
        build_backward_selection_recipe(6, 5)


def test_provider_positions_are_preferred_and_validated() -> None:
    target = _target("|abc target", "target", caret=0)
    positions = TextUnitPositions(2, 3, 0, 0)

    recipe = build_keyboard_selection_recipe(
        target,
        512,
        provider_positions=positions,
    )

    assert recipe.movement_basis is MovementBasis.PROVIDER
    assert recipe.movement_taps == 3
    with pytest.raises(KeyboardRecipeError, match="contradictory"):
        build_keyboard_selection_recipe(
            target,
            512,
            provider_positions=TextUnitPositions(0, 1, 2, 2),
        )
    shared_boundary = _target("target", "target", caret=0)
    with pytest.raises(KeyboardRecipeError, match="contradictory"):
        build_keyboard_selection_recipe(
            shared_boundary,
            512,
            provider_positions=TextUnitPositions(1, 2, 0, 0),
        )


@pytest.mark.parametrize(
    ("text", "units"),
    [
        ("a\r\nb", 3),
        ("a\U0001f600b", 3),
        ("a\u0301b", 2),
        ("\u2764\ufe0fb", 2),
        ("\U0001f469\u200d\U0001f4bbb", 2),
    ],
)
def test_estimator_handles_required_unicode_units(text: str, units: int) -> None:
    assert estimated_caret_units(text) == units


def test_estimator_rejects_boundaries_inside_grouped_units() -> None:
    assert estimated_caret_positions("a\r\nb", (0, 2)) is None
    assert estimated_caret_positions("a\u0301b", (0, 1)) is None


def test_exact_post_observation_verifies_and_contradiction_is_typed() -> None:
    target = _target("alpha |target omega", "target", caret=6)
    selected = _platform_snapshot("alpha target omega", selection=(6, 12))
    wrong = _platform_snapshot("alpha target omega", selection=(0, 5))

    verified = assess_keyboard_observation(target, WINDOW, selected, _compare)
    mismatch = assess_keyboard_observation(target, WINDOW, wrong, _compare)

    assert verified.kind == "verified"
    assert mismatch.kind == "mismatch"


def test_caret_fresh_noop_and_post_observation_require_exact_raw_boundary() -> None:
    target = _target("alpha |target omega", "target", caret=6)
    exact = _platform_snapshot("alpha target omega", selection=(6, 6))
    wrong = _platform_snapshot("alpha target omega", selection=(5, 5))

    preparation = assess_keyboard_caret_preparation(
        target,
        "before",
        WINDOW,
        exact,
        _compare,
    )
    verified = assess_keyboard_caret_observation(
        target,
        "before",
        WINDOW,
        exact,
        _compare,
    )
    mismatch = assess_keyboard_caret_observation(
        target,
        "before",
        WINDOW,
        wrong,
        _compare,
    )

    assert preparation.kind == "already_satisfied"
    assert verified.kind == "verified"
    assert mismatch.kind == "mismatch"


def test_caret_boundary_proof_survives_adjacent_occurrence_tie() -> None:
    endpoint = _target("targettarget", "target", caret=3)
    shared_boundary = _platform_snapshot("targettarget", selection=(6, 6))

    preparation = assess_keyboard_caret_preparation(
        endpoint,
        "after",
        WINDOW,
        shared_boundary,
        _compare,
    )
    observation = assess_keyboard_caret_observation(
        endpoint,
        "after",
        WINDOW,
        shared_boundary,
        _compare,
    )

    assert preparation.kind == "already_satisfied"
    assert observation.kind == "verified"


def test_read_only_abandonment_is_bounded_and_ignores_late_publication() -> None:
    entered = threading.Event()
    release = threading.Event()
    done = threading.Event()
    cancel = threading.Event()

    def work(deadline: float) -> str:
        del deadline
        entered.set()
        assert release.wait(timeout=1)
        return "late"

    def cancel_wait(event: threading.Event, timeout: float) -> bool:
        del event, timeout
        assert entered.wait(timeout=1)
        cancel.set()
        return False

    def thread_factory(target):  # type: ignore[no-untyped-def]
        def wrapped() -> None:
            try:
                target()
            finally:
                done.set()

        return threading.Thread(target=wrapped, daemon=True)

    runner = ReadOnlySemanticRunner(
        wait_for_publication=cancel_wait,
        thread_factory=thread_factory,
    )
    outcome = runner.run_until(
        work,
        deadline_monotonic=10**9,
        cancel=cancel,
    )

    assert outcome.status == "cancelled"
    release.set()
    assert done.wait(timeout=1)
    assert runner.ignored_late_publications == 1


def _target(
    marked_text: str,
    phrase: str,
    *,
    caret: int | None = None,
    selection: tuple[int, int] | None = None,
) -> ResolvedTextTarget:
    raw = marked_text.replace("|", "")
    if caret is None and selection is None:
        marker = marked_text.index("|")
        caret = marker
    if selection is None:
        assert caret is not None
        anchor_start = anchor_end = caret
        collapsed = True
        edge = "collapsed"
    else:
        anchor_start, anchor_end = selection
        collapsed = False
        edge = "selection_start" if raw.index(phrase) < anchor_start else "selection_end"
    start = raw.index(phrase)
    end = start + len(phrase)
    positions = estimated_caret_positions(
        raw,
        (start, end, anchor_start, anchor_end),
    )
    assert positions is not None
    indexed = normalize_text_with_indices(raw)
    normalized_start = indexed.normalized_boundary(start)
    normalized_end = indexed.normalized_boundary(end)
    assert normalized_start is not None and normalized_end is not None
    return ResolvedTextTarget(
        phrase,
        "document",
        start,
        end,
        raw[:start],
        raw[end:],
        0,
        1,
        FOCUS,
        anchor_start_offset=anchor_start,
        anchor_end_offset=anchor_end,
        anchor_collapsed=collapsed,
        anchor_edge=edge,  # type: ignore[arg-type]
        source_segment="document",
        source_text_length=len(raw),
        signature=TextTargetSignature(
            raw,
            indexed.normalized,
            normalized_start,
            normalized_end,
        ),
        estimated_target_start=positions[0],
        estimated_target_end=positions[1],
        estimated_anchor_start=positions[2],
        estimated_anchor_end=positions[3],
    )


def _space_adjustment(
    left: int,
    right: int,
    *,
    selected: str = "",
) -> BoundarySpaceAdjustment:
    return BoundarySpaceAdjustment(
        left=(
            BoundarySpaceSideAdjustment(
                "left",
                "planned",
                "punctuation_join",
                adjacent_space_count=left,
                required_space_count=0,
                remove_count=left,
                guard=f"x{' ' * left}",
                provenance="test:join_left",
            )
            if left
            else BoundarySpaceSideAdjustment("left")
        ),
        right=(
            BoundarySpaceSideAdjustment(
                "right",
                "planned",
                "punctuation_join",
                adjacent_space_count=right,
                required_space_count=0,
                remove_count=right,
                guard=f"{' ' * right}x",
                provenance="test:join_right",
            )
            if right
            else BoundarySpaceSideAdjustment("right")
        ),
        replacing_selection=bool(selected),
        selection_text=selected,
        selection_text_hash=(
            None
            if not selected
            else hashlib.sha256(selected.encode()).hexdigest()
        ),
    )


def _continuity_target(marked_text: str, phrase: str) -> ResolvedTextTarget:
    target = _target(marked_text, phrase)
    assert target.signature is not None
    tail = marked_text.replace("|", "")
    lease = DictationContinuityLease(
        chain_id="dictation-context:test",
        source_utterance_id="dictated",
        retained_tail=tail,
        expected_foreground_count=1,
        expected_keyboard_count=2,
        expected_mouse_button_count=3,
    )
    return replace(
        target,
        source="dictation_continuity",
        signature=replace(
            target.signature,
            left_complete=False,
            right_complete=False,
        ),
        evidence="context_unavailable",
        overlap_status="no_overlap",
        continuity_lease=lease,
    )


def _platform_snapshot(
    text: str,
    *,
    selection: tuple[int, int],
) -> SemanticReadObservation:
    start, end = selection
    selected = text[start:end]
    snapshot = PlatformContextSnapshot(
        windows=WindowCatalog(
            active_window=WINDOW,
            windows=(WindowInfo(WINDOW, is_active=True),),
        ),
        focus=FocusContext(element_ref=FOCUS, is_password=False),
        selection=SelectionContext(
            text=selected,
            is_collapsed=start == end,
        ),
        document=DocumentContext(
            full_text=text,
            full_text_available=True,
            full_text_truncated=False,
        ),
        surrounding_text=SurroundingTextContext(
            before=text[:start],
            selected=selected,
            after=text[end:],
        ),
        foreground_consistent=True,
    )
    return SemanticReadObservation(snapshot)


def _compare(expected: WindowRef, current: WindowRef) -> WindowRefComparison:
    return WindowRefComparison(
        expected == current,
        "full" if expected == current else "none",
    )
