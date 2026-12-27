# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from dataclasses import replace

import pytest

from voice_muffin.commands.model import (
    DICTATION_CONTINUITY_TAIL_MAX_CHARS,
    DictationContinuityLease,
    ResolvedTextTarget,
)
from voice_muffin.commands.slots import (
    SlotResolutionFailure,
    TextSlotResolver,
    adjudicate_text_target_evidence,
    enumerate_normalized_occurrences,
    normalize_text_with_indices,
    resolve_continuity_text_target,
)
from voice_muffin.context.model import (
    ContextQuality,
    ContextSnapshot,
    DocumentContext,
    ElementRef,
    FocusContext,
    SelectionContext,
    SurroundingTextContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)

ACTIVE_REF = WindowRef("test", "active")
FOCUS_REF = ElementRef("test", "editor")


def test_indexed_normalization_maps_whitespace_and_casefold_expansion_to_raw() -> None:
    indexed = normalize_text_with_indices("A\t \nStraße")

    assert indexed.normalized == "a strasse"
    occurrences = enumerate_normalized_occurrences(indexed, "strasse")
    assert [(value.raw_start, value.raw_end) for value in occurrences] == [(4, 10)]
    assert indexed.raw_span(2, 9) == (4, 10)
    assert indexed.normalized_boundary(4) == 2
    assert indexed.raw_boundary(2) == 4
    assert indexed.raw_boundaries[7] is None
    assert indexed.normalized_boundary(2) is None

    expansion = normalize_text_with_indices("\N{LATIN SMALL LETTER SHARP S}")
    assert enumerate_normalized_occurrences(expansion, "s") == ()
    assert [
        (value.raw_start, value.raw_end)
        for value in enumerate_normalized_occurrences(expansion, "ss")
    ] == [(0, 1)]


def test_indexed_scan_enumerates_overlapping_occurrences() -> None:
    indexed = normalize_text_with_indices("aaaa")

    assert [
        (value.normalized_start, value.normalized_end, value.raw_start, value.raw_end)
        for value in enumerate_normalized_occurrences(indexed, "aa")
    ] == [
        (0, 2, 0, 2),
        (1, 3, 1, 3),
        (2, 4, 2, 4),
    ]


def test_complete_document_uses_unique_anchor_and_forward_equal_distance_tie() -> None:
    snapshot = _snapshot(
        document="hitabcdhit",
        selection=SelectionContext(text="", is_collapsed=True),
        surrounding=SurroundingTextContext(before="hitab", after="cdhit"),
    )

    target = _resolve("hit", snapshot)

    assert target.source == "document"
    assert (target.start_offset, target.end_offset, target.text) == (7, 10, "hit")
    assert (target.anchor_start_offset, target.anchor_end_offset) == (5, 5)
    assert target.anchor_collapsed
    assert target.anchor_edge == "collapsed"
    assert (target.direction, target.boundary_distance) == ("forward", 2)
    assert (target.occurrence_index, target.total_occurrences) == (1, 2)
    assert target.focus_ref == FOCUS_REF
    assert target.match_strategy == "exact_normalized"
    assert target.source_segment == "document"
    assert not target.gap_before and not target.gap_after


def test_nearest_backward_and_overlap_are_selected_in_complete_document() -> None:
    backward = _resolve(
        "one",
        _snapshot(
            document="one two three one",
            selection=SelectionContext(text="", is_collapsed=True),
            surrounding=SurroundingTextContext(
                before="one two three one",
                after="",
            ),
        ),
    )
    overlap = _resolve(
        "target",
        _snapshot(
            document="alpha target omega",
            selection=SelectionContext(text="target", is_collapsed=False),
            surrounding=SurroundingTextContext(
                before="alpha ",
                selected="target",
                after=" omega",
            ),
        ),
    )

    assert (backward.start_offset, backward.direction, backward.boundary_distance) == (
        14,
        "backward",
        0,
    )
    assert (overlap.direction, overlap.boundary_distance) == ("overlap", 0)
    assert overlap.anchor_edge == "selection_end"
    assert not overlap.anchor_collapsed


def test_equal_distance_and_direction_uses_stable_raw_offset() -> None:
    target = _resolve(
        "aa",
        _snapshot(
            selection=SelectionContext(text="a", is_collapsed=False),
            surrounding=SurroundingTextContext(before="a", selected="a", after="a"),
        ),
    )

    assert (target.start_offset, target.end_offset) == (0, 2)
    assert (target.direction, target.boundary_distance) == ("overlap", 0)
    assert (target.occurrence_index, target.total_occurrences) == (0, 2)


def test_ambiguous_document_anchor_falls_back_to_contiguous_surrounding() -> None:
    snapshot = _snapshot(
        document="foo X bar / foo X bar",
        selection=SelectionContext(text="X", is_collapsed=False),
        surrounding=SurroundingTextContext(
            before="foo ",
            selected="X",
            after=" bar",
        ),
    )

    target = _resolve("bar", snapshot)

    assert target.source == "surrounding"
    assert target.source_segment == "contiguous"
    assert target.text == "bar"
    assert target.direction == "forward"
    assert (target.anchor_start_offset, target.anchor_end_offset) == (4, 5)


def test_collapsed_and_complete_selection_segments_allow_contiguous_crossing() -> None:
    collapsed = _resolve(
        "target",
        _snapshot(
            selection=SelectionContext(text="", is_collapsed=True),
            surrounding=SurroundingTextContext(before="tar", after="get"),
        ),
    )
    selected = _resolve(
        "target",
        _snapshot(
            selection=SelectionContext(text="rg", is_collapsed=False),
            surrounding=SurroundingTextContext(
                before="ta",
                selected="rg",
                after="et",
            ),
        ),
    )

    assert collapsed.source == selected.source == "surrounding"
    assert collapsed.text == selected.text == "target"
    assert collapsed.direction == selected.direction == "overlap"


@pytest.mark.parametrize(
    "quality",
    [
        ContextQuality(approximate_fields=("selection.text",)),
        ContextQuality(approximate_fields=("selection.is_collapsed",)),
        ContextQuality(unavailable_fields=("surrounding_text.selected",)),
        ContextQuality(unavailable_fields=("selection",)),
        ContextQuality(approximate_fields=("selection.ranges",)),
    ],
)
def test_unknown_selected_text_is_a_gap_that_no_match_crosses(
    quality: ContextQuality,
) -> None:
    snapshot = _snapshot(
        selection=SelectionContext(
            text="get",
            is_collapsed=False,
            text_truncated=quality == ContextQuality(approximate_fields=("selection.text",)),
        ),
        surrounding=SurroundingTextContext(
            before="alpha tar",
            selected="get",
            after=" phrase omega",
        ),
        quality=quality,
    )

    failure = TextSlotResolver().resolve(("target", "phrase"), snapshot)
    before = _resolve("alpha", snapshot)
    after = _resolve("phrase", snapshot)

    assert failure == SlotResolutionFailure(
        "text_not_found",
        "text was not found in captured context",
    )
    assert (before.source_segment, before.gap_after, before.direction) == (
        "before",
        True,
        "backward",
    )
    assert (after.source_segment, after.gap_before, after.direction) == (
        "after",
        True,
        "forward",
    )


def test_truncated_side_remains_searchable_but_uncaptured_text_is_not() -> None:
    snapshot = _snapshot(
        selection=SelectionContext(text="", is_collapsed=True),
        surrounding=SurroundingTextContext(
            before="visible target",
            after=" tail",
            before_truncated=True,
        ),
        quality=ContextQuality(approximate_fields=("surrounding_text.before",)),
    )

    assert _resolve("visible target", snapshot).text == "visible target"
    assert isinstance(
        TextSlotResolver().resolve(("uncaptured",), snapshot),
        SlotResolutionFailure,
    )


def test_context_slices_and_signature_boundaries_preserve_raw_target() -> None:
    snapshot = _snapshot(
        selection=SelectionContext(text="", is_collapsed=True),
        surrounding=SurroundingTextContext(
            before="012345 Straße  ",
            after="FOO abcdef",
        ),
    )

    target = _resolve("strasse foo", snapshot, context_chars=4)

    assert target.text == "Straße  FOO"
    assert target.context_before == "345 "
    assert target.context_after == " abc"
    assert target.signature is not None
    signature = target.signature
    assert signature.raw_text == "345 Straße  FOO abc"
    assert signature.normalized_text[
        signature.normalized_target_start : signature.normalized_target_end
    ] == "strasse foo"


@pytest.mark.parametrize(
    "phrase",
    [
        "target!",
        "targit",
        "tahrget",
        "desired concept",
    ],
)
def test_punctuation_fuzzy_phonetic_and_semantic_near_matches_do_not_resolve(
    phrase: str,
) -> None:
    snapshot = _snapshot(
        selection=SelectionContext(text="", is_collapsed=True),
        surrounding=SurroundingTextContext(before="the target", after=" value"),
    )

    assert isinstance(TextSlotResolver().resolve((phrase,), snapshot), SlotResolutionFailure)


def test_no_active_window_or_no_text_anchor_returns_context_unavailable() -> None:
    no_window = replace(
        _snapshot(
            selection=SelectionContext(text="", is_collapsed=True),
            surrounding=SurroundingTextContext(before="target"),
        ),
        windows=WindowCatalog(),
    )
    no_anchor = _snapshot(document="target")

    no_window_result = TextSlotResolver().resolve(("target",), no_window)
    no_anchor_result = TextSlotResolver().resolve(("target",), no_anchor)
    assert isinstance(no_window_result, SlotResolutionFailure)
    assert isinstance(no_anchor_result, SlotResolutionFailure)
    assert no_window_result.reason == "context_unavailable"
    assert no_anchor_result.reason == "context_unavailable"


def test_continuity_evidence_distinguishes_complete_incomplete_and_unavailable() -> None:
    complete_document = _snapshot(
        document="complete document without it",
        selection=SelectionContext(text="", is_collapsed=True),
        surrounding=SurroundingTextContext(
            before="without it",
            before_edge="contiguous",
        ),
    )
    complete_left = _snapshot(
        selection=SelectionContext(text="", is_collapsed=True),
        surrounding=SurroundingTextContext(
            before="complete left context",
            before_edge="document_edge",
        ),
    )
    incomplete_left = _snapshot(
        selection=SelectionContext(text="", is_collapsed=True),
        surrounding=SurroundingTextContext(
            before="adjacent suffix",
            before_truncated=True,
            before_edge="contiguous",
        ),
    )
    unavailable = _snapshot(selection=SelectionContext(text="", is_collapsed=True))

    results = []
    for snapshot, continuity_tail in zip(
        (
            complete_document,
            complete_left,
            incomplete_left,
            unavailable,
        ),
        (
            None,
            None,
            "retained target adjacent suffix",
            "retained target",
        ),
        strict=True,
    ):
        captured = TextSlotResolver().resolve(("target",), snapshot)
        assert isinstance(captured, SlotResolutionFailure)
        results.append(
            adjudicate_text_target_evidence(
                ("target",),
                snapshot,
                captured,
                continuity_tail=continuity_tail,
            )
        )

    assert [result.evidence for result in results] == [
        "definitive_miss",
        "definitive_miss",
        "incomplete_left_miss",
        "context_unavailable",
    ]
    assert results[2].overlap_status == "match"


def test_exact_caret_adjacent_utf16_overlap_detects_contradiction() -> None:
    snapshot = _snapshot(
        selection=SelectionContext(text="", is_collapsed=True),
        surrounding=SurroundingTextContext(
            before="\N{GRINNING FACE} changed",
            before_truncated=True,
            before_edge="contiguous",
        ),
    )
    captured = TextSlotResolver().resolve(("target",), snapshot)
    assert isinstance(captured, SlotResolutionFailure)

    adjudication = adjudicate_text_target_evidence(
        ("target",),
        snapshot,
        captured,
        continuity_tail="\N{GRINNING FACE} retained target",
    )

    assert adjudication.evidence == "contradiction"
    assert adjudication.overlap_status == "contradiction"


def test_continuity_target_uses_nearest_tail_occurrence_and_clipped_signature() -> None:
    tail = "target first then target"
    snapshot = _snapshot(selection=SelectionContext(text="", is_collapsed=True))
    captured = TextSlotResolver().resolve(("target",), snapshot)
    assert isinstance(captured, SlotResolutionFailure)
    adjudication = adjudicate_text_target_evidence(
        ("target",),
        snapshot,
        captured,
        continuity_tail=tail,
    )
    lease = _lease(tail)

    target = resolve_continuity_text_target(
        ("target",),
        snapshot,
        lease,
        adjudication,
        target_context_chars=5,
    )

    assert isinstance(target, ResolvedTextTarget)
    assert target.source == "dictation_continuity"
    assert target.continuity_lease is lease
    assert (target.occurrence_index, target.total_occurrences) == (1, 2)
    assert target.start_offset == tail.rindex("target")
    assert target.anchor_start_offset == target.anchor_end_offset == len(tail)
    assert target.signature is not None
    assert not target.signature.left_complete
    assert not target.signature.right_complete


def test_continuity_lease_tail_is_bounded() -> None:
    with pytest.raises(ValueError, match="reviewed bound"):
        _lease("x" * (DICTATION_CONTINUITY_TAIL_MAX_CHARS + 1))

    ordinary = _resolve(
        "target",
        _snapshot(
            selection=SelectionContext(text="", is_collapsed=True),
            surrounding=SurroundingTextContext(before="target"),
        ),
    )
    with pytest.raises(ValueError, match="exactly one continuity lease"):
        replace(ordinary, source="dictation_continuity")
    with pytest.raises(ValueError, match="exactly one continuity lease"):
        replace(ordinary, continuity_lease=_lease("target"))


def _resolve(
    phrase: str,
    snapshot: ContextSnapshot,
    *,
    context_chars: int = 32,
) -> ResolvedTextTarget:
    result = TextSlotResolver(context_chars).resolve((phrase,), snapshot)
    assert isinstance(result, ResolvedTextTarget), result
    return result


def _snapshot(
    *,
    document: str | None = None,
    selection: SelectionContext | None = None,
    surrounding: SurroundingTextContext | None = None,
    quality: ContextQuality = ContextQuality(),
) -> ContextSnapshot:
    info = WindowInfo(
        ACTIVE_REF,
        title="Editor",
        app_name="Code",
        is_active=True,
        is_visible=True,
    )
    return ContextSnapshot(
        snapshot_id="endpoint",
        environment_generation=7,
        windows=WindowCatalog(active_window=ACTIVE_REF, windows=(info,)),
        focus=FocusContext(element_ref=FOCUS_REF, is_editable=True),
        selection=selection,
        surrounding_text=surrounding,
        document=(
            None
            if document is None
            else DocumentContext(
                full_text=document,
                full_text_available=True,
                full_text_truncated=False,
            )
        ),
        quality=quality,
    )


def _lease(tail: str) -> DictationContinuityLease:
    return DictationContinuityLease(
        chain_id="dictation-context:test",
        source_utterance_id="dictated",
        retained_tail=tail,
        expected_foreground_count=1,
        expected_keyboard_count=2,
        expected_mouse_button_count=3,
    )
