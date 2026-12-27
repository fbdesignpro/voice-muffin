# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import pytest

from voice_muffin.transcription.span_map import SpanEdit, SpanMap


def _equal_length() -> SpanMap:
    # "abcXXghi" from "abcdefghi" is not possible with one edit of equal length
    # unless the edit keeps its length; use a 3->3 rewrite at [3, 6).
    return SpanMap(9, 9, (SpanEdit(3, 6, 3, 6),))


def _expansion() -> SpanMap:
    # [3, 6) grew to five characters.
    return SpanMap(9, 11, (SpanEdit(3, 6, 3, 8),))


def _contraction() -> SpanMap:
    # [3, 6) shrank to one character.
    return SpanMap(9, 7, (SpanEdit(3, 6, 3, 4),))


def _deletion() -> SpanMap:
    return SpanMap(9, 6, (SpanEdit(3, 6, 3, 3),))


def _insertion() -> SpanMap:
    return SpanMap(9, 12, (SpanEdit(3, 3, 3, 6),))


def test_identity_map_moves_nothing() -> None:
    identity = SpanMap.identity(5)

    assert identity.edits == ()
    assert identity.map_range(0, 5) == (0, 5)
    assert identity.map_point(2, "left") == identity.map_point(2, "right") == 2
    assert identity.is_exact(0, 5)


def test_empty_map_accepts_only_its_single_position() -> None:
    empty = SpanMap.identity(0)

    assert empty.map_point(0) == 0
    with pytest.raises(ValueError, match="outside the mapped text"):
        empty.map_point(1)


@pytest.mark.parametrize(
    ("build", "inside_left", "inside_right", "after"),
    [
        (_equal_length, 3, 6, 6),
        (_expansion, 3, 8, 8),
        (_contraction, 3, 4, 4),
        (_deletion, 3, 3, 3),
    ],
)
def test_points_at_every_edit_boundary_use_their_affinity(
    build: object,
    inside_left: int,
    inside_right: int,
    after: int,
) -> None:
    mapped = build()  # type: ignore[operator]

    assert mapped.map_point(2, "left") == mapped.map_point(2, "right") == 2
    # Both affinities agree on an edit's own boundaries.
    assert mapped.map_point(3, "left") == mapped.map_point(3, "right") == 3
    assert mapped.map_point(6, "left") == mapped.map_point(6, "right") == after
    # Only a position strictly inside the edit is ambiguous.
    assert mapped.map_point(4, "left") == inside_left
    assert mapped.map_point(4, "right") == inside_right


def test_insertion_point_resolves_by_affinity() -> None:
    mapped = _insertion()

    assert mapped.map_point(3, "left") == 3
    assert mapped.map_point(3, "right") == 6
    assert mapped.map_range(3, 3) == (3, 6)
    # A range ending at the insertion point encloses the inserted text.
    assert mapped.map_range(0, 3) == (0, 6)
    assert mapped.map_range(0, 2) == (0, 2)
    assert mapped.map_point(4) == 7


def test_ranges_before_after_enclosing_and_overlapping_an_edit() -> None:
    mapped = _expansion()

    assert mapped.map_range(0, 3) == (0, 3)
    assert mapped.map_range(6, 9) == (8, 11)
    assert mapped.map_range(2, 7) == (2, 9)
    assert mapped.map_range(3, 6) == (3, 8)
    # A range that starts inside the edit still encloses the whole output.
    assert mapped.map_range(4, 9) == (3, 11)
    assert mapped.map_range(0, 4) == (0, 8)


def test_is_exact_distinguishes_touched_from_untouched_ranges() -> None:
    mapped = _expansion()

    assert mapped.is_exact(0, 3)
    assert mapped.is_exact(6, 9)
    assert mapped.is_exact(4, 4) is False
    assert mapped.is_exact(2, 4) is False
    assert mapped.is_exact(3, 6) is False
    assert mapped.is_exact(0, 9) is False


def test_is_exact_treats_a_touching_insertion_as_inexact() -> None:
    mapped = _insertion()

    assert mapped.is_exact(0, 3) is False
    assert mapped.is_exact(3, 9) is False
    assert mapped.is_exact(0, 2)
    assert mapped.is_exact(4, 9)


def test_join_trim_deletions_beside_a_replacement_stay_exact() -> None:
    # "a  ,  b" with a join-left/join-right punctuation replacement at [3, 4):
    # the gaps on both sides are deleted and the punctuation output is one
    # character, so only the untouched words map unchanged.
    mapped = SpanMap(
        7,
        3,
        (
            SpanEdit(1, 3, 1, 1),
            SpanEdit(3, 4, 1, 2),
            SpanEdit(4, 6, 2, 2),
        ),
    )

    assert mapped.map_range(0, 1) == (0, 1)
    assert mapped.map_range(6, 7) == (2, 3)
    assert mapped.is_exact(0, 1)
    assert mapped.is_exact(6, 7)
    assert mapped.is_exact(1, 6) is False
    assert mapped.map_range(1, 6) == (1, 2)


def test_source_range_before_and_after_an_edit_is_the_unchanged_preimage() -> None:
    mapped = _expansion()

    assert mapped.source_range(0, 3) == (0, 3)
    assert mapped.source_range(8, 11) == (6, 9)
    assert mapped.source_range(9, 10) == (7, 8)


def test_source_range_covers_the_whole_input_of_every_edit_it_touches() -> None:
    mapped = _expansion()

    assert mapped.source_range(3, 8) == (3, 6)
    # Partially overlapping an edit output still claims all of its input.
    assert mapped.source_range(4, 5) == (3, 6)
    assert mapped.source_range(0, 4) == (0, 6)
    assert mapped.source_range(7, 11) == (3, 9)
    # Enclosing the edit adds the unchanged characters on both sides.
    assert mapped.source_range(2, 9) == (2, 7)


def test_source_range_through_a_contraction() -> None:
    mapped = _contraction()

    assert mapped.source_range(3, 4) == (3, 6)
    assert mapped.source_range(2, 5) == (2, 7)
    assert mapped.source_range(4, 7) == (6, 9)
    assert mapped.source_range(0, 3) == (0, 3)


def test_source_range_of_an_insertion_is_its_input_point() -> None:
    mapped = _insertion()

    assert mapped.source_range(3, 6) == (3, 3)
    assert mapped.source_range(2, 7) == (2, 4)
    # A range that only touches the inserted text does not intersect it.
    assert mapped.source_range(0, 3) == (0, 3)
    assert mapped.source_range(6, 12) == (3, 9)


def test_source_range_counts_a_deletion_only_strictly_inside_the_range() -> None:
    mapped = _deletion()

    # "abcdefghi" -> "abcghi": the deletion sits at output position 3.
    assert mapped.source_range(0, 3) == (0, 3)
    assert mapped.source_range(3, 6) == (6, 9)
    assert mapped.source_range(2, 4) == (2, 7)


def test_source_range_excludes_the_join_trim_a_following_period_deletes() -> None:
    # "new york city period" -> "NY city.": the lexicon stage rewrote
    # "new york", and the spoken period joins left, deleting the space before
    # it exactly at the end of the later hard match "NY city".
    text = "new york city period"
    mapped = SpanMap(
        20,
        8,
        (SpanEdit(0, 8, 0, 2), SpanEdit(13, 14, 7, 7), SpanEdit(14, 20, 7, 8)),
    )

    start, end = mapped.source_range(0, 7)

    assert text[start:end] == "new york city"
    # Both preimages map forward onto "NY city", so inverting map_range's own
    # affinities could claim the deleted space; source_range never does.
    assert mapped.map_range(0, 13) == mapped.map_range(0, 14) == (0, 7)


def test_source_range_includes_a_join_trim_fused_into_the_range() -> None:
    # "alpha beta gamma" -> "Abeta gamma": a joining output fused with the
    # token after it, and a later match covers both.
    text = "alpha beta gamma"
    mapped = SpanMap(16, 11, (SpanEdit(0, 5, 0, 1), SpanEdit(5, 6, 1, 1)))

    start, end = mapped.source_range(0, 5)

    assert text[start:end] == "alpha beta"


def test_source_range_rejects_an_empty_or_outside_range() -> None:
    with pytest.raises(ValueError, match="nonempty and inside"):
        _expansion().source_range(3, 3)
    with pytest.raises(ValueError, match="nonempty and inside"):
        _expansion().source_range(0, 12)


def test_composition_equals_mapping_in_sequence() -> None:
    first = SpanMap(11, 7, (SpanEdit(0, 6, 0, 4), SpanEdit(8, 11, 6, 7)))
    second = SpanMap(7, 10, (SpanEdit(4, 6, 4, 9),))

    composed = first.then(second)

    for index in range(first.input_length + 1):
        for affinity in ("left", "right"):
            assert composed.map_point(index, affinity) == second.map_point(  # type: ignore[arg-type]
                first.map_point(index, affinity),  # type: ignore[arg-type]
                affinity,  # type: ignore[arg-type]
            )
    assert composed.input_length == 11
    assert composed.output_length == 10


def test_composition_merges_a_later_edit_that_consumes_an_earlier_one() -> None:
    # "twenty five d" -> "25 d" -> "25D": the hard replacement swallows the
    # number output, so the composed map has one enclosing edit.
    first = SpanMap(13, 4, (SpanEdit(0, 11, 0, 2),))
    second = SpanMap(4, 3, (SpanEdit(0, 4, 0, 3),))

    composed = first.then(second)

    assert composed.edits == (SpanEdit(0, 13, 0, 3),)
    assert composed.map_range(0, 13) == (0, 3)


def test_composition_with_identity_maps_is_unchanged() -> None:
    mapped = _contraction()

    assert mapped.then(SpanMap.identity(7)) == mapped
    assert SpanMap.identity(9).then(mapped) == mapped


def test_shifted_prepends_unchanged_text_to_both_sides() -> None:
    shifted = _expansion().shifted(4)

    assert shifted.input_length == 13
    assert shifted.output_length == 15
    assert shifted.edits == (SpanEdit(7, 10, 7, 12),)
    assert shifted.map_range(0, 4) == (0, 4)
    assert shifted.map_range(7, 10) == (7, 12)
    assert _expansion().shifted(0) == _expansion()


@pytest.mark.parametrize(
    ("edits", "message"),
    [
        ((SpanEdit(3, 6, 3, 6), SpanEdit(5, 8, 5, 8)), "ordered and disjoint"),
        ((SpanEdit(5, 8, 5, 8), SpanEdit(0, 3, 0, 3)), "ordered and disjoint"),
        ((SpanEdit(3, 12, 3, 12),), "exceeds the input length"),
        ((SpanEdit(3, 6, 4, 7),), "output start is inconsistent"),
    ],
)
def test_invalid_edit_lists_are_rejected(
    edits: tuple[SpanEdit, ...],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        SpanMap(9, 9, edits)


def test_output_length_must_match_the_edits() -> None:
    with pytest.raises(ValueError, match="output length is inconsistent"):
        SpanMap(9, 9, (SpanEdit(3, 6, 3, 8),))


def test_edits_must_describe_a_change() -> None:
    with pytest.raises(ValueError, match="must describe a change"):
        SpanEdit(3, 3, 3, 3)
    with pytest.raises(ValueError, match="must not decrease"):
        SpanEdit(6, 3, 6, 3)
    with pytest.raises(ValueError, match="non-negative integer"):
        SpanEdit(-1, 3, 0, 3)


def test_composition_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="matching lengths"):
        _expansion().then(SpanMap.identity(9))
