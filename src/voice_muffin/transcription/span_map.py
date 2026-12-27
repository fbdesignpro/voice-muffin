# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

SpanAffinity: TypeAlias = Literal["left", "right"]


@dataclass(frozen=True)
class SpanEdit:
    """One rewritten stretch: input ``[input_start, input_end)`` became output."""

    input_start: int
    input_end: int
    output_start: int
    output_end: int

    def __post_init__(self) -> None:
        for name in ("input_start", "input_end", "output_start", "output_end"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"span edit {name} must be a non-negative integer")
        if self.input_end < self.input_start or self.output_end < self.output_start:
            raise ValueError("span edit bounds must not decrease")
        if (
            self.input_end == self.input_start
            and self.output_end == self.output_start
        ):
            raise ValueError("span edit must describe a change")

    @property
    def input_is_empty(self) -> bool:
        return self.input_end == self.input_start

    @property
    def output_is_empty(self) -> bool:
        return self.output_end == self.output_start


@dataclass(frozen=True)
class SpanMap:
    """Exact positions across one rewriting stage.

    A stage is described by the stretches it rewrote; everything between them
    is carried through unchanged, so a position outside every edit moves only
    by the accumulated length difference before it.
    """

    input_length: int
    output_length: int
    edits: tuple[SpanEdit, ...] = ()

    def __post_init__(self) -> None:
        for name in ("input_length", "output_length"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"span map {name} must be a non-negative integer")
        if not isinstance(self.edits, tuple) or not all(
            isinstance(value, SpanEdit) for value in self.edits
        ):
            raise TypeError("span map edits must be an immutable SpanEdit tuple")
        delta = 0
        previous_input_end = 0
        for edit in self.edits:
            if edit.input_start < previous_input_end:
                raise ValueError("span map edits must be ordered and disjoint")
            if edit.input_end > self.input_length:
                raise ValueError("span map edit exceeds the input length")
            # Unchanged text between edits keeps its length, so an edit's output
            # start is fully determined by the edits before it. Checking it here
            # rejects an inconsistent edit list instead of mapping silently wrong.
            if edit.output_start != edit.input_start + delta:
                raise ValueError("span map edit output start is inconsistent")
            delta = edit.output_end - edit.input_end
            previous_input_end = edit.input_end
        if self.output_length != self.input_length + delta:
            raise ValueError("span map output length is inconsistent with its edits")

    @classmethod
    def identity(cls, length: int) -> SpanMap:
        return cls(length, length, ())

    def map_point(self, index: int, affinity: SpanAffinity = "left") -> int:
        """Map one input position; affinity only matters inside an edit."""

        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError("span map index must be an integer")
        if not 0 <= index <= self.input_length:
            raise ValueError("span map index is outside the mapped text")
        if affinity not in {"left", "right"}:
            raise ValueError(f"unsupported span map affinity: {affinity!r}")
        delta = 0
        for edit in self.edits:
            if index < edit.input_start:
                break
            if index > edit.input_end:
                delta = edit.output_end - edit.input_end
                continue
            if not edit.input_is_empty:
                if index == edit.input_start:
                    return edit.output_start
                if index == edit.input_end:
                    return edit.output_end
            return edit.output_start if affinity == "left" else edit.output_end
        return index + delta

    def map_range(self, start: int, end: int) -> tuple[int, int]:
        """Map a half-open range so that it encloses every edit it touches."""

        if not isinstance(start, int) or not isinstance(end, int):
            raise TypeError("span map range bounds must be integers")
        if end < start:
            raise ValueError("span map range bounds must not decrease")
        return self.map_point(start, "left"), self.map_point(end, "right")

    def is_exact(self, start: int, end: int) -> bool:
        """Return whether the mapped range selects the same characters."""

        if not isinstance(start, int) or not isinstance(end, int):
            raise TypeError("span map range bounds must be integers")
        if end < start:
            raise ValueError("span map range bounds must not decrease")
        if start < 0 or end > self.input_length:
            raise ValueError("span map range is outside the mapped text")
        return not any(self._touches(edit, start, end) for edit in self.edits)

    def source_range(self, start: int, end: int) -> tuple[int, int]:
        """Return the input a nonempty output range was produced from.

        The smallest input interval covering every unchanged character inside
        the range and the whole input of every edit whose nonempty output
        intersects it. A deletion (a join trim) counts only strictly inside the
        range: a spoken ``period`` joins left, so the space it deletes lies
        exactly at the end of a match before it and must not be claimed by it.
        Inverting ``map_range``'s own start-left/end-right rule would claim it.
        """

        if not isinstance(start, int) or not isinstance(end, int):
            raise TypeError("span map range bounds must be integers")
        if not 0 <= start < end <= self.output_length:
            raise ValueError("span map source range must be nonempty and inside the output")
        covered: list[tuple[int, int]] = []

        def cover_unchanged(input_start: int, output_start: int, output_end: int) -> None:
            low, high = max(start, output_start), min(end, output_end)
            if low < high:
                covered.append(
                    (input_start + low - output_start, input_start + high - output_start)
                )

        input_cursor = output_cursor = 0
        for edit in self.edits:
            cover_unchanged(input_cursor, output_cursor, edit.output_start)
            if edit.output_is_empty:
                if start < edit.output_start < end:
                    covered.append((edit.input_start, edit.input_end))
            elif edit.output_start < end and start < edit.output_end:
                covered.append((edit.input_start, edit.input_end))
            input_cursor, output_cursor = edit.input_end, edit.output_end
        cover_unchanged(input_cursor, output_cursor, self.output_length)
        # Every output character is unchanged or inside a nonempty edit output,
        # so a nonempty range always covers something.
        return min(value[0] for value in covered), max(value[1] for value in covered)

    def shifted(self, offset: int) -> SpanMap:
        """Return the same map with unchanged text prepended to both sides."""

        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ValueError("span map shift must be a non-negative integer")
        if not offset:
            return self
        return SpanMap(
            self.input_length + offset,
            self.output_length + offset,
            tuple(
                SpanEdit(
                    edit.input_start + offset,
                    edit.input_end + offset,
                    edit.output_start + offset,
                    edit.output_end + offset,
                )
                for edit in self.edits
            ),
        )

    def then(self, other: SpanMap) -> SpanMap:
        """Compose two consecutive stages into one input-to-final map."""

        if not isinstance(other, SpanMap):
            raise TypeError("span map composition requires a SpanMap")
        if self.output_length != other.input_length:
            raise ValueError("span map composition requires matching lengths")
        intervals = [(edit.input_start, edit.input_end) for edit in self.edits]
        # A later stage's edit is expressed in this stage's output coordinates;
        # pull it back so both stages' changed regions share one coordinate space.
        intervals.extend(
            (
                self._inverse_point(edit.input_start, "left"),
                self._inverse_point(edit.input_end, "right"),
            )
            for edit in other.edits
        )
        composed: list[SpanEdit] = []
        for start, end in _merge_intervals(intervals):
            output_start = other.map_point(self.map_point(start, "left"), "left")
            output_end = other.map_point(self.map_point(end, "right"), "right")
            if start == end and output_start == output_end:
                continue
            composed.append(SpanEdit(start, end, output_start, output_end))
        return SpanMap(self.input_length, other.output_length, tuple(composed))

    def _inverse_point(self, index: int, affinity: SpanAffinity) -> int:
        delta = 0
        for edit in self.edits:
            if index < edit.output_start:
                break
            if index > edit.output_end:
                delta = edit.input_end - edit.output_end
                continue
            if not edit.output_is_empty:
                if index == edit.output_start:
                    return edit.input_start
                if index == edit.output_end:
                    return edit.input_end
            return edit.input_start if affinity == "left" else edit.input_end
        return index + delta

    @staticmethod
    def _touches(edit: SpanEdit, start: int, end: int) -> bool:
        if edit.input_is_empty:
            # Inserted text lands beside the range's own bounds, so a touching
            # insertion is enclosed by the mapped range rather than excluded.
            return start <= edit.input_start <= end
        return edit.input_start < end and start < edit.input_end


def _merge_intervals(
    intervals: list[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(intervals):
        if not merged:
            merged.append((start, end))
            continue
        previous_start, previous_end = merged[-1]
        # Adjacent nonempty regions stay separate so a range starting exactly
        # between them is still reported exact; an empty region beside another
        # is ambiguous and merges.
        adjacent_empty = start == previous_end and (
            start == end or previous_start == previous_end
        )
        if start < previous_end or adjacent_empty:
            merged[-1] = (previous_start, max(previous_end, end))
            continue
        merged.append((start, end))
    return tuple(merged)


__all__ = [
    "SpanAffinity",
    "SpanEdit",
    "SpanMap",
]
