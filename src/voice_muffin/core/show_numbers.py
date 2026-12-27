# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from itertools import count, islice


def is_show_target_number(number: int) -> bool:
    """Keep positive labels that never need a spoken zero or 'oh'."""

    return (
        isinstance(number, int)
        and not isinstance(number, bool)
        and number > 0
        and "0" not in str(number)
    )


def show_target_numbers(target_count: int) -> tuple[int, ...]:
    """Assign a stable prefix of zero-free labels without dropping targets."""

    if not isinstance(target_count, int) or isinstance(target_count, bool):
        raise TypeError("Show target count must be an integer")
    if target_count < 0:
        raise ValueError("Show target count must be non-negative")
    # Skip confusing spoken 'oh' labels, not controls; the last label can exceed
    # the target count, and progressive captures must retain the same prefix.
    return tuple(islice(filter(is_show_target_number, count(1)), target_count))
