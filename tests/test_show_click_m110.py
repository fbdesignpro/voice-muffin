# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import pytest

from voice_muffin.commands.model import (
    ActionPlan,
    ActionPreconditions,
    Chord,
    OpKeyTap,
    OpMouseClickAt,
)
from voice_muffin.commands.plan_validation import (
    INVALID_SEMANTIC_PLAN,
    validate_action_plan,
)
from voice_muffin.context.model import WindowRef
from voice_muffin.platform.dryrun import DryRunBackend, format_op
from voice_muffin.platform.effects import (
    _requires_active_window_preflight,
    platform_effect_count,
)
from voice_muffin.platform.windows.keyboard import normalize_virtual_screen_point


def _plan(
    *ops: OpMouseClickAt | OpKeyTap,
    preconditions: ActionPreconditions = ActionPreconditions(),
) -> ActionPlan:
    return ActionPlan(
        plan_id="show-click",
        ops=ops,
        source_utterance_id="utterance",
        risk="low",
        preconditions=preconditions,
    )


def test_coordinate_click_is_standalone_without_active_window_preflight() -> None:
    click = OpMouseClickAt(-250, 900)
    valid = _plan(click)

    assert validate_action_plan(valid) is None
    assert platform_effect_count(valid.ops) == 1
    assert not _requires_active_window_preflight(click)
    assert (
        validate_action_plan(_plan(click, OpKeyTap(Chord("a"))))
        == INVALID_SEMANTIC_PLAN
    )
    assert (
        validate_action_plan(
            _plan(
                click,
                preconditions=ActionPreconditions(
                    expected_active_window=WindowRef("windows", "1:2:3")
                ),
            )
        )
        == INVALID_SEMANTIC_PLAN
    )


def test_dry_run_records_exact_coordinate_click() -> None:
    click = OpMouseClickAt(-250, 900)
    backend = DryRunBackend()

    result = backend.execute(_plan(click))

    assert result.status == "success"
    assert (result.executed_ops, result.total_ops) == (1, 1)
    assert backend.ops == [click]
    assert "x=-250; y=900; button=left" in result.details
    assert format_op(click) == "mouse_click_at(x=-250, y=900, button=left)"


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        ((-1920, -1080), (0, 0)),
        ((1919, 1079), (65535, 65535)),
        ((-1921, -1081), (0, 0)),
        ((1920, 1080), (65535, 65535)),
        ((0, 0), (32776, 32783)),
    ],
)
def test_virtual_screen_normalization_edges_clamping_and_negative_origins(
    point: tuple[int, int],
    expected: tuple[int, int],
) -> None:
    assert normalize_virtual_screen_point(
        *point,
        left=-1920,
        top=-1080,
        width=3840,
        height=2160,
    ) == expected


def test_virtual_screen_normalization_supports_one_pixel_dimensions() -> None:
    assert normalize_virtual_screen_point(
        500,
        -20,
        left=500,
        top=-20,
        width=1,
        height=1,
    ) == (0, 0)


@pytest.mark.parametrize(("width", "height"), [(0, 1), (1, 0), (-1, 1)])
def test_virtual_screen_normalization_rejects_invalid_dimensions(
    width: int,
    height: int,
) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        normalize_virtual_screen_point(
            0,
            0,
            left=0,
            top=0,
            width=width,
            height=height,
        )
