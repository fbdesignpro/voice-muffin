# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType

from voice_muffin.commands.model import ConditionKey, ContextCondition
from voice_muffin.context.model import ContextSnapshot, WindowInfo

ConditionEvaluator = Callable[[WindowInfo, str], bool]


def _matches_app(window: WindowInfo, expected: str) -> bool:
    return window.app_name.casefold() == expected.casefold()


def _matches_window_title(window: WindowInfo, expected: str) -> bool:
    return expected.casefold() in window.title.casefold()


_EVALUATORS: Mapping[ConditionKey, ConditionEvaluator] = MappingProxyType(
    {
        "app": _matches_app,
        "window_title": _matches_window_title,
    }
)


def registered_condition_keys() -> frozenset[str]:
    """Return the condition keys accepted by command-pack loading."""

    return frozenset(_EVALUATORS)


def evaluate_conditions(
    conditions: Sequence[ContextCondition],
    snapshot: ContextSnapshot | None,
) -> bool:
    """Evaluate all conditions against the snapshot's canonical active window."""

    if not conditions:
        return True
    if snapshot is None:
        return False

    active_window = snapshot.windows.active_info()
    if active_window is None:
        return False

    for condition in conditions:
        evaluator = _EVALUATORS.get(condition.key)
        if evaluator is None or not evaluator(active_window, condition.value):
            return False
    return True


__all__ = ["ConditionEvaluator", "evaluate_conditions", "registered_condition_keys"]
