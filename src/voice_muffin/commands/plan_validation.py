# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from voice_muffin.commands.model import (
    ActionPlan,
    ActionPreconditions,
    GuardedTextIntent,
    OpActivateWindow,
    OpMouseClickAt,
    OpMouseMoveAt,
    OpMoveCaretToText,
    OpRememberApplication,
    OpSelectText,
    OpSetGridMode,
    OpSetShowMode,
    OpSetWindowState,
    OpText,
)

INVALID_SEMANTIC_PLAN = "invalid_semantic_plan"
GUARDED_TEXT_SERVICE_REQUIRED = "guarded_text_service_required"
_LAST_DICTATION_VERBS = frozenset(
    {
        "select",
        "correct",
        "correction",
        "cap",
        "upper",
        "lower",
        "quote",
        "snake",
        "kebab",
        "camel",
        "pascal",
        "title",
        "delete",
    }
)


def validate_action_plan(plan: ActionPlan) -> str | None:
    """Return a stable failure code when a semantic plan is malformed."""

    coordinate_clicks = tuple(op for op in plan.ops if isinstance(op, OpMouseClickAt | OpMouseMoveAt))
    if coordinate_clicks:
        # A spoken Show number directly authorizes its captured coordinate, which
        # may belong to an exposed background window; no active-window guard applies.
        if (
            len(coordinate_clicks) != 1
            or len(plan.ops) != 1
            or plan.preconditions != ActionPreconditions()
            or plan.guarded_text_intent is not None
            or plan.last_dictation_verb is not None
        ):
            return INVALID_SEMANTIC_PLAN
        return None

    show_ops = tuple(op for op in plan.ops if isinstance(op, OpSetShowMode | OpSetGridMode | OpRememberApplication))
    if show_ops:
        if (
            len(show_ops) != 1
            or len(plan.ops) != 1
            or plan.preconditions != ActionPreconditions()
            or plan.guarded_text_intent is not None
            or plan.last_dictation_verb is not None
        ):
            return INVALID_SEMANTIC_PLAN
        return None

    if plan.last_dictation_verb is not None:
        expected = plan.preconditions.expected_active_window
        if (
            plan.last_dictation_verb not in _LAST_DICTATION_VERBS
            or plan.ops
            or plan.guarded_text_intent is not None
            or (plan.last_dictation_verb == "correction") != (
                plan.correction_replacement is not None
            )
            or plan.preconditions
            != ActionPreconditions(expected_active_window=expected)
        ):
            return INVALID_SEMANTIC_PLAN
        return None

    intent = plan.guarded_text_intent
    if plan.correction_replacement is not None:
        return INVALID_SEMANTIC_PLAN
    if intent is not None:
        if not isinstance(intent, GuardedTextIntent):
            return INVALID_SEMANTIC_PLAN
        if (
            len(plan.ops) != 1
            or not isinstance(plan.ops[0], OpText)
            or plan.source_utterance_id != intent.identity.utterance_id
            or plan.endpoint_context_id != intent.endpoint_capture_id
            or plan.endpoint_generation != intent.identity.endpoint_generation
        ):
            return INVALID_SEMANTIC_PLAN
        expected = plan.preconditions.expected_active_window
        if plan.preconditions != ActionPreconditions(expected_active_window=expected):
            return INVALID_SEMANTIC_PLAN
        return None

    semantic_ops = tuple(
        op
        for op in plan.ops
        if isinstance(
            op,
            OpActivateWindow | OpSetWindowState | OpSelectText | OpMoveCaretToText,
        )
    )
    if not semantic_ops:
        return None
    if len(semantic_ops) != 1 or len(plan.ops) != 1:
        return INVALID_SEMANTIC_PLAN

    semantic_op = semantic_ops[0]
    if isinstance(semantic_op, OpActivateWindow):
        if plan.preconditions != ActionPreconditions():
            return INVALID_SEMANTIC_PLAN
        return None

    expected = plan.preconditions.expected_active_window
    if isinstance(semantic_op, OpSetWindowState) and semantic_op.state not in {
        "maximize",
        "minimize",
        "restore",
    }:
        return INVALID_SEMANTIC_PLAN
    if isinstance(semantic_op, OpMoveCaretToText) and semantic_op.edge not in {
        "before",
        "after",
    }:
        return INVALID_SEMANTIC_PLAN
    if expected is None:
        return INVALID_SEMANTIC_PLAN
    if plan.preconditions != ActionPreconditions(expected_active_window=expected):
        return INVALID_SEMANTIC_PLAN
    return None


def contains_semantic_op(plan: ActionPlan) -> bool:
    return plan.last_dictation_verb is not None or any(
        isinstance(
            op,
            OpActivateWindow | OpSetWindowState | OpSelectText | OpMoveCaretToText,
        )
        for op in plan.ops
    )


__all__ = [
    "GUARDED_TEXT_SERVICE_REQUIRED",
    "INVALID_SEMANTIC_PLAN",
    "contains_semantic_op",
    "validate_action_plan",
]
