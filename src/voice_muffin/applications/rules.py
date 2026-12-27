# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Context rules compiled from application entries.

Each behavior has one detector in `context.app_rules`; data decides for which
windows it runs. A hint is stamped with the entry it is credited to, so the
user's note for that application can be shown beside a warning.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

from voice_muffin.context.app_rules import (
    DOCS_DEGRADED_RULE_ID,
    GRID_CELL_ENTRY_RULE_ID,
    AppContextRule,
    ContextAdjudication,
    detect_google_docs_accessibility,
    detect_grid_cell_entry,
)
from voice_muffin.context.model import ContextHint, WindowInfo
from voice_muffin.platform.base import PlatformContextSnapshot

from .model import ApplicationBehaviors

if TYPE_CHECKING:
    from .effective import ApplicationCatalog, EffectiveApplication

Detector = Callable[[WindowInfo, PlatformContextSnapshot], ContextAdjudication | None]

# One rule per behavior: the behavior that turns it on and the detector it runs.
_BEHAVIOR_RULES: tuple[tuple[str, str, Detector], ...] = (
    ("docs_accessibility", DOCS_DEGRADED_RULE_ID, detect_google_docs_accessibility),
    ("cell_entry", GRID_CELL_ENTRY_RULE_ID, detect_grid_cell_entry),
)


def compile_application_rules(catalog: ApplicationCatalog) -> tuple[AppContextRule, ...]:
    """The rules the catalog turns on; a behavior no entry uses has no rule at all."""

    rules: list[AppContextRule] = []
    for behavior, rule_id, detector in _BEHAVIOR_RULES:
        if any(_enables(entry.definition.behaviors, behavior) for entry in catalog.entries):
            rules.append(AppContextRule(rule_id, _matcher(catalog, behavior, detector)))
    return tuple(rules)


def _enables(behaviors: ApplicationBehaviors, behavior: str) -> bool:
    return bool(getattr(behaviors, behavior))


def _matcher(
    catalog: ApplicationCatalog, behavior: str, detector: Detector
) -> Callable[[WindowInfo, PlatformContextSnapshot], ContextAdjudication | None]:
    def match(
        window: WindowInfo, snapshot: PlatformContextSnapshot
    ) -> ContextAdjudication | None:
        credited = next(
            (
                entry
                for entry in catalog.matching(window)
                if _enables(entry.definition.behaviors, behavior)
            ),
            None,
        )
        if credited is None:
            return None
        verdict = detector(window, snapshot)
        if verdict is None:
            return None
        return replace(verdict, hints=tuple(_stamped(hint, credited) for hint in verdict.hints))

    return match


def _stamped(hint: ContextHint, entry: EffectiveApplication) -> ContextHint:
    return replace(
        hint,
        application_id=entry.id,
        application_label=entry.definition.label,
        # A note explains what to do about a problem, so only warnings carry it.
        application_note=entry.definition.note if hint.severity == "warning" else "",
    )


__all__ = ["compile_application_rules"]
