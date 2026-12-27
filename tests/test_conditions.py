# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from voice_muffin.commands.conditions import evaluate_conditions
from voice_muffin.commands.model import CommandSpec, ContextCondition, TextStep
from voice_muffin.commands.resolver import resolve_text
from voice_muffin.context.model import ContextSnapshot, WindowCatalog, WindowInfo, WindowRef


def test_app_and_title_conditions_use_casefolded_exact_and_substring_matching() -> None:
    snapshot = active_window_snapshot("Code", "main.py - Voice Muffin")

    assert evaluate_conditions((ContextCondition("app", "CODE"),), snapshot)
    assert not evaluate_conditions((ContextCondition("app", "visual code"),), snapshot)
    assert evaluate_conditions((ContextCondition("window_title", "VOICE muffin"),), snapshot)
    assert not evaluate_conditions((ContextCondition("window_title", "settings"),), snapshot)
    assert evaluate_conditions(
        (
            ContextCondition("app", "code"),
            ContextCondition("window_title", "main.py"),
        ),
        snapshot,
    )


def test_conditioned_commands_require_resolved_active_info_but_unconditioned_do_not() -> None:
    condition = (ContextCondition("app", "code"),)
    dangling_ref = WindowRef("test", "dangling")
    unrelated_ref = WindowRef("test", "other")
    unresolved = ContextSnapshot(
        windows=WindowCatalog(
            active_window=dangling_ref,
            windows=(WindowInfo(unrelated_ref, app_name="code"),),
        )
    )

    assert not evaluate_conditions(condition, None)
    assert not evaluate_conditions(condition, ContextSnapshot())
    assert not evaluate_conditions(condition, unresolved)
    assert evaluate_conditions((), None)


def test_condition_filtering_happens_before_global_ranking() -> None:
    conditioned = command(
        "conditioned.high",
        "choose",
        "conditioned",
        priority=100,
        conditions=(ContextCondition("app", "code"),),
    )
    unconditional = command("unconditional.low", "choose", "unconditional")

    notepad = resolve_text(
        "choose",
        (conditioned, unconditional),
        snapshot=active_window_snapshot("notepad", "Untitled - Notepad"),
    )
    code = resolve_text(
        "choose",
        (conditioned, unconditional),
        snapshot=active_window_snapshot("CODE", "main.py"),
    )

    assert notepad.command == unconditional
    assert notepad.filtered_command_ids == ("conditioned.high",)
    assert code.command == conditioned


def test_variants_use_first_surviving_declaration_then_fallback() -> None:
    first = command(
        "toggle.z-first",
        "comment that",
        "first",
        priority=0,
        conditions=(ContextCondition("app", "code"),),
        variant_group="toggle",
        variant_order=0,
    )
    second = command(
        "toggle.a-second",
        "comment that",
        "second",
        priority=100,
        conditions=(ContextCondition("window_title", "voice muffin"),),
        variant_group="toggle",
        variant_order=1,
    )
    fallback = command(
        "toggle.fallback",
        "comment that",
        "fallback",
        priority=200,
        variant_group="toggle",
        variant_order=2,
    )

    both_match = resolve_text(
        "comment that",
        (fallback, second, first),
        snapshot=active_window_snapshot("code", "Voice Muffin"),
    )
    title_only = resolve_text(
        "comment that",
        (fallback, second, first),
        snapshot=active_window_snapshot("devenv", "VOICE MUFFIN"),
    )
    neither = resolve_text(
        "comment that",
        (fallback, second, first),
        snapshot=active_window_snapshot("notepad", "Untitled"),
    )

    assert both_match.command == first
    assert title_only.command == second
    assert neither.command == fallback


def test_all_condition_failures_return_filtered_ids() -> None:
    conditioned = command(
        "app.save",
        "save it",
        "save",
        conditions=(ContextCondition("app", "notepad"),),
    )

    resolution = resolve_text(
        "save it",
        (conditioned,),
        snapshot=active_window_snapshot("code", "main.py"),
    )

    assert resolution.matches == ()
    assert resolution.plan is None
    assert resolution.rejection_reason == "conditions_not_met"
    assert resolution.filtered_command_ids == ("app.save",)


def command(
    command_id: str,
    spoken: str,
    text: str,
    *,
    priority: int = 0,
    conditions: tuple[ContextCondition, ...] = (),
    variant_group: str | None = None,
    variant_order: int = 0,
) -> CommandSpec:
    return CommandSpec(
        id=command_id,
        spoken_patterns=(spoken,),
        slots={},
        steps=(TextStep(text),),
        priority=priority,
        conditions=conditions,
        variant_group=variant_group,
        variant_order=variant_order,
    )


def active_window_snapshot(app_name: str, title: str) -> ContextSnapshot:
    active_ref = WindowRef("test", "active")
    return ContextSnapshot(
        windows=WindowCatalog(
            active_window=active_ref,
            windows=(
                WindowInfo(
                    ref=active_ref,
                    app_name=app_name,
                    title=title,
                    is_active=True,
                ),
            ),
        )
    )
