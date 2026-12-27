# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

import threading
from dataclasses import replace

import pytest

from voice_muffin.commands.model import (
    ActionPlan,
    Chord,
    OpKeyTap,
    OpModifierDown,
    OpModifierUp,
    OpMouseClick,
    OpSetMicState,
    OpText,
)
from voice_muffin.context.model import SelectionContext, SurroundingTextContext
from voice_muffin.platform.base import EffectEvidence
from voice_muffin.platform.dryrun import DryRunBackend, format_op, summarize_ops
from voice_muffin.platform.effects import EffectAuthority


def test_dryrun_records_plan_ops_and_returns_success() -> None:
    plan = ActionPlan(
        plan_id="utt-1:edit.copy",
        ops=(OpModifierUp("shift"), OpModifierUp("ctrl"), OpKeyTap(Chord("c"))),
        source_utterance_id="utt-1",
        risk="low",
    )
    backend = DryRunBackend()

    result = backend.execute(plan)

    assert result.status == "success"
    assert result.details == "recorded 3 ops"
    assert backend.plans == [plan]
    assert backend.ops == list(plan.ops)


def test_dryrun_preset_cancel_interrupts_before_any_op() -> None:
    plan = ActionPlan(
        plan_id="utt-1:edit.copy",
        ops=(OpModifierUp("shift"), OpKeyTap(Chord("c"))),
        source_utterance_id="utt-1",
        risk="low",
    )
    backend = DryRunBackend()
    cancel = threading.Event()
    cancel.set()

    result = backend.execute(plan, cancel=cancel)

    assert result.status == "interrupted"
    assert result.details == "interrupted after 0 of 2 ops"
    assert backend.ops == []
    assert backend.plans == [plan]


def test_dryrun_summarizes_all_phase_one_ops_including_internal_ops() -> None:
    ops = (
        OpModifierDown("ctrl"),
        OpKeyTap(Chord("z", frozenset({"shift"})), repeat=2, interval_ms=20),
        OpText("hello"),
        OpSetMicState("asleep"),
    )

    assert format_op(ops[1]) == "key(s-z x2 every 20 ms)"
    assert summarize_ops(ops) == (
        "modifier_down(ctrl), key(s-z x2 every 20 ms), text('hello'), "
        "set_mic_state(asleep)"
    )


def test_dryrun_names_the_click_count_only_for_a_double_click() -> None:
    assert format_op(OpMouseClick("left")) == "mouse_click(left)"
    assert format_op(OpMouseClick("right")) == "mouse_click(right)"
    assert format_op(OpMouseClick("left", 2)) == "mouse_click(left, click_count=2)"


def test_dryrun_selection_mutations_update_the_simulated_caret_context() -> None:
    backend = DryRunBackend()
    backend.platform_context = replace(
        backend.platform_context,
        selection=SelectionContext(text="old", is_collapsed=False),
        surrounding_text=SurroundingTextContext(
            before="before ",
            selected="old",
            after=" after",
            before_edge="contiguous",
            after_edge="contiguous",
        ),
    )

    replaced = backend.replace_selection_text("new")

    assert replaced.status == "success"
    assert replaced.effect_evidence is EffectEvidence.INPUT_DELIVERED
    assert backend.selection_mutations == [("replace", "new")]
    assert backend.platform_context.selection == SelectionContext(
        is_collapsed=True
    )
    assert backend.platform_context.surrounding_text is not None
    assert backend.platform_context.surrounding_text.before == "before new"
    assert backend.platform_context.surrounding_text.selected == ""

    backend.platform_context = replace(
        backend.platform_context,
        selection=SelectionContext(text="new", is_collapsed=False),
        surrounding_text=replace(
            backend.platform_context.surrounding_text,
            before="before ",
            selected="new",
        ),
    )
    deleted = backend.delete_selection()

    assert deleted.status == "success"
    assert backend.selection_mutations[-1] == ("delete", None)
    assert backend.platform_context.surrounding_text is not None
    assert backend.platform_context.surrounding_text.before == "before "


def test_dryrun_rejects_empty_selection_replacement() -> None:
    with pytest.raises(ValueError, match="nonempty"):
        DryRunBackend().replace_selection_text("")


def test_dryrun_selection_mutation_uses_shared_effect_authority() -> None:
    authority = EffectAuthority()
    backend = DryRunBackend(effect_authority=authority)
    started = threading.Event()
    finished = threading.Event()

    assert authority.acquire()

    def mutate() -> None:
        started.set()
        backend.delete_selection()
        finished.set()

    worker = threading.Thread(target=mutate)
    worker.start()
    try:
        assert started.wait(1)
        assert not finished.wait(0.05)
    finally:
        authority.release()
    assert finished.wait(1)
    worker.join(timeout=1)
    assert not worker.is_alive()
    assert backend.selection_mutations == [("delete", None)]


def test_dryrun_poison_blocks_selection_mutation_before_attempt() -> None:
    authority = EffectAuthority()
    backend = DryRunBackend(effect_authority=authority)
    authority.publish_poison("backend_effect_boundary_breach", "injected")

    result = backend.delete_selection()

    assert result.status == "error"
    assert result.executed_ops == 0
    assert backend.selection_mutations == []
