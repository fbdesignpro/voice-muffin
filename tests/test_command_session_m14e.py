# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from voice_muffin.context.state_store import StateStore, UtteranceStateTransaction
from voice_muffin.platform.base import EffectEvidence
from voice_muffin.runtime.events import (
    CommandOutcome,
    PlanExecuted,
    PlanOutcome,
    UtteranceOutcome,
)


@pytest.mark.parametrize(
    ("status", "executed_ops", "effect_evidence"),
    [
        ("success", 1, EffectEvidence.VERIFIED),
        ("success", 1, EffectEvidence.PROVIDER_ACKNOWLEDGED),
        ("success", 1, EffectEvidence.INPUT_DELIVERED),
        ("error", 1, EffectEvidence.INDETERMINATE),
        ("unsupported", 0, EffectEvidence.NOT_APPLICABLE),
    ],
)
def test_typed_semantic_result_survives_event_serialization_and_state_history(
    status: str,
    executed_ops: int,
    effect_evidence: EffectEvidence,
) -> None:
    details = f"stable_detail:{effect_evidence.value}"
    event = PlanExecuted(
        "m14e",
        "edit.select_text",
        status,  # type: ignore[arg-type]
        "select_text_range",
        1.0,
        2.0,
        details,
        platform_ops_total=1,
        platform_ops_executed=executed_ops,
        effect_evidence=effect_evidence,
    )
    event_payload = json.loads(json.dumps(asdict(event)))

    assert event.total_ops == 1
    assert event.executed_ops == executed_ops
    assert event_payload["status"] == status
    assert event_payload["platform_ops_total"] == 1
    assert event_payload["platform_ops_executed"] == executed_ops
    assert event_payload["effect_evidence"] == effect_evidence.value
    assert event_payload["details"] == details

    utterance = UtteranceOutcome(
        "m14e",
        "select target",
        status,  # type: ignore[arg-type]
        "snapshot",
        details,
        total_ops=1,
        executed_ops=executed_ops,
        effect_evidence=effect_evidence,
    )
    command = CommandOutcome(
        "edit.select_text",
        status,
        details,
        total_ops=1,
        executed_ops=executed_ops,
        effect_evidence=effect_evidence,
    )
    history = PlanOutcome(
        "m14e:edit.select_text",
        "edit.select_text",
        status,  # type: ignore[arg-type]
        1,
        executed_ops,
        details,
        effect_evidence,
    )
    store = StateStore(recent_actions_history=1)

    receipt = store.commit_utterance_result(
        transaction=UtteranceStateTransaction(
            f"state:{effect_evidence.value}",
            "m14e",
            None,
            None,
        ),
        prior_utterance=utterance,
        prior_command=command,
        plan_outcome=history,
    )
    assert receipt.committed
    committed = store.snapshot().voice_muffin

    assert committed.prior_utterance == utterance
    assert committed.prior_command == command
    assert committed.recent_actions == (history,)
    for stored in (
        committed.prior_utterance,
        committed.prior_command,
        committed.recent_actions[0],
    ):
        payload = json.loads(json.dumps(asdict(stored)))
        assert payload["effect_evidence"] == effect_evidence.value
        assert payload["details"] == details
