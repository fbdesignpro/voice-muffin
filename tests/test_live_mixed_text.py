# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.test_command_session_m19 import (
    DeterministicLiveBackend,
    _one,
    _process,
)
from tests.test_mixed_programs import config
from voice_muffin.context.directive_state import DirectiveState
from voice_muffin.platform.base import (
    BackendInfo,
    EffectEvidence,
    ExecutionResult,
    ModifierStateEvidence,
)
from voice_muffin.runtime.events import CommandProgramOutcome, MixedTextConsumed
from voice_muffin.runtime.guarded_text import (
    CanonicalTextEffectRecord,
    TextDeliveryResult,
    canonicalize_complete_text_effect,
    utf16_units,
)
from voice_muffin.runtime.live_mixed_text import LiveMixedTextConsumer


def test_production_consumer_cannot_relabel_an_unsupported_backend() -> None:
    with pytest.raises(ValueError, match="live or simulated backend"):
        LiveMixedTextConsumer(config(), BackendInfo())


def test_canonical_live_projection_accepts_delivered_or_verified_only() -> None:
    delivered = ExecutionResult(
        "success",
        "delivered",
        executed_ops=1,
        total_ops=1,
        effect_evidence=EffectEvidence.INPUT_DELIVERED,
    )
    verified = replace(
        delivered,
        effect_evidence=EffectEvidence.VERIFIED,
    )
    acknowledged = replace(
        delivered,
        effect_evidence=EffectEvidence.PROVIDER_ACKNOWLEDGED,
    )
    not_applicable = replace(
        delivered,
        effect_evidence=EffectEvidence.NOT_APPLICABLE,
    )

    expected = CanonicalTextEffectRecord(execution_mode="live")
    assert canonicalize_complete_text_effect("live", delivered) == expected
    assert canonicalize_complete_text_effect("live", verified) == expected
    assert canonicalize_complete_text_effect("live", acknowledged) is None
    assert canonicalize_complete_text_effect("live", not_applicable) is None


def test_delivery_result_rejects_impossible_complete_or_partial_evidence() -> None:
    result = ExecutionResult(
        "success",
        "simulated",
        executed_ops=1,
        total_ops=1,
        effect_evidence=EffectEvidence.NOT_APPLICABLE,
    )
    with pytest.raises(ValueError, match="complete text delivery"):
        TextDeliveryResult(
            execution_mode="simulated",
            status="complete",
            termination="none",
            utf16_units_total=2,
            utf16_units_confirmed=1,
            submission_batches=1,
            platform_result=result,
            canonical_complete_effect=CanonicalTextEffectRecord(
                execution_mode="simulated",
                effect_evidence=EffectEvidence.NOT_APPLICABLE,
            ),
            diagnostic_effect_evidence=EffectEvidence.NOT_APPLICABLE,
        )
    with pytest.raises(ValueError, match="partial delivery"):
        TextDeliveryResult(
            execution_mode="live",
            status="partial",
            termination="short_submission",
            utf16_units_total=2,
            utf16_units_confirmed=0,
            submission_batches=1,
            platform_result=replace(
                result,
                status="error",
                effect_evidence=EffectEvidence.INPUT_DELIVERED,
            ),
            canonical_complete_effect=None,
            diagnostic_effect_evidence=EffectEvidence.INPUT_DELIVERED,
        )
    with pytest.raises(ValueError, match="complete text delivery"):
        TextDeliveryResult(
            execution_mode="live",
            status="complete",
            termination="none",
            utf16_units_total=2,
            utf16_units_confirmed=2,
            submission_batches=1,
            platform_result=replace(
                result,
                effect_evidence=EffectEvidence.NOT_APPLICABLE,
            ),
            canonical_complete_effect=CanonicalTextEffectRecord(
                execution_mode="live",
            ),
            diagnostic_effect_evidence=EffectEvidence.NOT_APPLICABLE,
        )


def test_utf16_measurement_counts_supplementary_scalars_and_rejects_surrogates() -> None:
    assert utf16_units("a😀e\u0301") == 5
    with pytest.raises(ValueError, match="unpaired surrogate"):
        utf16_units("\ud800")


def test_non_neutral_retained_modifier_refuses_with_zero_text_effect() -> None:
    backend = DeterministicLiveBackend()
    backend.read_modifier_state = lambda: ModifierStateEvidence(
        "known",
        frozenset({"shift"}),
    )

    # Diagnostic events feed the explanation panel; the public queue redacts
    # delivery details under the default transcript policy.
    outcome, events, session, _ = _process("hello", backend=backend, diagnostic=True)

    terminal = _one(events, CommandProgramOutcome)
    consumed = _one(events, MixedTextConsumed)
    assert outcome.status == "rejected"
    assert backend.text_calls == 0
    assert backend.ops == []
    assert terminal.platform_effects_total == 0
    assert terminal.platform_effects_executed == 0
    assert terminal.text_effect_disposition == "not_requested"
    assert consumed.failure_code == "modifiers_not_neutral"
    # A preflight refusal has no delivery, so the refusal explanation must
    # travel in the delivery-details field for the explanation panel.
    assert consumed.text_delivery_details.startswith(
        "modifiers_not_neutral; held=shift; "
    )
    assert "earlier voice command" in consumed.text_delivery_details
    assert not consumed.committed
    assert session.state_store.snapshot().voice_muffin.directive_state == (
        DirectiveState()
    )
