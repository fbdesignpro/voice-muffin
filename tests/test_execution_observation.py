# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading

import pytest

from tests.m136_helpers import shipped_app_rules
from voice_muffin.context.capture_service import CaptureService
from voice_muffin.context.execution_observation import (
    ExecutionObservationService,
    ObservationRequirementsError,
)
from voice_muffin.context.generation import EnvironmentGenerationCounter
from voice_muffin.context.state_store import StateStore
from voice_muffin.platform.base import CaptureGroup, CaptureRequest, PlatformContextSnapshot
from voice_muffin.platform.dryrun import DryRunBackend


def test_fresh_observation_carries_exact_identity_and_minimal_groups() -> None:
    backend = DryRunBackend()
    generation = EnvironmentGenerationCounter()
    service = observation_service(backend, generation)
    requirements = service.prepare({"focus", "surrounding_text"})

    result = service.capture_after_step(
        utterance_id="utterance",
        program_id="utterance:program",
        parent_context_id="endpoint-context",
        after_step_index=2,
        requirements=requirements,
    )

    assert result.status == "captured"
    assert result.observation is not None
    assert result.observation.utterance_id == "utterance"
    assert result.observation.program_id == "utterance:program"
    assert result.observation.parent_context_id == "endpoint-context"
    assert result.observation.observed_after_step_index == 2
    assert result.observation.environment_generation == 0
    assert result.observation.directive_epoch == 0
    assert result.observation.requested_fields == frozenset(
        {"focus", "surrounding_text"}
    )
    assert requirements.groups == frozenset(
        {CaptureGroup.WINDOWS, CaptureGroup.FOCUS, CaptureGroup.TEXT}
    )
    assert backend.capture_requests == [
        CaptureRequest(
            reason="execution_observation",
            deadline_monotonic=backend.capture_requests[0].deadline_monotonic,
            groups=frozenset(
                {CaptureGroup.WINDOWS, CaptureGroup.FOCUS, CaptureGroup.TEXT}
            ),
        )
    ]


def test_observation_rejects_unknown_or_unsupported_fields_before_capture() -> None:
    backend = DryRunBackend()
    generation = EnvironmentGenerationCounter()
    service = ExecutionObservationService(
        CaptureService(backend, generation),
        generation,
        StateStore(),
        {CaptureGroup.WINDOWS},
        app_rules=shipped_app_rules,
    )

    with pytest.raises(ObservationRequirementsError, match="unknown"):
        service.prepare({"transcript"})
    with pytest.raises(ObservationRequirementsError, match="does not support"):
        service.prepare({"focus"})

    assert backend.capture_requests == []


def test_generation_change_during_observation_is_stale_and_exposes_no_platform() -> None:
    generation = EnvironmentGenerationCounter()

    class InvalidatingBackend(DryRunBackend):
        def capture_context(self, request: CaptureRequest) -> PlatformContextSnapshot:
            generation.increment("external_input")
            return super().capture_context(request)

    backend = InvalidatingBackend()
    service = observation_service(backend, generation)
    requirements = service.prepare({"focus"})

    result = service.capture_after_step(
        utterance_id="utterance",
        program_id="utterance:program",
        parent_context_id="endpoint-context",
        after_step_index=0,
        requirements=requirements,
    )

    assert result.status == "stale"
    assert result.observation is None
    assert "generation" in result.details


def test_observation_timeout_is_bounded_and_abandons_late_platform_data() -> None:
    class BlockingBackend(DryRunBackend):
        def __init__(self) -> None:
            super().__init__()
            self.entered = threading.Event()
            self.release = threading.Event()

        def capture_context(self, request: CaptureRequest) -> PlatformContextSnapshot:
            self.entered.set()
            assert self.release.wait(timeout=2)
            return super().capture_context(request)

    backend = BlockingBackend()
    generation = EnvironmentGenerationCounter()
    service = observation_service(backend, generation, timeout_ms=20)
    requirements = service.prepare({"focus"})

    try:
        result = service.capture_after_step(
            utterance_id="utterance",
            program_id="utterance:program",
            parent_context_id="endpoint-context",
            after_step_index=0,
            requirements=requirements,
        )
    finally:
        backend.release.set()

    assert backend.entered.is_set()
    assert result.status == "timeout"
    assert result.observation is None


def observation_service(
    backend: DryRunBackend,
    generation: EnvironmentGenerationCounter,
    *,
    timeout_ms: int = 400,
) -> ExecutionObservationService:
    return ExecutionObservationService(
        CaptureService(backend, generation),
        generation,
        StateStore(),
        frozenset(CaptureGroup),
        capabilities=backend.info().capabilities,
        capture_timeout_ms=timeout_ms,
        app_rules=shipped_app_rules,
    )
