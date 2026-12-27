# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Immutable context values captured at an utterance boundary.

The public names are loaded lazily so low-level modules can import
``voice_muffin.context.model`` without making the package initializer pull in
the capture service and create a platform/commands import cycle.
"""

# ruff: noqa: F401

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from voice_muffin.context.app_rules import (
        AppContextRule,
        AppRuleSource,
        ContextAdjudication,
        ContextPredicate,
        ContextPredicateEvaluation,
        PredicateContextSource,
        PredicateContextView,
        PredicateKey,
        SelectionPredicateValue,
        adjudicate_snapshot,
        evaluate_context_predicate,
        normalize_application_id,
    )
    from voice_muffin.context.builder import CaptureOutcome, CaptureSource, ContextBuilder
    from voice_muffin.context.capture_service import (
        CaptureService,
        CaptureServiceState,
        PendingCapture,
        PendingCaptureOutcome,
        PendingCaptureState,
    )
    from voice_muffin.context.directive_state import (
        DIRECTIVE_STATE_SCHEMA_VERSION,
        AppliedDirectiveStateOrigin,
        BuiltInDirectiveStateOrigin,
        CapsMode,
        DirectiveAxis,
        DirectiveAxisProvenance,
        DirectiveState,
        DirectiveStateSchemaVersion,
        DirectiveStateSlot,
        NextTokenCase,
        NumberStyle,
        WordJoinMode,
        directive_state_fingerprint,
    )
    from voice_muffin.context.execution_observation import (
        ExecutionObservation,
        ExecutionObservationResult,
        ExecutionObservationService,
        ExecutionObservationStatus,
        ObservationField,
        ObservationFieldEvidence,
        ObservationFieldRequest,
        ObservationFieldStatus,
        ObservationRequirements,
        ObservationRequirementsError,
        ObservationSource,
    )
    from voice_muffin.context.generation import EnvironmentGenerationCounter
    from voice_muffin.context.model import (
        AdjacentEdgeStatus,
        CapabilityReport,
        ContextCaptureReceipt,
        ContextConsistency,
        ContextHint,
        ContextQuality,
        ContextSnapshot,
        DocumentContext,
        DocumentRef,
        ElementRef,
        FocusContext,
        LastDictationSummary,
        PlatformContext,
        Rect,
        SelectionContext,
        SurroundingTextContext,
        SyntaxContext,
        TextEntryMode,
        TextRangeRef,
        VoiceMuffinContext,
        WindowCatalog,
        WindowInfo,
        WindowRef,
    )
    from voice_muffin.context.prefetch import ContextPrefetcher
    from voice_muffin.context.state_store import (
        DirectiveStateUpdate,
        LastDictationSummaryUpdate,
        PreparedStateCommit,
        StateCommitReceipt,
        StatePrepareRejected,
        StateSnapshot,
        StateStore,
        UtteranceStateTransaction,
    )


_EXPORT_MODULES = {
    "AdjacentEdgeStatus": "voice_muffin.context.model",
    "AppliedDirectiveStateOrigin": "voice_muffin.context.directive_state",
    "AppContextRule": "voice_muffin.context.app_rules",
    "AppRuleSource": "voice_muffin.context.app_rules",
    "BuiltInDirectiveStateOrigin": "voice_muffin.context.directive_state",
    "CapsMode": "voice_muffin.context.directive_state",
    "DIRECTIVE_STATE_SCHEMA_VERSION": "voice_muffin.context.directive_state",
    "CapabilityReport": "voice_muffin.context.model",
    "CaptureOutcome": "voice_muffin.context.builder",
    "CaptureService": "voice_muffin.context.capture_service",
    "CaptureServiceState": "voice_muffin.context.capture_service",
    "CaptureSource": "voice_muffin.context.builder",
    "ContextAdjudication": "voice_muffin.context.app_rules",
    "ContextPredicate": "voice_muffin.context.app_rules",
    "ContextPredicateEvaluation": "voice_muffin.context.app_rules",
    "ContextBuilder": "voice_muffin.context.builder",
    "ContextCaptureReceipt": "voice_muffin.context.model",
    "ContextConsistency": "voice_muffin.context.model",
    "ContextHint": "voice_muffin.context.model",
    "ContextPrefetcher": "voice_muffin.context.prefetch",
    "ContextQuality": "voice_muffin.context.model",
    "ContextSnapshot": "voice_muffin.context.model",
    "DirectiveAxis": "voice_muffin.context.directive_state",
    "DirectiveAxisProvenance": "voice_muffin.context.directive_state",
    "DirectiveState": "voice_muffin.context.directive_state",
    "DirectiveStateSchemaVersion": "voice_muffin.context.directive_state",
    "DirectiveStateSlot": "voice_muffin.context.directive_state",
    "DirectiveStateUpdate": "voice_muffin.context.state_store",
    "DocumentContext": "voice_muffin.context.model",
    "DocumentRef": "voice_muffin.context.model",
    "ElementRef": "voice_muffin.context.model",
    "EnvironmentGenerationCounter": "voice_muffin.context.generation",
    "ExecutionObservation": "voice_muffin.context.execution_observation",
    "ExecutionObservationResult": "voice_muffin.context.execution_observation",
    "ExecutionObservationService": "voice_muffin.context.execution_observation",
    "ExecutionObservationStatus": "voice_muffin.context.execution_observation",
    "FocusContext": "voice_muffin.context.model",
    "LastDictationSummary": "voice_muffin.context.model",
    "LastDictationSummaryUpdate": "voice_muffin.context.state_store",
    "NextTokenCase": "voice_muffin.context.directive_state",
    "NumberStyle": "voice_muffin.context.directive_state",
    "ObservationField": "voice_muffin.context.execution_observation",
    "ObservationFieldEvidence": "voice_muffin.context.execution_observation",
    "ObservationFieldRequest": "voice_muffin.context.execution_observation",
    "ObservationFieldStatus": "voice_muffin.context.execution_observation",
    "ObservationRequirements": "voice_muffin.context.execution_observation",
    "ObservationRequirementsError": "voice_muffin.context.execution_observation",
    "ObservationSource": "voice_muffin.context.execution_observation",
    "PendingCapture": "voice_muffin.context.capture_service",
    "PendingCaptureOutcome": "voice_muffin.context.capture_service",
    "PendingCaptureState": "voice_muffin.context.capture_service",
    "PlatformContext": "voice_muffin.context.model",
    "PredicateContextSource": "voice_muffin.context.app_rules",
    "PredicateContextView": "voice_muffin.context.app_rules",
    "PredicateKey": "voice_muffin.context.app_rules",
    "PreparedStateCommit": "voice_muffin.context.state_store",
    "Rect": "voice_muffin.context.model",
    "SelectionContext": "voice_muffin.context.model",
    "SelectionPredicateValue": "voice_muffin.context.app_rules",
    "StateCommitReceipt": "voice_muffin.context.state_store",
    "StatePrepareRejected": "voice_muffin.context.state_store",
    "StateSnapshot": "voice_muffin.context.state_store",
    "StateStore": "voice_muffin.context.state_store",
    "SurroundingTextContext": "voice_muffin.context.model",
    "SyntaxContext": "voice_muffin.context.model",
    "TextEntryMode": "voice_muffin.context.model",
    "TextRangeRef": "voice_muffin.context.model",
    "UtteranceStateTransaction": "voice_muffin.context.state_store",
    "VoiceMuffinContext": "voice_muffin.context.model",
    "WindowCatalog": "voice_muffin.context.model",
    "WindowInfo": "voice_muffin.context.model",
    "WindowRef": "voice_muffin.context.model",
    "WordJoinMode": "voice_muffin.context.directive_state",
    "adjudicate_snapshot": "voice_muffin.context.app_rules",
    "directive_state_fingerprint": "voice_muffin.context.directive_state",
    "evaluate_context_predicate": "voice_muffin.context.app_rules",
    "normalize_application_id": "voice_muffin.context.app_rules",
}

__all__ = list(_EXPORT_MODULES)


def __getattr__(name: str) -> Any:
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted((*globals(), *__all__))
