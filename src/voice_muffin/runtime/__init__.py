# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Runtime session orchestration for Voice Muffin."""

# ruff: noqa: F401

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from voice_muffin.runtime.coordinator import (
        CoordinatorDiagnostics,
        InteractionCoordinator,
        TransactionDiagnostics,
    )
    from voice_muffin.runtime.events import MicChangeOrigin
    from voice_muffin.runtime.guarded_text import (
        BoundarySpaceAdjustmentOutcome,
        CanonicalTextEffectRecord,
        GuardedLiveTextRequest,
        GuardedLiveTextService,
        GuardedTextResult,
        TextDeliveryResult,
    )
    from voice_muffin.runtime.live_mixed_text import (
        LiveMixedTextConsumer,
        MixedTextQuarantine,
    )
    from voice_muffin.runtime.mixed_text import (
        MixedTextConsumer,
        MixedTextHandoff,
        MixedTextHandoffKind,
        MixedTextOutcome,
        MixedTextPreparationFailure,
        MixedTextStatus,
        PreparedMixedTextApplication,
        RecordingMixedTextConsumer,
    )
    from voice_muffin.runtime.session import (
        CommandSession,
        MicChangeAction,
        PendingUtteranceCounter,
        PendingUtteranceLease,
        SessionAlreadyStarted,
        SessionStartCancelled,
        SessionState,
        SessionStopResult,
    )


_EXPORT_MODULES = {
    "BoundarySpaceAdjustmentOutcome": "voice_muffin.runtime.guarded_text",
    "CanonicalTextEffectRecord": "voice_muffin.runtime.guarded_text",
    "CommandSession": "voice_muffin.runtime.session",
    "CoordinatorDiagnostics": "voice_muffin.runtime.coordinator",
    "GuardedLiveTextRequest": "voice_muffin.runtime.guarded_text",
    "GuardedLiveTextService": "voice_muffin.runtime.guarded_text",
    "GuardedTextResult": "voice_muffin.runtime.guarded_text",
    "InteractionCoordinator": "voice_muffin.runtime.coordinator",
    "LiveMixedTextConsumer": "voice_muffin.runtime.live_mixed_text",
    "MicChangeAction": "voice_muffin.runtime.session",
    "MicChangeOrigin": "voice_muffin.runtime.events",
    "MixedTextConsumer": "voice_muffin.runtime.mixed_text",
    "MixedTextHandoff": "voice_muffin.runtime.mixed_text",
    "MixedTextHandoffKind": "voice_muffin.runtime.mixed_text",
    "MixedTextOutcome": "voice_muffin.runtime.mixed_text",
    "MixedTextPreparationFailure": "voice_muffin.runtime.mixed_text",
    "MixedTextQuarantine": "voice_muffin.runtime.live_mixed_text",
    "MixedTextStatus": "voice_muffin.runtime.mixed_text",
    "PendingUtteranceCounter": "voice_muffin.runtime.session",
    "PendingUtteranceLease": "voice_muffin.runtime.session",
    "PreparedMixedTextApplication": "voice_muffin.runtime.mixed_text",
    "RecordingMixedTextConsumer": "voice_muffin.runtime.mixed_text",
    "SessionAlreadyStarted": "voice_muffin.runtime.session",
    "SessionStartCancelled": "voice_muffin.runtime.session",
    "SessionState": "voice_muffin.runtime.session",
    "SessionStopResult": "voice_muffin.runtime.session",
    "TextDeliveryResult": "voice_muffin.runtime.guarded_text",
    "TransactionDiagnostics": "voice_muffin.runtime.coordinator",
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
