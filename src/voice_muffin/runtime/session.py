# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Literal, Protocol, TypeAlias, TypeGuard, TypeVar, cast
from uuid import uuid4

from voice_muffin.applications.effective import ApplicationCatalog
from voice_muffin.applications.store import ApplicationStore
from voice_muffin.audio.capture import AudioCaptureService
from voice_muffin.audio.devices import CaptureSelection
from voice_muffin.audio.endpointing import EndpointDetector
from voice_muffin.audio.spans import (
    CanonicalAudioLease,
    CanonicalAudioStore,
    CanonicalAudioStoreDiagnostics,
    CanonicalUtteranceAudio,
)
from voice_muffin.commands.application_preferences import (
    ApplicationPreference,
    ApplicationPreferenceSnapshot,
    ApplicationResolution,
)
from voice_muffin.commands.model import (
    ActionPlan,
    ActionPreconditions,
    CharacterSequence,
    Chord,
    ClosedCommandStep,
    CommandSpec,
    DeclaredPayload,
    DictationContinuityLease,
    ExecutionOp,
    ExecutionStatus,
    GuardedTextIntent,
    InterpretationRepair,
    LastDictationTransform,
    LastDictationVerb,
    MicState,
    ModifierName,
    OpKeyTap,
    OpRememberApplication,
    OpSelectText,
    OpSetGridMode,
    OpSetMicState,
    OpSetShowMode,
    OpText,
    ProgramExecutionIdentity,
    ResolvedTextTarget,
    ResolvedWindowTarget,
    SelectTextRangeStep,
    UtteranceProgram,
)
from voice_muffin.commands.plan_validation import (
    INVALID_SEMANTIC_PLAN,
    contains_semantic_op,
    validate_action_plan,
)
from voice_muffin.commands.reserved import enabled_reserved_spell_ids
from voice_muffin.commands.resolver import (
    CommandResolver,
    ContextSlotResolver,
    LegacyContextSlotResolver,
    ProgramResolution,
    TextResolution,
    specs_by_listens_when,
)
from voice_muffin.commands.slots import selection_is_reliably_collapsed
from voice_muffin.context.app_rules import AppContextRule
from voice_muffin.context.builder import CaptureOutcome, ContextBuilder
from voice_muffin.context.capture_service import CaptureService
from voice_muffin.context.directive_state import (
    DIRECTIVE_STATE_SCHEMA_VERSION,
    DirectiveState,
    directive_state_fingerprint,
)
from voice_muffin.context.execution_observation import (
    ExecutionObservation,
    ExecutionObservationResult,
    ExecutionObservationService,
    ObservationFieldRequest,
    ObservationRequirements,
    ObservationRequirementsError,
)
from voice_muffin.context.generation import (
    EnvironmentGenerationCounter,
    NativePointerEvent,
)
from voice_muffin.context.model import (
    ContextCaptureReceipt,
    ContextSnapshot,
    GridMode,
    ShowMode,
    SurroundingTextContext,
    WindowRef,
)
from voice_muffin.context.prefetch import ContextPrefetcher
from voice_muffin.context.state_store import (
    LastDictationSummaryUpdate,
    PreparedStateCommit,
    StateCommitReceipt,
    StatePrepareRejected,
    StateStore,
    UtteranceStateTransaction,
)
from voice_muffin.core.config import AppConfig, SensitiveDebugPolicy
from voice_muffin.core.events import HangoverStarted, SpeechEnd, SpeechFrame, SpeechStart
from voice_muffin.directives.interpreter import (
    DirectiveStateInterpreter,
    DirectiveTransitionProposal,
)
from voice_muffin.directives.model import (
    DirectiveStep,
    DirectiveTimeline,
    InlineDirectiveChain,
    PayloadTextSegment,
)
from voice_muffin.insertion.context_view import (
    EffectiveInsertionContext,
    UnavailableFinalContext,
    build_final_context,
    derive_effective_insertion_context,
)
from voice_muffin.lexicon.correction_candidates import (
    CandidateKind,
    CorrectionCandidates,
    build_correction_candidates,
    column_row_display,
)
from voice_muffin.lexicon.corrections_store import PersistenceFailure
from voice_muffin.lexicon.learning import CountingBasis, OfferRow, ResolvedOffer
from voice_muffin.lexicon.model import (
    LexiconChangeReason,
    LexiconSnapshot,
)
from voice_muffin.lexicon.pronunciation_prep import PreparedPronunciations
from voice_muffin.lexicon.proposal_worker import LexiconProposalWorker
from voice_muffin.lexicon.scoring import LexiconScoringContext
from voice_muffin.lexicon.store import LexiconChangeDetails, LexiconStore
from voice_muffin.platform.application_prompt import (
    ApplicationChooserPrompt,
    ApplicationPromptRenderer,
)
from voice_muffin.platform.base import (
    BackendInfo,
    CaptureGroup,
    CaptureRequest,
    EffectEvidence,
    ExecutionResult,
    InvalidationSource,
    PlatformBackend,
)
from voice_muffin.platform.caret_geometry import CaretAnchorProvider, UnavailableCaretAnchorProvider
from voice_muffin.platform.correction_chooser import (
    CHOOSER_ACKNOWLEDGEMENT_TIMEOUT_MS,
    CHOOSER_DOUBLE_CLICK_MS,
    NO_CORRECTION_CANDIDATES_NOTICE,
    CorrectionChooserChoice,
    CorrectionChooserColumn,
    CorrectionChooserColumnView,
    CorrectionChooserInputObservation,
    CorrectionChooserPicks,
    CorrectionChooserRenderer,
    CorrectionChooserRow,
    CorrectionChooserSnapshot,
    CorrectionSource,
    UnavailableCorrectionChooserRenderer,
    create_correction_chooser_renderer,
    numbered_labels,
)
from voice_muffin.platform.dryrun import summarize_ops
from voice_muffin.platform.effects import _is_platform_affecting, platform_effect_count
from voice_muffin.platform.grid import GridRenderer
from voice_muffin.recognition.arbitration import (
    ArbitrationResult,
    CandidateArbitrator,
    CandidateEvaluation,
)
from voice_muffin.recognition.casing import build_casing_repair
from voice_muffin.recognition.correction_labels import resolve_correction_utterance
from voice_muffin.recognition.correction_numbers import resolve_correction_number
from voice_muffin.recognition.grid import (
    GridAction,
    GridCodeParser,
    GridResolution,
    resolve_grid_utterance,
)
from voice_muffin.recognition.model import (
    ImmediateSource,
    RecognitionCandidate,
    RecognitionRoutingMode,
    RecognitionSource,
    RecognitionTicket,
    RecognizerProfile,
    StreamingRecognitionOutcome,
    failed_recognition_outcome,
)
from voice_muffin.recognition.model import (
    candidate_id as recognition_candidate_id,
)
from voice_muffin.recognition.overlay_actions import PointerAction
from voice_muffin.recognition.overlay_controls import (
    microphone_control_phrases,
    mode_control_phrases,
    overlay_control_phrases,
    show_off_phrases,
)
from voice_muffin.recognition.overlay_navigation import (
    StickyOverlayRoute,
    overlay_navigation_specs,
)
from voice_muffin.recognition.payload import (
    PayloadBoundaryResult,
    PayloadRecognition,
    PayloadSelection,
    UnavailablePayload,
    project_quality_payload,
    resolve_payload_boundary,
    unavailable_payload_boundary,
)
from voice_muffin.recognition.quality import (
    PayloadFallbackDisposition,
    PayloadFallbackReason,
    QualityRecognitionOutcome,
    QualityStatus,
)
from voice_muffin.recognition.quality_manager import (
    ExplicitPayloadRecognitionHandle,
    QualityRecognitionManager,
    SuppressedQualityResult,
)
from voice_muffin.recognition.show_numbers import (
    ShowUtteranceResolution,
    resolve_show_utterance,
)
from voice_muffin.recognition.streaming import (
    ModeAwareStreamingRecognitionManager,
    MultiSourceRecognitionDiagnostics,
    RecognitionManager,
    StreamingRecognitionManager,
    StreamingRecognizerAdapter,
)
from voice_muffin.recognition.window_vocabulary import (
    WindowVocabularyInput,
    captured_at_ns,
    prioritize_application_words,
    window_vocabulary_input,
)
from voice_muffin.runtime import timing_ledger
from voice_muffin.runtime.application_controller import (
    ApplicationController,
)
from voice_muffin.runtime.context_status import (
    CONTINUITY_ACTIVE_WINDOW_CHANGED,
    CONTINUITY_CHAIN_VALID,
    CONTINUITY_FOREGROUND_UNAVAILABLE,
    NO_CHAIN,
    RECORDED_SOURCES,
    ChainState,
    ContextStatus,
    classify_context_status,
    context_status_labels,
    is_not_sampled,
    not_sampled_status,
    with_continuity,
)
from voice_muffin.runtime.context_status_sampler import (
    HOLD_SPEECH,
    ContextStatusSampler,
)
from voice_muffin.runtime.coordinator import InteractionCoordinator
from voice_muffin.runtime.correction_controller import (
    CorrectionChoice,
    CorrectionController,
    CorrectionOffer,
    CorrectionOfferTarget,
    bind_correction_choices,
)
from voice_muffin.runtime.dictation_context import (
    DictationContextCandidate,
    DictationContextChain,
    DictationContextResolution,
    DictationInputCounts,
    continuity_lease_is_current,
    dictation_input_change_reason,
)
from voice_muffin.runtime.events import (
    ApplicationInteractionEvent,
    ApplicationSwitchResolved,
    CommandMatched,
    CommandOutcome,
    CommandProgramAdmission,
    CommandProgramOutcome,
    CommandProgramResolved,
    CommandProgramStepOutcome,
    CommandProgramStepSelected,
    CommandRejected,
    ContextCaptured,
    ContextStatusChanged,
    CorrectionLearningUpdated,
    CorrectionNotice,
    CorrectionOffered,
    CorrectionPicksChanged,
    CorrectionRecognitionResolved,
    CorrectionResolved,
    DictationContinuity,
    DirectiveProgramStepSelected,
    DirectiveStateEvidence,
    DirectiveStateOriginEvidence,
    DirectiveTimelineSegmentEvidence,
    DirectiveTimelineStepEvidence,
    EffectiveInsertionContextResolved,
    ExecutionObservationCaptured,
    FormattingDisputeResolved,
    GridEvent,
    LastDictationDisposition,
    LastDictationRecorded,
    LexiconChanged,
    LexiconPersistenceFailed,
    LexiconProposalDiscarded,
    MicChangeOrigin,
    MicStateChanged,
    MixedTextConsumed,
    MixedTextQuarantineChanged,
    PlanExecuted,
    PlanOutcome,
    PreviousDictationCommandResolved,
    ProgramStatus,
    ProgramStepStatus,
    ProgramTerminalStage,
    QualityCommandFallbackResolved,
    QualityRecognitionResolved,
    QualityRecognitionSuppressed,
    RecognitionArbitrated,
    RuntimeEvent,
    ShowModeChanged,
    ShowModeChangeReason,
    ShowRecognitionDisposition,
    ShowRecognitionResolved,
    ShowTargetsChanged,
    ShowTransitionRefused,
    TextTargetResolutionObserved,
    TimingLedgerRoute,
    UtteranceOutcome,
    UtteranceRecognized,
    UtteranceStatus,
)
from voice_muffin.runtime.explanation import ExplanationCollector
from voice_muffin.runtime.grid_controller import (
    GridAdmission,
    GridController,
    GridTransition,
    grid_transition_events,
)
from voice_muffin.runtime.guarded_text import (
    ExecutionMode,
    GuardedLiveTextRequest,
    GuardedLiveTextService,
    GuardedTextResult,
    TextDeliveryResult,
    TextDeliveryStatus,
    TextEffectDisposition,
    utf16_units,
)
from voice_muffin.runtime.last_dictation import (
    LAST_DICTATION_REASON_CLASSIFICATIONS,
    LastDictationLexiconEvidence,
    LastDictationReasonCode,
    LastDictationRecord,
    PhaseAGuardStage,
    PhaseARefusal,
    PhaseBGuardStage,
    PhaseBRefusal,
    RecordSelectionRequest,
    TransformedTarget,
    VerifiedTarget,
    before_tail_diagnostics,
    evaluate_phase_a_initial,
    evaluate_phase_a_readback,
    evaluate_phase_b_transform,
)
from voice_muffin.runtime.live_mixed_text import MixedTextQuarantine
from voice_muffin.runtime.mixed_text import (
    MixedTextConsumer,
    MixedTextConsumerAdmission,
    MixedTextHandoff,
    MixedTextOutcome,
    MixedTextPreparationFailure,
    PreparedMixedTextApplication,
    consumer_identity,
)
from voice_muffin.runtime.privacy import (
    stable_exception_code,
    transcript_for_debug,
    transcript_metadata,
)
from voice_muffin.runtime.show_controller import (
    ShowClickPreparation,
    ShowController,
    ShowControllerService,
    ShowTransitionRequest,
    ShowTransitionResult,
    ShowUtteranceAdmission,
    UnavailableShowController,
)
from voice_muffin.transcription.model import (
    AddedLexiconDecision,
    RawRangeProbe,
    RenderBasis,
    RenderReplay,
    TextInsertionProposal,
    TextJoin,
)
from voice_muffin.transcription.numbers import NumberRenderDecision
from voice_muffin.transcription.renderer import replay_render


class RecognizerLike(StreamingRecognizerAdapter, Protocol):
    """Compatibility name for the recognizer-neutral M13B1 adapter contract."""


class RecognizerFactory(Protocol):
    def __call__(
        self,
        config: AppConfig,
        sample_rate: int,
    ) -> StreamingRecognizerAdapter: ...


RecognizerAdapterFactory = RecognizerFactory


ProducerEvent = SpeechStart | SpeechFrame | HangoverStarted | SpeechEnd
MicChangeAction: TypeAlias = Literal["awake", "asleep", "toggle"]

_LAST_DICTATION_READBACK_RECHECK_MILLISECONDS = 40
_LAST_DICTATION_READBACK_RECHECK_SECONDS = (
    _LAST_DICTATION_READBACK_RECHECK_MILLISECONDS / 1000.0
)


class SpeechEventSource(Protocol):
    def __iter__(self) -> Iterator[ProducerEvent]: ...


class SpeechEndSource(SpeechEventSource, Protocol):
    """Compatibility name retained for pre-M13B1 callers."""


class StartableSpeechEventSource(SpeechEventSource, Protocol):
    def start(self) -> None: ...

    def stop(self) -> None: ...


class StartableSpeechEndSource(StartableSpeechEventSource, Protocol):
    """Compatibility name retained for pre-M13B1 callers."""


class ThreadFactory(Protocol):
    def __call__(
        self,
        *,
        target: Callable[[], None],
        name: str,
        daemon: bool = False,
    ) -> threading.Thread: ...


class SessionState(StrEnum):
    NEW = "new"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"


class SessionAlreadyStarted(RuntimeError):
    """Raised when start is called more than once on a one-shot session."""


class SessionStartCancelled(RuntimeError):
    """Raised when stop wins a race with session startup."""


class PendingUtteranceCounter:
    """Count queued and executing utterances through idempotent ownership leases."""

    def __init__(self) -> None:
        self._lock = threading.Condition()
        self._count = 0
        self._next_lease_id = 1
        self._admission_open = True
        self._leases: dict[int, PendingUtteranceLease] = {}

    @property
    def count(self) -> int:
        with self._lock:
            return self._count

    @property
    def pending_utterance_count(self) -> int:
        return self.count

    @property
    def admission_open(self) -> bool:
        with self._lock:
            return self._admission_open

    def acquire(self, owner_id: str) -> PendingUtteranceLease | None:
        with self._lock:
            return self._acquire_locked(owner_id)

    def close_admission(self) -> None:
        with self._lock:
            self._admission_open = False
            self._lock.notify_all()

    def wait_for_count(self, expected: int, timeout: float | None = None) -> bool:
        if expected < 0:
            raise ValueError("expected count must be non-negative")
        with self._lock:
            return self._lock.wait_for(lambda: self._count == expected, timeout=timeout)

    def revoke_owned(self, owner_id: str) -> int:
        """Revoke every lease owned by one stopped run and return the number revoked."""

        with self._lock:
            revoked = 0
            for lease_id, lease in tuple(self._leases.items()):
                if lease.owner_id != owner_id:
                    continue
                self._release_locked(lease)
                revoked += 1
            return revoked

    def owned_count(self, owner_id: str) -> int:
        with self._lock:
            return sum(lease.owner_id == owner_id for lease in self._leases.values())

    def _acquire_locked(self, owner_id: str) -> PendingUtteranceLease | None:
        if not self._admission_open:
            return None
        lease_id = self._next_lease_id
        self._next_lease_id += 1
        lease = PendingUtteranceLease(self, lease_id, owner_id)
        self._leases[lease_id] = lease
        self._count += 1
        self._lock.notify_all()
        return lease

    def _release(self, lease: PendingUtteranceLease) -> bool:
        with self._lock:
            return self._release_locked(lease)

    def _release_locked(self, lease: PendingUtteranceLease) -> bool:
        if lease._released:
            return False
        if self._leases.get(lease.lease_id) is not lease:
            raise RuntimeError("pending utterance lease registry is inconsistent")
        if self._count <= 0:
            raise RuntimeError("pending utterance count underflow")

        del self._leases[lease.lease_id]
        lease._released = True
        self._count -= 1
        self._lock.notify_all()
        return True


class PendingUtteranceLease:
    """One idempotent unit of pending-utterance ownership."""

    def __init__(
        self,
        counter: PendingUtteranceCounter,
        lease_id: int,
        owner_id: str,
    ) -> None:
        self._counter = counter
        self.lease_id = lease_id
        self.owner_id = owner_id
        self._released = False

    @property
    def released(self) -> bool:
        with self._counter._lock:
            return self._released

    @property
    def is_released(self) -> bool:
        return self.released

    def release(self) -> bool:
        return self._counter._release(self)


@dataclass(frozen=True)
class SessionStopResult:
    deadline_monotonic: float
    completed_monotonic: float
    revoked_pending_leases: int = 0
    timed_out_components: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def timed_out(self) -> bool:
        return bool(self.timed_out_components)


@dataclass(frozen=True)
class _QueuedSpeechEnd:
    event: SpeechEnd
    ticket: RecognitionTicket
    lease: PendingUtteranceLease
    show_admission: ShowUtteranceAdmission | None = None
    grid_admission: GridAdmission | None = None
    # Producer-side handoff instant, for the timing ledger's queue wait.
    enqueued_monotonic: float | None = None


@dataclass(frozen=True)
class _QueuedMicChange:
    action: MicChangeAction
    origin: MicChangeOrigin
    request_id: str


@dataclass(frozen=True)
class _QueuedShowChange:
    requested: ShowMode
    reason: ShowModeChangeReason
    transition_id: str


@dataclass(frozen=True)
class _QueuedShowCaptureCompletion:
    continuation_id: str


@dataclass(frozen=True)
class _QueuedShowStop:
    transition_id: str
    deadline_monotonic: float
    acknowledged: threading.Event
    timed_out: threading.Event


@dataclass(frozen=True)
class _WorkerStop:
    pass


_WORKER_STOP = _WorkerStop()


@dataclass
class _RunResources:
    recognizer: StreamingRecognizerAdapter | None = None
    recognition_manager: RecognitionManager | None = None
    quality_manager: QualityRecognitionManager | None = None
    audio_source: SpeechEndSource | None = None
    invalidation_source: InvalidationSource | None = None
    producer: threading.Thread | None = None
    worker: threading.Thread | None = None
    audio_stop_claimed: bool = False


@dataclass(frozen=True)
class _CommitDecision:
    utterance: UtteranceOutcome
    command: CommandOutcome | CommandProgramOutcome | None = None
    plan: PlanOutcome | CommandProgramOutcome | None = None
    mic_state: MicState | None = None
    show_mode: ShowMode | None = None
    grid_mode: GridMode | None = None
    terminal_events: tuple[RuntimeEvent, ...] = ()
    program_identity: ProgramExecutionIdentity | None = None
    transition_id: str | None = None
    pending_mixed_text: PreparedMixedTextApplication | None = None
    state_commit_receipt: StateCommitReceipt | None = None
    state_commit_attempted: bool = False
    state_publication_suppressed: bool = False


@dataclass(frozen=True)
class _PlanExecution:
    result: ExecutionResult
    plan_outcome: PlanOutcome
    mic_state: MicState | None
    show_mode: ShowMode | None
    events: tuple[RuntimeEvent, ...]
    grid_mode: GridMode | None = None
    state_commit_receipt: StateCommitReceipt | None = None
    state_commit_attempted: bool = False
    state_publication_suppressed: bool = False


@dataclass(frozen=True)
class _CorrectionPress:
    down: NativePointerEvent
    up: NativePointerEvent | None = None
    correlation_deadline: float | None = None
    down_confirmed: bool = False
    up_kind: Literal["accepted_up", "cancelled", "ignored_up", "scroll_up"] | None = None


@dataclass(frozen=True)
class _CorrectionWheel:
    event: NativePointerEvent
    correlation_deadline: float


@dataclass(frozen=True)
class _ProgramAdmissionFailure:
    step_index: int | None
    result: ExecutionResult
    reason: str | None = None


@dataclass(frozen=True)
class _PreparedProgramAdmission:
    program: UtteranceProgram
    consumer: MixedTextConsumer | None
    consumer_id: str | None
    requirements: ObservationRequirements
    observation_required: bool
    failure: _ProgramAdmissionFailure | None


@dataclass(frozen=True)
class _PreparedGuardedSpell:
    request: GuardedLiveTextRequest | None
    insertion_context: EffectiveInsertionContext | None
    refusal: str | None


@dataclass(frozen=True)
class _PreparedExactAdmission:
    last_dictation_target: VerifiedTarget | RecordSelectionRequest | None = None
    last_dictation_requirements: ObservationRequirements | None = None
    guarded_spell: _PreparedGuardedSpell | None = None


_PreparedCommandAdmission: TypeAlias = _PreparedProgramAdmission | _PreparedExactAdmission


@dataclass(frozen=True)
class _PendingPayloadSelection:
    declared_payload: DeclaredPayload
    immediate: PayloadSelection | None = None
    handle: ExplicitPayloadRecognitionHandle | None = None

    def __post_init__(self) -> None:
        if (self.immediate is None) == (self.handle is None):
            raise ValueError("pending payload selection requires exactly one source")


@dataclass(frozen=True)
class _PendingLastDictationUpdate:
    record: LastDictationRecord | None
    suppression: Literal[
        "suppressed_password",
        "suppressed_privacy",
        "suppressed_empty_intrinsic",
    ] | None = None

    def __post_init__(self) -> None:
        if (self.record is None) == (self.suppression is None):
            raise ValueError(
                "a pending last-dictation update requires a record or suppression"
            )

    @property
    def summary_update(self) -> LastDictationSummaryUpdate:
        return LastDictationSummaryUpdate(
            None if self.record is None else self.record.summary()
        )


@dataclass(frozen=True)
class _LastDictationMutationUpdate:
    record: LastDictationRecord | None
    disposition: LastDictationDisposition

    @property
    def summary_update(self) -> LastDictationSummaryUpdate:
        return LastDictationSummaryUpdate(
            None if self.record is None else self.record.summary()
        )


_HANDOFF_MAX_EVENTS = 64
_STOP_TIMEOUT_SECONDS = 2.0
_T = TypeVar("_T")


class CommandSession:
    """One-shot owner of audio production and serialized utterance transactions."""

    def __init__(
        self,
        config: AppConfig,
        specs: Iterable[CommandSpec],
        backend: PlatformBackend,
        recognizer_factory: RecognizerFactory | None = None,
        audio_source: SpeechEndSource | None = None,
        *,
        transcribe_only: bool = False,
        capture_selection: CaptureSelection | None = None,
        pending_counter: PendingUtteranceCounter | None = None,
        state_store: StateStore | None = None,
        generation: EnvironmentGenerationCounter | None = None,
        coordinator: InteractionCoordinator | None = None,
        capture_service: CaptureService | None = None,
        prefetcher: ContextPrefetcher | None = None,
        context_builder: ContextBuilder | None = None,
        invalidation_source: InvalidationSource | None = None,
        event_queue: queue.Queue[RuntimeEvent] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        perf_counter: Callable[[], float] = time.perf_counter,
        program_step_wait: Callable[[float], bool] | None = None,
        thread_factory: ThreadFactory = threading.Thread,
        stop_timeout_seconds: float = _STOP_TIMEOUT_SECONDS,
        handoff_max_events: int = _HANDOFF_MAX_EVENTS,
        context_slot_resolver: ContextSlotResolver | LegacyContextSlotResolver | None = None,
        recognition_manager: RecognitionManager | None = None,
        recognition_source: ImmediateSource = "general",
        recognition_frame_queue_capacity: int = 64,
        canonical_audio_store: CanonicalAudioStore | None = None,
        quality_manager: QualityRecognitionManager | None = None,
        mixed_text_consumer: MixedTextConsumer | None = None,
        execution_observation_service: ExecutionObservationService | None = None,
        guarded_text_service: GuardedLiveTextService | None = None,
        diagnostic_event_sink: Callable[[RuntimeEvent], None] | None = None,
        public_event_policy: SensitiveDebugPolicy | None = None,
        explanation_collector: ExplanationCollector | None = None,
        show_controller: ShowControllerService | None = None,
        grid_controller: GridController | None = None,
        lexicon_store: LexiconStore | None = None,
        lexicon_worker: LexiconProposalWorker | None = None,
        caret_anchor_provider: CaretAnchorProvider | None = None,
        correction_chooser_renderer: CorrectionChooserRenderer | None = None,
        application_store: ApplicationStore | None = None,
        application_renderer: ApplicationPromptRenderer | None = None,
    ) -> None:
        if stop_timeout_seconds <= 0:
            raise ValueError("stop_timeout_seconds must be positive")
        if handoff_max_events <= 0:
            raise ValueError("handoff_max_events must be positive")
        if recognition_frame_queue_capacity <= 0:
            raise ValueError("recognition_frame_queue_capacity must be positive")
        if program_step_wait is not None and not callable(program_step_wait):
            raise TypeError("program_step_wait must be callable or None")
        if public_event_policy is not None and not isinstance(public_event_policy, SensitiveDebugPolicy):
            raise TypeError("public_event_policy must be a SensitiveDebugPolicy or None")
        if show_controller is not None and not callable(
            getattr(show_controller, "request_transition", None)
        ):
            raise TypeError("show_controller must implement request_transition")

        self.config = config
        self.specs = tuple(specs)
        self._grid_controller = grid_controller or GridController(config.grid, GridRenderer(None))
        self._grid_parser = GridCodeParser(config.number_catalog)
        self._overlay_controls = overlay_control_phrases(self.specs)
        # Derived from the effective commands, like every other modal control.
        self._mode_controls = mode_control_phrases(self.specs)
        self._show_off_phrases = show_off_phrases(self.specs)
        self.backend = backend
        self.recognizer_factory = recognizer_factory
        self.events = event_queue if event_queue is not None else queue.Queue()
        self.transcribe_only = transcribe_only
        self.dropped_speech_events = 0

        self._monotonic = monotonic
        self._perf_counter = perf_counter
        self._thread_factory = thread_factory
        self._stop_timeout_seconds = stop_timeout_seconds
        self._handoff_max_events = handoff_max_events
        self._recognition_frame_queue_capacity = recognition_frame_queue_capacity
        self._audio_source_seed = audio_source
        self._capture_selection = capture_selection
        self._injected_invalidation_source = invalidation_source
        self._supported_groups = _sample_supported_groups(backend)
        self._backend_info = _sample_backend_info(backend)

        self._generation = generation or EnvironmentGenerationCounter()
        self._state_store = state_store or StateStore(
            recent_actions_history=config.context.recent_actions_history
        )
        self._coordinator = coordinator or InteractionCoordinator(
            self._generation,
            monotonic=monotonic,
        )
        self._capture_service = capture_service or CaptureService(
            backend,
            self._generation,
            max_capture_threads=config.context.max_capture_threads,
            monotonic=monotonic,
        )
        self._prefetcher = prefetcher or ContextPrefetcher(
            self._capture_service,
            backend,
            self._generation,
            self._supported_groups,
            capture_timeout_ms=config.context.capture_timeout_ms,
            max_prefetch_age_ms=config.context.max_prefetch_age_ms,
            monotonic=monotonic,
        )
        # The environment's store when there is one; otherwise the built-in
        # entries as shipped, and nothing can be taught or remembered.
        self._application_store = application_store
        self._builtin_applications = ApplicationCatalog.from_builtin(
            config.application_catalog
        )
        # Set by an edit made elsewhere (the Applications window); the worker
        # republishes switch names on its own thread.
        self._application_publish_pending = threading.Event()
        builder_prefetcher = self._prefetcher if config.context.speculative else None
        self._context_builder = context_builder or ContextBuilder(
            self._capture_service,
            self._generation,
            self._state_store,
            self._supported_groups,
            prefetcher=builder_prefetcher,
            enabled=config.context.enabled,
            capture_timeout_ms=config.context.capture_timeout_ms,
            monotonic=monotonic,
            app_rules=self._application_rules,
        )
        self._pending_counter = pending_counter or PendingUtteranceCounter()
        self._canonical_audio_store = canonical_audio_store or CanonicalAudioStore()
        self._mixed_text_consumer = mixed_text_consumer
        self._guarded_text_service = guarded_text_service or GuardedLiveTextService(
            backend,
            config.actions,
            backend_info=self._backend_info,
            allow_unknown_editability=(config.insertion.allow_unknown_editability),
            monotonic=monotonic,
        )
        if self._guarded_text_service.backend is not backend:
            raise ValueError("guarded text service must retain the session backend")
        self._mixed_text_quarantine: MixedTextQuarantine | None = None
        self._mixed_text_quarantine_lock = threading.Lock()
        self._directive_interpreter = DirectiveStateInterpreter(config.directive_catalog)
        self._execution_observation_service = (
            execution_observation_service
            or ExecutionObservationService(
                self._capture_service,
                self._generation,
                self._state_store,
                self._supported_groups,
                capabilities=self._backend_info.capabilities,
                enabled=config.context.enabled,
                capture_timeout_ms=config.context.capture_timeout_ms,
                monotonic=monotonic,
                app_rules=self._application_rules,
            )
        )
        self._run_id = uuid4().hex
        self._correction_controller = CorrectionController(self._run_id)
        self._correction_pointer_cursor = 0
        self._correction_seen_mouse_buttons = 0
        self._correction_seen_wheels = 0
        # Presses awaiting correlation, in native order: the column view stays
        # open after a pick, so several may be in flight (C124).
        self._correction_presses: list[_CorrectionPress] = []
        self._correction_wheels: list[_CorrectionWheel] = []
        # The last accepted alternative click (choice index, input time), for
        # the double-click rule, and how many second clicks it dropped (C129).
        self._correction_last_click: tuple[int, int] | None = None
        self._correction_double_clicks_dropped = 0
        self._correction_pending_choices: list[tuple[CorrectionChooserChoice, float]] = []
        self._correction_pending_observations: list[
            tuple[CorrectionChooserInputObservation, float]
        ] = []
        self._caret_anchor_provider = caret_anchor_provider or UnavailableCaretAnchorProvider()
        self._correction_chooser_renderer = (
            correction_chooser_renderer or UnavailableCorrectionChooserRenderer()
        )
        self._application_renderer = application_renderer or ApplicationChooserPrompt(
            create_correction_chooser_renderer(
                replace(config.lexicon.chooser, max_choices=max(3, config.lexicon.chooser.max_choices)),
                live=self._backend_info.effect_mode == "live",
            )
        )
        self._application_controller = ApplicationController(
            self._switch_names, self._application_renderer, self.specs,
            save=self._save_switch_name,
            can_listen=self._application_naming_available,
            publish=self._publish_application_preferences,
            emit=self._emit, max_words=config.recognition.bias_context_max_dynamic_words,
            monotonic=self._monotonic,
        )
        self._microphone_controls = microphone_control_phrases(self.specs)
        self._show_controller = show_controller or UnavailableShowController()
        self._show_epoch_lock = threading.Lock()
        self._show_mode_epoch = 0
        # Initialize lazily at the first real routing sample so construction does
        # not consume observable StateStore snapshots used by race diagnostics.
        self._recognition_routing_mode: RecognitionRoutingMode | None = None
        self._recognition_routing_generation = 0
        controller_extension = cast(Any, self._show_controller)
        if hasattr(controller_extension, "synchronize"):
            controller_extension.synchronize(
                self._state_store.snapshot().voice_muffin.show_mode,
                mode_epoch=self._show_mode_epoch,
                routing_generation=self._recognition_routing_generation,
            )
        self._last_state_commit_receipt: StateCommitReceipt | None = None
        self._last_dictation: LastDictationRecord | None = None
        # Session-private and kept in lockstep with _last_dictation: set and
        # replaced with it, cleared with it, and dropped when a `that`
        # transform rewrites the text (M128 detail 5).
        self._last_dictation_lexicon: LastDictationLexiconEvidence | None = None
        # The displayed `correct that` offer still owed its one learning update
        # (M132), with the counting basis it was offered under. Whichever
        # terminal path runs first takes it, so every later one is a no-op.
        self._correction_learning_pending: CorrectionOffer | None = None
        self._correction_learning_basis: CountingBasis | None = None
        self._dictation_context_chain: DictationContextChain | None = None
        self._dictation_context_unavailable_reason: str | None = None
        # Last published advisory status and the chain object it reflects, so
        # continuity notices fire only when the chain itself changed.
        self._context_status_lock = threading.Lock()
        self._last_context_status: ContextStatus | None = None
        self._last_context_status_event: ContextStatusChanged | None = None
        self._context_status_chain: DictationContextChain | None = None
        # M123 sampler; created at startup only when sampling is on and the
        # invalidation source started.
        self._context_status_sampler: ContextStatusSampler | None = None

        self._stop_requested = threading.Event()
        self._program_step_wait = (
            self._stop_requested.wait
            if program_step_wait is None
            else program_step_wait
        )
        self._handoff: queue.Queue[
            _QueuedSpeechEnd
            | _QueuedMicChange
            | _QueuedShowChange
            | _QueuedShowCaptureCompletion
            | _QueuedShowStop
            | _WorkerStop
        ] = queue.Queue(
            maxsize=handoff_max_events
        )
        self._lifecycle_condition = threading.Condition()
        self._lifecycle_state = SessionState.NEW
        self._startup_failure: BaseException | None = None
        self._startup_diagnostics: list[str] = []
        self._startup_step_active = False
        self._teardown_claimed = False
        self._stop_deadline: float | None = None
        self._stop_result: SessionStopResult | None = None
        self._run = _RunResources()
        self._worker_errors: list[str] = []
        self._show_completion_overflow: queue.SimpleQueue[str] = queue.SimpleQueue()
        if hasattr(controller_extension, "bind_continuation_notifier"):
            controller_extension.bind_continuation_notifier(
                self._enqueue_show_capture_completion
            )
        self._show_stop_signal_lock = threading.Lock()
        self._show_stop_enqueued = False
        self._show_stop_acknowledged: threading.Event | None = None
        self._show_stop_timed_out: threading.Event | None = None
        self._worker_stop_enqueued = False
        self._privacy_lock = threading.Lock()
        self._diagnostic_contexts: dict[str, ContextSnapshot] = {}
        self._diagnostic_event_sink = diagnostic_event_sink
        # Queue consumers choose their own local display policy without adding
        # a diagnostic sink callback to the latency-sensitive utterance path.
        # Ordinary event consumers inherit the same authored output setting as Copy.
        self._public_event_policy = public_event_policy or config.debug.sensitive_policy
        explanation = config.explanation
        self._explanation_collector = (
            explanation_collector
            or ExplanationCollector(
                retention_count=explanation.retention_count,
                entry_cap=explanation.entry_cap,
                pending_event_queue_bound=(
                    explanation.pending_event_queue_bound
                ),
            )
        )
        self._recognition_profile = RecognizerProfile(
            source=recognition_source,
            sample_rate=config.audio.sample_rate,
            channels=config.audio.channels,
            sample_width_bytes=config.audio.sample_width_bytes,
        )
        self._recognition_manager = recognition_manager
        self._quality_manager = quality_manager
        if quality_manager is not None:
            quality_manager.set_suppressed_result_callback(self._emit_suppressed_quality_result)
        self._candidate_arbitrator = CandidateArbitrator()

        # Preserve the Phase 1 private seams for callers that inspect or join them.
        self._recognizer: StreamingRecognizerAdapter | None = None
        self._audio_source: SpeechEndSource | None = audio_source
        self._producer: threading.Thread | None = None
        self._thread: threading.Thread | None = None

        auto_release_modifiers = cast(
            tuple[ModifierName, ...],
            config.commands.auto_release_modifiers,
        )
        from voice_muffin.phonetics.pronunciation import PronunciationService

        pronunciation_service = PronunciationService(config.phonetics)
        self._overlay_navigation_resolvers: dict[RecognitionRoutingMode, CommandResolver] = {}
        # From every effective command: a disabled spelling command frees its words.
        reserved_spell_ids = enabled_reserved_spell_ids(spec.id for spec in self.specs)
        if config.commands.overlay_navigation_enabled:
            overlay_routes: tuple[StickyOverlayRoute, ...] = ("grid_sticky", "show_sticky")
            for route in overlay_routes:
                self._overlay_navigation_resolvers[route] = CommandResolver(
                    overlay_navigation_specs(self.specs, route),
                    auto_release_modifiers,
                    self._backend_info.capabilities,
                    program_max_steps=config.recognition.program_max_steps,
                    program_max_segmentations=config.recognition.program_max_segmentations,
                    directive_specs=(),
                    configuration_generation=config.configuration_generation,
                    reserved_spell_ids=reserved_spell_ids,
                )
        self._resolvers: dict[MicState, CommandResolver] = {
            "awake": CommandResolver(
                specs_by_listens_when(self.specs, {"awake", "always"}),
                auto_release_modifiers,
                self._backend_info.capabilities,
                context_slot_resolver,
                program_max_steps=config.recognition.program_max_steps,
                program_max_segmentations=(config.recognition.program_max_segmentations),
                directive_catalog=config.directive_catalog,
                target_context_chars=config.actions.target_context_chars,
                configuration_generation=config.configuration_generation,
                pronunciation_service=pronunciation_service,
                reserved_spell_ids=reserved_spell_ids,
            ),
            "asleep": CommandResolver(
                specs_by_listens_when(self.specs, {"asleep", "always"}),
                auto_release_modifiers,
                self._backend_info.capabilities,
                context_slot_resolver,
                program_max_steps=config.recognition.program_max_steps,
                program_max_segmentations=(config.recognition.program_max_segmentations),
                directive_catalog=config.directive_catalog,
                target_context_chars=config.actions.target_context_chars,
                configuration_generation=config.configuration_generation,
                pronunciation_service=pronunciation_service,
                reserved_spell_ids=reserved_spell_ids,
            ),
        }
        self.pronunciation_service = pronunciation_service
        if lexicon_worker is not None and not isinstance(
            lexicon_worker, LexiconProposalWorker
        ):
            raise TypeError("lexicon_worker must be a LexiconProposalWorker or None")
        # Set before the store callback below, which reads it on any edit.
        self._lexicon_worker = lexicon_worker
        self._lexicon_binding: int | None = None
        self._lexicon_store = lexicon_store
        self._publish_application_preferences()
        if application_store is not None:
            application_store.set_change_callback(self._application_publish_pending.set)
            names_file = application_store.snapshot().switch_names_file
            if not names_file.usable:
                self._emit(ApplicationInteractionEvent(
                    "store_unavailable", recognized=names_file.error,
                ))
        if lexicon_store is not None:
            # One service per session: the lexicon reuses its cache and its
            # failure latch instead of initializing a second native backend.
            lexicon_store.attach_pronunciation_service(pronunciation_service)
            lexicon_store.set_change_callback(self._publish_lexicon_change)
            lexicon_store.set_persistence_callback(self._publish_lexicon_persistence)
            findings = lexicon_store.load_findings()
            if findings.has_findings:
                # Orphans, a counting-basis reset, or an unusable learned
                # store are reported once per session, not silently absorbed.
                self._emit(
                    self._lexicon_changed_event(
                        lexicon_store.snapshot(), "loaded", findings
                    )
                )
        if lexicon_worker is not None:
            # The worker outlives sessions; this session is one binding of it.
            # Bound after the service is attached, so its warm start warms
            # this session's service.
            self._lexicon_binding = lexicon_worker.bind(self._publish_lexicon_discard)

    @property
    def lexicon_store(self) -> LexiconStore | None:
        return self._lexicon_store

    def _lexicon_changed_event(
        self,
        snapshot: LexiconSnapshot,
        reason: LexiconChangeReason,
        details: LexiconChangeDetails,
    ) -> LexiconChanged:
        store = self._lexicon_store
        # Only the session holds both layers: the store knows the user file and
        # AppConfig knows the shipped catalog, so shadowing is resolved here.
        effective = snapshot.effective_replacements(self.config.replacement_catalog)
        return LexiconChanged(
            generation=snapshot.generation.value,
            reason=reason,
            data_dir="" if store is None else str(store.data_dir),
            vocabulary_entries=len(snapshot.vocabulary),
            replacement_entries=len(snapshot.replacements),
            load_errors=snapshot.load_errors,
            shadowed_forms=effective.shadowed,
            customized_builtins=tuple(
                value.id for value in snapshot.builtin_changes.overrides
            ),
            disabled_builtins=tuple(sorted(snapshot.builtin_changes.disabled)),
            stale_builtins=details.stale_builtins,
            corrections_entries=details.corrections_entries,
            corrections_status=details.corrections_status,
            corrections_reset_fields=details.reset_fields,
            withheld_orphans=details.withheld_orphans,
            withheld_linked=details.withheld_linked,
            cascaded_corrections=details.cascaded,
            refreshed_entries=details.refreshed_entries,
            corrections_over_capacity=details.over_capacity,
            corrections_detail=details.detail,
            validity_revision=snapshot.validity_revision,
        )

    def _publish_lexicon_change(
        self,
        snapshot: LexiconSnapshot,
        reason: LexiconChangeReason,
    ) -> None:
        store = self._lexicon_store
        # A learning publication is reported by its `correction_learning`
        # event, which is ordered after `executed`; emitting here would print
        # before the edit it resulted from.
        if reason != "learned":
            self._emit(
                self._lexicon_changed_event(
                    snapshot,
                    reason,
                    LexiconChangeDetails() if store is None else store.last_change,
                )
            )
        worker = self._lexicon_worker
        if worker is not None:
            # New entries may need the native backend; warm it now rather than
            # inside the next dictation's deadline. This never blocks.
            worker.warm_start()

    def _publish_lexicon_persistence(self, failure: PersistenceFailure) -> None:
        """Report a failed learned-store save; runs on the save thread."""

        self._emit(
            LexiconPersistenceFailed(
                store=failure.store,
                path=failure.path,
                revision=failure.revision,
                error=failure.error,
            )
        )

    def _publish_lexicon_discard(self, proposal_id: str, elapsed_ms: float) -> None:
        """Report a proposal that finished after its dictation stopped waiting."""

        self._emit(
            LexiconProposalDiscarded(
                proposal_id=proposal_id,
                elapsed_ms=elapsed_ms,
            )
        )

    def _detach_lexicon_store(self) -> None:
        worker = self._lexicon_worker
        binding = self._lexicon_binding
        if worker is not None and binding is not None:
            # A late result of this session must never reach the next one.
            worker.unbind(binding)
            self._lexicon_binding = None
        store = self._lexicon_store
        if store is None:
            return
        # The store outlives the session, so a stopped session must stop
        # borrowing its service and stop claiming its change notifications.
        store.set_change_callback(None)
        store.set_persistence_callback(None)
        store.attach_pronunciation_service(None)
        # Usage counts are kept in memory; hand them to the writer at stop.
        store.request_save()

    @property
    def lifecycle_state(self) -> SessionState:
        with self._lifecycle_condition:
            return self._lifecycle_state

    @property
    def state(self) -> SessionState:
        return self.lifecycle_state

    def pause_at_boundary(self, deadline: float, cancelled: Callable[[], bool]) -> None:
        """Stop admission after SpeechEnd and let admitted edits finish before a modal switch."""
        source = self._audio_source
        if not isinstance(source, _AudioEndpointSource):
            raise TypeError("No pausable audio source")
        source.pause.set()
        while not source.paused.is_set() or self.pending_utterance_count:
            if cancelled() or time.monotonic() >= deadline:
                source.pause.clear()
                raise RuntimeError("Speech did not drain or model switch cancelled")
            time.sleep(0.02)

    @property
    def pending_utterance_count(self) -> int:
        return self._pending_counter.count

    @property
    def pending_counter(self) -> PendingUtteranceCounter:
        return self._pending_counter

    @property
    def state_store(self) -> StateStore:
        return self._state_store

    @property
    def last_state_commit_receipt(self) -> StateCommitReceipt | None:
        return self._last_state_commit_receipt

    @property
    def last_dictation(self) -> LastDictationRecord | None:
        return self._last_dictation

    @property
    def last_dictation_lexicon(self) -> LastDictationLexiconEvidence | None:
        """Lexicon evidence for the current last-dictation record, if any."""

        return self._last_dictation_lexicon

    @property
    def dictation_context_chain(self) -> DictationContextChain | None:
        return self._dictation_context_chain

    @property
    def last_context_status(self) -> ContextStatus | None:
        with self._context_status_lock:
            return self._last_context_status

    @property
    def context_status_sampler(self) -> ContextStatusSampler | None:
        return self._context_status_sampler

    @property
    def coordinator(self) -> InteractionCoordinator:
        return self._coordinator

    @property
    def context_builder(self) -> ContextBuilder:
        return self._context_builder

    @property
    def capture_service(self) -> CaptureService:
        return self._capture_service

    @property
    def audio_capture(self) -> AudioCaptureService | None:
        source = self._audio_source
        return source.capture if isinstance(source, _AudioEndpointSource) else None

    @property
    def prefetcher(self) -> ContextPrefetcher:
        return self._prefetcher

    @property
    def supported_capture_groups(self) -> frozenset[CaptureGroup]:
        return self._supported_groups

    @property
    def mic_state(self) -> MicState:
        return self._state_store.snapshot().voice_muffin.mic_state

    @property
    def show_mode(self) -> ShowMode:
        return self._state_store.snapshot().voice_muffin.show_mode

    @property
    def show_mode_epoch(self) -> int:
        with self._show_epoch_lock:
            return self._show_mode_epoch

    @property
    def recognition_routing_mode(self) -> RecognitionRoutingMode:
        mode, _generation = self._sample_recognition_routing()
        return mode

    @property
    def recognition_routing_generation(self) -> int:
        _mode, generation = self._sample_recognition_routing()
        return generation

    @property
    def show_controller(self) -> ShowControllerService:
        return self._show_controller

    def request_mic_change(
        self,
        action: MicChangeAction,
        *,
        origin: MicChangeOrigin,
    ) -> bool:
        """Non-blockingly enqueue one worker-serialized mic-state request."""

        if not isinstance(action, str):
            raise TypeError("mic-change action must be a string")
        if action not in {"awake", "asleep", "toggle"}:
            raise ValueError(f"unsupported mic-change action: {action!r}")
        if not isinstance(origin, str):
            raise TypeError("mic-change origin must be a string")
        if origin not in {"command", "hotkey", "gui", "api"}:
            raise ValueError(f"unsupported mic-change origin: {origin!r}")

        # Lifecycle and queue admission share this short critical section so a
        # caller either wins before STOPPING or observes that admission closed.
        with self._lifecycle_condition:
            if self._lifecycle_state is not SessionState.RUNNING:
                return False
            worker = self._run.worker
            if worker is None or not worker.is_alive():
                return False
            try:
                self._handoff.put_nowait(
                    _QueuedMicChange(
                        action=action,
                        origin=origin,
                        request_id=uuid4().hex,
                    )
                )
            except queue.Full:
                return False
        return True

    def request_show_transition(
        self,
        mode: ShowMode,
        *,
        reason: ShowModeChangeReason,
    ) -> str | None:
        """Enqueue one non-utterance Show lifecycle request."""

        if mode not in {"off", "transient", "sticky"}:
            raise ValueError(f"unsupported requested Show mode: {mode!r}")
        transition_id = self._new_show_transition_id()
        # Lifecycle and queue admission share the mic-control critical section.
        with self._lifecycle_condition:
            if self._lifecycle_state is not SessionState.RUNNING:
                return None
            worker = self._run.worker
            if worker is None or not worker.is_alive():
                return None
            try:
                self._handoff.put_nowait(
                    _QueuedShowChange(mode, reason, transition_id)
                )
            except queue.Full:
                return None
        return transition_id

    def request_show_change(
        self,
        mode: ShowMode,
        *,
        reason: ShowModeChangeReason,
    ) -> bool:
        """Boolean compatibility wrapper for external control surfaces."""

        return self.request_show_transition(mode, reason=reason) is not None

    def _enqueue_show_capture_completion(self, continuation_id: str) -> None:
        """Hand one opaque completion token to the serialized session worker."""

        item = _QueuedShowCaptureCompletion(continuation_id)
        with self._lifecycle_condition:
            if self._lifecycle_state is not SessionState.RUNNING:
                return
            worker = self._run.worker
            if worker is None or not worker.is_alive():
                return
            try:
                self._handoff.put_nowait(item)
            except queue.Full:
                # A full bounded queue already guarantees a worker wake-up. Keep
                # the token off-thread, then append it at the tail after space opens.
                self._show_completion_overflow.put(continuation_id)

    def _flush_show_completion_overflow(self) -> None:
        """Append deferred capture tokens without overtaking queued speech."""

        while True:
            try:
                continuation_id = self._show_completion_overflow.get_nowait()
            except queue.Empty:
                return
            try:
                self._handoff.put_nowait(
                    _QueuedShowCaptureCompletion(continuation_id)
                )
            except queue.Full:
                self._show_completion_overflow.put(continuation_id)
                return

    @property
    def worker_errors(self) -> tuple[str, ...]:
        return tuple(self._worker_errors)

    @property
    def startup_diagnostics(self) -> tuple[str, ...]:
        return tuple(self._startup_diagnostics)

    @property
    def recognition_manager(self) -> RecognitionManager | None:
        return self._recognition_manager

    @property
    def quality_manager(self) -> QualityRecognitionManager | None:
        return self._quality_manager

    @property
    def mixed_text_consumer(self) -> MixedTextConsumer | None:
        return self._mixed_text_consumer

    @property
    def execution_observation_service(self) -> ExecutionObservationService:
        return self._execution_observation_service

    @property
    def mixed_text_quarantine(self) -> MixedTextQuarantine | None:
        with self._mixed_text_quarantine_lock:
            return self._mixed_text_quarantine

    def reset_mixed_text_quarantine(self) -> MixedTextQuarantine | None:
        """Explicitly clear an invariant quarantine after human reconciliation."""

        resolved = self._resolve_mixed_text_quarantine()
        if resolved is not None and resolved.reason == "commit_receipt_unresolved":
            self._emit_mixed_text_quarantine_event(
                resolved,
                action="explicit_reset_refused",
            )
            return resolved
        with self._mixed_text_quarantine_lock:
            previous = self._mixed_text_quarantine
            self._mixed_text_quarantine = None
        if previous is not None:
            self._emit_mixed_text_quarantine_event(
                previous,
                action="explicit_reset_exit",
            )
        return previous

    def _resolve_mixed_text_quarantine(
        self,
    ) -> MixedTextQuarantine | None:
        with self._mixed_text_quarantine_lock:
            quarantine = self._mixed_text_quarantine
        if quarantine is None or quarantine.reason != "commit_receipt_unresolved":
            return quarantine
        try:
            receipt = self._state_store.receipt_for(quarantine.transaction_id)
        except Exception:
            return quarantine
        if receipt is None:
            return quarantine
        with self._mixed_text_quarantine_lock:
            if self._mixed_text_quarantine is not quarantine:
                return self._mixed_text_quarantine
            if receipt.committed:
                self._mixed_text_quarantine = None
                replacement = None
            else:
                replacement = replace(
                    quarantine,
                    reason="post_effect_prepared_root_conflict",
                )
                self._mixed_text_quarantine = replacement
        if replacement is None:
            self._emit_mixed_text_quarantine_event(
                quarantine,
                action="receipt_resolved_exit",
            )
            return None
        self._emit_mixed_text_quarantine_event(
            replacement,
            action="receipt_rejected_transition",
            previous_reason=quarantine.reason,
        )
        return replacement

    def start(self) -> None:
        with self._lifecycle_condition:
            if self._lifecycle_state is SessionState.STARTING:
                self._lifecycle_condition.wait_for(
                    lambda: self._lifecycle_state is not SessionState.STARTING
                )
                failure = self._startup_failure
                if failure is not None:
                    raise failure
                raise SessionAlreadyStarted("CommandSession is one-shot and already started")
            if self._lifecycle_state is not SessionState.NEW:
                failure = self._startup_failure
                if failure is not None:
                    raise failure
                raise SessionAlreadyStarted("CommandSession is one-shot and already started")

            self._lifecycle_state = SessionState.STARTING
            self._lifecycle_condition.notify_all()

        try:
            self._perform_startup()
        except BaseException as exc:
            failure, owns_teardown = self._publish_startup_failure(exc)
            if owns_teardown:
                self._teardown()
            else:
                self._wait_for_stopped()
            if failure is exc:
                raise
            raise failure from exc

        with self._lifecycle_condition:
            if self._lifecycle_state is SessionState.STARTING:
                self._lifecycle_state = SessionState.RUNNING
                self._lifecycle_condition.notify_all()
                return
            failure = self._startup_failure or SessionStartCancelled(
                "session startup was cancelled"
            )

        self._wait_for_stopped()
        raise failure

    def stop(self, timeout: float | None = None) -> SessionStopResult:
        budget = self._stop_timeout_seconds if timeout is None else timeout
        if budget <= 0:
            raise ValueError("stop timeout must be positive")

        now = self._monotonic()
        owns_teardown = False
        with self._lifecycle_condition:
            if self._lifecycle_state is SessionState.STOPPED:
                assert self._stop_result is not None
                return self._stop_result

            if self._lifecycle_state is SessionState.STOPPING:
                deadline = self._stop_deadline
                assert deadline is not None
            else:
                previous = self._lifecycle_state
                self._lifecycle_state = SessionState.STOPPING
                deadline = now + budget
                self._stop_deadline = deadline
                if previous is SessionState.STARTING and self._startup_failure is None:
                    self._startup_failure = SessionStartCancelled(
                        "stop requested while session startup was in progress"
                    )
                if not self._teardown_claimed:
                    self._teardown_claimed = True
                    owns_teardown = True
                self._lifecycle_condition.notify_all()

        self._stop_requested.set()
        if owns_teardown:
            return self._teardown()
        return self._wait_for_stopped(deadline)

    def join(self, timeout: float | None = None) -> None:
        deadline = None if timeout is None else self._monotonic() + max(0.0, timeout)
        with self._lifecycle_condition:
            threads = (self._run.producer, self._run.worker)
        for thread in threads:
            if thread is None or thread is threading.current_thread():
                continue
            remaining = None if deadline is None else max(0.0, deadline - self._monotonic())
            thread.join(timeout=remaining)

    def process_speech_end(
        self,
        event: SpeechEnd,
        ticket: RecognitionTicket,
        *,
        show_admission: ShowUtteranceAdmission | None = None,
        grid_admission: GridAdmission | None = None,
    ) -> UtteranceOutcome:
        """Consume an already-published streaming ticket in one transaction."""

        self._canonical_audio_store.try_retain_speech_end(event)
        try:
            with self._coordinator.resolve_utterance(event.utterance_id):
                return self._process_transaction(
                    event,
                    ticket,
                    show_admission=show_admission,
                    grid_admission=grid_admission,
                )
        finally:
            self._canonical_audio_store.release_retained(
                event.utterance_id,
                "direct_process_exit",
            )

    @property
    def canonical_audio_store(self) -> CanonicalAudioStore:
        return self._canonical_audio_store

    def canonical_audio_diagnostics(self) -> CanonicalAudioStoreDiagnostics:
        return self._canonical_audio_store.diagnostics()

    @property
    def explanation_collector(self) -> ExplanationCollector:
        return self._explanation_collector

    def lease_canonical_audio(self, utterance_id: str) -> CanonicalAudioLease:
        return self._canonical_audio_store.lease(utterance_id)

    def _perform_startup(self) -> None:
        try:
            self._explanation_collector.start()
        except Exception as exc:
            # Explanation diagnostics are optional and cannot prevent the
            # command/audio authorities from starting.
            self._worker_errors.append(
                f"explanation collector start: {_exception_details(exc)}"
            )
        manager = self._recognition_manager
        if manager is None:
            recognizer_factory = self.recognizer_factory
            if recognizer_factory is None:
                raise ValueError("a recognizer adapter factory or recognition manager is required")
            recognizer = self._startup_step(
                lambda: recognizer_factory(self.config, self.config.audio.sample_rate),
                self._publish_recognizer,
            )
            manager = StreamingRecognitionManager(
                recognizer,
                self._recognition_profile,
                finalize_timeout_ms=self.config.recognition.stream_finalize_timeout_ms,
                frame_queue_capacity=self._recognition_frame_queue_capacity,
                casing_repair=build_casing_repair(
                    self.config.casing_lexicon,
                    enabled=self.config.recognition.casing.enabled,
                ),
                monotonic=self._monotonic,
                perf_counter=self._perf_counter,
                thread_factory=self._thread_factory,
            )

        self._startup_step(
            lambda: self._start_recognition_manager(manager),
            self._publish_recognition_manager,
            cleanup=self._stop_provisional_recognition_manager,
        )

        quality_manager = self._quality_manager
        if quality_manager is not None:
            try:
                self._startup_step(
                    lambda: self._start_quality_manager(quality_manager),
                    self._publish_quality_manager,
                    cleanup=self._stop_provisional_quality_manager,
                )
            except SessionStartCancelled:
                raise
            except Exception as exc:
                # Q0 is optional relative to the immediate routing authority.
                # Its startup failure must not prevent microphone admission.
                self._startup_diagnostics.append(
                    "quality recognition unavailable; using general fallback: "
                    f"{_exception_details(exc)}"
                )
                self._quality_manager = None

        self._publish_application_preferences()
        self._bootstrap_window_vocabulary(manager)
        self._grid_controller.start()

        controller_extension = cast(Any, self._show_controller)
        if hasattr(controller_extension, "start"):
            try:
                show_diagnostics = controller_extension.start()
            except Exception as exc:
                # Show is optional at session startup; activation reports the
                # same typed degradation without blocking ordinary dictation.
                self._startup_diagnostics.append(
                    "Show controller unavailable: " + _exception_details(exc)
                )
            else:
                last_failure = getattr(show_diagnostics, "last_failure", "")
                if last_failure:
                    self._startup_diagnostics.append(
                        "Show controller degraded: " + str(last_failure)
                    )

        source = self._audio_source_seed or _AudioEndpointSource(
            self.config, self._capture_selection,
        )
        # Retain provisional capture for cleanup if a driver rejects both start and close.
        self._audio_source = source
        self._startup_step(
            lambda: self._start_audio_source(source),
            self._publish_audio_source,
            cleanup=lambda provisional, deadline: self._stop_provisional_audio(provisional),
        )

        if self._should_start_invalidation():
            self._startup_step(
                self._start_invalidation_source,
                self._publish_invalidation_source,
                cleanup=self._stop_provisional_invalidation,
            )

        if self._context_status_sampling_requested():
            self._startup_step(
                self._start_context_status_sampler,
                self._publish_context_status_sampler,
                cleanup=self._stop_provisional_context_status_sampler,
            )

        producer = self._thread_factory(
            target=self._run_producer,
            name="voice-muffin-audio",
            daemon=False,
        )
        self._startup_step(
            lambda: self._start_thread(producer),
            self._publish_producer,
            cleanup=self._join_provisional_thread,
        )

        worker = self._thread_factory(
            target=self._run_worker,
            name="voice-muffin-session",
            daemon=False,
        )
        self._startup_step(
            lambda: self._start_thread(worker),
            self._publish_worker,
            cleanup=self._join_provisional_thread,
        )

    def _startup_step(
        self,
        action: Callable[[], _T],
        publish: Callable[[_T], None],
        cleanup: Callable[[_T, float | None], None] | None = None,
    ) -> _T:
        with self._lifecycle_condition:
            self._require_starting_locked()
            self._startup_step_active = True
            self._lifecycle_condition.notify_all()

        try:
            value = action()
        except BaseException:
            with self._lifecycle_condition:
                self._startup_step_active = False
                self._lifecycle_condition.notify_all()
            raise

        accepted = False
        deadline: float | None
        try:
            with self._lifecycle_condition:
                self._startup_step_active = False
                if self._lifecycle_state is SessionState.STARTING:
                    publish(value)
                    accepted = True
                deadline = self._stop_deadline
                self._lifecycle_condition.notify_all()
        except BaseException:
            if cleanup is not None:
                cleanup(value, self._stop_deadline)
            raise

        if accepted:
            return value
        if cleanup is not None:
            cleanup(value, deadline)
        raise self._startup_failure or SessionStartCancelled("session startup was cancelled")

    def _require_starting_locked(self) -> None:
        if self._lifecycle_state is not SessionState.STARTING:
            raise self._startup_failure or SessionStartCancelled("session startup was cancelled")

    def _publish_recognizer(self, recognizer: StreamingRecognizerAdapter) -> None:
        self._run.recognizer = recognizer
        self._recognizer = recognizer

    def _publish_recognition_manager(self, manager: RecognitionManager) -> None:
        self._run.recognition_manager = manager
        self._recognition_manager = manager

    def _publish_quality_manager(self, manager: QualityRecognitionManager) -> None:
        manager.set_suppressed_result_callback(self._emit_suppressed_quality_result)
        self._run.quality_manager = manager
        self._quality_manager = manager

    @staticmethod
    def _start_recognition_manager(
        manager: RecognitionManager,
    ) -> RecognitionManager:
        manager.start()
        return manager

    @staticmethod
    def _stop_provisional_recognition_manager(
        manager: RecognitionManager,
        deadline: float | None,
    ) -> None:
        manager.stop(deadline)

    @staticmethod
    def _start_quality_manager(
        manager: QualityRecognitionManager,
    ) -> QualityRecognitionManager:
        manager.start()
        return manager

    @staticmethod
    def _stop_provisional_quality_manager(
        manager: QualityRecognitionManager,
        deadline: float | None,
    ) -> None:
        manager.stop(deadline)

    def _bootstrap_window_vocabulary(self, manager: RecognitionManager) -> None:
        """Attempt the one bounded Windows-only seed before audio admission."""

        if (
            getattr(manager, "bias_vocabulary_mode", None) != "command_plus_context"
            or sys.platform != "win32"
            or CaptureGroup.WINDOWS not in self._supported_groups
        ):
            return

        deadline = self._monotonic() + self.config.recognition.catalog_bootstrap_timeout_ms / 1000.0
        try:
            pending = self._capture_service.begin(
                CaptureRequest(
                    reason="diagnostic",
                    deadline_monotonic=deadline,
                    groups=frozenset({CaptureGroup.WINDOWS}),
                )
            )
            outcome = pending.wait_until(deadline)
            result = None if outcome is None else outcome.platform_result
            if (
                outcome is None
                or result is None
                or CaptureGroup.WINDOWS not in result.obtained_groups
            ):
                self._startup_diagnostics.append(
                    "window vocabulary bootstrap unavailable; using command-only bias"
                )
                return
            source = window_vocabulary_input(
                result.windows,
                captured_at_ns=captured_at_ns(outcome.completed_monotonic),
                max_dynamic_words=manager.bias_context_max_dynamic_words,
            )
            if not manager.offer_window_vocabulary(source):
                return
            if not manager.wait_for_window_vocabulary(
                source.source_candidate_words,
                deadline,
            ):
                self._startup_diagnostics.append(
                    "window vocabulary bootstrap preparation timed out; using command-only bias"
                )
        except Exception as exc:
            self._startup_diagnostics.append(
                "window vocabulary bootstrap failed; using command-only bias: "
                f"{_exception_details(exc)}"
            )

    def _publish_audio_source(self, source: SpeechEndSource) -> None:
        self._run.audio_source = source
        self._audio_source = source

    def _publish_invalidation_source(self, source: InvalidationSource | None) -> None:
        self._run.invalidation_source = source

    def _publish_producer(self, producer: threading.Thread) -> None:
        self._run.producer = producer
        self._producer = producer

    def _publish_worker(self, worker: threading.Thread) -> None:
        self._run.worker = worker
        self._thread = worker

    def _start_audio_source(self, source: SpeechEndSource) -> SpeechEndSource:
        if not _is_startable_source(source):
            return source
        try:
            source.start()
        except BaseException:
            try:
                source.stop()
            except Exception:  # noqa: S110 -- rollback preserves the original start error.
                pass
            raise
        return source

    def _stop_provisional_audio(self, source: SpeechEndSource) -> None:
        if _is_startable_source(source):
            source.stop()

    def _should_start_invalidation(self) -> bool:
        return (
            (
                (
                    self.config.context.enabled
                    and self.config.context.speculative
                )
                or self.config.insertion.dictation_context_fallback
                or self._context_status_sampling_requested()
            )
            and self._backend_info.supports_invalidation_hooks
            and not self._prefetcher.enabled
        )

    def _context_status_sampling_requested(self) -> bool:
        return (
            self.config.context.enabled
            and self.config.context_status.enabled
            and self.config.context_status.sampling
        )

    def _start_context_status_sampler(self) -> ContextStatusSampler | None:
        """Start the M123 sampler; without hooks it stays off with a diagnostic."""

        source = self._run.invalidation_source
        if source is None:
            self._startup_diagnostics.append(
                "context status sampling unavailable: no invalidation source"
            )
            return None
        sampler = ContextStatusSampler(
            self._capture_service,
            self.backend,
            self._generation,
            self._supported_groups,
            self.config.context_status,
            host=_SessionSamplerHost(self),
            app_rules=self._application_rules,
            allow_unknown_editability=self.config.insertion.allow_unknown_editability,
            monotonic=self._monotonic,
            thread_factory=self._thread_factory,
        )
        sampler.start(source)
        return sampler

    def _publish_context_status_sampler(self, sampler: ContextStatusSampler | None) -> None:
        self._context_status_sampler = sampler

    def _stop_provisional_context_status_sampler(
        self,
        sampler: ContextStatusSampler | None,
        deadline: float | None,
    ) -> None:
        if sampler is not None:
            sampler.stop(deadline)

    def _stop_context_status_sampler(self) -> None:
        sampler = self._context_status_sampler
        if sampler is not None:
            sampler.stop(self._stop_deadline)

    def _start_invalidation_source(self) -> InvalidationSource | None:
        source = self._injected_invalidation_source
        if source is None:
            try:
                source = self.backend.start_invalidation_source()
            except Exception:
                return None
        if source is None:
            return None

        try:
            if not source.is_running():
                source.stop(self._stop_deadline)
                return None
            self._generation.attach(source)
            if (
                self.config.context.speculative
                and not self._prefetcher.enable(source)
            ):
                raise SessionStartCancelled("prefetch admission closed during startup")
            return source
        except BaseException:
            try:
                source.stop(self._stop_deadline)
            except Exception:  # noqa: S110 -- rollback preserves the original start error.
                pass
            raise

    def _stop_provisional_invalidation(
        self,
        source: InvalidationSource | None,
        deadline: float | None,
    ) -> None:
        if source is None:
            return
        self._prefetcher.disable()
        source.stop(deadline)

    @staticmethod
    def _start_thread(thread: threading.Thread) -> threading.Thread:
        thread.start()
        return thread

    def _join_provisional_thread(
        self,
        thread: threading.Thread,
        deadline: float | None,
    ) -> None:
        self._stop_requested.set()
        if thread is threading.current_thread():
            return
        timeout = None if deadline is None else max(0.0, deadline - self._monotonic())
        thread.join(timeout=timeout)

    def _publish_startup_failure(self, exc: BaseException) -> tuple[BaseException, bool]:
        owns_teardown = False
        with self._lifecycle_condition:
            if self._lifecycle_state is SessionState.STARTING:
                self._lifecycle_state = SessionState.STOPPING
                self._stop_deadline = self._monotonic() + self._stop_timeout_seconds
                if self._startup_failure is None:
                    self._startup_failure = exc
                if not self._teardown_claimed:
                    self._teardown_claimed = True
                    owns_teardown = True
            elif self._startup_failure is None:
                self._startup_failure = SessionStartCancelled("session startup was cancelled")

            primary = self._startup_failure
            assert primary is not None
            if exc is not primary:
                self._startup_diagnostics.append(_exception_details(exc))
            self._lifecycle_condition.notify_all()

        self._stop_requested.set()
        return primary, owns_teardown

    def _teardown(self) -> SessionStopResult:
        with self._lifecycle_condition:
            deadline = self._stop_deadline
            if deadline is None:
                deadline = self._monotonic() + self._stop_timeout_seconds
                self._stop_deadline = deadline

        errors: list[str] = []
        timed_out: list[str] = []

        # This order is part of the M5 shutdown contract.
        self._pending_counter.close_admission()
        self._stop_requested.set()
        self._run_teardown_step("audio_source.stop", self._stop_audio_source_once, errors)
        self._run_teardown_step(
            "context_status_sampler.stop",
            self._stop_context_status_sampler,
            errors,
        )
        self._run_teardown_step("prefetcher.disable", self._prefetcher.disable, errors)
        self._run_teardown_step(
            "lexicon_store.detach",
            self._detach_lexicon_store,
            errors,
        )
        self._run_teardown_step(
            "application_store.detach",
            self._detach_application_store,
            errors,
        )
        self._run_teardown_step("capture_service.close", self._capture_service.close, errors)
        # The queued Show control is ordered after ordinary handoff items and
        # before the sentinel; recognition and renderer teardown wait for it.
        self._signal_worker()

        for name, thread in (
            ("audio_thread", self._run.producer),
            ("session_thread", self._run.worker),
        ):
            if thread is None or thread is threading.current_thread():
                continue
            thread.join(timeout=max(0.0, deadline - self._monotonic()))
            if thread.is_alive():
                timed_out.append(name)

        show_stop_timed_out = self._show_stop_timed_out
        show_stop_acknowledged = self._show_stop_acknowledged
        # The GUI loads a session and starts it only on ACTIVE. Without a worker
        # nothing can acknowledge the queued Show stop, and nothing ever showed;
        # reporting it as a timeout made every uninstall from OFF fail.
        if self._run.worker is not None and ((
            show_stop_timed_out is not None
            and show_stop_timed_out.is_set()
        ) or (
            show_stop_acknowledged is not None
            and not show_stop_acknowledged.is_set()
        )):
            timed_out.append("show_cleanup")

        controller_extension = cast(Any, self._show_controller)
        if hasattr(controller_extension, "stop"):
            try:
                if not controller_extension.stop(deadline):
                    timed_out.append("show_renderer")
            except Exception as exc:
                errors.append(f"show_controller.stop: {_exception_details(exc)}")

        recognition_manager = self._run.recognition_manager
        try:
            if not self._grid_controller.stop(deadline):
                timed_out.append("grid_renderer")
        except Exception as exc:
            errors.append(f"grid_controller.stop: {_exception_details(exc)}")
        self._application_controller.cancel("shutdown")
        self._correction_controller.retire()
        # An offer still open at stop was never resolved, so it teaches nothing
        # and no callback of this session can write into a replacement one.
        self._correction_learning_pending = None
        for name, facility in (
            ("application_prompt", self._application_renderer),
            ("correction_chooser", self._correction_chooser_renderer),
            ("caret_anchor", self._caret_anchor_provider),
        ):
            try:
                if not facility.stop(deadline):
                    timed_out.append(name)
            except Exception as exc:
                errors.append(f"{name}.stop: {_exception_details(exc)}")
        if recognition_manager is not None:
            try:
                if not recognition_manager.stop(deadline):
                    timed_out.append("recognition_thread")
            except Exception as exc:
                errors.append(f"recognition_manager.stop: {_exception_details(exc)}")
        elif self._run.recognizer is not None:
            self._run_teardown_step(
                "recognizer_adapter.close",
                self._run.recognizer.close,
                errors,
            )
        quality_manager = self._run.quality_manager or self._quality_manager
        if quality_manager is not None:
            try:
                if not quality_manager.stop(deadline):
                    timed_out.append("quality_thread")
            except Exception as exc:
                errors.append(f"quality_manager.stop: {_exception_details(exc)}")

        self._drain_handoff()
        source = self._run.invalidation_source
        if source is not None:
            self._run_teardown_step(
                "invalidation_source.stop",
                lambda: source.stop(deadline),
                errors,
            )

        with self._lifecycle_condition:
            while self._startup_step_active:
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    timed_out.append("startup_step")
                    break
                if not self._lifecycle_condition.wait(timeout=remaining):
                    timed_out.append("startup_step")
                    break

        revoked = self._pending_counter.revoke_owned(self._run_id)
        if self._pending_counter.owned_count(self._run_id) != 0:
            raise RuntimeError("stopped run retained pending utterance leases")
        self._last_dictation = None
        self._last_dictation_lexicon = None
        self._dictation_context_chain = None
        self._dictation_context_unavailable_reason = None
        self._publish_continuity_context_status_if_changed()
        try:
            if not self._explanation_collector.shutdown(
                max(0.0, deadline - self._monotonic())
            ):
                timed_out.append("explanation_collector")
        except Exception as exc:
            # Collector teardown is isolated for the same reason as projection.
            self._worker_errors.append(
                f"explanation collector stop: {_exception_details(exc)}"
            )

        if self._monotonic() > deadline and not timed_out:
            timed_out.append("teardown_deadline")
        result = SessionStopResult(
            deadline_monotonic=deadline,
            completed_monotonic=self._monotonic(),
            revoked_pending_leases=revoked,
            timed_out_components=tuple(dict.fromkeys(timed_out)),
            errors=tuple(errors),
        )
        return self._finalize_stop(result)

    def _wait_for_stopped(self, deadline: float | None = None) -> SessionStopResult:
        with self._lifecycle_condition:
            shared_deadline = self._stop_deadline if deadline is None else deadline
            if shared_deadline is None:
                shared_deadline = self._monotonic() + self._stop_timeout_seconds

            while self._lifecycle_state is not SessionState.STOPPED:
                remaining = shared_deadline - self._monotonic()
                if remaining <= 0:
                    break
                if not self._lifecycle_condition.wait(timeout=remaining):
                    break
            if self._lifecycle_state is SessionState.STOPPED:
                assert self._stop_result is not None
                return self._stop_result

        revoked = self._pending_counter.revoke_owned(self._run_id)
        fallback = SessionStopResult(
            deadline_monotonic=shared_deadline,
            completed_monotonic=self._monotonic(),
            revoked_pending_leases=revoked,
            timed_out_components=("teardown",),
        )
        return self._finalize_stop(fallback)

    def _finalize_stop(self, result: SessionStopResult) -> SessionStopResult:
        with self._lifecycle_condition:
            if self._stop_result is None:
                self._stop_result = result
                self._lifecycle_state = SessionState.STOPPED
                self._lifecycle_condition.notify_all()
            return self._stop_result

    @staticmethod
    def _run_teardown_step(
        name: str,
        action: Callable[[], None],
        errors: list[str],
    ) -> None:
        try:
            action()
        except Exception as exc:
            errors.append(f"{name}: {_exception_details(exc)}")

    def _stop_audio_source_once(self) -> None:
        with self._lifecycle_condition:
            source = self._run.audio_source
            if source is None or self._run.audio_stop_claimed:
                return
            self._run.audio_stop_claimed = True
        if _is_startable_source(source):
            source.stop()

    def _process_transaction(
        self,
        event: SpeechEnd,
        ticket: RecognitionTicket,
        *,
        show_admission: ShowUtteranceAdmission | None = None,
        grid_admission: GridAdmission | None = None,
        enqueued_monotonic: float | None = None,
    ) -> UtteranceOutcome:
        # One ambient stopwatch per transaction; it observes and never gates.
        stopwatch = timing_ledger.UtteranceStopwatch(
            event.utterance_id,
            event.ended_at_monotonic,
            monotonic=self._monotonic,
            perf_counter=self._perf_counter,
            enqueued_monotonic=enqueued_monotonic,
        )
        with timing_ledger.activated(stopwatch):
            return self._run_transaction(
                event,
                ticket,
                stopwatch,
                show_admission=show_admission,
                grid_admission=grid_admission,
            )

    def _run_transaction(
        self,
        event: SpeechEnd,
        ticket: RecognitionTicket,
        stopwatch: timing_ledger.UtteranceStopwatch,
        *,
        show_admission: ShowUtteranceAdmission | None = None,
        grid_admission: GridAdmission | None = None,
    ) -> UtteranceOutcome:
        capture: CaptureOutcome | None = None
        recognized_text = ""
        recognition: StreamingRecognitionOutcome | None = None
        show_resolution: ShowUtteranceResolution | None = None
        grid_resolution: GridResolution | None = None
        overlay_control = False
        navigation: tuple[TextResolution, ProgramResolution | None] | None = None
        control_candidate: RecognitionCandidate | None = None
        endpoint_vocabulary: WindowVocabularyInput | None = None
        # Branches that bypass command/program execution name their route here.
        route_hint: TimingLedgerRoute | None = None
        self._clear_last_dictation_if_backend_poisoned()
        try:
            if ticket.utterance_id != event.utterance_id:
                raise ValueError("SpeechEnd and recognition ticket utterance ids must match")
            with stopwatch.span("capture_wait"):
                capture = self._context_builder.capture_for_utterance(event.utterance_id)
            stopwatch.note_capture_source(capture.source)
            with self._privacy_lock:
                self._diagnostic_contexts[event.utterance_id] = capture.snapshot
            hook_status, hook_running, hook_counts = self._invalidation_event_diagnostics()
            self._emit(
                _context_captured_event(
                    capture,
                    invalidation_status=hook_status,
                    invalidation_running=hook_running,
                    invalidation_counts=hook_counts,
                )
            )
            self._publish_endpoint_context_status(capture)
            if ticket.routing_mode == "normal":
                with stopwatch.span("window_vocabulary_offer"):
                    endpoint_vocabulary = self._offer_passive_window_vocabulary(capture)
            with stopwatch.span("fast_wait"):
                recognition = self._await_recognition(ticket)
            stopwatch.mark("fast_final_consumed")
            stopwatch.mark_monotonic("fast_final_available", ticket.completed_monotonic)
            if self._stop_requested.is_set() and recognition.candidates:
                recognition = failed_recognition_outcome(
                    event.utterance_id,
                    ticket.source_profiles,
                    "stopped",
                    detail="session stopped before command resolution",
                )
            self._emit_recognition_events(event, ticket, recognition)
            # Endpoint noise can produce SpeechEnd with no ASR text. It is not an
            # invalid modal attempt, so leave even one-shot overlays armed.
            empty_modal_result = (
                ticket.routing_mode != "normal"
                and not recognition.candidates
                and bool(recognition.sources)
                and all(
                    source.status in {"no_speech", "no_text"}
                    for source in recognition.sources
                )
            )
            general_text = next((candidate.text for candidate in recognition.candidates
                                 if candidate.source == "general"), "")
            control_source: ImmediateSource = (
                "grid_label" if ticket.routing_mode in {"grid_transient", "grid_sticky"} else
                "show_number" if ticket.routing_mode in {"show_transient", "show_sticky"}
                else "correction_number" if ticket.routing_mode == "correct_transient"
                else "general"
            )
            control_candidate = next((candidate for candidate in recognition.candidates
                                      if candidate.source == control_source), None)
            control_text = "" if control_candidate is None else " ".join(control_candidate.text.casefold().split())
            overlay_control = (ticket.routing_mode not in {"normal", "correct_transient", "remember_application"}
                               and control_text in self._overlay_controls)
            if overlay_control and control_source != "general":
                # A delayed one-shot control cannot change a newer overlay session.
                overlay_control = self._sample_recognition_routing() == (
                    ticket.routing_mode, ticket.routing_generation,
                )
            if not overlay_control and control_candidate is not None:
                navigation = self._resolve_overlay_navigation(ticket, control_candidate, capture)
            if (
                ticket.routing_mode in {"grid_transient", "grid_sticky"}
                and not overlay_control
                and navigation is None
                and not empty_modal_result
            ):
                current_grid = self._grid_controller.admission()
                if grid_admission is None:
                    grid_admission = (current_grid if current_grid is not None
                                      and current_grid.epoch == ticket.routing_generation
                                      and current_grid.routing_mode == ticket.routing_mode else
                                      GridAdmission("sticky" if ticket.routing_mode == "grid_sticky"
                                                    else "transient", ticket.routing_generation, None))
                constrained_text = next((candidate.text for candidate in recognition.candidates
                                         if candidate.source == "grid_label"), "")
                grid_resolution = resolve_grid_utterance(
                    self._grid_parser, sticky=ticket.routing_mode == "grid_sticky",
                    constrained_text=constrained_text, general_text=general_text,
                    controls=self._mode_controls,
                )
                grid_sources = {"grid_label"}
                if any(source.source in grid_sources and source.status not in
                       {"success", "no_speech", "no_text"} for source in recognition.sources):
                    grid_resolution = GridResolution("dismiss", "grid_recognition_failed")
                if (current_grid is None or current_grid.epoch != grid_admission.epoch
                        or current_grid.mode != grid_admission.mode
                        or current_grid.snapshot is not grid_admission.snapshot):
                    grid_resolution = GridResolution("reject", "grid_snapshot_stale")
            if (
                ticket.routing_mode in {"show_transient", "show_sticky"}
                and not overlay_control
                and navigation is None
                and not empty_modal_result
            ):
                if show_admission is None:
                    show_admission = self._show_admission_for_ticket(ticket)
                candidates = {
                    candidate.source: candidate for candidate in recognition.candidates
                }
                current_mode, current_generation = self._sample_recognition_routing()
                constrained_candidate = candidates.get("show_number")
                general_candidate = candidates.get("general")
                show_resolution = resolve_show_utterance(
                    routing_mode=ticket.routing_mode,
                    routing_generation=ticket.routing_generation,
                    constrained_text=(
                        None
                        if constrained_candidate is None
                        else constrained_candidate.text
                    ),
                    general_text=(
                        None if general_candidate is None else general_candidate.text
                    ),
                    transient_general_safety_veto=(
                        ticket.transient_general_safety_veto
                    ),
                    target_count=(
                        show_admission.target_count
                        if self._controller_show_admission() is not None
                        else None
                    ),
                    current_routing_mode=current_mode,
                    current_routing_generation=current_generation,
                    catalog=self.config.number_catalog,
                    navigation_enabled=self.config.commands.overlay_navigation_enabled,
                    off_phrases=self._show_off_phrases,
                )
                controller_extension = cast(Any, self._show_controller)
                if hasattr(controller_extension, "resolve_recognition"):
                    show_resolution = controller_extension.resolve_recognition(
                        show_admission,
                        show_resolution,
                    )
                    if not isinstance(show_resolution, ShowUtteranceResolution):
                        raise TypeError(
                            "show controller must return ShowUtteranceResolution"
                        )
                if show_resolution.disposition not in {"number", "pointer"}:
                    self._emit_show_recognition_resolution(
                        event.utterance_id,
                        show_resolution,
                        show_admission,
                    )
        except Exception as exc:
            route_hint = "failed"
            self._discard_quality_unroutable(
                event.utterance_id,
                detail="immediate routing failed before a payload could be declared",
            )
            decision = self._internal_error_decision(
                event,
                recognized_text,
                "" if capture is None else capture.snapshot.snapshot_id,
                exc,
            )
        else:
            assert recognition is not None
            assert capture is not None
            # Correction, overlay-control, Grid, and Show branches are modal.
            route_hint = "modal"
            if (
                overlay_control
                or (grid_resolution is not None and grid_resolution.disposition == "control")
                or (show_resolution is not None and show_resolution.disposition == "fall_through")
            ):
                # Exact restricted controls take the dedicated branch below.
                recognition = StreamingRecognitionOutcome(
                    recognition.utterance_id,
                    recognition.sources,
                    tuple(
                        candidate
                        for candidate in recognition.candidates
                        if candidate.source == "general"
                    ),
                )
            if ticket.routing_mode == "remember_application":
                self._discard_quality_control(event.utterance_id)
                decision = self._application_modal_decision(event, ticket, capture, control_candidate)
            elif ticket.routing_mode == "correct_transient":
                self._discard_quality_control(event.utterance_id)
                decision = self._correction_modal_decision(
                    event, ticket, capture, control_candidate,
                )
            elif overlay_control and control_candidate is not None and control_candidate.source != "general":
                # The whole utterance matched the small control allowlist above.
                self._discard_quality_control(event.utterance_id)
                decision = self._resolve_and_execute(
                    event, control_candidate.text, capture, candidate=control_candidate,
                )
            elif navigation is not None:
                assert control_candidate is not None
                self._discard_quality_control(event.utterance_id)
                try:
                    decision = self._execute_overlay_navigation(
                        event, ticket, capture, control_candidate, *navigation,
                        grid_admission=grid_admission, show_admission=show_admission,
                    )
                except Exception as exc:
                    decision = self._internal_error_decision(
                        event, control_candidate.text, capture.snapshot.snapshot_id, exc,
                    )
            elif grid_resolution is not None and grid_resolution.disposition != "control":
                assert grid_admission is not None
                self._discard_quality_control(event.utterance_id)
                decision = self._grid_modal_decision(event, capture, grid_resolution, grid_admission,
                                                      general_text, constrained_text)
            elif (
                show_resolution is not None
                and show_resolution.disposition != "fall_through"
            ):
                assert show_admission is not None
                self._discard_quality_control(event.utterance_id)
                decision = self._show_modal_decision(
                    event,
                    capture,
                    show_resolution,
                    show_admission,
                )
            elif not recognition.candidates:
                route_hint = "failed"
                self._discard_quality_unroutable(event.utterance_id)
                decision = self._recognition_failure_decision(event, capture, recognition)
            elif self.transcribe_only:
                route_hint = "plain_dictation"
                selected_candidate = _preferred_transcription_candidate(recognition.candidates)
                recognized_text = self._select_plain_quality_text(
                    event.utterance_id,
                    selected_candidate.text,
                )
                decision = self._resolve_and_execute(
                    event,
                    recognized_text,
                    capture,
                )
            else:
                # Executed commands, programs, and dictation name their route
                # from the decision; refusals below mark themselves failed.
                route_hint = None
                snapshot = capture.snapshot
                resolver = self._resolvers[snapshot.voice_muffin.mic_state]
                preselected_payload: PayloadRecognition | None = None
                prepared_admission: _PreparedCommandAdmission | None = None
                try:
                    with stopwatch.span("immediate_arbitration"):
                        arbitration = self._candidate_arbitrator.resolve(
                            recognition.candidates,
                            resolver,
                            event.utterance_id,
                            snapshot,
                            bias_vocabulary=ticket.bias_vocabulary,
                            endpoint_source_candidate_words=(
                                None
                                if endpoint_vocabulary is None
                                else endpoint_vocabulary.source_candidate_words
                            ),
                        )
                    formatting_general = arbitration.formatting_dispute_general
                    if ticket.regular_fallback_allowed and formatting_general is not None:
                        arbitration, preselected_payload = self._resolve_formatting_dispute(
                            event, capture, arbitration, formatting_general
                        )
                    elif (
                        ticket.regular_fallback_allowed
                        and arbitration.status == "selected"
                        and arbitration.selected is not None
                        and arbitration.selected.actionable_plain
                        and self._quality_manager is not None
                    ):
                        arbitration, preselected_payload, prepared_admission = (
                            self._resolve_quality_command_fallback(event, capture, arbitration)
                        )
                except Exception as exc:
                    route_hint = "failed"
                    self._discard_quality_unroutable(
                        event.utterance_id,
                        detail="immediate arbitration failed before payload declaration",
                    )
                    decision = self._internal_error_decision(
                        event,
                        recognized_text,
                        snapshot.snapshot_id,
                        exc,
                    )
                else:
                    self._emit_arbitration_event(
                        event, arbitration, recognition,
                        quality_attempted=(
                            preselected_payload is not None or arbitration.selected_source == "quality"
                            or (ticket.regular_fallback_allowed and formatting_general is not None)
                        ),
                    )
                    if (
                        arbitration.status == "program_rejected"
                        and arbitration.selected is not None
                        # Program refusals must not revive a discarded exact plan;
                        # only legacy exact refusals use the single-command path.
                        and (
                            arbitration.selected.program_resolution is None
                            or (
                                arbitration.selected.program_resolution.reason
                                == "exact_single_precedence"
                                and not arbitration.selected.program_resolution.supersedes_exact
                            )
                        )
                        and (
                            arbitration.selected.resolution.matches
                            or arbitration.selected.resolution.rejection_reason is not None
                        )
                    ):
                        selected_evaluation = arbitration.selected
                        self._discard_quality_control(event.utterance_id)
                        decision = self._resolve_and_execute(
                            event,
                            selected_evaluation.candidate.text,
                            capture,
                            resolution=selected_evaluation.resolution,
                            candidate=selected_evaluation.candidate,
                        )
                    elif (
                        arbitration.status
                        in {
                            "recognition_ambiguous",
                            "recognition_context_stale",
                            "program_rejected",
                        }
                        or arbitration.selected is None
                    ):
                        route_hint = "failed"
                        self._discard_quality_control(event.utterance_id)
                        decision = self._arbitration_rejection_decision(
                            event,
                            capture,
                            arbitration,
                        )
                    else:
                        selected_evaluation = arbitration.selected
                        recognized_text = selected_evaluation.candidate.text
                        selected_resolution = selected_evaluation.resolution
                        selected_program_resolution = selected_evaluation.program_resolution
                        classified_program = selected_evaluation.classified_program
                        if not selected_evaluation.eligible:
                            selected_program_resolution = None
                            classified_program = None
                        if (
                            selected_program_resolution is not None
                            and classified_program is not None
                            and classified_program.requires_mixed_text_consumer
                        ):
                            selected_program_resolution = replace(
                                selected_program_resolution,
                                mixed_text_consumer_available=(
                                    self._mixed_text_consumer is not None
                                ),
                            )
                        program_diagnostic: CommandProgramResolved | None = None
                        if selected_evaluation.candidate.source == "quality":
                            # Q0 arguments and admission were prepared before final routing.
                            if (
                                classified_program is not None
                                and classified_program.open_tail_command is not None
                                and selected_program_resolution is not None
                            ):
                                program_diagnostic = _program_resolution_event(
                                    event.utterance_id,
                                    selected_evaluation.candidate,
                                    selected_program_resolution,
                                )
                        elif (
                            classified_program is not None
                            and classified_program.requires_mixed_text_consumer
                        ):
                            if (
                                self._mixed_text_consumer is None and preselected_payload is None
                                and not (ticket.regular_fallback_allowed and formatting_general is not None)
                            ):
                                self._discard_quality_control(event.utterance_id)
                        elif (
                            selected_evaluation.shape == "free_text"
                            and classified_program is not None
                            and classified_program.open_tail_command is not None
                            and selected_program_resolution is not None
                        ):
                            (
                                payload_recognition,
                                selected_program_resolution,
                            ) = self._select_open_tail_payload(
                                event,
                                selected_program_resolution,
                            )
                            if isinstance(payload_recognition, UnavailablePayload) or (
                                selected_evaluation.quality_payload_required
                                and payload_recognition.source != "quality"
                            ):
                                (
                                    selected_resolution,
                                    selected_program_resolution,
                                ) = _reject_quality_required_open_tail(
                                    selected_resolution,
                                    selected_program_resolution,
                                    payload_recognition,
                                )
                            else:
                                (
                                    selected_resolution,
                                    selected_program_resolution,
                                ) = self._bind_open_tail_text(
                                    selected_resolution,
                                    selected_program_resolution,
                                    payload_recognition,
                                    snapshot,
                                )
                            program_diagnostic = _program_resolution_event(
                                event.utterance_id,
                                selected_evaluation.candidate,
                                selected_program_resolution,
                                endpoint_context_id=snapshot.snapshot_id,
                                endpoint_generation=(snapshot.environment_generation),
                            )
                        elif (
                            classified_program is not None
                            and classified_program.form in {"closed_commands", "plain_payload"}
                        ):
                            # Program execution owns Q0 disposal for selected chains.
                            pass
                        elif selected_evaluation.shape == "free_text":
                            self._discard_quality_explicit_payload(event.utterance_id)
                        elif selected_evaluation.shape is not None:
                            self._discard_quality_control(event.utterance_id)
                        else:
                            recognized_text = self._select_plain_quality_text(
                                event.utterance_id,
                                selected_evaluation.candidate.text,
                            )
                        decision = self._resolve_and_execute(
                            event,
                            recognized_text,
                            capture,
                            resolution=selected_resolution,
                            program_resolution=selected_program_resolution,
                            candidate=selected_evaluation.candidate,
                            preselected_payload=preselected_payload,
                            prepared_admission=prepared_admission,
                            whole_utterance_resolved=(
                                ticket.regular_fallback_allowed and formatting_general is not None
                            ),
                        )
                        if program_diagnostic is not None:
                            decision = replace(
                                decision,
                                terminal_events=(
                                    program_diagnostic,
                                    *decision.terminal_events,
                                ),
                            )

        try:
            program_identity = decision.program_identity
            isolated_state = (
                self._backend_info.effect_mode == "simulated"
                or (
                    decision.pending_mixed_text is not None
                    and decision.pending_mixed_text.execution_mode == "recording"
                )
            )
            transaction = UtteranceStateTransaction(
                state_transaction_id=self._state_transaction_id(event.utterance_id),
                utterance_id=event.utterance_id,
                program_identity=program_identity,
                configuration_generation=(
                    self.config.configuration_generation if program_identity is not None else None
                ),
                transition_id=decision.transition_id,
                receipt_role=(
                    "isolated_simulation"
                    if isolated_state
                    else "failure_bookkeeping"
                ),
            )
            if (
                (
                    decision.utterance.executed_ops > 0
                    or decision.utterance.effect_evidence
                    is EffectEvidence.INDETERMINATE
                )
                and (
                    decision.pending_mixed_text is None
                    or decision.pending_mixed_text.guarded_text_request
                    is None
                )
            ):
                self._end_continuity_after_effect()
            if decision.pending_mixed_text is not None:
                decision = self._finalize_mixed_text_decision(
                    decision,
                    transaction,
                    event,
                )
            receipt = decision.state_commit_receipt
            quarantine = self.mixed_text_quarantine
            unresolved_state_commit = (
                quarantine is not None and quarantine.reason == "commit_receipt_unresolved"
            )
            if (
                receipt is None
                and not decision.state_commit_attempted
                and not decision.state_publication_suppressed
                and not unresolved_state_commit
            ):
                with stopwatch.span("state_commit"):
                    receipt = self._state_store.commit_utterance_result(
                        transaction=transaction,
                        prior_utterance=_durable_utterance_outcome(decision.utterance),
                        prior_command=_durable_command_history(decision.command),
                        plan_outcome=_durable_plan_history(decision.plan),
                        mic_state=decision.mic_state,
                        show_mode=decision.show_mode,
                        grid_mode=decision.grid_mode,
                        last_dictation_update=(
                            self._current_last_dictation_summary_update()
                        ),
                    )
            self._last_state_commit_receipt = receipt
            if (
                receipt is not None
                and not receipt.committed
                and decision.state_commit_receipt is None
            ):
                if any(
                    isinstance(event, ShowModeChanged)
                    for event in decision.terminal_events
                ):
                    self._compensate_show_state_commit_failure()
                if decision.grid_mode is not None:
                    self._grid_controller.transition("off", reason="grid_state_commit_failed")
                raise RuntimeError(
                    f"terminal state commit rejected before swap: {receipt.diagnostic_code}"
                )
            if receipt is not None:
                decision = self._attach_terminal_state_receipt(
                    decision,
                    transaction,
                    receipt,
                )
            if receipt is not None and receipt.committed:
                self._commit_show_mode_epoch(decision.terminal_events)
            for runtime_event in decision.terminal_events:
                self._emit(runtime_event)
            # The ledger immediately precedes the outcome, which is the final
            # member of the terminal event channel and the sole
            # explanation-finalization authority.
            self._emit_timing_ledger(stopwatch, decision, route_hint)
            self._emit(decision.utterance)
            return decision.utterance
        finally:
            manager = self._recognition_manager
            if manager is not None:
                manager.release_ticket(event.utterance_id)
            quality = self._quality_manager
            if quality is not None:
                quality.release_ticket(event.utterance_id)
            self._canonical_audio_store.release_retained(
                event.utterance_id,
                "transaction_complete",
            )
            with self._privacy_lock:
                self._diagnostic_contexts.pop(event.utterance_id, None)
            self._clear_last_dictation_if_backend_poisoned()
            # After the outcome, so these session-scoped notices follow the
            # utterance block; the continuity notice also covers the poison
            # clear just above and stays last.
            self._publish_foreground_change_context_status()
            self._publish_continuity_context_status_if_changed()

    def _emit_timing_ledger(
        self,
        stopwatch: timing_ledger.UtteranceStopwatch,
        decision: _CommitDecision,
        route_hint: TimingLedgerRoute | None,
    ) -> None:
        """Publish the utterance's ledger; a diagnostics failure never blocks the outcome."""

        try:
            mixed = next(
                (
                    value
                    for value in reversed(decision.terminal_events)
                    if isinstance(value, MixedTextConsumed)
                ),
                None,
            )
            if mixed is not None and mixed.lexicon_status is not None:
                stopwatch.note_lexicon(mixed.lexicon_status, len(mixed.lexicon_decisions))
            ledger = stopwatch.to_event(
                self._timing_ledger_route(stopwatch, decision, route_hint)
            )
        except Exception as exc:
            self._worker_errors.append(
                f"timing ledger {decision.utterance.utterance_id}: {_exception_details(exc)}"
            )
            return
        self._emit(ledger)

    def _timing_ledger_route(
        self,
        stopwatch: timing_ledger.UtteranceStopwatch,
        decision: _CommitDecision,
        route_hint: TimingLedgerRoute | None,
    ) -> TimingLedgerRoute:
        if self._stop_requested.is_set() and decision.utterance.status not in {
            "success",
            "transcribed",
        }:
            return "stopped"
        if route_hint is not None:
            return route_hint
        command = decision.command
        if isinstance(command, CommandProgramOutcome):
            form = stopwatch.program_form
            if form == "plain_payload":
                return "plain_dictation"
            return "command" if form == "closed_commands" else "program"
        if isinstance(command, CommandOutcome):
            return "command"
        # Unmatched, asleep, and condition refusals never reached a command.
        return "failed"

    def _compensate_show_state_commit_failure(self) -> None:
        controller_extension = cast(Any, self._show_controller)
        if hasattr(controller_extension, "state_commit_failed"):
            controller_extension.state_commit_failed()

    def _commit_show_mode_epoch(self, events: Iterable[RuntimeEvent]) -> None:
        """Advance the session epoch only after the matching root swap succeeded."""

        changes = tuple(event for event in events if isinstance(event, ShowModeChanged))
        if not changes:
            return
        if len(changes) != 1:
            raise RuntimeError("one state transaction cannot publish multiple Show changes")
        change = changes[0]
        if self._state_store.snapshot().voice_muffin.show_mode != change.mode:
            raise RuntimeError("committed Show state differs from its lifecycle event")
        controller_admission = self._controller_show_admission()
        with self._show_epoch_lock:
            if change.mode_epoch != self._show_mode_epoch + 1:
                raise RuntimeError("Show mode epoch did not advance exactly once")
            self._show_mode_epoch = change.mode_epoch
            if controller_admission is not None:
                if (
                    controller_admission.mode != change.mode
                    or controller_admission.mode_epoch != change.mode_epoch
                ):
                    raise RuntimeError(
                        "committed Show event differs from controller admission"
                    )
                return
            if self._recognition_routing_mode is None:
                self._recognition_routing_mode = _routing_mode_for_show_mode(
                    change.previous
                )
            next_routing_mode = _routing_mode_for_show_mode(change.mode)
            if next_routing_mode != self._recognition_routing_mode:
                self._recognition_routing_generation += 1
                self._recognition_routing_mode = next_routing_mode

    def _emit_show_recognition_resolution(
        self,
        utterance_id: str,
        resolution: ShowUtteranceResolution,
        admission: ShowUtteranceAdmission,
    ) -> None:
        self._emit(
            ShowRecognitionResolved(
                utterance_id=utterance_id,
                disposition=resolution.disposition,
                reason=resolution.reason,
                routing_mode=resolution.routing_mode,
                routing_generation=resolution.routing_generation,
                number=resolution.number,
                constrained_text=resolution.constrained_text,
                general_veto=resolution.general_veto,
                mode=admission.mode,
                mode_epoch=admission.mode_epoch,
                target_epoch=admission.target_epoch,
                target_revision=admission.target_revision,
                action=_pointer_action_name(resolution.action),
                modifiers=resolution.action.modifiers,
            )
        )

    def _grid_modal_decision(
        self, event: SpeechEnd, capture: CaptureOutcome, resolution: GridResolution,
        admission: GridAdmission, general_text: str, constrained_text: str,
    ) -> _CommitDecision:
        """Consume grid attempts without letting failed addresses become dictation."""
        _ = general_text
        text = constrained_text
        action = resolution.action
        pointer_action = resolution.pointer_action
        terminal: list[RuntimeEvent] = []
        plan_outcome: PlanOutcome | None = None
        result: ExecutionResult | None = None
        reason = resolution.reason
        lifecycle_recorded = False
        if resolution.disposition in {"action", "pointer", "shift"}:
            sequence = self._grid_controller.perform_sequence(
                admission,
                resolution.directions,
                action=action,
                pointer_action=pointer_action,
                utterance_id=event.utterance_id,
                execute=self._execute_backend_plan,
            )
            reason = sequence.reason
            sequence_length = len(resolution.directions) + int(
                action is not None or pointer_action is not None
            )
            for index, (direction, shifted) in enumerate(
                zip(resolution.directions, sequence.shifts, strict=False),
                start=1,
            ):
                snapshot = shifted.snapshot
                epoch = (
                    snapshot.epoch
                    if snapshot is not None
                    else shifted.transition.epoch
                    if shifted.transition is not None
                    else admission.epoch
                )
                terminal.append(GridEvent(
                    "shift", shifted.reason, admission.mode, epoch, event.utterance_id,
                    recognized_text=text, constrained_text=constrained_text,
                    monitor_id=None if snapshot is None else snapshot.display.monitor_id,
                    dpi=None if snapshot is None else snapshot.display.dpi,
                    cell_size_px=None if snapshot is None else snapshot.layout.cell_size_px,
                    cells=None if snapshot is None else len(snapshot.layout.visible_cells),
                    direction=direction, step_px=shifted.step_px,
                    offset_x_px=None if snapshot is None else snapshot.layout.offset_x_px,
                    offset_y_px=None if snapshot is None else snapshot.layout.offset_y_px,
                    sequence_index=index, sequence_length=sequence_length,
                ))
                if shifted.transition is not None:
                    terminal.extend(grid_transition_events(shifted.transition, event.utterance_id))
                    lifecycle_recorded = True

            performed = sequence.action_result
            if performed is not None:
                result = performed.execution
                terminal_action = action if action is not None else pointer_action
                assert terminal_action is not None
                snapshot = performed.snapshot
                point = (
                    None
                    if snapshot is None or action is None
                    else snapshot.point(action.label)
                )
                terminal.append(GridEvent(
                    "action", performed.reason, admission.mode,
                    snapshot.epoch if snapshot is not None else self._grid_controller.epoch,
                    event.utterance_id,
                    recognized_text=text, constrained_text=constrained_text,
                    label=None if action is None else action.label,
                    action=_pointer_action_name(terminal_action),
                    modifiers=terminal_action.modifiers,
                    click_x=None if point is None else point[0],
                    click_y=None if point is None else point[1],
                    monitor_id=None if snapshot is None else snapshot.display.monitor_id,
                    dpi=None if snapshot is None else snapshot.display.dpi,
                    cell_size_px=None if snapshot is None else snapshot.layout.cell_size_px,
                    cells=None if snapshot is None else len(snapshot.layout.visible_cells),
                    offset_x_px=None if snapshot is None else snapshot.layout.offset_x_px,
                    offset_y_px=None if snapshot is None else snapshot.layout.offset_y_px,
                    sequence_index=len(sequence.shifts) + 1,
                    sequence_length=sequence_length,
                ))
                if performed.plan is not None and result is not None:
                    command_id = "grid.action" if action is not None else "grid.pointer"
                    count, executed = _normalized_execution_counts(result, 1)
                    plan_outcome = PlanOutcome(
                        performed.plan.plan_id, command_id, result.status,
                        count, executed, result.details, result.effect_evidence,
                    )
                    terminal.append(PlanExecuted(
                        utterance_id=event.utterance_id, command_id=command_id,
                        status=result.status, ops_summary=summarize_ops(performed.plan.ops),
                        plan_ms=0.0, execute_ms=performed.execute_ms, details=result.details,
                        platform_ops_total=count, platform_ops_executed=executed,
                        effect_evidence=result.effect_evidence,
                    ))
                if performed.transition is not None:
                    terminal.extend(grid_transition_events(performed.transition, event.utterance_id))
                    lifecycle_recorded = True
            else:
                last_shift = sequence.shifts[-1]
                result = ExecutionResult(
                    "success" if reason == "grid_shift_success" else
                    "error" if last_shift.transition is not None
                    and not last_shift.transition.success else "precondition_failed",
                    reason,
                    total_ops=0,
                )
        else:
            self._grid_controller.discard_attempt(admission, force_close=resolution.disposition == "dismiss")
            snapshot = admission.snapshot
            terminal.append(GridEvent(
                "recognition", reason, admission.mode, admission.epoch, event.utterance_id,
                recognized_text=text, constrained_text=constrained_text,
                monitor_id=None if snapshot is None else snapshot.display.monitor_id,
                dpi=None if snapshot is None else snapshot.display.dpi,
                cell_size_px=None if snapshot is None else snapshot.layout.cell_size_px,
                cells=None if snapshot is None else len(snapshot.layout.visible_cells),
                offset_x_px=None if snapshot is None else snapshot.layout.offset_x_px,
                offset_y_px=None if snapshot is None else snapshot.layout.offset_y_px,
            ))
        mode = self._grid_controller.mode
        has_terminal_action = action is not None or pointer_action is not None
        status: UtteranceStatus = (
            "success" if not has_terminal_action else "precondition_failed"
        ) if result is None else result.status
        if not lifecycle_recorded and mode != admission.mode:
            terminal.append(GridEvent("mode", reason, mode, self._grid_controller.epoch, event.utterance_id))
        return _CommitDecision(
            utterance=UtteranceOutcome(
                event.utterance_id, text, status, capture.snapshot.snapshot_id, reason,
                total_ops=0 if plan_outcome is None else plan_outcome.platform_ops_total,
                executed_ops=0 if plan_outcome is None else plan_outcome.platform_ops_executed,
                effect_evidence=EffectEvidence.NOT_APPLICABLE if result is None else result.effect_evidence,
                terminal_stage="complete" if status == "success" else "commands",
                primary_failure_reason=None if status == "success" else reason,
            ),
            plan=plan_outcome, grid_mode=mode, terminal_events=tuple(terminal),
        )

    def _publish_grid_transition(self, transition: GridTransition) -> None:
        """Publish out-of-utterance display/microphone cleanup through StateStore."""
        if transition.mode != "off" and self._correction_controller.admission() is not None:
            self._dismiss_correction("invalidated", reason="grid_activated")
        current = self._state_store.snapshot().voice_muffin
        synthetic_id = "grid-control:" + uuid4().hex
        receipt = self._state_store.commit_utterance_result(
            transaction=UtteranceStateTransaction(synthetic_id, synthetic_id, None, None),
            prior_utterance=current.prior_utterance, prior_command=current.prior_command,
            grid_mode=transition.mode,
        )
        if not receipt.committed:
            self._grid_controller.transition("off", reason="grid_state_commit_failed")
            raise RuntimeError("external Grid state commit rejected")
        self._last_state_commit_receipt = receipt
        for event in grid_transition_events(transition):
            self._emit(event)

    def _poll_grid(self) -> None:
        if self._stop_requested.is_set():
            return
        if self._state_store.snapshot().voice_muffin.mic_state != "awake" and self._grid_controller.mode != "off":
            self._publish_grid_transition(self._grid_controller.transition("off", reason="grid_microphone_off"))
        else:
            transition = self._grid_controller.poll()
            if transition is not None:
                self._publish_grid_transition(transition)

    def _show_modal_decision(
        self,
        event: SpeechEnd,
        capture: CaptureOutcome,
        resolution: ShowUtteranceResolution,
        admission: ShowUtteranceAdmission,
    ) -> _CommitDecision:
        """Swallow one modal result, optionally staging the required Show exit."""

        text = resolution.constrained_text or ""
        if resolution.disposition == "number":
            assert resolution.number is not None
            return self._show_number_decision(
                event,
                capture,
                resolution,
                admission,
            )
        if resolution.disposition == "pointer":
            return self._show_pointer_decision(
                event,
                capture,
                resolution,
                admission,
            )
        should_exit = resolution.disposition == "turn_off" or (
            resolution.routing_mode == "show_transient"
            and resolution.disposition == "dismiss_unknown"
        )
        if not should_exit:
            return _CommitDecision(
                utterance=UtteranceOutcome(
                    event.utterance_id,
                    text,
                    "success",
                    capture.snapshot.snapshot_id,
                    resolution.reason,
                    terminal_stage="complete",
                )
            )

        cause: ShowModeChangeReason = (
            "show_off"
            if resolution.disposition == "turn_off"
            else "transient_unknown"
        )
        result, terminal_events = self._evaluate_show_transition(
            "off",
            utterance_id=event.utterance_id,
            cause=cause,
        )
        if result.disposition == "refused":
            assert result.refusal_reason is not None
            return _CommitDecision(
                utterance=UtteranceOutcome(
                    event.utterance_id,
                    text,
                    "unsupported",
                    capture.snapshot.snapshot_id,
                    result.refusal_reason,
                    terminal_stage="admission",
                    primary_failure_reason=result.refusal_reason,
                ),
                terminal_events=terminal_events,
            )
        return _CommitDecision(
            utterance=UtteranceOutcome(
                event.utterance_id,
                text,
                "success",
                capture.snapshot.snapshot_id,
                resolution.reason,
                terminal_stage="complete",
            ),
            show_mode=result.mode if result.disposition == "changed" else None,
            terminal_events=terminal_events,
        )

    def _show_pointer_decision(
        self,
        event: SpeechEnd,
        capture: CaptureOutcome,
        resolution: ShowUtteranceResolution,
        admission: ShowUtteranceAdmission,
    ) -> _CommitDecision:
        """Execute an explicit current-pointer click under the active Show lifecycle."""

        transition_id = self._new_show_transition_id()
        controller = cast(Any, self._show_controller)
        if not hasattr(controller, "prepare_pointer_click") or not hasattr(
            controller,
            "complete_click",
        ):
            self._emit(
                ShowRecognitionResolved(
                    utterance_id=event.utterance_id,
                    disposition="pointer_refused",
                    reason="show_click_unavailable",
                    routing_mode=resolution.routing_mode,
                    routing_generation=resolution.routing_generation,
                    constrained_text=resolution.constrained_text,
                    general_veto=resolution.general_veto,
                    mode=admission.mode,
                    mode_epoch=admission.mode_epoch,
                    target_epoch=admission.target_epoch,
                    target_revision=admission.target_revision,
                    preflight_status="validator_unavailable",
                    click_status="refused",
                    action=_pointer_action_name(resolution.action),
                    modifiers=resolution.action.modifiers,
                )
            )
            return _CommitDecision(
                utterance=UtteranceOutcome(
                    event.utterance_id,
                    resolution.constrained_text or "",
                    "success",
                    capture.snapshot.snapshot_id,
                    "show_click_unavailable",
                    terminal_stage="complete",
                )
            )

        preparation = controller.prepare_pointer_click(
            admission,
            utterance_id=event.utterance_id,
            action=resolution.action,
        )
        if not isinstance(preparation, ShowClickPreparation):
            raise TypeError("show controller must return ShowClickPreparation")
        return self._complete_show_click_decision(
            event,
            capture,
            resolution,
            admission,
            preparation,
            transition_id=transition_id,
            command_id="show.pointer",
        )

    def _show_number_decision(
        self,
        event: SpeechEnd,
        capture: CaptureOutcome,
        resolution: ShowUtteranceResolution,
        admission: ShowUtteranceAdmission,
    ) -> _CommitDecision:
        """Preflight, execute, and apply one controller-owned Show click."""

        number = resolution.number
        assert number is not None
        transition_id = self._new_show_transition_id()
        controller = cast(Any, self._show_controller)
        if not hasattr(controller, "prepare_click") or not hasattr(
            controller,
            "complete_click",
        ):
            self._emit(
                ShowRecognitionResolved(
                    utterance_id=event.utterance_id,
                    disposition="number_refused",
                    reason="show_click_unavailable",
                    routing_mode=resolution.routing_mode,
                    routing_generation=resolution.routing_generation,
                    number=number,
                    constrained_text=resolution.constrained_text,
                    general_veto=resolution.general_veto,
                    mode=admission.mode,
                    mode_epoch=admission.mode_epoch,
                    target_epoch=admission.target_epoch,
                    target_revision=admission.target_revision,
                    preflight_status="validator_unavailable",
                    click_status="refused",
                    action=_pointer_action_name(resolution.action),
                    modifiers=resolution.action.modifiers,
                )
            )
            return _CommitDecision(
                utterance=UtteranceOutcome(
                    event.utterance_id,
                    resolution.constrained_text or "",
                    "success",
                    capture.snapshot.snapshot_id,
                    "show_click_unavailable",
                    terminal_stage="complete",
                )
            )

        preparation = controller.prepare_click(
            admission,
            number,
            utterance_id=event.utterance_id,
            action=resolution.action,
        )
        if not isinstance(preparation, ShowClickPreparation):
            raise TypeError("show controller must return ShowClickPreparation")
        plan = preparation.plan
        execution: ExecutionResult | None = None
        plan_ms = 0.0
        execute_ms = 0.0
        if plan is not None:
            execute_started = self._perf_counter()
            execution = self._execute_backend_plan(plan)
            execute_ms = max(0.0, (self._perf_counter() - execute_started) * 1000)

        previous_mode = self._state_store.snapshot().voice_muffin.show_mode
        lifecycle = controller.complete_click(
            preparation,
            execution,
            transition_id=transition_id,
        )
        if not isinstance(lifecycle, ShowTransitionResult):
            raise TypeError("show controller must return ShowTransitionResult")

        click_status = _show_click_status(preparation, execution)
        disposition: ShowRecognitionDisposition
        if (
            preparation.preflight.status != "valid"
            and lifecycle.disposition == "silent"
            and lifecycle.target_events
        ):
            disposition = "refresh_started"
        elif click_status == "success":
            disposition = "number_executed"
        else:
            disposition = "number_refused"
        point = (
            None
            if preparation.preflight.target is None
            else preparation.preflight.target.click_point
        )
        reason = (
            "show_click_success"
            if click_status == "success"
            else (
                preparation.preflight.status
                if preparation.preflight.status != "valid"
                else f"show_click_{click_status}"
            )
        )
        self._emit(
            ShowRecognitionResolved(
                utterance_id=event.utterance_id,
                disposition=disposition,
                reason=reason,
                routing_mode=resolution.routing_mode,
                routing_generation=resolution.routing_generation,
                number=number,
                constrained_text=resolution.constrained_text,
                general_veto=resolution.general_veto,
                mode=admission.mode,
                mode_epoch=admission.mode_epoch,
                target_epoch=preparation.preflight.target_epoch,
                target_revision=preparation.preflight.target_revision,
                preflight_status=preparation.preflight.status,
                click_status=click_status,
                click_x=None if point is None else point.x,
                click_y=None if point is None else point.y,
                action=_pointer_action_name(resolution.action),
                modifiers=resolution.action.modifiers,
            )
        )

        lifecycle_events = self._show_result_events(
            lifecycle,
            transition_id=transition_id,
            utterance_id=event.utterance_id,
            requested=previous_mode,
            previous=previous_mode,
        )
        terminal_events: list[RuntimeEvent] = []
        plan_outcome: PlanOutcome | None = None
        if plan is not None and execution is not None:
            effect_total, executed = _normalized_execution_counts(execution, 1)
            plan_outcome = PlanOutcome(
                plan_id=plan.plan_id,
                command_id="show.number",
                status=execution.status,
                platform_ops_total=effect_total,
                platform_ops_executed=executed,
                details=execution.details,
                effect_evidence=execution.effect_evidence,
            )
            terminal_events.append(
                PlanExecuted(
                    utterance_id=event.utterance_id,
                    command_id="show.number",
                    status=execution.status,
                    ops_summary=summarize_ops(plan.ops),
                    plan_ms=plan_ms,
                    execute_ms=execute_ms,
                    details=execution.details,
                    platform_ops_total=effect_total,
                    platform_ops_executed=executed,
                    effect_evidence=execution.effect_evidence,
                )
            )
        terminal_events.extend(lifecycle_events)

        details: str
        if execution is None:
            status: UtteranceStatus = "precondition_failed"
            total_ops = executed_ops = 0
            evidence = EffectEvidence.NOT_APPLICABLE
            details = preparation.preflight.status
        else:
            status = execution.status
            total_ops, executed_ops = _normalized_execution_counts(execution, 1)
            evidence = execution.effect_evidence
            details = execution.details
        return _CommitDecision(
            utterance=UtteranceOutcome(
                event.utterance_id,
                resolution.constrained_text or "",
                status,
                capture.snapshot.snapshot_id,
                details,
                total_ops=total_ops,
                executed_ops=executed_ops,
                effect_evidence=evidence,
                terminal_stage=("complete" if status == "success" else "commands"),
                primary_failure_reason=(None if status == "success" else reason),
            ),
            plan=plan_outcome,
            show_mode=(
                lifecycle.mode if lifecycle.disposition == "changed" else None
            ),
            terminal_events=tuple(terminal_events),
        )

    def _complete_show_click_decision(
        self,
        event: SpeechEnd,
        capture: CaptureOutcome,
        resolution: ShowUtteranceResolution,
        admission: ShowUtteranceAdmission,
        preparation: ShowClickPreparation,
        *,
        transition_id: str,
        command_id: str,
    ) -> _CommitDecision:
        """Execute a prepared Show effect and publish its shared click lifecycle."""

        plan = preparation.plan
        execution: ExecutionResult | None = None
        execute_ms = 0.0
        if plan is not None:
            execute_started = self._perf_counter()
            execution = self._execute_backend_plan(plan)
            execute_ms = max(0.0, (self._perf_counter() - execute_started) * 1000)

        previous_mode = self._state_store.snapshot().voice_muffin.show_mode
        controller = cast(Any, self._show_controller)
        lifecycle = controller.complete_click(
            preparation,
            execution,
            transition_id=transition_id,
        )
        if not isinstance(lifecycle, ShowTransitionResult):
            raise TypeError("show controller must return ShowTransitionResult")

        click_status = _show_click_status(preparation, execution)
        disposition: ShowRecognitionDisposition = (
            "pointer_executed" if click_status == "success" else "pointer_refused"
        )
        reason = (
            "show_click_success"
            if click_status == "success"
            else (
                preparation.preflight.status
                if preparation.preflight.status != "valid"
                else f"show_click_{click_status}"
            )
        )
        self._emit(
            ShowRecognitionResolved(
                utterance_id=event.utterance_id,
                disposition=disposition,
                reason=reason,
                routing_mode=resolution.routing_mode,
                routing_generation=resolution.routing_generation,
                constrained_text=resolution.constrained_text,
                general_veto=resolution.general_veto,
                mode=admission.mode,
                mode_epoch=admission.mode_epoch,
                target_epoch=preparation.preflight.target_epoch,
                target_revision=preparation.preflight.target_revision,
                preflight_status=preparation.preflight.status,
                click_status=click_status,
                action=_pointer_action_name(resolution.action),
                modifiers=resolution.action.modifiers,
            )
        )

        lifecycle_events = self._show_result_events(
            lifecycle,
            transition_id=transition_id,
            utterance_id=event.utterance_id,
            requested=previous_mode,
            previous=previous_mode,
        )
        terminal_events: list[RuntimeEvent] = []
        plan_outcome: PlanOutcome | None = None
        if plan is not None and execution is not None:
            effect_total, executed = _normalized_execution_counts(execution, 1)
            plan_outcome = PlanOutcome(
                plan_id=plan.plan_id,
                command_id=command_id,
                status=execution.status,
                platform_ops_total=effect_total,
                platform_ops_executed=executed,
                details=execution.details,
                effect_evidence=execution.effect_evidence,
            )
            terminal_events.append(
                PlanExecuted(
                    utterance_id=event.utterance_id,
                    command_id=command_id,
                    status=execution.status,
                    ops_summary=summarize_ops(plan.ops),
                    plan_ms=0.0,
                    execute_ms=execute_ms,
                    details=execution.details,
                    platform_ops_total=effect_total,
                    platform_ops_executed=executed,
                    effect_evidence=execution.effect_evidence,
                )
            )
        terminal_events.extend(lifecycle_events)

        details: str
        if execution is None:
            status: UtteranceStatus = "precondition_failed"
            total_ops = executed_ops = 0
            evidence = EffectEvidence.NOT_APPLICABLE
            details = preparation.preflight.status
        else:
            status = execution.status
            total_ops, executed_ops = _normalized_execution_counts(execution, 1)
            evidence = execution.effect_evidence
            details = execution.details
        return _CommitDecision(
            utterance=UtteranceOutcome(
                event.utterance_id,
                resolution.constrained_text or "",
                status,
                capture.snapshot.snapshot_id,
                details,
                total_ops=total_ops,
                executed_ops=executed_ops,
                effect_evidence=evidence,
                terminal_stage=("complete" if status == "success" else "commands"),
                primary_failure_reason=(None if status == "success" else reason),
            ),
            plan=plan_outcome,
            show_mode=(
                lifecycle.mode if lifecycle.disposition == "changed" else None
            ),
            terminal_events=tuple(terminal_events),
        )

    def _state_transaction_id(self, utterance_id: str) -> str:
        return f"state-transaction:{self._run_id}:{utterance_id}"

    def _finalize_mixed_text_decision(
        self,
        decision: _CommitDecision,
        transaction: UtteranceStateTransaction,
        event: SpeechEnd,
    ) -> _CommitDecision:
        application = decision.pending_mixed_text
        assert application is not None
        if (
            application.state_transaction_id != transaction.state_transaction_id
            or application.identity is not transaction.program_identity
            or application.configuration_generation != transaction.configuration_generation
        ):
            return self._mixed_text_failure_decision(
                decision,
                application,
                code="prepared_application_transaction_mismatch",
                terminal_stage="consumer",
            )
        if (
            application.execution_mode != "recording"
            and application.execution_mode != self._backend_info.effect_mode
        ):
            return self._mixed_text_failure_decision(
                decision,
                application,
                code="prepared_application_execution_mode_mismatch",
                terminal_stage="consumer",
            )

        application = self._recheck_dictation_context_lease(
            application,
            reason="lease_changed_before_state_prepare",
        )
        (
            prepared,
            last_dictation_update,
        ) = self._prepare_mixed_text_success_state(
            decision,
            transaction,
            application,
        )
        if isinstance(prepared, StatePrepareRejected):
            failure = self._mixed_text_failure_decision(
                decision,
                application,
                code=(f"state_prepare_{prepared.receipt.diagnostic_code or 'rejected'}"),
                terminal_stage="state_commit",
                receipt=prepared.receipt,
            )
            return replace(
                failure,
                pending_mixed_text=None,
                state_commit_receipt=prepared.receipt,
            )
        assert isinstance(prepared, PreparedStateCommit)

        rechecked_application = self._recheck_dictation_context_lease(
            application,
            reason="lease_changed_after_state_prepare",
        )
        if rechecked_application is not application:
            self._discard_prepared_state(prepared)
            application = rechecked_application
            (
                prepared,
                last_dictation_update,
            ) = self._prepare_mixed_text_success_state(
                decision,
                transaction,
                application,
            )
            if isinstance(prepared, StatePrepareRejected):
                failure = self._mixed_text_failure_decision(
                    decision,
                    application,
                    code=(
                        "state_prepare_"
                        f"{prepared.receipt.diagnostic_code or 'rejected'}"
                    ),
                    terminal_stage="state_commit",
                    receipt=prepared.receipt,
                )
                return replace(
                    failure,
                    pending_mixed_text=None,
                    state_commit_receipt=prepared.receipt,
                )
            assert isinstance(prepared, PreparedStateCommit)

        request = application.guarded_text_request
        if request is None:
            if self._stop_requested.is_set():
                self._state_store.discard_prepared(prepared)
                failure = self._mixed_text_failure_decision(
                    decision,
                    application,
                    code="cancelled_before_state_commit",
                    terminal_stage="state_commit",
                    cancelled_without_delivery=True,
                )
                return self._commit_mixed_text_failure_root(
                    failure,
                    transaction,
                    application,
                )
            receipt = self._commit_prepared_with_receipt_resolution(prepared)
            if receipt is None:
                self._enter_mixed_text_quarantine(
                    application,
                    "commit_receipt_unresolved",
                )
                failure = self._mixed_text_failure_decision(
                    decision,
                    application,
                    code="commit_receipt_unresolved",
                    terminal_stage="state_commit",
                )
                return replace(
                    failure,
                    pending_mixed_text=None,
                    state_commit_attempted=True,
                )
            if receipt.committed:
                return self._publish_committed_last_dictation(
                    self._mixed_text_success_decision(
                        decision,
                        application,
                        delivery=None,
                        receipt=receipt,
                    ),
                    application,
                    last_dictation_update,
                )
            failure = self._mixed_text_failure_decision(
                decision,
                application,
                code=(f"state_commit_{receipt.diagnostic_code or 'rejected'}"),
                terminal_stage="state_commit",
                receipt=receipt,
            )
            return replace(failure, pending_mixed_text=None)

        directive_update = application.directive_state_update
        assert directive_update is not None
        current = self._state_store.snapshot()
        effective_mic_state = (
            decision.mic_state if decision.mic_state is not None else current.voice_muffin.mic_state
        )
        if (
            current.voice_muffin_state_epoch != request.expected_state_epoch
            or current.voice_muffin.directive_state != directive_update.before
            or effective_mic_state != "awake"
        ):
            self._state_store.discard_prepared(prepared)
            failure = self._mixed_text_failure_decision(
                decision,
                application,
                code=(
                    "microphone_state_changed"
                    if effective_mic_state != "awake"
                    else "state_basis_changed_before_text"
                ),
                terminal_stage="text_effect",
            )
            return self._commit_mixed_text_failure_root(
                failure,
                transaction,
                application,
            )

        # This is the dictation equivalent of a command's first execution attempt.
        text_delivery_started_monotonic = self._monotonic()
        endpoint_to_text_delivery_ms = max(
            0.0,
            (text_delivery_started_monotonic - event.ended_at_monotonic) * 1000.0,
        )
        timing_ledger.mark("execution_start")
        with timing_ledger.span("delivery"):
            guarded = self._guarded_text_service.execute(
                request,
                cancel=self._stop_requested,
            )
        delivery = guarded.delivery
        canonical = None if delivery is None else delivery.canonical_complete_effect
        if (
            guarded.disposition in {"live_applied", "simulated"}
            and canonical == application.expected_complete_effect
        ):
            receipt = self._commit_prepared_with_receipt_resolution(prepared)
            if receipt is None:
                self._enter_mixed_text_quarantine(
                    application,
                    "commit_receipt_unresolved",
                )
                failure = self._mixed_text_failure_decision(
                    decision,
                    application,
                    code="commit_receipt_unresolved",
                    terminal_stage="state_commit",
                    guarded=guarded,
                    endpoint_to_text_delivery_ms=endpoint_to_text_delivery_ms,
                )
                return replace(
                    failure,
                    pending_mixed_text=None,
                    state_commit_attempted=True,
                )
            if receipt.committed:
                return self._publish_committed_last_dictation(
                    self._mixed_text_success_decision(
                        decision,
                        application,
                        delivery=delivery,
                        receipt=receipt,
                        endpoint_to_text_delivery_ms=endpoint_to_text_delivery_ms,
                    ),
                    application,
                    last_dictation_update,
                )
            self._enter_mixed_text_quarantine(
                application,
                "post_effect_prepared_root_conflict",
            )
            failure = self._mixed_text_failure_decision(
                decision,
                application,
                code=(
                    f"post_effect_prepared_root_conflict:{receipt.diagnostic_code or 'rejected'}"
                ),
                terminal_stage="state_commit",
                guarded=guarded,
                receipt=receipt,
                endpoint_to_text_delivery_ms=endpoint_to_text_delivery_ms,
            )
            return replace(failure, pending_mixed_text=None)

        self._state_store.discard_prepared(prepared)
        if guarded.disposition in {"live_applied", "simulated"}:
            self._enter_mixed_text_quarantine(
                application,
                "canonical_effect_mismatch",
            )
            code = "canonical_effect_mismatch"
        else:
            code = guarded.code or "text_delivery_failed"
        failure = self._mixed_text_failure_decision(
            decision,
            application,
            code=code,
            terminal_stage="text_effect",
            guarded=guarded,
            endpoint_to_text_delivery_ms=endpoint_to_text_delivery_ms,
        )
        return self._commit_mixed_text_failure_root(
            failure,
            transaction,
            application,
        )

    def _recheck_dictation_context_lease(
        self,
        application: PreparedMixedTextApplication,
        *,
        reason: str,
    ) -> PreparedMixedTextApplication:
        resolution = application.dictation_context_resolution
        if resolution is None or not resolution.used_chain:
            return application
        counts, monitor_reason = self._sample_dictation_input_counts()
        if continuity_lease_is_current(resolution, counts):
            return application
        cause = monitor_reason or "monitor_unavailable"
        if counts is not None and resolution.counts_current is not None:
            cause = dictation_input_change_reason(resolution.counts_current, counts)
        return application.select_continuity_fallback(reason, unavailable_reason=cause)

    def _prepare_mixed_text_success_state(
        self,
        decision: _CommitDecision,
        transaction: UtteranceStateTransaction,
        application: PreparedMixedTextApplication,
    ) -> tuple[
        PreparedStateCommit | StatePrepareRejected,
        _PendingLastDictationUpdate | None,
    ]:
        last_dictation_update = self._prepare_last_dictation_update(
            application
        )
        expected_success = self._mixed_text_success_decision(
            decision,
            application,
            delivery=None,
            receipt=None,
        )
        success_transaction = (
            transaction
            if transaction.receipt_role == "isolated_simulation"
            else replace(transaction, receipt_role="mixed_success")
        )
        with timing_ledger.span("state_commit"):
            prepared = self._state_store.prepare_utterance_result(
                transaction=success_transaction,
                prior_utterance=_durable_utterance_outcome(
                    expected_success.utterance
                ),
                prior_command=_durable_command_history(
                    expected_success.command
                ),
                plan_outcome=_durable_plan_history(expected_success.plan),
                mic_state=expected_success.mic_state,
                directive_state_update=application.directive_state_update,
                last_dictation_update=(
                    self._current_last_dictation_summary_update()
                    if last_dictation_update is None
                    else last_dictation_update.summary_update
                ),
            )
        return prepared, last_dictation_update

    def _commit_prepared_with_receipt_resolution(
        self,
        prepared: PreparedStateCommit,
    ) -> StateCommitReceipt | None:
        with timing_ledger.span("state_commit"):
            try:
                return self._state_store.commit_prepared(prepared)
            except Exception:
                try:
                    return self._state_store.receipt_for(
                        prepared.transaction.state_transaction_id
                    )
                except Exception:
                    return None

    def _discard_prepared_state(
        self,
        prepared: PreparedStateCommit,
    ) -> None:
        try:
            self._state_store.discard_prepared(prepared)
        except Exception:
            return

    def _prepare_last_dictation_update(
        self,
        application: PreparedMixedTextApplication,
    ) -> _PendingLastDictationUpdate | None:
        proposal = application.proposal
        request = application.guarded_text_request
        if (
            not isinstance(proposal, TextInsertionProposal)
            or request is None
        ):
            return None
        # Observe-only: password targets keep their last-dictation record; the
        # "suppressed_password" disposition stays registered but is unreachable
        # (see AGENTS.md core design decision).
        retained = transcript_for_debug(
            proposal.rendered_text,
            self.config.debug.sensitive_policy,
            request.endpoint_context,
        )
        if retained != proposal.rendered_text:
            return _PendingLastDictationUpdate(
                None,
                "suppressed_privacy",
            )
        intrinsic_start, intrinsic_end = proposal.intrinsic_span
        if intrinsic_start == intrinsic_end:
            return _PendingLastDictationUpdate(
                None,
                "suppressed_empty_intrinsic",
            )
        return _PendingLastDictationUpdate(
            LastDictationRecord(
                visible_text=proposal.rendered_text,
                intrinsic_start=intrinsic_start,
                intrinsic_end=intrinsic_end,
                visible_utf16_units=utf16_units(proposal.rendered_text),
                window_ref=request.final_target.active_window,
                element_ref=request.final_target.focus_element,
                execution_mode=application.execution_mode,
                source_utterance_id=application.identity.utterance_id,
                source_program_id=application.identity.program_id,
                created_at=self._monotonic(),
            )
        )

    def _count_learned_usage(self, application: PreparedMixedTextApplication) -> None:
        """Count learned entries a committed dictation applied; usage only (M132).

        Called only once the state commit succeeded, and read from the variant
        actually inserted, so previews, failed proposals, an unused continuity
        variant, and rejected transactions never count. A no-op casing
        decision changed no text and is not usage either.
        """

        store = self._lexicon_store
        basis = application.render_basis
        if store is None or basis is None:
            return
        keys = tuple(
            decision.candidate.learned_id
            for decision in basis.proposal.lexicon_decisions
            if decision.disposition == "applied"
            and decision.candidate.learned_id is not None
            and not decision.candidate.no_op
        )
        if keys:
            store.record_auto_applied(keys)

    def _publish_committed_last_dictation(
        self,
        decision: _CommitDecision,
        application: PreparedMixedTextApplication,
        update: _PendingLastDictationUpdate | None,
    ) -> _CommitDecision:
        terminal_events = decision.terminal_events
        self._count_learned_usage(application)
        if update is not None:
            previous = self._last_dictation
            self._last_dictation = update.record
            # Built from the variant actually inserted: after a continuity
            # fallback the application already carries the fallback's basis.
            self._last_dictation_lexicon = (
                None
                if update.record is None or application.render_basis is None
                else LastDictationLexiconEvidence.from_render_basis(
                    application.render_basis,
                    source_utterance_id=update.record.source_utterance_id,
                    raw_tokens=application.payload_tokens,
                )
            )
            disposition: Literal[
                "created_from_dictation",
                "replaced_from_dictation",
                "suppressed_password",
                "suppressed_privacy",
                "suppressed_empty_intrinsic",
            ]
            if update.suppression is not None:
                disposition = update.suppression
            elif previous is None:
                disposition = "created_from_dictation"
            else:
                disposition = "replaced_from_dictation"
            terminal_events = (
                *terminal_events,
                LastDictationRecorded(
                    utterance_id=application.identity.utterance_id,
                    source_program_id=application.identity.program_id,
                    disposition=disposition,
                    record_present_after=update.record is not None,
                    execution_mode=application.execution_mode,
                    diagnostic_visible_text=(
                        None
                        if update.record is None
                        else update.record.visible_text
                    ),
                    diagnostic_intrinsic_text=(
                        None
                        if update.record is None
                        else update.record.intrinsic_text
                    ),
                ),
            )
        continuity_event = self._publish_dictation_context_success(
            application,
            update,
        )
        if continuity_event is not None:
            terminal_events = (*terminal_events, continuity_event)
        return replace(
            decision,
            terminal_events=terminal_events,
        )

    def _publish_dictation_context_success(
        self,
        application: PreparedMixedTextApplication,
        update: _PendingLastDictationUpdate | None,
    ) -> DictationContinuity | None:
        resolution = application.dictation_context_resolution
        proposal = application.proposal
        request = application.guarded_text_request
        if (
            resolution is None
            or not isinstance(proposal, TextInsertionProposal)
            or request is None
        ):
            return None

        lease_before = resolution.counts_current
        diagnostic_before = (
            resolution.counts_before or resolution.counts_current
        )
        after, monitor_reason = self._sample_dictation_input_counts()
        prior_chain = self._dictation_context_chain
        event_update: Literal[
            "seeded",
            "extended",
            "cleared",
            "none",
        ] = "none"
        event_reason = resolution.reason

        if application.execution_mode != "live":
            if prior_chain is not None:
                event_update = "cleared"
            self._dictation_context_chain = None
            event_reason = "execution_mode_not_live"
        elif resolution.mode == "exact" or (
            resolution.mode in {"captured", "app_rule_seed"}
            and not resolution.seed_eligible
        ):
            if prior_chain is not None:
                event_update = "cleared"
            self._dictation_context_chain = None
        elif update is None or update.record is None:
            if prior_chain is not None:
                event_update = "cleared"
            self._dictation_context_chain = None
            event_reason = (
                "retention_suppressed"
                if update is None or update.suppression is None
                else update.suppression
            )
        elif after is None or lease_before is None:
            if prior_chain is not None:
                event_update = "cleared"
            self._dictation_context_chain = None
            event_reason = monitor_reason or "monitor_unavailable_after_delivery"
        elif lease_before.relevant != after.relevant:
            if prior_chain is not None:
                event_update = "cleared"
            self._dictation_context_chain = None
            event_reason = "continuity_changed_during_delivery"
        elif resolution.mode in {
            "captured",
            "exact_seed",
            "app_rule_seed",
        }:
            # Captured and fresh-target renders seed a new delivered tail,
            # even when a captured quote borrowed intent from the prior chain.
            self._dictation_context_chain = DictationContextChain.seed(
                rendered_text=proposal.rendered_text,
                trailing_quote_role=proposal.trailing_quote_role,
                window_ref=request.final_target.active_window,
                element_ref=request.final_target.focus_element,
                input_counts=after,
                source_utterance_id=application.identity.utterance_id,
            )
            event_update = "seeded"
        elif (
            resolution.mode == "inferred_left"
            and prior_chain is not None
            and prior_chain.chain_id == resolution.chain_id
        ):
            self._dictation_context_chain = prior_chain.extend(
                rendered_text=proposal.rendered_text,
                trailing_quote_role=proposal.trailing_quote_role,
                element_ref=request.final_target.focus_element,
                input_counts=after,
                source_utterance_id=application.identity.utterance_id,
            )
            event_update = "extended"
        else:
            if prior_chain is not None:
                event_update = "cleared"
            self._dictation_context_chain = None
            event_reason = "chain_changed_before_publication"

        chain = self._dictation_context_chain
        # Retention happens after the renderer's decision. Keep its failure for
        # the next insertion, without overwriting this insertion's resolution.
        self._dictation_context_unavailable_reason = (
            (
                resolution.seed_ineligible_reason or "continuity_not_retained"
                if event_reason == "captured_context_available"
                else event_reason
            )
            if chain is None
            else None
        )
        event_chain_id = (
            chain.chain_id
            if chain is not None
            else resolution.chain_id
        )
        return DictationContinuity(
            utterance_id=application.identity.utterance_id,
            mode=resolution.mode,
            selection_unavailable=resolution.selection_unavailable,
            update=event_update,
            reason=event_reason,
            chain_id=event_chain_id,
            target_match=resolution.target_match,
            counts_before=_dictation_relevant_counts(
                diagnostic_before
            ),
            counts_after=_dictation_relevant_counts(after),
            ignored_wheel_delta=_dictation_wheel_delta(
                diagnostic_before,
                after,
            ),
            tail_before=resolution.tail_before,
            effective_left=resolution.effective_left,
            rendered=proposal.rendered_text,
            tail_after="" if chain is None else chain.tail,
            program_id=application.identity.program_id,
            resolution_reason=resolution.reason,
            unavailable_reason=resolution.unavailable_reason,
            source_utterance_id=resolution.source_utterance_id,
        )

    def _clear_dictation_context(self, reason: str) -> None:
        """Remember why continuity was lost without retaining unusable text."""

        self._dictation_context_chain = None
        self._dictation_context_unavailable_reason = reason

    def _end_continuity_after_effect(self) -> None:
        """Any effect other than guarded dictation ends continuity and resamples the status."""

        self._clear_dictation_context("preceding_voice_muffin_effect")
        # The same non-text effects may have moved the target (switch, tab, key
        # presses): refresh the status once they commit. Plain dictation does
        # not trigger a sample.
        sampler = self._context_status_sampler
        if sampler is not None:
            sampler.request_refresh()

    def _clear_last_dictation_if_backend_poisoned(self) -> None:
        try:
            poisoned = getattr(self.backend, "poison_record", None)
        except Exception:
            poisoned = None
        if poisoned is not None:
            self._last_dictation = None
            self._last_dictation_lexicon = None
            self._clear_dictation_context("backend_poisoned")

    def _current_last_dictation_summary_update(
        self,
    ) -> LastDictationSummaryUpdate:
        record = self._last_dictation
        return LastDictationSummaryUpdate(
            None if record is None else record.summary()
        )

    def _commit_mixed_text_failure_root(
        self,
        decision: _CommitDecision,
        transaction: UtteranceStateTransaction,
        application: PreparedMixedTextApplication,
    ) -> _CommitDecision:
        prepared = self._state_store.prepare_utterance_result(
            transaction=transaction,
            prior_utterance=_durable_utterance_outcome(decision.utterance),
            prior_command=_durable_command_history(decision.command),
            plan_outcome=_durable_plan_history(decision.plan),
            mic_state=decision.mic_state,
            directive_state_update=None,
            last_dictation_update=(
                self._current_last_dictation_summary_update()
            ),
        )
        if isinstance(prepared, StatePrepareRejected):
            return self._attach_mixed_text_state_receipt(
                replace(
                    decision,
                    pending_mixed_text=None,
                    state_commit_receipt=prepared.receipt,
                ),
                application,
                prepared.receipt,
            )
        receipt = self._commit_prepared_with_receipt_resolution(prepared)
        if receipt is None:
            self._enter_mixed_text_quarantine(
                application,
                "commit_receipt_unresolved",
            )
            return replace(
                decision,
                pending_mixed_text=None,
                state_commit_attempted=True,
            )
        program = cast(CommandProgramOutcome, decision.command)
        if not receipt.committed and program.text_effect_disposition in {
            "partially_applied",
            "indeterminate",
        }:
            self._enter_mixed_text_quarantine(
                application,
                "post_effect_prepared_root_conflict",
            )
        return self._attach_mixed_text_state_receipt(
            replace(
                decision,
                pending_mixed_text=None,
                state_commit_receipt=receipt,
            ),
            application,
            receipt,
        )

    def _attach_mixed_text_state_receipt(
        self,
        decision: _CommitDecision,
        application: PreparedMixedTextApplication,
        receipt: StateCommitReceipt,
    ) -> _CommitDecision:
        if receipt.state_transaction_id != application.state_transaction_id:
            raise ValueError("mixed-text receipt transaction differs from application")
        program = cast(CommandProgramOutcome, decision.command)
        program = replace(
            program,
            state_transaction_id=receipt.state_transaction_id,
            state_commit_disposition=receipt.disposition,
            state_commit_role=receipt.role,
            resulting_state_epoch=receipt.resulting_epoch,
        )
        utterance = replace(
            decision.utterance,
            state_transaction_id=receipt.state_transaction_id,
            state_commit_disposition=receipt.disposition,
            state_commit_role=receipt.role,
            resulting_state_epoch=receipt.resulting_epoch,
        )
        terminal_events = tuple(
            (
                replace(
                    event,
                    state_transaction_id=receipt.state_transaction_id,
                    state_commit_disposition=receipt.disposition,
                    state_commit_role=receipt.role,
                    resulting_state_epoch=receipt.resulting_epoch,
                )
                if isinstance(event, MixedTextConsumed)
                else cast(CommandProgramOutcome, program)
                if isinstance(event, CommandProgramOutcome)
                else event
            )
            for event in decision.terminal_events
        )
        return replace(
            decision,
            utterance=utterance,
            command=program,
            plan=program,
            terminal_events=terminal_events,
        )

    @staticmethod
    def _attach_terminal_state_receipt(
        decision: _CommitDecision,
        transaction: UtteranceStateTransaction,
        receipt: StateCommitReceipt,
    ) -> _CommitDecision:
        if receipt.state_transaction_id != transaction.state_transaction_id:
            raise ValueError("terminal receipt transaction differs from utterance")
        program = (
            replace(
                decision.command,
                state_transaction_id=receipt.state_transaction_id,
                state_commit_disposition=receipt.disposition,
                state_commit_role=receipt.role,
                resulting_state_epoch=receipt.resulting_epoch,
            )
            if isinstance(decision.command, CommandProgramOutcome)
            else decision.command
        )
        utterance = replace(
            decision.utterance,
            state_transaction_id=receipt.state_transaction_id,
            state_commit_disposition=receipt.disposition,
            state_commit_role=receipt.role,
            resulting_state_epoch=receipt.resulting_epoch,
        )
        terminal_events = tuple(
            (
                replace(
                    event,
                    state_transaction_id=receipt.state_transaction_id,
                    state_commit_disposition=receipt.disposition,
                    state_commit_role=receipt.role,
                    resulting_state_epoch=receipt.resulting_epoch,
                )
                if isinstance(event, MixedTextConsumed)
                else cast(CommandProgramOutcome, program)
                if isinstance(event, CommandProgramOutcome)
                else event
            )
            for event in decision.terminal_events
        )
        return replace(
            decision,
            utterance=utterance,
            command=program,
            plan=(
                program
                if isinstance(program, CommandProgramOutcome)
                else decision.plan
            ),
            terminal_events=terminal_events,
        )

    def _mixed_text_success_decision(
        self,
        decision: _CommitDecision,
        application: PreparedMixedTextApplication,
        *,
        delivery: TextDeliveryResult | None,
        receipt: StateCommitReceipt | None,
        endpoint_to_text_delivery_ms: float | None = None,
    ) -> _CommitDecision:
        program = cast(CommandProgramOutcome, decision.command)
        expected = application.expected_complete_effect
        text_total = int(application.guarded_text_request is not None)
        text_executed = text_total
        evidence = EffectEvidence.NOT_APPLICABLE if expected is None else expected.effect_evidence
        disposition: TextEffectDisposition
        if application.execution_mode == "recording":
            disposition = "recorded_no_effect"
        elif application.guarded_text_request is None:
            disposition = "not_requested"
        elif application.execution_mode == "live":
            disposition = "live_applied"
        else:
            disposition = "simulated"
        delivery_status: TextDeliveryStatus = (
            "not_started" if delivery is None and text_total == 0 else "complete"
        )
        units_total = 0
        units_confirmed = 0
        canonical = expected
        if delivery is not None:
            text_executed = delivery.platform_result.executed_ops
            evidence = delivery.platform_result.effect_evidence
            disposition = "live_applied" if application.execution_mode == "live" else "simulated"
            delivery_status = delivery.status
            units_total = delivery.utf16_units_total
            units_confirmed = delivery.utf16_units_confirmed
            canonical = delivery.canonical_complete_effect
        elif application.guarded_text_request is not None:
            units_total = utf16_units(application.guarded_text_request.text)
            units_confirmed = units_total
        public_committed = application.execution_mode == "live" and (
            receipt is None or receipt.committed
        )
        terminal_stage: ProgramTerminalStage = (
            program.terminal_stage
            if program.failure_reason is not None
            else "complete"
        )
        merged_evidence = _merge_effect_evidence(
            program.effect_evidence,
            evidence,
        )
        program = replace(
            program,
            platform_effects_total=(program.platform_effects_total + text_total),
            platform_effects_executed=(program.platform_effects_executed + text_executed),
            mixed_text_consumed=True,
            mixed_text_committed=public_committed,
            effect_evidence=merged_evidence,
            execution_mode=application.execution_mode,
            text_effect_disposition=disposition,
            text_delivery_status=delivery_status,
            text_utf16_units_total=units_total,
            text_utf16_units_confirmed=units_confirmed,
            canonical_text_effect=canonical,
            terminal_stage=terminal_stage,
        )
        utterance = replace(
            decision.utterance,
            total_ops=decision.utterance.total_ops + text_total,
            executed_ops=(decision.utterance.executed_ops + text_executed),
            effect_evidence=merged_evidence,
            terminal_stage=terminal_stage,
            primary_failure_reason=program.failure_reason,
            secondary_failure_reason=program.secondary_failure_reason,
        )
        mixed_event = self._updated_mixed_text_event(
            decision,
            application,
            status="success",
            consumed=True,
            committed=public_committed,
            disposition=disposition,
            delivery=delivery,
            receipt=receipt,
            terminal_stage=terminal_stage,
            endpoint_to_text_delivery_ms=endpoint_to_text_delivery_ms,
            primary_failure_reason=program.failure_reason,
            secondary_failure_reason=program.secondary_failure_reason,
        )
        terminal_events = _replace_mixed_text_terminal_events(
            decision.terminal_events,
            mixed_event,
            program,
            insertion_context=application.insertion_context,
            dictation_context_resolution=application.dictation_context_resolution,
            text_plan_event=(
                None
                if delivery is None
                else _mixed_text_plan_event(
                    application,
                    delivery,
                )
            ),
        )
        return replace(
            decision,
            utterance=utterance,
            command=program,
            plan=program,
            terminal_events=terminal_events,
            pending_mixed_text=(application if receipt is None else None),
            state_commit_receipt=receipt,
        )

    def _mixed_text_failure_decision(
        self,
        decision: _CommitDecision,
        application: PreparedMixedTextApplication,
        *,
        code: str,
        terminal_stage: ProgramTerminalStage,
        guarded: GuardedTextResult | None = None,
        receipt: StateCommitReceipt | None = None,
        cancelled_without_delivery: bool = False,
        endpoint_to_text_delivery_ms: float | None = None,
    ) -> _CommitDecision:
        program = cast(CommandProgramOutcome, decision.command)
        delivery = None if guarded is None else guarded.delivery
        text_total = int(delivery is not None)
        text_executed = 0 if delivery is None else delivery.platform_result.executed_ops
        text_evidence = (
            EffectEvidence.NOT_APPLICABLE
            if delivery is None
            else delivery.platform_result.effect_evidence
        )
        merged_evidence = _merge_effect_evidence(
            program.effect_evidence,
            text_evidence,
        )
        prior_effect = program.platform_effects_executed + text_executed
        cancelled = cancelled_without_delivery or (
            delivery is not None and delivery.status in {"cancelled", "timeout"}
        )
        preflight = guarded is not None and guarded.disposition == "not_requested"
        if prior_effect:
            program_status: ProgramStatus = "partial_failure"
            utterance_status: UtteranceStatus = "partial_failure"
        elif cancelled:
            program_status = "cancelled"
            utterance_status = "cancelled"
        elif preflight:
            program_status = "rejected"
            utterance_status = "rejected"
        else:
            program_status = "internal_error"
            utterance_status = "internal_error"
        details = f"mixed-text finalization failed: {code}"
        mixed_failure_reason = f"mixed_text_{code}"
        existing_primary = program.failure_reason
        primary_failure_reason = existing_primary or mixed_failure_reason
        secondary_failure_reason = (
            mixed_failure_reason
            if existing_primary is not None
            and existing_primary != mixed_failure_reason
            else program.secondary_failure_reason
        )
        program_terminal_stage = (
            program.terminal_stage
            if existing_primary is not None
            else terminal_stage
        )
        disposition = "not_requested" if guarded is None else guarded.disposition
        delivery_status = "not_started" if delivery is None else delivery.status
        units_total = 0 if delivery is None else delivery.utf16_units_total
        units_confirmed = 0 if delivery is None else delivery.utf16_units_confirmed
        program = replace(
            program,
            status=program_status,
            platform_effects_total=(program.platform_effects_total + text_total),
            platform_effects_executed=prior_effect,
            details=details,
            terminal_stage=program_terminal_stage,
            failure_reason=primary_failure_reason,
            secondary_failure_reason=secondary_failure_reason,
            mixed_text_consumed=False,
            mixed_text_committed=False,
            effect_evidence=merged_evidence,
            execution_mode=application.execution_mode,
            text_effect_disposition=disposition,
            text_delivery_status=delivery_status,
            text_utf16_units_total=units_total,
            text_utf16_units_confirmed=units_confirmed,
            canonical_text_effect=None,
        )
        utterance = replace(
            decision.utterance,
            status=utterance_status,
            details=details,
            total_ops=decision.utterance.total_ops + text_total,
            executed_ops=prior_effect,
            effect_evidence=merged_evidence,
            terminal_stage=program_terminal_stage,
            primary_failure_reason=primary_failure_reason,
            secondary_failure_reason=secondary_failure_reason,
        )
        event_status: Literal[
            "success",
            "rejected",
            "error",
            "cancelled",
        ] = "cancelled" if cancelled else "rejected" if preflight else "error"
        mixed_event = self._updated_mixed_text_event(
            decision,
            application,
            status=event_status,
            consumed=False,
            committed=False,
            disposition=disposition,
            delivery=delivery,
            receipt=receipt,
            terminal_stage=terminal_stage,
            endpoint_to_text_delivery_ms=endpoint_to_text_delivery_ms,
            details=details,
            failure_code=code,
            primary_failure_reason=primary_failure_reason,
            secondary_failure_reason=secondary_failure_reason,
            refusal_details=(
                None
                if guarded is None or guarded.details == guarded.code
                else guarded.details
            ),
        )
        terminal_events = _replace_mixed_text_terminal_events(
            decision.terminal_events,
            mixed_event,
            program,
            insertion_context=application.insertion_context,
            dictation_context_resolution=application.dictation_context_resolution,
            text_plan_event=(
                None if delivery is None else _mixed_text_plan_event(application, delivery)
            ),
        )
        continuity_event = self._clear_dictation_context_after_failure(
            application,
            reason=code,
        )
        if continuity_event is not None:
            terminal_events = (*terminal_events, continuity_event)
        return replace(
            decision,
            utterance=utterance,
            command=program,
            plan=program,
            terminal_events=terminal_events,
            pending_mixed_text=None,
            state_commit_receipt=receipt,
        )

    def _clear_dictation_context_after_failure(
        self,
        application: PreparedMixedTextApplication,
        *,
        reason: str,
    ) -> DictationContinuity | None:
        resolution = application.dictation_context_resolution
        proposal = application.proposal
        if (
            resolution is None
            or not isinstance(proposal, TextInsertionProposal)
            or application.guarded_text_request is None
        ):
            return None
        prior_chain = self._dictation_context_chain
        self._clear_dictation_context(f"attempt_failed:{reason}")
        after, _ = self._sample_dictation_input_counts()
        diagnostic_before = (
            resolution.counts_before or resolution.counts_current
        )
        return DictationContinuity(
            utterance_id=application.identity.utterance_id,
            mode=resolution.mode,
            selection_unavailable=resolution.selection_unavailable,
            update="cleared" if prior_chain is not None else "none",
            reason=f"attempt_failed:{reason}",
            chain_id=resolution.chain_id,
            target_match=resolution.target_match,
            counts_before=_dictation_relevant_counts(
                diagnostic_before
            ),
            counts_after=_dictation_relevant_counts(after),
            ignored_wheel_delta=_dictation_wheel_delta(
                diagnostic_before,
                after,
            ),
            tail_before=resolution.tail_before,
            effective_left=resolution.effective_left,
            rendered=proposal.rendered_text,
            tail_after="",
            program_id=application.identity.program_id,
            resolution_reason=resolution.reason,
            unavailable_reason=resolution.unavailable_reason,
            source_utterance_id=resolution.source_utterance_id,
        )

    @staticmethod
    def _updated_mixed_text_event(
        decision: _CommitDecision,
        application: PreparedMixedTextApplication,
        *,
        status: Literal["success", "rejected", "error", "cancelled"],
        consumed: bool,
        committed: bool,
        disposition: TextEffectDisposition,
        delivery: TextDeliveryResult | None,
        receipt: StateCommitReceipt | None,
        terminal_stage: ProgramTerminalStage,
        endpoint_to_text_delivery_ms: float | None = None,
        details: str | None = None,
        failure_code: str | None = None,
        primary_failure_reason: str | None = None,
        secondary_failure_reason: str | None = None,
        refusal_details: str | None = None,
    ) -> MixedTextConsumed:
        original = next(
            event for event in decision.terminal_events if isinstance(event, MixedTextConsumed)
        )
        proposal = application.proposal
        text_proposal = proposal if isinstance(proposal, TextInsertionProposal) else None
        space_plan = (
            None if text_proposal is None else text_proposal.space_adjustment
        )
        space_outcome = (
            None if delivery is None else delivery.space_adjustment
        )
        policy = application.insertion_policy
        guidelines = application.transcription_guidelines
        transforms = () if text_proposal is None else text_proposal.applied_transforms
        applicable_one_shot_slots = (
            ()
            if text_proposal is None
            else tuple(sorted(text_proposal.one_shot_slots_to_consume_on_success))
        )
        state_was_committed = (
            status == "success"
            and application.execution_mode != "recording"
            and receipt is not None
            and receipt.committed
        )
        consumed_one_shot_slots = (
            applicable_one_shot_slots if state_was_committed else ()
        )
        punctuation_join_decisions: list[tuple[str, TextJoin, TextJoin]] = []
        punctuation_replacements: list[tuple[str, str, str]] = []
        for transform in transforms:
            if transform.transform != "spoken_punctuation":
                continue
            assert transform.join_left is not None
            assert transform.join_right is not None
            assert transform.input_text is not None
            assert transform.output_text is not None
            # Retain exact spoken and rendered punctuation for the user-facing
            # explanation instead of making the GUI reconstruct transformed text.
            punctuation_replacements.append(
                (
                    transform.origin_id,
                    transform.input_text,
                    transform.output_text,
                )
            )
            join_decision = (
                transform.origin_id,
                transform.join_left,
                transform.join_right,
            )
            if join_decision not in punctuation_join_decisions:
                punctuation_join_decisions.append(join_decision)
        proposed_state = (
            None
            if text_proposal is None
            else _directive_state_evidence(
                text_proposal.successor_state_after_success
            )
        )
        state_after = original.directive_state_before
        update = application.directive_state_update
        if state_was_committed and update is not None:
            state_after = _directive_state_evidence(update.after)
        request = application.guarded_text_request
        text_effects_total = int(
            delivery is not None
            or (status == "success" and request is not None)
        )
        text_effects_executed = (
            text_effects_total
            if delivery is None and status == "success"
            else 0
            if delivery is None
            else delivery.platform_result.executed_ops
        )
        text_effect_evidence = (
            application.expected_complete_effect.effect_evidence
            if delivery is None
            and status == "success"
            and application.expected_complete_effect is not None
            else EffectEvidence.NOT_APPLICABLE
            if delivery is None
            else delivery.platform_result.effect_evidence
        )
        text_utf16_units_total = (
            delivery.utf16_units_total
            if delivery is not None
            else 0
            if request is None or status != "success"
            else utf16_units(request.text)
        )
        text_utf16_units_confirmed = (
            delivery.utf16_units_confirmed
            if delivery is not None
            else text_utf16_units_total
            if status == "success"
            else 0
        )
        # The application is the selected variant, so after a continuity
        # fallback these describe the fallback's own phonetic pass.
        lexicon = (
            None
            if application.render_basis is None
            else application.render_basis.lexicon_proposal
        )
        return replace(
            original,
            status=status,
            consumed=consumed,
            committed=committed,
            terminal_stage=terminal_stage,
            details=original.details if details is None else details,
            execution_mode=application.execution_mode,
            text_effect_disposition=disposition,
            text_delivery_status=("not_started" if delivery is None else delivery.status),
            text_delivery_termination=(None if delivery is None else delivery.termination),
            # A preflight refusal has no delivery; keep its explanation visible.
            text_delivery_details=(
                (refusal_details or "")
                if delivery is None
                else delivery.platform_result.details
            ),
            text_utf16_units_total=text_utf16_units_total,
            text_utf16_units_confirmed=text_utf16_units_confirmed,
            endpoint_to_text_delivery_ms=endpoint_to_text_delivery_ms,
            proposal_id=application.proposal_id,
            final_target_evidence_id=(application.final_target_evidence_id),
            insertion_policy_resolution_id=(
                None if text_proposal is None else text_proposal.insertion_policy_resolution_id
            ),
            insertion_policy=None if policy is None else policy.name,
            insertion_policy_source=None if policy is None else policy.source,
            insertion_policy_rule_id=(
                None if policy is None else policy.matched_rule_id
            ),
            insertion_policy_fallback_reason=(
                None if policy is None else policy.fallback_reason
            ),
            insertion_policy_application_id=(
                None if policy is None else policy.matched_application_id
            ),
            insertion_policy_application_label=(
                "" if policy is None else policy.matched_application_label
            ),
            guideline_resolution_id=(
                None if text_proposal is None else text_proposal.guideline_resolution_id
            ),
            guideline_applied_overlays=(
                () if guidelines is None else guidelines.applied_overlays
            ),
            guideline_property_sources=(
                ()
                if guidelines is None
                else tuple(
                    (source.property_path, source.overlay_id)
                    for source in guidelines.property_sources
                )
            ),
            guideline_sentence_initial_caps=(
                None
                if guidelines is None
                else guidelines.values.capitalization.sentence_initial_caps
            ),
            guideline_after_terminal_punctuation=(
                None
                if guidelines is None
                else guidelines.values.capitalization.after_terminal_punctuation
            ),
            render_status=(
                "not_requested"
                if text_proposal is None
                else "prepared"
            ),
            boundary_decisions=(
                ()
                if text_proposal is None
                else tuple(
                    (decision.side, decision.status, decision.rule_id)
                    for decision in text_proposal.boundary_decisions
                )
            ),
            boundary_decision_details=(
                ()
                if text_proposal is None
                else tuple(
                    (
                        decision.side,
                        decision.status,
                        decision.characters,
                        decision.rule_id,
                    )
                    for decision in text_proposal.boundary_decisions
                )
            ),
            space_adjustment=(
                "not_requested"
                if space_outcome is None
                else space_outcome.status
            ),
            space_adjustment_planned_left=(
                0 if space_plan is None else space_plan.left.remove_count
            ),
            space_adjustment_planned_right=(
                0 if space_plan is None else space_plan.right.remove_count
            ),
            space_adjustment_removed_left=(
                0 if space_outcome is None else space_outcome.removed_left
            ),
            space_adjustment_removed_right=(
                0 if space_outcome is None else space_outcome.removed_right
            ),
            space_adjustment_reason=(
                "not_requested"
                if space_outcome is None
                else space_outcome.reason
            ),
            space_adjustment_strategy=(
                "none" if space_outcome is None else space_outcome.strategy
            ),
            space_adjustment_plan_details=(
                ()
                if space_plan is None
                else tuple(
                    (
                        side.side,
                        side.status,
                        side.reason,
                        side.adjacent_space_count,
                        side.remove_count,
                        side.required_space_count,
                        side.provenance,
                    )
                    for side in (space_plan.left, space_plan.right)
                )
            ),
            applicable_one_shot_slots=applicable_one_shot_slots,
            consumed_one_shot_slots=consumed_one_shot_slots,
            directive_state_proposed=proposed_state,
            directive_state_after=state_after,
            text_transform_ids=tuple(
                dict.fromkeys(
                    f"{transform.transform}:{transform.origin_id}"
                    for transform in transforms
                )
            ),
            capitalization_outcomes=(
                ()
                if text_proposal is None
                else text_proposal.capitalization_outcomes
            ),
            number_decisions=(
                () if text_proposal is None else text_proposal.number_decisions
            ),
            replacement_decisions=(
                ()
                if text_proposal is None
                else text_proposal.replacement_decisions
            ),
            lexicon_status=None if lexicon is None else lexicon.status,
            lexicon_generation=(
                None if lexicon is None else lexicon.lexicon_generation or None
            ),
            lexicon_context_source=(
                None if lexicon is None else lexicon.context_source
            ),
            lexicon_elapsed_ms=None if lexicon is None else lexicon.elapsed_ms,
            lexicon_detail="" if lexicon is None else lexicon.detail,
            lexicon_decisions=(
                () if text_proposal is None else text_proposal.lexicon_decisions
            ),
            punctuation_join_decisions=tuple(punctuation_join_decisions),
            punctuation_replacements=tuple(punctuation_replacements),
            # Application order, without repeating a kind: one escaped span can
            # veto successive stages, and both are evidence.
            literal_veto_target_kinds=tuple(
                dict.fromkeys(
                    transform.target_kind
                    for transform in transforms
                    if transform.transform == "literal_veto"
                    and transform.target_kind is not None
                )
            ),
            text_plan_part_roles=(
                ()
                if text_proposal is None
                else tuple(dict.fromkeys(part.role for part in text_proposal.plan.parts))
            ),
            text_plan_part_count=(0 if text_proposal is None else len(text_proposal.plan.parts)),
            text_output_length=(0 if text_proposal is None else text_proposal.output_length),
            platform_text_effects_total=text_effects_total,
            platform_text_effects_executed=text_effects_executed,
            text_effect_evidence=text_effect_evidence,
            state_transaction_id=application.state_transaction_id,
            state_commit_disposition=(None if receipt is None else receipt.disposition),
            state_commit_role=(None if receipt is None else receipt.role),
            resulting_state_epoch=(None if receipt is None else receipt.resulting_epoch),
            primary_failure_reason=primary_failure_reason,
            secondary_failure_reason=secondary_failure_reason,
            failure_code=failure_code,
            diagnostic_rendered_text=(
                None
                if text_proposal is None
                else text_proposal.rendered_text
            ),
        )

    def _enter_mixed_text_quarantine(
        self,
        application: PreparedMixedTextApplication,
        reason: Literal[
            "canonical_effect_mismatch",
            "post_effect_prepared_root_conflict",
            "commit_receipt_unresolved",
        ],
    ) -> None:
        quarantine = MixedTextQuarantine(
            transaction_id=application.state_transaction_id,
            identity=application.identity,
            reason=reason,
        )
        entered = False
        with self._mixed_text_quarantine_lock:
            if self._mixed_text_quarantine is None:
                self._mixed_text_quarantine = quarantine
                entered = True
        if entered:
            self._emit_mixed_text_quarantine_event(
                quarantine,
                action="entered",
            )

    def _emit_mixed_text_quarantine_event(
        self,
        quarantine: MixedTextQuarantine,
        *,
        action: Literal[
            "entered",
            "blocked",
            "receipt_resolved_exit",
            "receipt_rejected_transition",
            "explicit_reset_exit",
            "explicit_reset_refused",
        ],
        utterance_id: str | None = None,
        previous_reason: Literal[
            "canonical_effect_mismatch",
            "post_effect_prepared_root_conflict",
            "commit_receipt_unresolved",
        ]
        | None = None,
    ) -> None:
        self._emit(
            MixedTextQuarantineChanged(
                utterance_id=(
                    quarantine.identity.utterance_id if utterance_id is None else utterance_id
                ),
                affected_utterance_id=quarantine.identity.utterance_id,
                transaction_id=quarantine.transaction_id,
                action=action,
                reason=quarantine.reason,
                previous_reason=previous_reason,
            )
        )

    def _resolve_formatting_dispute(
        self,
        event: SpeechEnd,
        capture: CaptureOutcome,
        immediate: ArbitrationResult,
        general: CandidateEvaluation,
    ) -> tuple[ArbitrationResult, PayloadRecognition | None]:
        # Q0 owns both sides of the boundary; no biased prefix or timed suffix is reused.
        manager = self._quality_manager
        outcome: QualityRecognitionOutcome | None = None
        failure = self._command_transaction_failure(capture.snapshot)
        fallback_reason: PayloadFallbackReason = "provider_unavailable"
        if manager is not None and failure is None:
            try:
                outcome = _timed_q0_selection(
                    manager.select_whole_utterance,
                    event.utterance_id,
                    general.candidate.text,
                )
            except Exception as exc:
                self._worker_errors.append(
                    f"formatting quality selection {event.utterance_id}: {_exception_details(exc)}"
                )
                fallback_reason = "quality_error"
            else:
                fallback_reason = "q0_not_releasable"
                if outcome is not None:
                    self._emit_quality_outcome(outcome)
                    fallback_reason = outcome.fallback_reason or _quality_fallback_reason(outcome.status)

        selected = general
        evaluations = immediate.evaluations
        decision: Literal["quality", "general_fallback", "aborted"] = "general_fallback"
        reason: str = fallback_reason
        payload: PayloadRecognition | None = None
        if (
            outcome is not None
            and outcome.status == "success"
            and outcome.use == "whole_utterance_candidate"
            and outcome.text is not None
        ):
            candidate = RecognitionCandidate(
                source="quality",
                text=outcome.text,
                tokens=tuple(outcome.text.split(" ")),
                candidate_id=recognition_candidate_id(event.utterance_id, "quality"),
                utterance_id=event.utterance_id,
            )
            with timing_ledger.span("quality_arbitration"):
                quality = self._candidate_arbitrator.resolve(
                    (candidate,), self._resolvers[capture.snapshot.voice_muffin.mic_state],
                    event.utterance_id, capture.snapshot,
                )
            evaluations = (*evaluations, *quality.evaluations)
            if quality.status == "selected" and quality.selected is not None and quality.selected.formatting_only:
                selected = quality.selected
                decision = "quality"
                reason = "quality_formatting_selected"
                assert selected.program is not None
                if selected.program.payload is not None:
                    payload = project_quality_payload(selected.program, outcome)
            else:
                # Formatting recovery cannot promote a newly heard executable command.
                reason = "quality_not_formatting"
                fallback_reason = "quality_not_formatting"

        program = selected.program
        assert program is not None
        if decision == "general_fallback" and program.payload is not None:
            # Q0's fallback contains the whole general phrase, not this declared suffix.
            payload = PayloadRecognition(
                text=program.payload.fallback_text,
                source="general_fallback",
                quality_outcome=None,
                declared_payload=program.payload,
                identity=program.identity,
                fallback_reason=fallback_reason,
                fallback_disposition=(
                    outcome.fallback_disposition
                    if outcome is not None and outcome.fallback_reason == fallback_reason
                    and outcome.fallback_disposition is not None
                    else _fallback_disposition(fallback_reason)
                ),
            )
        failure = failure or self._command_transaction_failure(capture.snapshot)
        if failure is not None:
            decision = "aborted"
            reason = failure.result.details
        bias = next(value for value in immediate.evaluations if value.candidate.source == "command_bias")
        self._emit(FormattingDisputeResolved(
            utterance_id=event.utterance_id,
            decision=decision,
            reason=reason,
            immediate_reason=immediate.reason,
            general_text=general.candidate.text,
            bias_text=bias.candidate.text,
            quality_text=(
                outcome.text if outcome is not None and outcome.status == "success" else None
            ),
            directive_ids=tuple(step.directive_id for step in program.directives),
            payload_text=None if payload is None else payload.text,
            payload_token_start=None if program.payload is None else program.payload.token_span.start,
            payload_token_end=None if program.payload is None else program.payload.token_span.end,
        ))
        return (
            ArbitrationResult(
                "selected", f"formatting_dispute_{decision}", selected, evaluations
            ),
            payload,
        )

    def _resolve_quality_command_fallback(
        self,
        event: SpeechEnd,
        capture: CaptureOutcome,
        immediate: ArbitrationResult,
    ) -> tuple[ArbitrationResult, PayloadRecognition | None, _PreparedCommandAdmission | None]:
        # Only a selected plain route may probe Q0; a failed probe never enters execution.
        selected = immediate.selected
        assert selected is not None and selected.program is not None
        plain_payload = self._select_plain_payload_recognition(
            selected.program, for_command_fallback=True
        )
        outcome = plain_payload.quality_outcome
        failure = self._command_transaction_failure(capture.snapshot)
        if failure is not None or plain_payload.source != "quality":
            self._emit(QualityCommandFallbackResolved(
                utterance_id=event.utterance_id,
                decision="aborted" if failure is not None else "dictation",
                reason=(
                    failure.result.details if failure is not None
                    else plain_payload.fallback_reason or "quality_unavailable"
                ),
                fast_text=selected.candidate.text,
                quality_text=None if outcome is None or outcome.status != "success" else outcome.text,
                quality_candidate_id=(
                    recognition_candidate_id(event.utterance_id, "quality")
                    if plain_payload.source == "quality" else None
                ),
            ))
            return immediate, plain_payload, None

        assert outcome is not None and outcome.text is not None
        candidate = RecognitionCandidate(
            source="quality",
            text=outcome.text,
            tokens=tuple(outcome.text.split(" ")),
            candidate_id=recognition_candidate_id(event.utterance_id, "quality"),
            utterance_id=event.utterance_id,
        )
        with timing_ledger.span("quality_arbitration"):
            quality = self._candidate_arbitrator.resolve(
                (candidate,),
                self._resolvers[capture.snapshot.voice_muffin.mic_state],
                event.utterance_id,
                capture.snapshot,
            )
        evaluation = quality.evaluations[0]
        payload: PayloadRecognition | None = None
        preparation: _PreparedCommandAdmission | None = None
        reason: str | None = (
            quality.reason
            if quality.status in {"program_rejected", "recognition_ambiguous"}
            and quality.reason != "exact_single_precedence"
            else evaluation.ineligible_reason or evaluation.resolution.rejection_reason or quality.reason
        )
        if quality.status == "selected" and evaluation.actionable_control:
            evaluation, payload, preparation, reason = self._prepare_quality_command(
                evaluation, capture, outcome
            )
        failure = self._command_transaction_failure(capture.snapshot)
        admitted = reason is None and failure is None
        program = evaluation.classified_program
        program_resolution = evaluation.program_resolution
        considered_ids = [match.command_id for match in evaluation.resolution.matches]
        considered_ids.extend(evaluation.resolution.filtered_command_ids)
        if program_resolution is not None:
            considered_ids.extend(
                match.command_id
                for parsed in program_resolution.parse.programs
                for step in parsed.steps
                for match in step.matches
            )
            if program_resolution.reserved_refusal is not None:
                considered_ids.append(program_resolution.reserved_refusal.command_id)
        if program is not None:
            considered_ids.extend(step.command_id for step in program.closed_commands)
            if program.open_tail_command is not None:
                considered_ids.append(program.open_tail_command.command_id)
        command_ids = tuple(dict.fromkeys(considered_ids))
        self._emit(QualityCommandFallbackResolved(
            utterance_id=event.utterance_id,
            decision="aborted" if failure is not None else "command" if admitted else "dictation",
            reason=(
                failure.result.details if failure is not None
                else reason or "quality_command_selected"
            ),
            fast_text=selected.candidate.text,
            quality_text=outcome.text,
            quality_candidate_id=candidate.candidate_id,
            command_ids=command_ids,
            directive_ids=() if program is None else tuple(step.directive_id for step in program.directives),
            payload_text=None if not admitted or payload is None else payload.text,
            payload_token_start=(
                None if not admitted or payload is None else payload.declared_payload.token_span.start
            ),
            payload_token_end=(
                None if not admitted or payload is None else payload.declared_payload.token_span.end
            ),
        ))
        evaluations = (*immediate.evaluations, evaluation)
        if not admitted:
            # Retain the original plain program so the quality phrase cannot be parsed again.
            return replace(immediate, evaluations=evaluations), plain_payload, None
        return (
            ArbitrationResult("selected", "quality_command_fallback", evaluation, evaluations),
            payload,
            preparation,
        )

    def _prepare_quality_command(
        self,
        evaluation: CandidateEvaluation,
        capture: CaptureOutcome,
        outcome: QualityRecognitionOutcome,
    ) -> tuple[
        CandidateEvaluation, PayloadRecognition | None, _PreparedCommandAdmission | None, str | None
    ]:
        # Bind arguments and admit the full interpretation without platform effects or state commits.
        program = evaluation.classified_program
        payload = None
        if program is not None and program.payload is not None:
            payload = project_quality_payload(program, outcome)
            if program.open_tail_command is not None:
                resolution, program_resolution = self._bind_open_tail_text(
                    evaluation.resolution, evaluation.program_resolution, payload, capture.snapshot
                )
                evaluation = replace(
                    evaluation, resolution=resolution, program_resolution=program_resolution
                )
                if resolution.plan is None:
                    return evaluation, None, None, resolution.rejection_reason or "quality_target_unavailable"

        if evaluation.program is not None:
            preparation = self._prepare_program_admission(
                evaluation.program, capture, emit_diagnostics=False
            )
            failure = preparation.failure
            if failure is not None:
                return evaluation, None, None, failure.reason or failure.result.details or failure.result.status
            assert evaluation.program_resolution is not None
            return (
                replace(evaluation, program_resolution=replace(
                    evaluation.program_resolution, program=preparation.program
                )),
                payload,
                preparation,
                None,
            )

        plan = evaluation.plan
        command = evaluation.command
        if plan is None or command is None:
            return evaluation, None, None, "quality_command_not_executable"
        plan = self._attach_active_window_precondition(plan, command, capture)
        failure = self._admit_action_plan(
            plan,
            # Semantic commands have their own capability checks in the resolver or text service.
            require_key_capability=not contains_semantic_op(plan) and plan.guarded_text_intent is None,
        )
        if failure is not None:
            return evaluation, None, None, failure.reason or failure.result.details or failure.result.status
        exact_admission = None
        if plan.last_dictation_verb is not None:
            initial = self._prepare_last_dictation_target(plan, capture)
            if isinstance(initial, PhaseARefusal):
                return evaluation, None, None, initial.reason_code
            requirements = None
            if isinstance(initial, RecordSelectionRequest) and plan.last_dictation_verb != "correct":
                try:
                    requirements = self._execution_observation_service.prepare(
                        frozenset({"windows", "focus", "selection"})
                    )
                except (ObservationRequirementsError, TypeError, ValueError):
                    return evaluation, None, None, "verification_unavailable"
                if not self._backend_info.capabilities.can_send_keys:
                    return evaluation, None, None, "selection_failed"
            exact_admission = _PreparedExactAdmission(initial, requirements)
        elif plan.guarded_text_intent is not None:
            spell = self._prepare_guarded_spell(outcome.utterance_id, plan, capture, evaluation.candidate)
            if spell.refusal is not None:
                return evaluation, None, None, spell.refusal
            assert spell.request is not None
            refusal = self._guarded_text_service.admit(spell.request, cancel=self._stop_requested)
            if refusal is not None:
                return evaluation, None, None, refusal
            exact_admission = _PreparedExactAdmission(guarded_spell=spell)
        return (
            replace(evaluation, resolution=replace(evaluation.resolution, plan=plan)),
            payload,
            exact_admission,
            None,
        )

    def _bind_open_tail_text(
        self,
        resolution: TextResolution,
        program_resolution: ProgramResolution | None,
        payload: PayloadRecognition,
        snapshot: ContextSnapshot,
    ) -> tuple[TextResolution, ProgramResolution]:
        # Both recognition paths use the same continuity evidence and final target binding.
        assert program_resolution is not None
        command = resolution.command
        selection_index = None if command is None else next(
            (index for index, step in enumerate(command.steps) if isinstance(step, SelectTextRangeStep)),
            None,
        )
        continuity_lease = None
        continuity_reason = None
        if selection_index is not None:
            continuity_lease, continuity_reason = self._selection_continuity_binding_lease(
                snapshot, had_preceding_effects=selection_index > 0
            )
        return self._resolvers[snapshot.voice_muffin.mic_state].bind_open_tail_payload(
            resolution,
            program_resolution,
            payload.text,
            snapshot,
            payload_from_quality=payload.source == "quality",
            continuity_lease=continuity_lease,
            continuity_unavailable_reason=continuity_reason,
        )

    def _select_plain_quality_text(
        self,
        utterance_id: str,
        general_fallback_text: str,
    ) -> str:
        manager = self._quality_manager
        if manager is None:
            return general_fallback_text
        try:
            outcome = _timed_q0_selection(
                manager.select_plain_payload,
                utterance_id,
                general_fallback_text,
            )
        except Exception as exc:
            self._worker_errors.append(
                f"quality selection {utterance_id}: {_exception_details(exc)}"
            )
            return general_fallback_text
        if outcome is None:
            return general_fallback_text
        self._emit_quality_outcome(outcome)
        return general_fallback_text if outcome.text is None else outcome.text

    def _select_plain_payload_recognition(
        self,
        program: UtteranceProgram,
        *,
        for_command_fallback: bool = False,
    ) -> PayloadRecognition:
        payload = program.payload
        if payload is None or payload.owner != "plain":
            raise ValueError("plain payload selection needs a plain program")
        manager = self._quality_manager
        if manager is None:
            return PayloadRecognition(
                text=payload.fallback_text,
                source="general_fallback",
                quality_outcome=None,
                declared_payload=payload,
                fallback_reason="provider_unavailable",
                identity=program.identity,
                fallback_disposition="provider_absent",
            )
        try:
            select = (
                manager.select_whole_utterance
                if for_command_fallback
                else manager.select_plain_payload
            )
            outcome = _timed_q0_selection(
                select,
                program.utterance_id,
                payload.fallback_text,
            )
        except Exception as exc:
            self._worker_errors.append(
                f"quality selection {program.utterance_id}: {type(exc).__name__}"
            )
            return PayloadRecognition(
                text=payload.fallback_text,
                source="general_fallback",
                quality_outcome=None,
                declared_payload=payload,
                fallback_reason="quality_error",
                identity=program.identity,
                fallback_disposition="selection_error",
            )
        if outcome is None:
            return PayloadRecognition(
                text=payload.fallback_text,
                source="general_fallback",
                quality_outcome=None,
                declared_payload=payload,
                fallback_reason="q0_not_releasable",
                identity=program.identity,
                fallback_disposition="ticket_unavailable",
            )
        self._emit_quality_outcome(outcome)
        if (
            outcome.status == "success"
            and outcome.use in {"fast_plain_payload", "whole_utterance_candidate"}
            and outcome.text is not None
        ):
            return PayloadRecognition(
                text=outcome.text,
                source="quality",
                quality_outcome=outcome,
                declared_payload=payload,
                identity=program.identity,
            )
        fallback_reason = outcome.fallback_reason or _quality_fallback_reason(outcome.status)
        return PayloadRecognition(
            text=payload.fallback_text,
            source="general_fallback",
            quality_outcome=outcome,
            declared_payload=payload,
            fallback_reason=fallback_reason,
            identity=program.identity,
            fallback_disposition=(
                outcome.fallback_disposition or _fallback_disposition(fallback_reason)
            ),
        )

    def _discard_quality_control(self, utterance_id: str) -> None:
        manager = self._quality_manager
        if manager is None:
            return
        outcome = manager.discard_control_program(utterance_id)
        if outcome is not None:
            self._emit_quality_outcome(outcome)

    def _discard_quality_explicit_payload(self, utterance_id: str) -> None:
        manager = self._quality_manager
        if manager is None:
            return
        outcome = manager.discard_explicit_payload(utterance_id)
        if outcome is not None:
            self._emit_quality_outcome(outcome)

    def _select_open_tail_payload(
        self,
        event: SpeechEnd,
        program_resolution: ProgramResolution,
    ) -> tuple[PayloadSelection, ProgramResolution]:
        boundary, program_resolution = self._bind_explicit_payload_boundary(
            event,
            program_resolution,
        )
        pending, program_resolution = self._begin_explicit_payload(
            event,
            program_resolution,
            boundary,
        )
        updated_program = program_resolution.program
        assert updated_program is not None
        return (
            self._finish_explicit_payload(pending, updated_program.identity),
            program_resolution,
        )

    def _bind_explicit_payload_boundary(
        self,
        event: SpeechEnd,
        program_resolution: ProgramResolution,
    ) -> tuple[PayloadBoundaryResult, ProgramResolution]:
        program = program_resolution.program
        assert program is not None
        payload = program.payload
        assert payload is not None

        manager = self._quality_manager
        lead_in_ms = (
            self.config.recognition.quality.payload_lead_in_ms
            if manager is None
            else manager.payload_lead_in_ms
        )
        try:
            audio = CanonicalUtteranceAudio.from_speech_end(event)
        except (TypeError, ValueError) as exc:
            boundary = unavailable_payload_boundary(
                payload,
                "invalid_boundary",
                f"canonical endpoint audio is unavailable: {_exception_details(exc)}",
            )
        else:
            boundary = resolve_payload_boundary(
                program,
                audio,
                lead_in_ms=lead_in_ms,
            )

        program = replace(program, payload=boundary.declared_payload)
        program_resolution = replace(program_resolution, program=program)
        return boundary, program_resolution

    def _begin_explicit_payload(
        self,
        event: SpeechEnd,
        program_resolution: ProgramResolution,
        boundary: PayloadBoundaryResult,
    ) -> tuple[_PendingPayloadSelection, ProgramResolution]:
        program = program_resolution.program
        assert program is not None
        manager = self._quality_manager
        if manager is None:
            reason = boundary.fallback_reason or "provider_unavailable"
            return (
                _PendingPayloadSelection(
                    boundary.declared_payload,
                    immediate=_immediate_payload_selection(
                        boundary.declared_payload,
                        reason,
                        program.identity,
                    ),
                ),
                program_resolution,
            )

        self._discard_quality_explicit_payload(event.utterance_id)
        audio_lease = None
        if boundary.valid:
            try:
                audio_lease = self._canonical_audio_store.lease(
                    event.utterance_id,
                    expected_format=event.format,
                )
            except (KeyError, RuntimeError, TypeError, ValueError) as exc:
                boundary = unavailable_payload_boundary(
                    boundary.declared_payload,
                    "invalid_boundary",
                    f"canonical replay lease is unavailable: {_exception_details(exc)}",
                )
                program = replace(program, payload=boundary.declared_payload)
                program_resolution = replace(program_resolution, program=program)

        try:
            handle = manager.begin_explicit_payload(
                event.utterance_id,
                boundary.declared_payload,
                audio_lease,
                identity=program.identity,
                ended_at_monotonic=event.ended_at_monotonic,
                boundary_reason=boundary.fallback_reason,
                boundary_detail=boundary.detail,
            )
        except Exception as exc:
            if audio_lease is not None and not audio_lease.released:
                audio_lease.release("quality_payload_start_failed")
            self._worker_errors.append(
                f"quality payload start {event.utterance_id}: {_exception_details(exc)}"
            )
            pending = _PendingPayloadSelection(
                boundary.declared_payload,
                immediate=_immediate_payload_selection(
                    boundary.declared_payload,
                    boundary.fallback_reason or "quality_error",
                    program.identity,
                ),
            )
        else:
            pending = _PendingPayloadSelection(
                boundary.declared_payload,
                handle=handle,
            )
        return pending, program_resolution

    def _finish_explicit_payload(
        self,
        pending: _PendingPayloadSelection,
        identity: ProgramExecutionIdentity,
    ) -> PayloadSelection:
        if pending.immediate is not None:
            if (
                isinstance(pending.immediate, PayloadRecognition)
                and pending.immediate.identity is not identity
            ):
                raise ValueError("immediate payload lost the selected identity")
            return pending.immediate
        manager = self._quality_manager
        handle = pending.handle
        assert manager is not None and handle is not None
        try:
            with timing_ledger.span("qpayload_wait"):
                recognition = manager.finish_explicit_payload(handle)
        except Exception as exc:
            self._worker_errors.append(
                f"quality payload selection {handle.utterance_id}: {_exception_details(exc)}"
            )
            if handle.ticket.outcome is None:
                try:
                    cancelled = manager.cancel_explicit_payload(
                        handle,
                        detail="quality payload selection failed internally",
                    )
                except Exception as cancel_exc:
                    self._worker_errors.append(
                        f"quality payload cleanup {handle.utterance_id}: "
                        f"{_exception_details(cancel_exc)}"
                    )
                else:
                    self._emit_quality_outcome(cancelled)
            recognition = _immediate_payload_selection(
                pending.declared_payload,
                "quality_error",
                identity,
            )
        quality_outcome = recognition.quality_outcome
        if quality_outcome is not None:
            self._emit_quality_outcome(quality_outcome)
        if isinstance(recognition, PayloadRecognition) and recognition.identity is not identity:
            raise ValueError("quality payload lost the selected identity")
        return recognition

    def _cancel_explicit_payload(
        self,
        pending: _PendingPayloadSelection | None,
        *,
        detail: str,
    ) -> None:
        if pending is None or pending.handle is None:
            return
        manager = self._quality_manager
        if manager is None:
            return
        try:
            outcome = manager.cancel_explicit_payload(pending.handle, detail=detail)
        except Exception as exc:
            self._worker_errors.append(
                f"quality payload cancellation {pending.handle.utterance_id}: "
                f"{_exception_details(exc)}"
            )
            return
        self._emit_quality_outcome(outcome)

    def _discard_quality_unroutable(
        self,
        utterance_id: str,
        *,
        detail: str = "no immediate plain-payload candidate was available",
    ) -> None:
        manager = self._quality_manager
        if manager is None:
            return
        ticket = manager.ticket_for(utterance_id)
        if ticket is not None and ticket.outcome is not None:
            # A routing exception after Q0 selection must not publish its outcome twice.
            return
        outcome = manager.discard_unroutable(utterance_id, detail=detail)
        if outcome is not None:
            self._emit_quality_outcome(outcome)

    def _emit_quality_outcome(self, outcome: QualityRecognitionOutcome) -> None:
        stopwatch = timing_ledger.active()
        if stopwatch is not None:
            stopwatch.note_quality(outcome)
        span = outcome.canonical_audio_span
        manager = self._quality_manager
        diagnostics = None if manager is None else manager.diagnostics()
        audio_duration_ms = (
            0.0
            if span is None or manager is None
            else span.sample_count / manager.profile.sample_rate * 1000.0
        )
        real_time_factor = (
            0.0
            if audio_duration_ms <= 0 or not outcome.decode_duration_known
            else outcome.decode_duration_ms / audio_duration_ms
        )
        self._emit(
            QualityRecognitionResolved(
                utterance_id=outcome.utterance_id,
                quality_session_id=outcome.quality_session_id,
                provider_id=outcome.provider_id,
                model_id=outcome.model_id,
                purpose=outcome.purpose,
                status=outcome.status,
                use=outcome.use,
                text=outcome.text,
                canonical_start_sample=(None if span is None else span.start_sample),
                canonical_end_sample=None if span is None else span.end_sample,
                started_monotonic=outcome.started_monotonic,
                completed_monotonic=outcome.completed_monotonic,
                decode_duration_ms=outcome.decode_duration_ms,
                decode_duration_known=outcome.decode_duration_known,
                finalize_budget_ms=(
                    0.0
                    if manager is None
                    else manager.payload_finalize_timeout_ms
                    if outcome.purpose == "explicit_payload"
                    else manager.fast_finalize_timeout_ms
                ),
                audio_duration_ms=audio_duration_ms,
                real_time_factor=real_time_factor,
                queue_high_water_mark=(
                    0 if diagnostics is None else diagnostics.queue_high_water_mark
                ),
                frame_admission_failures=(
                    0 if diagnostics is None else diagnostics.frame_admission_failures
                ),
                producer_delay_ms_max=(
                    0.0 if diagnostics is None else diagnostics.producer_delay_ms_max
                ),
                detail=outcome.detail,
                generation=outcome.generation,
                replayed_sample_count=outcome.replayed_sample_count,
                live_sample_count=outcome.live_sample_count,
                handoff_sample=outcome.handoff_sample,
                fallback_reason=outcome.fallback_reason,
                fallback_disposition=outcome.fallback_disposition,
                provider_text_trace=outcome.provider_text_trace,
                finish_requested_monotonic=outcome.finish_requested_monotonic,
                finish_started_monotonic=outcome.finish_started_monotonic,
                casing_repair_ms=outcome.casing_repair_ms,
                device=outcome.device,
                compute_type=outcome.compute_type,
            )
        )

    def _emit_suppressed_quality_result(
        self,
        result: SuppressedQualityResult,
    ) -> None:
        self._emit(
            QualityRecognitionSuppressed(
                utterance_id=result.utterance_id,
                quality_session_id=result.quality_session_id,
                provider_id=result.provider_id,
                model_id=result.model_id,
                purpose=result.purpose,
                status=result.status,
                completed_monotonic=result.completed_monotonic,
                decode_duration_ms=result.decode_duration_ms,
                deadline_lateness_ms=result.deadline_lateness_ms,
                detail=result.detail,
                provider_text_trace=result.provider_text_trace,
            )
        )

    def _offer_passive_window_vocabulary(
        self,
        capture: CaptureOutcome,
    ) -> WindowVocabularyInput | None:
        manager = self._recognition_manager
        if (
            manager is None
            or getattr(manager, "bias_vocabulary_mode", None) != "command_plus_context"
            or CaptureGroup.WINDOWS not in capture.obtained_groups
        ):
            return None
        source = window_vocabulary_input(
            capture.snapshot.windows,
            captured_at_ns=captured_at_ns(capture.snapshot.captured_at),
            max_dynamic_words=manager.bias_context_max_dynamic_words,
        )
        source = prioritize_application_words(source, self._switch_names().words)
        manager.offer_window_vocabulary(source)
        return source

    def _await_recognition(
        self,
        ticket: RecognitionTicket,
    ) -> StreamingRecognitionOutcome:
        outcome = ticket.outcome
        if outcome is not None:
            return outcome
        deadline = ticket.deadline_monotonic
        if deadline is None:
            raise RuntimeError("streaming recognition ticket has no SpeechEnd deadline")
        remaining = max(0.0, deadline - self._monotonic())
        outcome = ticket.wait(timeout=remaining)
        if outcome is not None:
            return outcome
        manager = self._recognition_manager
        if manager is not None:
            return manager.expire_ticket(ticket)
        ticket.fail(
            "deadline_exceeded",
            detail="stream finalization deadline exceeded",
        )
        outcome = ticket.outcome
        assert outcome is not None
        return outcome

    def _emit_recognition_events(
        self,
        event: SpeechEnd,
        ticket: RecognitionTicket,
        outcome: StreamingRecognitionOutcome,
    ) -> None:
        if outcome.utterance_id != event.utterance_id or not outcome.sources:
            raise RuntimeError("recognition outcome must contain matching source outcomes")
        if len({source.source for source in outcome.sources}) != len(outcome.sources):
            raise RuntimeError("recognition outcome sources must be unique")
        if tuple(source.source for source in outcome.sources) != tuple(
            profile.source for profile in ticket.source_profiles
        ):
            raise RuntimeError("recognition outcome sources do not match the ticket source set")
        expected_candidates = tuple(
            source.candidate for source in outcome.sources if source.candidate is not None
        )
        if outcome.candidates != expected_candidates:
            raise RuntimeError("recognition candidate set does not match source outcomes")

        diagnostics = (
            None if self._recognition_manager is None else self._recognition_manager.diagnostics()
        )
        configured_sources = (
            tuple(profile.source for profile in ticket.source_profiles)
            if diagnostics is None
            else (
                diagnostics.configured_sources
                if isinstance(diagnostics, MultiSourceRecognitionDiagnostics)
                else (diagnostics.source,)
            )
        )
        enabled_sources = (
            configured_sources
            if not isinstance(diagnostics, MultiSourceRecognitionDiagnostics)
            else diagnostics.enabled_sources
        )
        completed = ticket.completed_monotonic
        endpoint_to_final_ms = (
            0.0 if completed is None else max(0.0, (completed - event.ended_at_monotonic) * 1000.0)
        )
        vocabulary = ticket.bias_vocabulary
        for source in outcome.sources:
            if source.status == "success" and source.candidate is None:
                raise RuntimeError("successful source outcome must publish a candidate")
            if source.status != "success" and source.candidate is not None:
                raise RuntimeError("failed source outcome cannot publish a candidate")
            candidate = source.candidate
            if candidate is not None and candidate.source != source.source:
                raise RuntimeError("source outcome and candidate labels do not match")
            source_diagnostics = (
                diagnostics.for_source(source.source)
                if isinstance(diagnostics, MultiSourceRecognitionDiagnostics)
                else diagnostics
            )
            total_decode_ms = source.decode_duration_ms + source.finalize_duration_ms
            real_time_factor = (
                0.0 if source.audio_duration_ms <= 0 else total_decode_ms / source.audio_duration_ms
            )
            self._emit(
                UtteranceRecognized(
                    utterance_id=event.utterance_id,
                    text="" if candidate is None else candidate.text,
                    decode_ms=total_decode_ms,
                    source=source.source,
                    status=source.status,
                    frame_count=source.frame_count,
                    audio_duration_ms=source.audio_duration_ms,
                    decode_duration_ms=source.decode_duration_ms,
                    finalize_duration_ms=source.finalize_duration_ms,
                    endpoint_to_final_ms=endpoint_to_final_ms,
                    real_time_factor=real_time_factor,
                    queue_high_water_mark=(
                        0
                        if source_diagnostics is None
                        else source_diagnostics.queue_high_water_mark
                    ),
                    frame_admission_failures=(
                        0
                        if source_diagnostics is None
                        else source_diagnostics.frame_admission_failures
                    ),
                    producer_delay_ms_max=(
                        0.0
                        if source_diagnostics is None
                        else source_diagnostics.producer_delay_ms_max
                    ),
                    pre_roll_frame_age_ms_max=(
                        0.0
                        if source_diagnostics is None
                        else source_diagnostics.pre_roll_frame_age_ms_max
                    ),
                    capture_callback_gap_ms_max=self._capture_timing_ms("callback_gap_ms_max"),
                    capture_queue_delay_ms_max=self._capture_timing_ms("queue_delay_ms_max"),
                    capture_dropped_chunks=self._capture_dropped_chunks(),
                    capture_status_frames=self._capture_status_frames(),
                    detail=source.detail,
                    configured_sources=configured_sources,
                    enabled_sources=enabled_sources,
                    admitted_sources=tuple(
                        profile.source for profile in ticket.source_profiles
                    ),
                    routing_mode=ticket.routing_mode,
                    routing_generation=ticket.routing_generation,
                    regular_fallback_allowed=ticket.regular_fallback_allowed,
                    safety_veto_only=(
                        source.source == "general"
                        and ticket.routing_mode == "show_transient"
                        and ticket.transient_general_safety_veto
                    ),
                    bias_vocabulary_mode=(
                        (
                            None
                            if source_diagnostics is None
                            else source_diagnostics.bias_vocabulary_mode
                        )
                        if candidate is None
                        else candidate.bias_vocabulary_mode
                    ),
                    bias_vocabulary_version=(
                        (
                            None
                            if source.source != "command_bias" or vocabulary is None
                            else vocabulary.version
                        )
                        if candidate is None
                        else candidate.bias_vocabulary_version
                    ),
                    bias_source_window_count=(
                        0
                        if source.source != "command_bias" or vocabulary is None
                        else vocabulary.source_window_count
                    ),
                    bias_dynamic_word_count=(
                        0
                        if source.source != "command_bias" or vocabulary is None
                        else len(vocabulary.dynamic_words)
                    ),
                    bias_omitted_oov_count=(
                        0
                        if source.source != "command_bias" or vocabulary is None
                        else vocabulary.omitted_oov_count
                    ),
                    bias_truncated_count=(
                        0
                        if source.source != "command_bias" or vocabulary is None
                        else vocabulary.truncated_count
                    ),
                    bias_provider_locale=(
                        None
                        if source.source != "command_bias" or vocabulary is None
                        else vocabulary.provider_locale
                    ),
                    bias_literal_candidate_count=(
                        0
                        if source.source != "command_bias" or vocabulary is None
                        else vocabulary.literal_candidate_count
                    ),
                    bias_generated_candidate_count=(
                        0
                        if source.source != "command_bias" or vocabulary is None
                        else vocabulary.generated_candidate_count
                    ),
                    bias_provenance_counts=(
                        ()
                        if source.source != "command_bias" or vocabulary is None
                        else vocabulary.provenance_counts
                    ),
                    bias_dynamic_cap_reached=(
                        False
                        if source.source != "command_bias" or vocabulary is None
                        else vocabulary.dynamic_cap_reached
                    ),
                    bias_vocabulary_age_ms=(
                        0.0
                        if source.source != "command_bias" or vocabulary is None
                        else max(
                            0.0,
                            self._monotonic() * 1000.0 - vocabulary.prepared_at_ns / 1_000_000.0,
                        )
                    ),
                    contains_unknown=(False if candidate is None else candidate.contains_unknown),
                    canonical_sample_count=_canonical_sample_count(event),
                    timed_word_count=(
                        0
                        if candidate is None or candidate.timing is None
                        else len(candidate.timing.words)
                    ),
                    timing_complete=(
                        candidate is not None
                        and candidate.timing is not None
                        and candidate.timing.complete
                    ),
                    timing_unavailable_reason=(
                        None
                        if candidate is None or candidate.timing is None
                        else candidate.timing.unavailable_reason
                    ),
                    first_timed_sample=(
                        None
                        if candidate is None
                        or candidate.timing is None
                        or not candidate.timing.words
                        else candidate.timing.words[0].span.start_sample
                    ),
                    last_timed_sample=(
                        None
                        if candidate is None
                        or candidate.timing is None
                        or not candidate.timing.words
                        else candidate.timing.words[-1].span.end_sample
                    ),
                    speech_end_reason=event.reason,
                    casing_repairs=source.casing_repairs,
                    model_options=(
                        () if candidate is None else candidate.model_options
                    ),
                    text_trace=source.text_trace,
                )
            )

    def _capture_dropped_chunks(self) -> int:
        source = self._run.audio_source
        capture = getattr(source, "capture", None)
        value = getattr(capture, "dropped_chunks", 0)
        return value if isinstance(value, int) else 0

    def _capture_status_frames(self) -> int:
        source = self._run.audio_source
        value = getattr(source, "status_frames", 0)
        return value if isinstance(value, int) else 0

    def _capture_timing_ms(self, attribute: str) -> float:
        source = self._run.audio_source
        capture = getattr(source, "capture", None)
        value = getattr(capture, attribute, 0.0)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return 0.0
        return max(0.0, float(value))

    @staticmethod
    def _recognition_failure_decision(
        event: SpeechEnd,
        capture: CaptureOutcome,
        recognition: StreamingRecognitionOutcome,
    ) -> _CommitDecision:
        source = next(
            (value for value in recognition.sources if value.source == "general"),
            recognition.sources[0],
        )
        detail = source.detail or source.status
        return _CommitDecision(
            utterance=UtteranceOutcome(
                event.utterance_id,
                "",
                "rejected",
                capture.snapshot.snapshot_id,
                detail,
                terminal_stage="admission",
                primary_failure_reason=f"recognition_{source.status}",
            ),
            terminal_events=(
                CommandRejected(
                    event.utterance_id,
                    "",
                    source.status,
                    details=detail,
                ),
            ),
        )

    def _emit_arbitration_event(
        self,
        event: SpeechEnd,
        arbitration: ArbitrationResult,
        recognition: StreamingRecognitionOutcome,
        *,
        quality_attempted: bool = False,
    ) -> None:
        manager = self._recognition_manager
        if not quality_attempted and (manager is None or not isinstance(
            manager.diagnostics(),
            MultiSourceRecognitionDiagnostics,
        )):
            return
        candidate_repairs = _candidate_directive_repairs(arbitration)
        self._emit(
            RecognitionArbitrated(
                utterance_id=event.utterance_id,
                status=arbitration.status,
                selected_source=arbitration.selected_source,
                reason=arbitration.reason,
                candidate_count=len(arbitration.evaluations),
                selected_shape=(
                    None
                    if arbitration.selected is None
                    else arbitration.selected.shape
                ),
                deduplicated=arbitration.deduplicated,
                candidate_directive_repair_counts=tuple(
                    (source, len(repairs)) for source, repairs in candidate_repairs
                ),
                candidate_directive_repairs=candidate_repairs,
                endpoint_to_selected_plan_ms=max(
                    0.0,
                    (self._monotonic() - event.ended_at_monotonic) * 1000.0,
                ),
            )
        )

    @staticmethod
    def _arbitration_rejection_decision(
        event: SpeechEnd,
        capture: CaptureOutcome,
        arbitration: ArbitrationResult,
    ) -> _CommitDecision:
        reason = (
            arbitration.selected.ineligible_reason
            if (
                arbitration.selected is not None
                and arbitration.selected.ineligible_reason == "mic_asleep"
            )
            else arbitration.status
            if arbitration.status in {"recognition_ambiguous", "recognition_context_stale"}
            else arbitration.reason
            if arbitration.status == "program_rejected"
            else "recognition_no_eligible_candidate"
        )
        text = "" if arbitration.selected is None else arbitration.selected.candidate.text
        terminal_events: list[RuntimeEvent] = []
        if arbitration.selected is not None and arbitration.selected.program_resolution is not None:
            terminal_events.append(
                _program_resolution_event(
                    event.utterance_id,
                    arbitration.selected.candidate,
                    arbitration.selected.program_resolution,
                    endpoint_context_id=capture.snapshot.snapshot_id,
                    endpoint_generation=capture.snapshot.environment_generation,
                )
            )
        terminal_events.append(
            CommandRejected(
                event.utterance_id,
                text,
                reason,
                details=arbitration.reason,
            )
        )
        return _CommitDecision(
            utterance=UtteranceOutcome(
                event.utterance_id,
                text,
                "mic_asleep" if reason == "mic_asleep" else "rejected",
                capture.snapshot.snapshot_id,
                reason,
                terminal_stage="admission",
                primary_failure_reason=reason,
            ),
            terminal_events=tuple(terminal_events),
        )

    def _invalidation_event_diagnostics(
        self,
    ) -> tuple[str, bool, tuple[tuple[str, int], ...]]:
        source = self._run.invalidation_source
        try:
            counts = tuple(sorted(self._generation.counts().items()))
        except Exception:
            counts = ()
        try:
            running = source is not None and source.is_running()
        except Exception:
            running = False

        if source is not None:
            status = str(getattr(source, "startup_status", "ready"))
        else:
            status = "not_started"
            diagnostics = getattr(self.backend, "invalidation_diagnostics", None)
            if callable(diagnostics):
                try:
                    status = str(diagnostics().status)
                except Exception:
                    status = "diagnostics_unavailable"
        return status, running, counts

    def _sample_dictation_input_counts(
        self,
    ) -> tuple[DictationInputCounts | None, str]:
        source = self._run.invalidation_source
        if source is None:
            return None, "monitor_unavailable"
        try:
            if not source.is_running():
                return None, "monitor_terminated"
            counts = DictationInputCounts.from_mapping(source.counts())
            if counts is None:
                return None, "monitor_counts_unavailable"
            if not source.is_running():
                return None, "monitor_terminated"
        except Exception:
            return None, "monitor_failed"
        return counts, ""

    def _context_status_chain_state(
        self,
        chain: DictationContextChain | None,
    ) -> ChainState:
        """Validate a retained chain against current counters and foreground."""

        if chain is None:
            # No chain needs no evidence, so this path makes zero platform calls.
            # The retained clear reason (for example preceding_voice_muffin_effect)
            # tells the card why nothing is retained.
            reason = self._dictation_context_unavailable_reason
            if not reason:
                return NO_CHAIN
            return replace(NO_CHAIN, reason=reason)
        window_matches: bool | None
        try:
            current = self.backend.read_foreground_stamp()
            window_matches = (
                None
                if current is None
                else self.backend.compare_window_refs(chain.window_ref, current).matches
            )
        except Exception:
            window_matches = None
        counts, monitor_reason = self._sample_dictation_input_counts()
        counts_match = (
            None if counts is None else chain.input_counts.relevant == counts.relevant
        )
        # Same precedence as resolve_dictation_context: window, then counters.
        if window_matches is False:
            reason = CONTINUITY_ACTIVE_WINDOW_CHANGED
        elif counts is None:
            reason = monitor_reason or "monitor_unavailable"
        elif counts_match is False:
            reason = dictation_input_change_reason(chain.input_counts, counts)
        elif window_matches is None:
            reason = CONTINUITY_FOREGROUND_UNAVAILABLE
        else:
            reason = CONTINUITY_CHAIN_VALID
        return ChainState(
            present=True,
            window_matches=window_matches,
            counts_match=counts_match,
            reason=reason,
        )

    def _record_context_status(
        self,
        event: ContextStatusChanged,
        chain: DictationContextChain | None,
    ) -> None:
        with self._context_status_lock:
            self._last_context_status = event.status
            self._last_context_status_event = event
            self._context_status_chain = chain

    def _publish_endpoint_context_status(self, capture: CaptureOutcome) -> None:
        """Classify the endpoint capture; status failures never affect the utterance."""

        if not self.config.context_status.enabled:
            return
        chain = self._dictation_context_chain
        snapshot = capture.snapshot
        try:
            status = classify_context_status(
                snapshot,
                chain=self._context_status_chain_state(chain),
                source="endpoint",
                receipt=capture.receipt,
                allow_unknown_editability=(
                    self.config.insertion.allow_unknown_editability
                ),
            )
            app_name, window_title, focus_role = context_status_labels(
                snapshot.windows,
                snapshot.focus,
            )
            event = ContextStatusChanged(
                utterance_id=snapshot.utterance_id,
                source="endpoint",
                status=status,
                snapshot_id=snapshot.snapshot_id,
                captured_monotonic=snapshot.captured_at,
                capture_duration_ms=snapshot.capture_duration_ms,
                capture_groups_obtained=capture.obtained_groups,
                app_name=app_name,
                window_title=window_title,
                focus_role=focus_role,
                hints=snapshot.quality.hints,
                active_window=snapshot.windows.active_window,
            )
        except Exception as exc:
            self._worker_errors.append(f"context status: {_exception_details(exc)}")
            return
        self._record_context_status(event, chain)
        self._emit(event)

    def _execution_observation_context_status(
        self,
        result: ExecutionObservationResult,
        utterance_id: str,
    ) -> ContextStatusChanged | None:
        """Classify a successful post-effect observation for the terminal events."""

        observation = result.observation
        if (
            not self.config.context_status.enabled
            or observation is None
            or result.status not in {"captured", "captured_degraded"}
        ):
            return None
        chain = self._dictation_context_chain
        platform = observation.platform
        try:
            status = classify_context_status(
                platform,
                chain=self._context_status_chain_state(chain),
                source="execution_observation",
                environment_generation=observation.environment_generation,
                allow_unknown_editability=(
                    self.config.insertion.allow_unknown_editability
                ),
            )
            app_name, window_title, focus_role = context_status_labels(
                platform.windows,
                platform.focus,
            )
            event = ContextStatusChanged(
                utterance_id=utterance_id,
                source="execution_observation",
                status=status,
                captured_monotonic=observation.captured_monotonic,
                capture_duration_ms=platform.capture_duration_ms,
                capture_groups_obtained=platform.obtained_groups,
                app_name=app_name,
                window_title=window_title,
                focus_role=focus_role,
                hints=result.hints,
                active_window=platform.windows.active_window,
            )
        except Exception as exc:
            self._worker_errors.append(f"context status: {_exception_details(exc)}")
            return None
        self._record_context_status(event, chain)
        return event

    def _publish_foreground_change_context_status(self) -> None:
        """After an utterance, mark the status "not sampled yet" if the window moved.

        Switch, tab, and swap commands change the foreground after the endpoint
        capture, so the last status would otherwise describe the old window
        until the next utterance. Two Win32 calls, no capture.
        """

        if not self.config.context_status.enabled:
            return
        with self._context_status_lock:
            previous = self._last_context_status_event
        if previous is None or previous.active_window is None or is_not_sampled(
            previous.status
        ):
            return
        try:
            current = self.backend.read_foreground_stamp()
            # Plain ref equality, not compare_window_refs: this is advisory,
            # a false "changed" only shows TBD until the next sample, and the
            # comparison count stays the command preflight's own evidence.
            if current is None or current == previous.active_window:
                return
            chain = self._dictation_context_chain
            event = ContextStatusChanged(
                utterance_id="",
                source="foreground_change",
                status=not_sampled_status(
                    chain=self._context_status_chain_state(chain),
                    environment_generation=self._generation.generation(),
                ),
                captured_monotonic=self._monotonic(),
                active_window=current,
            )
        except Exception as exc:
            self._worker_errors.append(f"context status: {_exception_details(exc)}")
            return
        self._record_context_status(event, chain)
        try:
            self._emit(event)
        except Exception as exc:
            self._worker_errors.append(f"context status: {_exception_details(exc)}")

    def _publish_continuity_context_status_if_changed(self) -> None:
        """Publish a continuity notice when the chain changed since the last status."""

        if not self.config.context_status.enabled:
            return
        chain = self._dictation_context_chain
        with self._context_status_lock:
            previous = self._last_context_status_event
            if previous is None or chain is self._context_status_chain:
                return
        try:
            # Other axes are copied from the last evidence; only continuity is new.
            event = replace(
                previous,
                utterance_id="",
                source="continuity",
                status=with_continuity(
                    previous.status,
                    self._context_status_chain_state(chain),
                ),
            )
        except Exception as exc:
            self._worker_errors.append(f"context status: {_exception_details(exc)}")
            return
        self._record_context_status(event, chain)
        try:
            self._emit(event)
        except Exception as exc:
            # Called from transaction finally blocks and teardown; an advisory
            # publication failure must not replace the transaction's own error.
            self._worker_errors.append(f"context status: {_exception_details(exc)}")

    def _selection_continuity_binding_lease(
        self,
        snapshot: ContextSnapshot,
        *,
        had_preceding_effects: bool = False,
    ) -> tuple[DictationContinuityLease | None, str | None]:
        """Snapshot the current chain and relevant counters at final binding."""

        if not self.config.insertion.dictation_context_fallback:
            return None, None
        if self._backend_info.effect_mode != "live":
            return None, None
        if had_preceding_effects:
            return None, "continuity_preceding_voice_muffin_effect"
        active = snapshot.windows.active_info()
        if active is None:
            return None, "continuity_active_window_unavailable"
        if not selection_is_reliably_collapsed(snapshot):
            return None, "continuity_selection_not_reliably_collapsed"
        chain = self._dictation_context_chain
        if chain is None:
            return None, "continuity_chain_unavailable"
        if active.ref != chain.window_ref:
            return None, "continuity_window_mismatch"
        focus_ref = None if snapshot.focus is None else snapshot.focus.element_ref
        if (
            focus_ref is not None
            and chain.element_ref is not None
            and focus_ref != chain.element_ref
        ):
            return None, "continuity_focus_mismatch"
        counts, monitor_reason = self._sample_dictation_input_counts()
        if counts is None:
            return None, f"continuity_{monitor_reason or 'monitor_unavailable'}"
        counter_reason = _continuity_counter_change_reason(chain.input_counts, counts)
        if counter_reason is not None:
            return None, counter_reason
        return (
            DictationContinuityLease(
                chain_id=chain.chain_id,
                source_utterance_id=chain.source_utterance_id,
                retained_tail=chain.tail,
                expected_foreground_count=counts.foreground,
                expected_keyboard_count=counts.keyboard,
                expected_mouse_button_count=counts.mouse_button,
            ),
            None,
        )

    def _dictation_context_candidate(
        self,
        *,
        had_preceding_effects: bool,
    ) -> DictationContextCandidate:
        enabled = (
            self.config.insertion.dictation_context_fallback
            and self._backend_info.effect_mode == "live"
        )
        counts, reason = self._sample_dictation_input_counts()
        return DictationContextCandidate(
            enabled=enabled,
            monitor_running=counts is not None,
            current_counts=counts,
            chain=self._dictation_context_chain,
            had_preceding_effects=had_preceding_effects,
            reason=reason if enabled else "fallback_disabled",
            unavailable_reason=(
                self._dictation_context_unavailable_reason
                if self._dictation_context_chain is None
                else None
            ),
        )

    def _resolve_overlay_navigation(
        self,
        ticket: RecognitionTicket,
        candidate: RecognitionCandidate,
        capture: CaptureOutcome,
    ) -> tuple[TextResolution, ProgramResolution | None] | None:
        """Interpret only complete commands from the current route's closed vocabulary."""
        resolver = self._overlay_navigation_resolvers.get(ticket.routing_mode)
        if (
            resolver is None or self.transcribe_only or candidate.contains_unknown
            or capture.snapshot.voice_muffin.mic_state != "awake"
        ):
            return None
        exact = resolver.resolve(
            candidate.text, ticket.utterance_id, capture.snapshot,
            program_source=candidate.source, source_candidate_id=candidate.candidate_id,
        )
        if exact.lexical_match:
            return exact, None
        program = resolver.resolve_program(
            candidate, ticket.utterance_id, capture.snapshot, exact_resolution=exact,
        )
        if program.program is not None and program.program.form == "closed_commands":
            return exact, program
        if program.parse.complete_segmentations or program.fatal:
            return exact, program
        return None

    def _execute_overlay_navigation(
        self,
        event: SpeechEnd,
        ticket: RecognitionTicket,
        capture: CaptureOutcome,
        candidate: RecognitionCandidate,
        exact: TextResolution,
        sequence: ProgramResolution | None,
        *,
        grid_admission: GridAdmission | None,
        show_admission: ShowUtteranceAdmission | None,
    ) -> _CommitDecision:
        """Admit the whole utterance before invalidating Show or sending any input."""
        text = candidate.text
        snapshot = capture.snapshot

        def reject(reason: str, status: UtteranceStatus = "rejected") -> _CommitDecision:
            return _CommitDecision(
                utterance=UtteranceOutcome(
                    event.utterance_id, text, status, snapshot.snapshot_id, reason,
                    terminal_stage="admission", primary_failure_reason=reason,
                ),
                terminal_events=(CommandRejected(event.utterance_id, text, reason),),
            )

        if self._sample_recognition_routing() != (ticket.routing_mode, ticket.routing_generation):
            return reject("overlay_navigation_stale")
        if ticket.routing_mode == "grid_sticky":
            current = self._grid_controller.admission()
            if (
                current is None or current.snapshot is None or grid_admission is None
                or current.epoch != grid_admission.epoch
                or current.mode != grid_admission.mode
                or current.snapshot is not grid_admission.snapshot
            ):
                return reject("grid_snapshot_stale")

        def execute_exact() -> _CommitDecision:
            return self._resolve_and_execute(
                event, text, capture, resolution=exact, candidate=candidate,
                require_transaction_freshness=True,
            )

        execute: Callable[[], _CommitDecision] = execute_exact
        if sequence is not None:
            program = sequence.program
            if program is None or program.form != "closed_commands":
                return reject(sequence.reason)
            prepared = self._prepare_program_admission(program, capture)

            def execute_sequence() -> _CommitDecision:
                return self._execute_program(
                    event, text, capture, sequence, prepared_admission=prepared,
                )

            if prepared.failure is not None:
                return execute_sequence()
            execute = execute_sequence
        elif exact.plan is None or exact.command is None:
            return execute_exact()
        else:
            plan = self._attach_active_window_precondition(exact.plan, exact.command, capture)
            failure = self._command_transaction_failure(
                snapshot, total_ops=platform_effect_count(plan.ops),
            ) or self._admit_action_plan(
                plan, require_key_capability=any(isinstance(op, OpKeyTap) for op in plan.ops),
            )
            if failure is not None:
                return reject(failure.reason or failure.result.details, failure.result.status)

        if ticket.routing_mode == "grid_sticky":
            return execute()

        controller = self._show_controller
        if not isinstance(controller, ShowController):
            return reject("show_navigation_unavailable")
        if show_admission is None or (show_admission.routing_mode, show_admission.routing_generation) != (
            ticket.routing_mode, ticket.routing_generation,
        ):
            return reject("overlay_navigation_stale")
        request = ShowTransitionRequest(
            self._new_show_transition_id(), event.utterance_id, "sticky", "sticky",
            cause="navigation",
        )
        decision: _CommitDecision | None = None

        def execute_during_refresh() -> None:
            nonlocal decision
            try:
                decision = execute()
            except Exception as exc:
                decision = self._internal_error_decision(event, text, snapshot.snapshot_id, exc)

        lifecycle = controller.run_navigation(
            request, show_admission, execute_during_refresh, self._stop_requested.is_set,
        )
        if lifecycle is None:
            return reject("show_navigation_stale")
        if decision is None:
            decision = reject("show_navigation_not_executed")
        return replace(
            decision,
            show_mode=lifecycle.mode,
            terminal_events=(
                *decision.terminal_events,
                *self._show_result_events(
                    lifecycle, transition_id=request.transition_id, utterance_id=event.utterance_id,
                    requested="sticky", previous="sticky",
                ),
            ),
        )

    def _resolve_and_execute(
        self,
        event: SpeechEnd,
        text: str,
        capture: CaptureOutcome,
        *,
        resolution: TextResolution | None = None,
        program_resolution: ProgramResolution | None = None,
        candidate: RecognitionCandidate | None = None,
        preselected_payload: PayloadRecognition | None = None,
        prepared_admission: _PreparedCommandAdmission | None = None,
        whole_utterance_resolved: bool = False,
        require_transaction_freshness: bool = False,
    ) -> _CommitDecision:
        snapshot = capture.snapshot
        if self.transcribe_only:
            return _CommitDecision(
                utterance=UtteranceOutcome(
                    event.utterance_id,
                    text,
                    "transcribed",
                    snapshot.snapshot_id,
                    terminal_stage="complete",
                )
            )

        if (
            program_resolution is not None
            and program_resolution.program is not None
            and (
                program_resolution.program.has_controls
                or program_resolution.program.requires_mixed_text_consumer
            )
            # A promoted chain owns execution even though its losing text
            # capture remains in the preliminary lexical evidence.
            and (
                program_resolution.supersedes_exact
                or not (resolution is not None and resolution.lexical_match)
            )
        ):
            return self._execute_program(
                event,
                text,
                capture,
                program_resolution,
                preselected_payload=preselected_payload,
                whole_utterance_resolved=whole_utterance_resolved,
                prepared_admission=(
                    prepared_admission if isinstance(prepared_admission, _PreparedProgramAdmission) else None
                ),
            )

        plan_started = self._perf_counter()
        mic_state = snapshot.voice_muffin.mic_state
        if resolution is None:
            try:
                resolution = self._resolvers[mic_state].resolve(
                    text,
                    event.utterance_id,
                    snapshot,
                )
            except Exception as exc:
                return self._internal_error_decision(
                    event,
                    text,
                    snapshot.snapshot_id,
                    exc,
                )
        plan_ms = max(0.0, (self._perf_counter() - plan_started) * 1000)

        if not resolution.matches:
            if resolution.rejection_reason == "conditions_not_met":
                return _CommitDecision(
                    utterance=UtteranceOutcome(
                        event.utterance_id,
                        text,
                        "rejected",
                        snapshot.snapshot_id,
                        "conditions_not_met",
                        terminal_stage="admission",
                        primary_failure_reason="conditions_not_met",
                    ),
                    terminal_events=(
                        CommandRejected(
                            event.utterance_id,
                            text,
                            "conditions_not_met",
                            resolution.filtered_command_ids,
                        ),
                    ),
                )

            no_match_status = cast(
                UtteranceStatus,
                "mic_asleep" if mic_state == "asleep" else "unmatched",
            )
            terminal_events: list[RuntimeEvent] = []
            if program_resolution is not None and candidate is not None:
                terminal_events.append(
                    _program_resolution_event(
                        event.utterance_id,
                        candidate,
                        program_resolution,
                        endpoint_context_id=snapshot.snapshot_id,
                        endpoint_generation=snapshot.environment_generation,
                    )
                )
            terminal_events.append(CommandRejected(event.utterance_id, text, no_match_status))
            return _CommitDecision(
                utterance=UtteranceOutcome(
                    event.utterance_id,
                    text,
                    no_match_status,
                    snapshot.snapshot_id,
                    no_match_status,
                    terminal_stage="admission",
                    primary_failure_reason=no_match_status,
                ),
                terminal_events=tuple(terminal_events),
            )

        top_match = resolution.matches[0]
        command = resolution.command
        if command is None:
            command = self._resolvers[mic_state].spec_for(top_match.command_id)
        matched = CommandMatched(
            utterance_id=event.utterance_id,
            command_id=top_match.command_id,
            slot_values=top_match.slot_values,
            ranked_alternatives=resolution.matches,
            source=None if candidate is None else candidate.source,
            repairs=top_match.repairs,
            diagnostic_repaired_text=(
                None
                if not top_match.repairs
                else top_match.apply_repairs(text)
            ),
        )
        target_event = _text_target_resolution_event(
            event.utterance_id, resolution, capture, program_resolution, candidate
        )
        matched_events: tuple[RuntimeEvent, ...] = (
            (matched,) if target_event is None else (matched, target_event)
        )

        if resolution.plan is None:
            rejection_reason = resolution.rejection_reason or "rejected"
            rejection_details = resolution.rejection_details
            outcome_details = rejection_details or rejection_reason
            return _CommitDecision(
                utterance=UtteranceOutcome(
                    event.utterance_id,
                    text,
                    "rejected",
                    snapshot.snapshot_id,
                    outcome_details,
                    terminal_stage="commands",
                    primary_failure_reason=rejection_reason,
                ),
                command=CommandOutcome(
                    top_match.command_id,
                    rejection_reason,
                    outcome_details,
                ),
                terminal_events=(
                    *matched_events,
                    CommandRejected(
                        event.utterance_id,
                        text,
                        rejection_reason,
                        resolution.filtered_command_ids,
                        rejection_details,
                        command_id=top_match.command_id,
                        rejected_slot_name=resolution.rejected_slot_name,
                        rejected_slot_value=resolution.rejected_slot_value,
                    ),
                ),
            )

        plan = resolution.plan
        if candidate is not None and candidate.source == "quality":
            # Q0 may have waited while context or microphone state changed after admission.
            failure = self._command_transaction_failure(
                snapshot, total_ops=platform_effect_count(plan.ops)
            )
            if failure is not None:
                reason = failure.result.details or failure.result.status
                return _CommitDecision(
                    utterance=UtteranceOutcome(
                        event.utterance_id,
                        text,
                        failure.result.status,
                        snapshot.snapshot_id,
                        reason,
                        total_ops=failure.result.total_ops or 0,
                        terminal_stage="admission",
                        primary_failure_reason=reason,
                    ),
                    command=CommandOutcome(top_match.command_id, failure.result.status, reason),
                    terminal_events=(
                        *matched_events,
                        CommandRejected(event.utterance_id, text, reason, command_id=top_match.command_id),
                    ),
                )
        # Capture this immediately before execution so the Logs card reflects
        # the delay from endpointing to the first execution attempt.
        execution_started_monotonic = self._monotonic()
        timing_ledger.mark("execution_start")
        try:
            with timing_ledger.span("delivery"):
                plan = self._attach_active_window_precondition(plan, command, capture)
                if plan.last_dictation_verb is not None:
                    execution = self._execute_select_last_dictation(
                        event.utterance_id,
                        text,
                        top_match.command_id,
                        plan,
                        plan_ms,
                        capture,
                        prepared=(
                            prepared_admission
                            if isinstance(prepared_admission, _PreparedExactAdmission) else None
                        ),
                    )
                elif plan.guarded_text_intent is not None:
                    execution = self._execute_guarded_spell(
                        event.utterance_id,
                        top_match.command_id,
                        plan,
                        plan_ms,
                        capture,
                        candidate,
                        **(
                            {"prepared": prepared_admission.guarded_spell}
                            if isinstance(prepared_admission, _PreparedExactAdmission) else {}
                        ),
                    )
                else:
                    execution = self._execute_plan(
                        event.utterance_id,
                        top_match.command_id,
                        plan,
                        plan_ms,
                        snapshot,
                        **(
                            {"require_transaction_freshness": True}
                            if require_transaction_freshness or (
                                candidate is not None and candidate.source == "quality"
                            ) else {}
                        ),
                    )
        except Exception as exc:
            return self._internal_error_decision(
                event,
                text,
                snapshot.snapshot_id,
                exc,
                command_id=top_match.command_id,
                plan=plan,
                plan_ms=plan_ms,
                prefix_events=matched_events,
            )

        status = execution.result.status
        return _CommitDecision(
            utterance=UtteranceOutcome(
                event.utterance_id,
                text,
                status,
                snapshot.snapshot_id,
                execution.result.details,
                total_ops=execution.plan_outcome.platform_ops_total,
                executed_ops=execution.plan_outcome.platform_ops_executed,
                effect_evidence=execution.plan_outcome.effect_evidence,
                terminal_stage=(
                    "complete" if status == "success" else "commands"
                ),
                primary_failure_reason=(
                    None if status == "success" else f"command_{status}"
                ),
            ),
            command=CommandOutcome(
                top_match.command_id,
                status,
                execution.result.details,
                total_ops=execution.plan_outcome.platform_ops_total,
                executed_ops=execution.plan_outcome.platform_ops_executed,
                effect_evidence=execution.plan_outcome.effect_evidence,
            ),
            plan=execution.plan_outcome,
            mic_state=execution.mic_state,
            show_mode=execution.show_mode,
            grid_mode=execution.grid_mode,
            terminal_events=(
                *matched_events,
                *(
                    replace(
                        execution_event,
                        endpoint_to_execution_ms=max(
                            0.0,
                            (
                                execution_started_monotonic
                                - event.ended_at_monotonic
                            )
                            * 1000.0,
                        ),
                    )
                    if isinstance(execution_event, PlanExecuted)
                    else execution_event
                    for execution_event in execution.events
                ),
            ),
            program_identity=(
                None if plan.guarded_text_intent is None else plan.guarded_text_intent.identity
            ),
            state_commit_receipt=execution.state_commit_receipt,
            state_commit_attempted=execution.state_commit_attempted,
            state_publication_suppressed=(
                execution.state_publication_suppressed
            ),
        )

    def _prepare_program_admission(
        self,
        program: UtteranceProgram,
        capture: CaptureOutcome,
        *,
        emit_diagnostics: bool = True,
    ) -> _PreparedProgramAdmission:
        # Prepare consumer requirements and all steps before choosing a Q0 command.
        snapshot = capture.snapshot
        attached_steps = tuple(
            replace(
                step,
                action_plan=self._attach_active_window_precondition(
                    step.action_plan,
                    self._resolvers[snapshot.voice_muffin.mic_state].spec_for(step.command_id),
                    capture,
                ),
            )
            for step in program.closed_commands
        )
        program = replace(program, closed_commands=attached_steps)
        effects_total = sum(
            platform_effect_count(step.action_plan.ops) for step in program.closed_commands
        )
        consumer = self._mixed_text_consumer if program.requires_mixed_text_consumer else None
        consumer_id = None if consumer is None else consumer_identity(consumer)
        requirements = ObservationRequirements()
        observation_required = False
        requirements_failure: _ProgramAdmissionFailure | None = None
        if consumer is not None:
            try:
                # Probing Q0 must not publish receipt reconciliation or change quarantine state.
                quarantine = (
                    self._resolve_mixed_text_quarantine()
                    if emit_diagnostics else self.mixed_text_quarantine
                )
                if quarantine is not None:
                    if emit_diagnostics:
                        self._emit_mixed_text_quarantine_event(
                            quarantine,
                            action="blocked",
                            utterance_id=program.identity.utterance_id,
                        )
                    requirements_failure = _ProgramAdmissionFailure(
                        None,
                        ExecutionResult(
                            "precondition_failed",
                            (f"mixed_text_quarantined:{quarantine.reason}"),
                            executed_ops=0,
                            total_ops=effects_total,
                        ),
                        "mixed_text_quarantined",
                    )
                admit_method = getattr(consumer, "admit", None)
                if requirements_failure is None and callable(admit_method):
                    consumer_admission = admit_method(program)
                    if not isinstance(
                        consumer_admission,
                        MixedTextConsumerAdmission,
                    ):
                        raise TypeError("consumer admit must return MixedTextConsumerAdmission")
                    if not consumer_admission.admitted:
                        requirements_failure = _ProgramAdmissionFailure(
                            None,
                            ExecutionResult(
                                "unsupported",
                                consumer_admission.reason,
                                executed_ops=0,
                                total_ops=effects_total,
                            ),
                            consumer_admission.reason,
                        )
                request_method = getattr(
                    consumer,
                    "observation_request",
                    None,
                )
                exact_request = None
                if requirements_failure is None and callable(request_method):
                    exact_request = request_method(program)
                if exact_request is not None:
                    if not isinstance(
                        exact_request,
                        ObservationFieldRequest,
                    ):
                        raise ObservationRequirementsError(
                            "consumer observation_request must return "
                            "ObservationFieldRequest or None"
                        )
                    observation_required = bool(
                        (exact_request.required_fields or exact_request.advisory_fields)
                        and effects_total
                    )
                    requirements = (
                        self._execution_observation_service.prepare(exact_request)
                        if observation_required
                        else ObservationRequirements()
                    )
                elif requirements_failure is None:
                    requested = consumer.required_observation_fields(program)
                    if not isinstance(requested, frozenset):
                        raise ObservationRequirementsError(
                            "consumer observation fields must be a frozenset"
                        )
                    observation_required = bool(requested and effects_total)
                    requirements = (
                        self._execution_observation_service.prepare(requested)
                        if observation_required
                        else ObservationRequirements()
                    )
            except Exception as exc:
                requirements_failure = _ProgramAdmissionFailure(
                    None,
                    ExecutionResult(
                        "unsupported",
                        f"invalid consumer observation request: {_exception_details(exc)}",
                        executed_ops=0,
                        total_ops=effects_total,
                    ),
                    (
                        "directive_consumer_invalid_observation_request"
                        if program.directives
                        else "mixed_text_consumer_invalid_observation_request"
                    ),
                )

        admission_failure = requirements_failure or self._admit_program(
            program,
            snapshot,
            mixed_text_consumer_available=consumer is not None,
        )
        return _PreparedProgramAdmission(
            program, consumer, consumer_id, requirements, observation_required, admission_failure
        )

    def _execute_program(
        self,
        event: SpeechEnd,
        text: str,
        capture: CaptureOutcome,
        resolution: ProgramResolution,
        *,
        preselected_payload: PayloadRecognition | None = None,
        prepared_admission: _PreparedProgramAdmission | None = None,
        whole_utterance_resolved: bool = False,
    ) -> _CommitDecision:
        program = resolution.program
        assert program is not None
        snapshot = capture.snapshot
        stopwatch = timing_ledger.active()
        if stopwatch is not None:
            stopwatch.note_program_form(program.form)
        if program.form == "closed_commands" and program.source != "quality":
            # Dispose once, before admission can reject or any chain step can run.
            self._discard_quality_control(event.utterance_id)

        preparation = prepared_admission or self._prepare_program_admission(program, capture)
        program = preparation.program
        consumer = preparation.consumer
        consumer_id = preparation.consumer_id
        requirements = preparation.requirements
        observation_required = preparation.observation_required
        effects_total = sum(
            platform_effect_count(step.action_plan.ops) for step in program.closed_commands
        )
        admission_failure = preparation.failure
        if admission_failure is None and prepared_admission is not None:
            # Recheck freshness after routing, without repeating consumer admission or parsing.
            admission_failure = self._admit_program(
                program, snapshot, mixed_text_consumer_available=consumer is not None
            )
        if admission_failure is not None:
            resolved_event = _program_resolution_event(
                event.utterance_id,
                None,
                replace(
                    resolution,
                    program=program,
                    mixed_text_consumer_available=consumer is not None,
                ),
            )
            self._emit(resolved_event)
            self._emit(
                CommandProgramAdmission(
                    utterance_id=event.utterance_id,
                    program_id=program.program_id,
                    status="rejected",
                    reason=(admission_failure.reason or admission_failure.result.status),
                    step_count=program.control_count,
                    platform_effects_total=effects_total,
                    failed_step_index=admission_failure.step_index,
                    directive_consumer_required=(program.requires_directive_consumer),
                    directive_consumer_available=(
                        program.requires_directive_consumer and consumer is not None
                    ),
                    mixed_text_consumer_required=(resolution.mixed_text_consumer_required),
                    mixed_text_consumer_available=(consumer is not None),
                    consumer_id=consumer_id,
                    required_observation_fields=tuple(sorted(requirements.fields)),
                    execution_observation_required=observation_required,
                )
            )
            if (
                consumer is not None and preselected_payload is None
                and program.source != "quality" and not whole_utterance_resolved
            ):
                self._discard_quality_control(event.utterance_id)
            return self._program_admission_rejection(
                event,
                text,
                snapshot,
                program,
                admission_failure,
                effects_total,
                consumer_id=consumer_id,
            )

        boundary: PayloadBoundaryResult | None = None
        if program.payload is not None and (
            preselected_payload is None or program.payload.owner == "plain"
        ) and program.source != "quality":
            boundary, resolution = self._bind_explicit_payload_boundary(
                event,
                replace(resolution, program=program),
            )
            program = resolution.program
            assert program is not None
            if preselected_payload is not None:
                assert program.payload is not None
                preselected_payload = replace(preselected_payload, declared_payload=program.payload)

        resolved_event = _program_resolution_event(
            event.utterance_id,
            None,
            replace(
                resolution,
                program=program,
                mixed_text_consumer_available=consumer is not None,
            ),
        )
        self._emit(resolved_event)
        self._emit(
            CommandProgramAdmission(
                utterance_id=event.utterance_id,
                program_id=program.program_id,
                status="admitted",
                reason="all_steps_initially_admitted",
                step_count=program.control_count,
                platform_effects_total=effects_total,
                directive_consumer_required=(program.requires_directive_consumer),
                directive_consumer_available=(
                    program.requires_directive_consumer and consumer is not None
                ),
                mixed_text_consumer_required=(resolution.mixed_text_consumer_required),
                mixed_text_consumer_available=(consumer is not None),
                consumer_id=consumer_id,
                required_observation_fields=tuple(sorted(requirements.fields)),
                execution_observation_required=observation_required,
            )
        )

        pending_payload: _PendingPayloadSelection | None = None
        if (
            preselected_payload is not None
            and program.payload is not None
            and program.payload.owner != "plain"
        ):
            pending_payload = _PendingPayloadSelection(program.payload, immediate=preselected_payload)
        elif (
            boundary is not None
            and program.payload is not None
            and program.payload.owner != "plain"
        ):
            pending_payload, resolution = self._begin_explicit_payload(
                event,
                replace(resolution, program=program),
                boundary,
            )
            program = resolution.program
            assert program is not None
        elif (
            program.form not in {"closed_commands", "plain_payload"}
            # A directive-only general fallback already settled and published Q0.
            and program.source != "quality" and not whole_utterance_resolved
        ):
            self._discard_quality_control(event.utterance_id)

        completed_steps = 0
        failed_step_index: int | None = None
        step_outcomes: list[CommandProgramStepOutcome] = []
        terminal_events: list[RuntimeEvent] = []
        failure_status: ExecutionStatus | None = None
        failure_details = ""
        proposed_mic_state: MicState | None = None
        proposed_show_mode: ShowMode | None = None
        proposed_grid_mode: GridMode | None = None

        for position, step in enumerate(program.closed_commands):
            if self._stop_requested.is_set():
                platform_total = platform_effect_count(step.action_plan.ops)
                plan_outcome = PlanOutcome(
                    plan_id=step.action_plan.plan_id,
                    command_id=step.command_id,
                    status="interrupted",
                    platform_ops_total=platform_total,
                    platform_ops_executed=0,
                    details="session stopped before program step started",
                )
                step_outcome = _program_step_outcome(
                    program,
                    step,
                    "interrupted",
                    plan_outcome,
                    plan_outcome.details,
                )
                step_outcomes.append(step_outcome)
                terminal_events.append(step_outcome)
                failed_step_index = step.index
                failure_status = "interrupted"
                failure_details = plan_outcome.details
                break

            # Each program step gets its own delay because later steps begin
            # only after the preceding step has completed.
            execution_started_monotonic = self._monotonic()
            timing_ledger.mark("execution_start")
            with timing_ledger.span("delivery"):
                execution = self._execute_plan(
                    event.utterance_id,
                    step.command_id,
                    step.action_plan,
                    0.0,
                    snapshot,
                    **(
                        {"require_transaction_freshness": True}
                        if program.source == "quality" else {}
                    ),
                )
            terminal_events.extend(
                replace(
                    execution_event,
                    endpoint_to_execution_ms=max(
                        0.0,
                        (
                            execution_started_monotonic
                            - event.ended_at_monotonic
                        )
                        * 1000.0,
                    ),
                )
                if isinstance(execution_event, PlanExecuted)
                else execution_event
                for execution_event in execution.events
            )
            step_outcome = _program_step_outcome(
                program,
                step,
                execution.result.status,
                execution.plan_outcome,
                execution.result.details,
            )
            step_outcomes.append(step_outcome)
            terminal_events.append(step_outcome)
            # Overlay cleanup remains real even when the replacement cannot render.
            if execution.grid_mode is not None:
                proposed_grid_mode = execution.grid_mode
            if execution.show_mode is not None:
                proposed_show_mode = execution.show_mode
            if execution.result.status == "success":
                completed_steps += 1
                if execution.mic_state is not None:
                    proposed_mic_state = execution.mic_state
                if execution.show_mode is not None:
                    proposed_show_mode = execution.show_mode
                # SendInput completion does not mean the application has
                # processed it; pace successive commands with a cancellable wait.
                if (
                    position + 1 < len(program.closed_commands)
                    and self.config.actions.program_step_delay_ms
                    and self._program_step_wait(
                        self.config.actions.program_step_delay_ms / 1000.0
                    )
                ):
                    self._stop_requested.set()
                continue

            failed_step_index = step.index
            failure_status = execution.result.status
            failure_details = execution.result.details
            break

        if failed_step_index is not None:
            for step in program.closed_commands[failed_step_index + 1 :]:
                unstarted = _program_step_outcome(
                    program,
                    step,
                    "not_started_after_failure",
                    None,
                    f"not started after step {failed_step_index} failed",
                )
                step_outcomes.append(unstarted)
                terminal_events.append(unstarted)

        observation_status: Literal[
            "not_required",
            "captured",
            "captured_degraded",
            "captured_unsafe",
            "cancelled",
            "timeout",
            "stale",
            "capture_failed",
        ] = "not_required"
        payload_recognition: PayloadRecognition | None = preselected_payload
        mixed_outcome: MixedTextOutcome | None = None
        prepared_mixed_text: PreparedMixedTextApplication | None = None
        directive_transition: DirectiveTransitionProposal | None = None
        handoff_kind: (
            Literal[
                "complete_program",
                "persistent_after_payload_failure",
            ]
            | None
        ) = None
        persistent_directive_ids: tuple[str, ...] = ()
        discarded_one_shot_directive_ids: tuple[str, ...] = ()
        payload_fallback_reason: PayloadFallbackReason | None = None
        payload_fallback_disposition: PayloadFallbackDisposition | None = None
        handoff_directives = program.directives
        selected_handoff_kind: Literal[
            "complete_program",
            "persistent_after_payload_failure",
        ] = "complete_program"
        terminal_stage: ProgramTerminalStage = "commands"
        failure_reason: str | None = None
        secondary_failure_reason: str | None = None

        if failure_status is not None:
            failure_reason = f"command_step_{failure_status}"
            self._cancel_explicit_payload(
                pending_payload,
                detail="a closed command failed before mixed-text handoff",
            )
        elif self._stop_requested.is_set():
            failure_status = "interrupted"
            failure_reason = (
                "cancelled_after_effect"
                if any(outcome.platform_ops_executed for outcome in step_outcomes)
                else "cancelled_after_commands"
            )
            self._cancel_explicit_payload(
                pending_payload,
                detail="session stopped after command block",
            )
        else:
            execution_observation = None
            # Resolve an already-started explicit payload before deciding
            # whether the frozen post-effect observation request is needed.
            # A quality failure can still hand off persistent directives, but
            # it has no text operation and therefore performs no target
            # capture.
            if pending_payload is not None and program.requires_mixed_text_consumer:
                payload_selection = self._finish_explicit_payload(
                    pending_payload,
                    program.identity,
                )
                pending_payload = None
                if isinstance(payload_selection, UnavailablePayload):
                    payload_fallback_reason = payload_selection.fallback_reason
                    payload_fallback_disposition = payload_selection.fallback_disposition
                    handoff_directives = tuple(
                        step for step in program.directives if step.lifetime == "persistent"
                    )
                    persistent_directive_ids = tuple(
                        step.directive_id for step in handoff_directives
                    )
                    discarded_one_shot_directive_ids = tuple(
                        step.directive_id
                        for step in program.directives
                        if step.lifetime == "one_shot"
                    )
                    failure_status = "precondition_failed"
                    failure_reason = "quality_payload_required"
                    terminal_stage = "payload"
                    failure_details = (
                        "quality-required payload text was unavailable; "
                        f"fallback_reason={payload_selection.fallback_reason}"
                    )
                    selected_handoff_kind = "persistent_after_payload_failure"
                else:
                    payload_recognition = payload_selection

            if observation_required and failure_status is None:
                last_step_index = program.closed_commands[-1].index
                try:
                    observation_result = self._execution_observation_service.capture_after_step(
                        utterance_id=event.utterance_id,
                        program_id=program.program_id,
                        parent_context_id=snapshot.snapshot_id,
                        after_step_index=last_step_index,
                        requirements=requirements,
                        cancel=self._stop_requested,
                        allow_unknown_editability=(
                            self.config.insertion.allow_unknown_editability
                        ),
                    )
                except Exception as exc:
                    observation_result = ExecutionObservationResult(
                        "capture_failed",
                        requirements,
                        details=_exception_details(exc),
                    )
                observation_status = observation_result.status
                terminal_events.append(
                    _execution_observation_event(observation_result, program, snapshot)
                )
                observation_status_event = self._execution_observation_context_status(
                    observation_result,
                    event.utterance_id,
                )
                if observation_status_event is not None:
                    terminal_events.append(observation_status_event)
                execution_observation = observation_result.observation
                if not observation_result.succeeded:
                    failure_status = (
                        "interrupted"
                        if observation_result.status == "cancelled"
                        else "precondition_failed"
                    )
                    failure_reason = f"execution_observation_{observation_result.status}"
                    terminal_stage = "observation"
                    failure_details = observation_result.details
                    self._cancel_explicit_payload(
                        pending_payload,
                        detail=("execution observation failed before mixed-text handoff"),
                    )

            if (
                failure_status is None
                and program.payload is not None
                and (proposed_mic_state or self._state_store.snapshot().voice_muffin.mic_state)
                != "awake"
            ):
                failure_status = "precondition_failed"
                failure_reason = "microphone_state_changed"
                failure_details = "microphone state is not awake before mixed-text application"
                terminal_stage = "consumer"

            if (
                failure_status is None or failure_reason == "quality_payload_required"
            ) and program.requires_mixed_text_consumer:
                if program.form == "plain_payload" and preselected_payload is None:
                    payload_recognition = self._select_plain_payload_recognition(program)
                if payload_recognition is not None:
                    payload_fallback_reason = payload_recognition.fallback_reason
                    payload_fallback_disposition = payload_recognition.fallback_disposition
                assert consumer is not None
                if (
                    selected_handoff_kind == "persistent_after_payload_failure"
                    and not handoff_directives
                ):
                    mixed_outcome, mixed_event = None, None
                else:
                    # Mixed-text preparation; the lexicon wait inside it is its own span.
                    with timing_ledger.span("render"):
                        handoff_result = _consume_mixed_text_handoff(
                            consumer=consumer,
                            consumer_id=consumer_id or type(consumer).__name__,
                            directive_interpreter=self._directive_interpreter,
                            configuration_generation=(self.config.configuration_generation),
                            state_transaction_id=self._state_transaction_id(event.utterance_id),
                            identity=program.identity,
                            program_form=program.form,
                            endpoint_context=snapshot,
                            endpoint_capture=capture.receipt,
                            execution_observation=execution_observation,
                            directives=handoff_directives,
                            payload=payload_recognition,
                            handoff_kind=selected_handoff_kind,
                            discarded_one_shot_directive_ids=(discarded_one_shot_directive_ids),
                            fallback_reason=payload_fallback_reason,
                            fallback_disposition=payload_fallback_disposition,
                            dictation_context_candidate=(
                                self._dictation_context_candidate(
                                    had_preceding_effects=any(
                                        _program_step_may_have_affected_platform(
                                            outcome
                                        )
                                        for outcome in step_outcomes
                                    )
                                )
                            ),
                        )
                    (
                        mixed_outcome,
                        mixed_event,
                        directive_transition,
                        prepared_mixed_text,
                    ) = handoff_result
                if (
                    mixed_outcome is not None
                    and mixed_outcome.status != "success"
                ):
                    mixed_failure_reason = (
                        f"mixed_text_{mixed_event.failure_code}"
                        if (mixed_event is not None and mixed_event.failure_code is not None)
                        else f"mixed_text_consumer_{mixed_outcome.status}"
                    )
                    if failure_reason == "quality_payload_required":
                        secondary_failure_reason = mixed_failure_reason
                    else:
                        failure_status = (
                            "interrupted"
                            if mixed_outcome.status == "cancelled"
                            else "unsupported"
                            if mixed_outcome.status == "rejected"
                            else "internal_error"
                        )
                        failure_reason = mixed_failure_reason
                        failure_details = mixed_outcome.details
                        terminal_stage = mixed_outcome.terminal_stage
                if (
                    prepared_mixed_text is not None
                    and prepared_mixed_text.insertion_context is not None
                ):
                    terminal_events.append(
                        _effective_insertion_context_event(
                            prepared_mixed_text.insertion_context,
                            prepared_mixed_text.dictation_context_resolution,
                        )
                    )
                if mixed_event is not None:
                    handoff_kind = selected_handoff_kind
                    terminal_events.append(
                        replace(
                            mixed_event,
                            primary_failure_reason=failure_reason,
                            secondary_failure_reason=secondary_failure_reason,
                        )
                    )

        if failure_status is None:
            program_status: ProgramStatus = "success"
            utterance_status: UtteranceStatus = "success"
            terminal_stage = "complete"
            details = (
                "mixed-text handoff consumed"
                if program.requires_mixed_text_consumer
                else "all program steps completed"
            )
        elif failure_reason == "quality_payload_required" and (
            completed_steps > 0
            or (
                mixed_outcome is not None
                and mixed_outcome.status == "success"
                and mixed_outcome.consumed
            )
        ):
            program_status = "partial_failure"
            utterance_status = "partial_failure"
            details = (
                f"payload failed after {completed_steps} completed commands: {failure_details}"
            )
            if mixed_outcome is not None and mixed_outcome.status != "success":
                details += (
                    "; persistent failure handoff consumer "
                    f"{mixed_outcome.status}: {mixed_outcome.details}"
                )
        elif failure_status == "interrupted":
            program_status = "cancelled"
            utterance_status = "cancelled"
            location = (
                f"at step {failed_step_index}"
                if failed_step_index is not None
                else f"during {terminal_stage}"
            )
            details = f"cancelled {location}: {failure_details or failure_reason}"
        elif failure_status == "internal_error":
            if completed_steps:
                program_status = "partial_failure"
                utterance_status = "partial_failure"
            else:
                program_status = "internal_error"
                utterance_status = "internal_error"
            details = (
                f"{terminal_stage} failed after {completed_steps} completed commands: "
                f"{failure_details or failure_reason}"
            )
        elif failed_step_index is None and completed_steps == 0:
            program_status = "rejected"
            utterance_status = "rejected"
            details = f"{terminal_stage} rejected: {failure_details or failure_reason}"
            if (
                failure_reason == "quality_payload_required"
                and mixed_outcome is not None
                and mixed_outcome.status != "success"
            ):
                details += (
                    "; persistent failure handoff consumer "
                    f"{mixed_outcome.status}: {mixed_outcome.details}"
                )
        else:
            program_status = "partial_failure"
            utterance_status = "partial_failure"
            details = (
                f"step {failed_step_index} failed: {failure_details}"
                if failed_step_index is not None
                else (
                    f"{terminal_stage} failed after {completed_steps} completed "
                    f"commands: {failure_details or failure_reason}"
                )
            )

        effects_executed = sum(outcome.platform_ops_executed for outcome in step_outcomes)
        effect_evidence = _program_effect_evidence(step_outcomes)
        unstarted_steps = sum(
            outcome.status == "not_started_after_failure" for outcome in step_outcomes
        )
        program_outcome = CommandProgramOutcome(
            utterance_id=event.utterance_id,
            program_id=program.program_id,
            status=program_status,
            step_outcomes=tuple(step_outcomes),
            completed_steps=completed_steps,
            failed_step_index=failed_step_index,
            unstarted_steps=unstarted_steps,
            platform_effects_total=effects_total,
            platform_effects_executed=effects_executed,
            details=details,
            endpoint_to_terminal_ms=max(
                0.0,
                (self._monotonic() - event.ended_at_monotonic) * 1000.0,
            ),
            terminal_stage=terminal_stage,
            failure_reason=failure_reason,
            secondary_failure_reason=secondary_failure_reason,
            observation_status=observation_status,
            consumer_id=consumer_id,
            mixed_text_consumed=(False if mixed_outcome is None else mixed_outcome.consumed),
            mixed_text_committed=(False if mixed_outcome is None else mixed_outcome.committed),
            payload_source=(None if payload_recognition is None else payload_recognition.source),
            effect_evidence=effect_evidence,
            handoff_kind=handoff_kind,
            persistent_directive_ids=persistent_directive_ids,
            discarded_one_shot_directive_ids=(discarded_one_shot_directive_ids),
            payload_fallback_reason=payload_fallback_reason,
            payload_fallback_disposition=payload_fallback_disposition,
        )
        terminal_events.append(program_outcome)
        return _CommitDecision(
            utterance=UtteranceOutcome(
                event.utterance_id,
                text,
                utterance_status,
                snapshot.snapshot_id,
                details,
                total_ops=effects_total,
                executed_ops=effects_executed,
                effect_evidence=effect_evidence,
                terminal_stage=terminal_stage,
                primary_failure_reason=failure_reason,
                secondary_failure_reason=secondary_failure_reason,
            ),
            command=program_outcome,
            plan=program_outcome,
            mic_state=proposed_mic_state,
            show_mode=proposed_show_mode,
            grid_mode=proposed_grid_mode,
            terminal_events=tuple(terminal_events),
            program_identity=program.identity,
            transition_id=(
                None if directive_transition is None else directive_transition.transition_id
            ),
            pending_mixed_text=prepared_mixed_text,
        )

    def _admit_program(
        self,
        program: UtteranceProgram,
        snapshot: ContextSnapshot,
        *,
        mixed_text_consumer_available: bool,
    ) -> _ProgramAdmissionFailure | None:
        if program.requires_mixed_text_consumer and not mixed_text_consumer_available:
            unavailable_reason = (
                "directive_consumer_unavailable"
                if program.directives
                else "mixed_text_consumer_unavailable"
            )
            return _ProgramAdmissionFailure(
                None,
                ExecutionResult(
                    "unsupported",
                    unavailable_reason,
                    executed_ops=0,
                    total_ops=sum(
                        platform_effect_count(step.action_plan.ops)
                        for step in program.closed_commands
                    ),
                ),
                unavailable_reason,
            )
        if program.form == "plain_payload" and snapshot.voice_muffin.mic_state != "awake":
            return _ProgramAdmissionFailure(
                None,
                ExecutionResult(
                    "precondition_failed",
                    "mic_asleep",
                    executed_ops=0,
                    total_ops=0,
                ),
                "mic_asleep",
            )
        first_step_index = 0 if program.closed_commands else None
        first_step_effects = (
            0
            if not program.closed_commands
            else platform_effect_count(program.closed_commands[0].action_plan.ops)
        )
        failure = self._command_transaction_failure(snapshot, first_step_index, first_step_effects)
        if failure is not None:
            return failure
        for step in program.closed_commands:
            failure = self._admit_action_plan(step.action_plan, step.index)
            if failure is not None:
                return failure
        return None

    def _command_transaction_failure(
        self,
        snapshot: ContextSnapshot,
        step_index: int | None = None,
        total_ops: int = 0,
    ) -> _ProgramAdmissionFailure | None:
        # These failures invalidate both candidate commands and fallback dictation.
        if self._stop_requested.is_set():
            return _ProgramAdmissionFailure(
                step_index,
                ExecutionResult(
                    "interrupted",
                    "session stopped before program admission",
                    executed_ops=0,
                    total_ops=total_ops,
                ),
            )
        if snapshot.environment_generation != self._generation.generation():
            return _ProgramAdmissionFailure(
                step_index,
                ExecutionResult(
                    "precondition_failed",
                    "environment_generation_changed",
                    executed_ops=0,
                    total_ops=total_ops,
                ),
            )
        if self._state_store.snapshot().voice_muffin.mic_state != snapshot.voice_muffin.mic_state:
            return _ProgramAdmissionFailure(
                step_index,
                ExecutionResult(
                    "precondition_failed",
                    "microphone_state_changed",
                    executed_ops=0,
                    total_ops=total_ops,
                ),
            )

        return None

    def _admit_action_plan(
        self,
        plan: ActionPlan,
        step_index: int = 0,
        *,
        require_key_capability: bool = True,
    ) -> _ProgramAdmissionFailure | None:
        # Share effect-free plan and foreground checks between exact and chained commands.
        effect_total = platform_effect_count(plan.ops)
        if require_key_capability and _has_platform_ops(plan.ops) and not self._backend_info.capabilities.can_send_keys:
            return _ProgramAdmissionFailure(
                step_index,
                ExecutionResult(
                    "unsupported",
                    "missing capability: can_send_keys",
                    executed_ops=0,
                    total_ops=effect_total,
                ),
            )
        validation_error = validate_action_plan(plan)
        if validation_error is not None:
            return _ProgramAdmissionFailure(
                step_index,
                ExecutionResult(
                    "internal_error",
                    INVALID_SEMANTIC_PLAN,
                    executed_ops=0,
                    total_ops=effect_total,
                ),
            )
        expected = plan.preconditions.expected_active_window
        if expected is None or not _has_platform_ops(plan.ops):
            return None
        try:
            current = self.backend.read_foreground_stamp()
            if current is None:
                return _ProgramAdmissionFailure(
                    step_index,
                    ExecutionResult(
                        "precondition_failed",
                        "active window is unavailable",
                        executed_ops=0,
                        total_ops=effect_total,
                    ),
                )
            comparison = self.backend.compare_window_refs(expected, current)
        except Exception as exc:
            return _ProgramAdmissionFailure(
                step_index,
                ExecutionResult(
                    "internal_error",
                    _exception_details(exc),
                    executed_ops=0,
                    total_ops=effect_total,
                ),
            )
        if not comparison.matches:
            return _ProgramAdmissionFailure(
                step_index,
                ExecutionResult(
                    "precondition_failed",
                    f"active window mismatch: {comparison.details}",
                    executed_ops=0,
                    total_ops=effect_total,
                ),
            )
        return None

    def _program_admission_rejection(
        self,
        event: SpeechEnd,
        text: str,
        snapshot: ContextSnapshot,
        program: UtteranceProgram,
        failure: _ProgramAdmissionFailure,
        effects_total: int,
        *,
        consumer_id: str | None = None,
    ) -> _CommitDecision:
        step_outcomes: list[CommandProgramStepOutcome] = []
        for step in program.closed_commands:
            if failure.step_index is not None and step.index == failure.step_index:
                plan_outcome = PlanOutcome(
                    plan_id=step.action_plan.plan_id,
                    command_id=step.command_id,
                    status=failure.result.status,
                    platform_ops_total=platform_effect_count(step.action_plan.ops),
                    platform_ops_executed=0,
                    details=failure.result.details,
                    effect_evidence=failure.result.effect_evidence,
                )
                step_outcomes.append(
                    _program_step_outcome(
                        program,
                        step,
                        failure.result.status,
                        plan_outcome,
                        failure.result.details,
                    )
                )
            else:
                step_outcomes.append(
                    _program_step_outcome(
                        program,
                        step,
                        "not_started_after_failure",
                        None,
                        "not started because whole-program admission failed",
                    )
                )

        program_status: ProgramStatus = (
            "cancelled"
            if failure.result.status == "interrupted"
            else "internal_error"
            if failure.result.status == "internal_error"
            else "rejected"
        )
        failure_location = (
            "before step zero" if failure.step_index is None else f"at step {failure.step_index}"
        )
        details = f"program admission failed {failure_location}: {failure.result.details}"
        program_outcome = CommandProgramOutcome(
            utterance_id=event.utterance_id,
            program_id=program.program_id,
            status=program_status,
            step_outcomes=tuple(step_outcomes),
            completed_steps=0,
            failed_step_index=failure.step_index,
            unstarted_steps=(
                len(program.closed_commands)
                if failure.step_index is None
                else len(program.closed_commands) - 1
            ),
            platform_effects_total=effects_total,
            platform_effects_executed=0,
            details=details,
            endpoint_to_terminal_ms=max(
                0.0,
                (self._monotonic() - event.ended_at_monotonic) * 1000.0,
            ),
            terminal_stage="admission",
            failure_reason=failure.reason or failure.result.status,
            consumer_id=consumer_id,
            effect_evidence=_program_effect_evidence(step_outcomes),
        )
        utterance_status: UtteranceStatus = (
            "cancelled" if failure.result.status == "interrupted" else failure.result.status
        )
        return _CommitDecision(
            utterance=UtteranceOutcome(
                event.utterance_id,
                text,
                utterance_status,
                snapshot.snapshot_id,
                details,
                total_ops=effects_total,
                executed_ops=0,
                effect_evidence=program_outcome.effect_evidence,
                terminal_stage="admission",
                primary_failure_reason=program_outcome.failure_reason,
            ),
            command=program_outcome,
            plan=program_outcome,
            terminal_events=(
                *step_outcomes,
                program_outcome,
                CommandRejected(
                    event.utterance_id,
                    text,
                    failure.reason or "program_admission_failed",
                    details=details,
                ),
            ),
            program_identity=program.identity,
        )

    def _prepare_last_dictation_target(
        self,
        plan: ActionPlan,
        capture: CaptureOutcome,
    ) -> VerifiedTarget | PhaseARefusal | RecordSelectionRequest:
        # Share the pre-key target checks so an ineligible Q0 command can remain dictation.
        snapshot = capture.snapshot
        record = self._last_dictation
        record_window_matches: bool | None = None
        selection = snapshot.selection
        if (
            record is not None
            and selection is not None
            and selection.is_collapsed is True
        ):
            current_window = snapshot.windows.active_window
            if current_window is not None:
                try:
                    record_window_matches = self.backend.compare_window_refs(
                        record.window_ref,
                        current_window,
                    ).matches
                except Exception:
                    record_window_matches = False

        return evaluate_phase_a_initial(
            snapshot,
            record,
            foreground_consistent=capture.foreground_consistent,
            record_window_matches=record_window_matches,
            require_editable=plan.last_dictation_verb != "select",
            max_selection_units=(
                self.config.actions.semantic_keyboard_max_steps
            ),
        )

    def _correction_identity_mismatch(
        self,
        initial: VerifiedTarget | PhaseARefusal | RecordSelectionRequest,
        capture: CaptureOutcome,
        offered: CorrectionOfferTarget,
    ) -> str | None:
        """Check frozen target identity before record acquisition can send keys."""
        source = (
            initial.target_source if isinstance(initial, PhaseARefusal)
            else "record" if isinstance(initial, RecordSelectionRequest)
            else initial.source
        )
        if source != offered.source:
            return "target_source"
        current_window = capture.snapshot.windows.active_window
        if current_window is None:
            return "window_ref"
        try:
            if not self.backend.compare_window_refs(offered.window_ref, current_window).matches:
                return "window_ref"
        except Exception:
            return "window_ref"
        focus = capture.snapshot.focus
        if (None if focus is None else focus.element_ref) != offered.element_ref:
            return "element_ref"
        if self.config.configuration_generation != offered.configuration_generation:
            return "configuration_generation"
        store = self._lexicon_store
        # User edits, reloads, and resets invalidate an offer; learning and
        # phone refreshes publish new snapshots without disturbing it (M132).
        if (
            store is None
            or store.snapshot().validity_revision
            != offered.lexicon_snapshot.validity_revision
        ):
            return "lexicon_revision"
        if offered.source == "record":
            record = self._last_dictation
            original = offered.record
            if record is None or original is None:
                return "record"
            if (record.source_utterance_id, record.created_at) != (
                original.source_utterance_id, original.created_at
            ):
                return "record"
            if record.visible_text != offered.visible_text:
                return "visible_text"
            if (record.intrinsic_start, record.intrinsic_end) != (
                offered.intrinsic_start, offered.intrinsic_end
            ):
                return "intrinsic_span"
        elif isinstance(initial, VerifiedTarget):
            if initial.text != offered.visible_text:
                return "visible_text"
            if (initial.intrinsic_start, initial.intrinsic_end) != (
                offered.intrinsic_start, offered.intrinsic_end
            ):
                return "intrinsic_span"
        return None

    def _execute_correct_last_dictation_open(
        self,
        utterance_id: str,
        command_id: str,
        plan: ActionPlan,
        plan_ms: float,
        capture: CaptureOutcome,
        initial: VerifiedTarget | PhaseARefusal | RecordSelectionRequest,
    ) -> _PlanExecution:
        started = self._perf_counter()
        try:
            return self._prepare_and_present_correction(
                utterance_id, command_id, plan, plan_ms, capture, initial,
            )
        except Exception as exc:
            # A failed native presentation or provider must not leave the route armed.
            self._worker_errors.append(
                f"correction presentation: {_exception_details(exc)}: {exc}"
            )
            if self._correction_controller.active_offer() is not None:
                self._dismiss_correction("invalidated", reason="presentation_error")
            else:
                if self._correction_controller.admission() is not None:
                    self._correction_controller.retire()
                self._correction_chooser_renderer.hide()
            source = (
                initial.target_source if isinstance(initial, PhaseARefusal)
                else "record" if isinstance(initial, RecordSelectionRequest)
                else initial.source
            )
            return self._correction_open_outcome(
                utterance_id, command_id, plan, plan_ms, started,
                "chooser_unavailable", source,
            )

    def _prepare_and_present_correction(
        self,
        utterance_id: str,
        command_id: str,
        plan: ActionPlan,
        plan_ms: float,
        capture: CaptureOutcome,
        initial: VerifiedTarget | PhaseARefusal | RecordSelectionRequest,
    ) -> _PlanExecution:
        """Freeze the Phase A target and show alternatives without selecting it."""
        started = self._perf_counter()
        if self._correction_controller.admission() is not None:
            self._dismiss_correction("invalidated", reason="new_offer")
        if isinstance(initial, PhaseARefusal):
            return self._correction_open_outcome(
                utterance_id, command_id, plan, plan_ms, started,
                initial.reason_code, initial.target_source, initial.stage,
            )
        if self._backend_info.effect_mode != "live":
            return self._correction_open_outcome(
                utterance_id, command_id, plan, plan_ms, started,
                "chooser_unavailable", initial.source if isinstance(initial, VerifiedTarget) else "record",
            )
        if self._grid_controller.mode != "off":
            self._publish_grid_transition(
                self._grid_controller.transition("off", reason="grid_replaced_by_correction")
            )
        if self.show_mode != "off":
            self._process_show_change(_QueuedShowChange(
                "off", "user_input", f"correction:{utterance_id}:show-off",
            ))
        renderer = self._correction_chooser_renderer
        anchor_provider = self._caret_anchor_provider
        if not renderer.diagnostics().available or not anchor_provider.diagnostics().available:
            return self._correction_open_outcome(
                utterance_id, command_id, plan, plan_ms, started,
                "chooser_unavailable", initial.source if isinstance(initial, VerifiedTarget) else "record",
            )
        store = self._lexicon_store
        if store is None:
            notice = self._flash_no_correction_candidates(
                utterance_id, capture.snapshot.windows.active_window,
            )
            return self._correction_open_outcome(
                utterance_id, command_id, plan, plan_ms, started,
                "no_correction_candidates", initial.source if isinstance(initial, VerifiedTarget) else "record",
                notice_event=notice,
            )
        pointer_baseline = self._generation.source_pointer_snapshot()
        if pointer_baseline is None:
            return self._correction_open_outcome(
                utterance_id, command_id, plan, plan_ms, started,
                "chooser_unavailable", initial.source if isinstance(initial, VerifiedTarget) else "record",
            )
        snapshot = capture.snapshot
        window = snapshot.windows.active_window
        if window is None:
            return self._correction_open_outcome(
                utterance_id, command_id, plan, plan_ms, started,
                "correction_target_changed", initial.source if isinstance(initial, VerifiedTarget) else "record",
            )
        if isinstance(initial, RecordSelectionRequest):
            source: Literal["record", "selection"] = "record"
            record = initial.record
            visible_text = record.visible_text
            intrinsic_start, intrinsic_end = record.intrinsic_start, record.intrinsic_end
            evidence = self._last_dictation_lexicon
        else:
            source = "selection"
            record = None
            visible_text = initial.text
            intrinsic_start, intrinsic_end = initial.intrinsic_start, initial.intrinsic_end
            evidence = None  # A standing selection never borrows an unrelated render basis.
        lexicon_snapshot = store.snapshot()
        target = CorrectionOfferTarget(
            offer_id=f"{self._run_id}:{self._correction_controller.next_epoch}",
            session_token=self._run_id,
            renderer_epoch=self._correction_controller.next_epoch,
            routing_generation=self._correction_controller.next_generation,
            owner_utterance_id=utterance_id,
            command_id=command_id,
            source=source,
            window_ref=window,
            element_ref=None if snapshot.focus is None else snapshot.focus.element_ref,
            visible_text=visible_text,
            intrinsic_start=intrinsic_start,
            intrinsic_end=intrinsic_end,
            record=record,
            lexicon_snapshot=lexicon_snapshot,
            configuration_generation=self.config.configuration_generation,
            # Retained evidence learns from exactly what the matcher scored;
            # without it, the opening capture supplies the surrounding text.
            scoring_context=(
                evidence.scoring_context
                if evidence is not None
                else _correction_capture_context(
                    snapshot.surrounding_text, source, visible_text,
                    intrinsic_start, intrinsic_end,
                )
            ),
            retained_evidence=evidence,
            native_counts=tuple(sorted(pointer_baseline.counts.items())),
            native_source_id=pointer_baseline.source_id,
            native_pointer_sequence=pointer_baseline.sequence,
            native_pointer_overflow=pointer_baseline.overflow,
        )
        self._correction_controller.begin(target)
        prepare_started = self._perf_counter()
        worker = self._lexicon_worker
        binding = self._lexicon_binding
        pronunciations = (
            worker.prepare_correction(
                target.intrinsic_text, token=binding,
                deadline_ms=self.config.lexicon.correction_prepare_deadline_ms,
            )
            if worker is not None and binding is not None
            else PreparedPronunciations(
                status="provider_unavailable", detail="lexicon worker unavailable"
            )
        )
        preparation_ms = max(0.0, (self._perf_counter() - prepare_started) * 1000)
        engine_started = self._perf_counter()
        replay_ms = 0.0

        def timed_replay(
            basis: RenderBasis, suppressed: frozenset[str] = frozenset(),
            added: Sequence[AddedLexiconDecision] = (), *,
            probes: tuple[RawRangeProbe, ...] = (),
        ) -> RenderReplay:
            nonlocal replay_ms
            started_at = self._perf_counter()
            try:
                return replay_render(basis, suppressed, added, probes=probes)
            finally:
                replay_ms += max(0.0, (self._perf_counter() - started_at) * 1000)

        # The warm start's shared index when it matches this snapshot and the
        # prepared identity; otherwise the engine builds one as before (M132).
        shared_index = (
            worker.correction_index(lexicon_snapshot, pronunciations.identity)
            if worker is not None and pronunciations.status == "ok"
            else None
        )
        result = build_correction_candidates(
            target.intrinsic_text,
            evidence=target.retained_evidence,
            snapshot=lexicon_snapshot,
            context=target.scoring_context,
            pronunciations=pronunciations,
            homophones=self.config.homophone_catalog,
            config=self.config.lexicon,
            common_words=self.config.common_words,
            # Without the counts every catalog pair would score alike and the
            # chooser would silently lose its frequency ranking (M132B).
            frequencies=self.config.word_frequencies,
            stopwords=self.config.stopwords.words,
            replay=timed_replay,
            index=shared_index,
            sound_alikes=self.config.sound_alikes,
            casing=self.config.casing_lexicon,
            phone_distances=self.config.phone_distances,
        )
        engine_ms = max(0.0, (self._perf_counter() - engine_started) * 1000)
        if not result.candidates:
            self._correction_controller.retire()
            notice = self._flash_no_correction_candidates(utterance_id, window)
            return self._correction_open_outcome(
                utterance_id, command_id, plan, plan_ms, started,
                "no_correction_candidates", source, notice_event=notice,
            )
        if (self._stop_requested.is_set() or self._last_dictation is not record and source == "record"
                or store.snapshot().validity_revision != lexicon_snapshot.validity_revision
                or self.config.configuration_generation != target.configuration_generation
                or (current_pointer := self._generation.source_pointer_snapshot()) is None
                or current_pointer.source_id != target.native_source_id
                or tuple(sorted(current_pointer.counts.items())) != target.native_counts
                or current_pointer.sequence != target.native_pointer_sequence):
            self._correction_controller.retire()
            return self._correction_open_outcome(
                utterance_id, command_id, plan, plan_ms, started,
                "correction_target_changed", source,
            )
        # A provider may silently rewrite a selection while phonetics are prepared.
        presentation_capture = self._context_builder.capture_for_utterance(
            f"{utterance_id}:correction-presentation"
        )
        presentation_target = self._prepare_last_dictation_target(plan, presentation_capture)
        if (isinstance(presentation_target, PhaseARefusal)
                or self._correction_identity_mismatch(
                    presentation_target, presentation_capture, target,
                ) is not None):
            self._correction_controller.retire()
            return self._correction_open_outcome(
                utterance_id, command_id, plan, plan_ms, started,
                "correction_target_changed", source,
            )
        anchor_observation = anchor_provider.observe(window)
        if anchor_observation.status != "available" or anchor_observation.anchor is None:
            self._correction_controller.retire()
            reason: LastDictationReasonCode = (
                "correction_target_changed" if anchor_observation.status == "target_changed"
                else "chooser_unavailable"
            )
            return self._correction_open_outcome(
                utterance_id, command_id, plan, plan_ms, started, reason, source,
            )
        if (anchor_observation.window_ref is not None
                and anchor_observation.window_ref != target.window_ref
                or anchor_observation.element_ref is not None
                and anchor_observation.element_ref != target.element_ref):
            self._correction_controller.retire()
            return self._correction_open_outcome(
                utterance_id, command_id, plan, plan_ms, started,
                "correction_target_changed", source,
            )
        labels, rows, column_view = _correction_chooser_rows(target.intrinsic_text, result)
        self._correction_controller.presenting()
        presentation_started = self._perf_counter()
        ack = renderer.show(CorrectionChooserSnapshot(
            target.renderer_epoch, anchor_observation.anchor, rows, column_view=column_view,
        ))
        presentation_ms = max(0.0, (self._perf_counter() - presentation_started) * 1000)
        if (ack.status != "shown" or ack.rendered_epoch != target.renderer_epoch
                or ack.window_handle is None or ack.popup_rect is None):
            self._correction_controller.retire()
            renderer.hide()
            return self._correction_open_outcome(
                utterance_id, command_id, plan, plan_ms, started,
                "chooser_unavailable", source,
            )
        presented_pointer = self._generation.source_pointer_snapshot()
        if (presented_pointer is None
                or presented_pointer.source_id != target.native_source_id
                or presented_pointer.sequence != target.native_pointer_sequence
                or tuple(sorted(presented_pointer.counts.items())) != target.native_counts):
            self._correction_controller.retire()
            renderer.hide()
            return self._correction_open_outcome(
                utterance_id, command_id, plan, plan_ms, started,
                "correction_target_changed", source,
            )
        shown_at = max(self._monotonic(), ack.completed_at_monotonic)
        offer = CorrectionOffer(
            target, result, labels, shown_at,
            ack.window_handle,
            ack.popup_rect,
            pronunciations=pronunciations,
        )
        self._correction_controller.shown(offer, shown_at + self.config.lexicon.chooser.timeout_s)
        # Only a displayed offer can teach; the first finalizer takes it.
        self._correction_learning_pending = offer
        self._correction_learning_basis = store.counting_basis
        self._correction_pointer_cursor = target.native_pointer_sequence
        self._correction_seen_mouse_buttons = 0
        self._correction_seen_wheels = 0
        self._correction_presses.clear()
        self._correction_last_click = None
        self._correction_wheels.clear()
        self._correction_pending_choices.clear()
        self._correction_pending_observations.clear()
        offered = CorrectionOffered(
            offer_id=target.offer_id,
            owner_utterance_id=utterance_id,
            target_source=source,
            visible_text=visible_text,
            intrinsic_text=target.intrinsic_text,
            renderer_epoch=target.renderer_epoch,
            routing_generation=target.routing_generation,
            labels=labels,
            candidates=result.candidates,
            exclusions=result.exclusions,
            pronunciation_status=pronunciations.status,
            pronunciation_detail=pronunciations.detail,
            anchor_source=anchor_observation.anchor.source,
            anchor_attempts=tuple(attempt.source for attempt in anchor_observation.attempts),
            replay_count=result.replay_count,
            preparation_ms=preparation_ms,
            engine_ms=engine_ms,
            presentation_ms=presentation_ms,
            configuration_generation=target.configuration_generation,
            replay_ms=replay_ms,
            view=result.view,
            columns=result.columns,
        )
        return self._correction_open_outcome(
            utterance_id, command_id, plan, plan_ms, started,
            None, source, offered_event=offered,
        )

    def _flash_no_correction_candidates(
        self, utterance_id: str, window: WindowRef | None,
    ) -> CorrectionNotice:
        """Briefly tell the user why no chooser appeared; best effort, never an outcome."""
        duration_s = self.config.lexicon.chooser.no_candidates_notice_s
        notice = CorrectionNotice(
            utterance_id, "disabled" if duration_s <= 0 else "no_window",
            NO_CORRECTION_CANDIDATES_NOTICE, duration_s,
        )
        if duration_s <= 0 or window is None:
            return notice
        try:
            observation = self._caret_anchor_provider.observe(window)
            notice = replace(
                notice, status="anchor_unavailable", anchor_status=observation.status,
                anchor_ms=observation.elapsed_ms,
                anchor_attempts=tuple(
                    f"{attempt.source}:{attempt.status}:{attempt.reason}"
                    for attempt in observation.attempts
                ),
            )
            if observation.status != "available" or observation.anchor is None:
                return notice
            notice = replace(notice, anchor_source=observation.anchor.source)
            presentation_started = self._perf_counter()
            ack = self._correction_chooser_renderer.show_notice(
                observation.anchor, notice.text, duration_s,
            )
            presentation_ms = max(0.0, (self._perf_counter() - presentation_started) * 1000)
        except Exception as exc:
            # The notice is informational; its failure must not change the refusal.
            detail = f"{_exception_details(exc)}: {exc}"
            self._worker_errors.append(f"correction notice: {detail}")
            return replace(notice, status="error", detail=detail)
        if ack.status not in {"shown", "unavailable"}:
            self._worker_errors.append(f"correction notice: {ack.status}: {ack.detail}")
        return replace(
            notice, status=ack.status, detail=ack.detail, popup_rect=ack.popup_rect,
            placement=ack.placement or "", presentation_ms=presentation_ms,
        )

    def _dismiss_correction(
        self,
        resolution: Literal["cancelled", "timed_out", "invalidated", "refused"],
        *, reason: str = "", input: Literal["voice", "click"] | None = None,
        choice_utterance_id: str | None = None,
        mismatch_field: str | None = None,
        correlation: str = "",
        learn: bool = True,
    ) -> None:
        """Retire the route before hiding so late callbacks cannot reactivate it."""
        if not learn:
            # Released before anything else can finalize it: nothing is taught (C127).
            self._correction_learning_pending = None
        offer = self._correction_controller.retire()
        self._correction_presses.clear()
        self._correction_pending_choices.clear()
        self._correction_pending_observations.clear()
        self._correction_chooser_renderer.hide()
        if offer is not None:
            self._emit(CorrectionResolved(
                offer.target.offer_id, offer.target.owner_utterance_id,
                resolution, input, choice_utterance_id,
                reason=reason, mismatch_field=mismatch_field, correlation=correlation,
            ))
            # A dismissal learns right after its resolution; a refusal of a
            # chosen row is a dismissal too, never approval.
            learned = self._finalize_correction_learning(
                offer, resolution=resolution,
                reason=reason if mismatch_field is None else f"{reason}:{mismatch_field}",
            )
            if learned is not None:
                self._emit(learned)

    def _execute_correction_choice(
        self, choice: CorrectionChoice, *, execution_id: str,
        recognized_text: str,
    ) -> _PlanExecution:
        """Reacquire one offered target through the normal readback and edit path."""
        try:
            capture = self._context_builder.capture_for_utterance(
                f"{execution_id}:correction-execution"
            )
            plan = ActionPlan(
                plan_id=f"{execution_id}:correction:{choice.offer.target.offer_id}",
                ops=(),
                source_utterance_id=execution_id,
                risk="medium",
                preconditions=ActionPreconditions(
                    expected_active_window=choice.offer.target.window_ref,
                ),
                last_dictation_verb="correction",
            )
            execution = self._execute_select_last_dictation(
                execution_id, recognized_text, choice.offer.target.command_id,
                plan, 0.0, capture, correction_choice=choice,
            )
        except Exception:
            # A failed capture must retire the already consumed one-shot choice.
            self._dismiss_correction(
                "refused", reason="execution_error", input=choice.origin,
                choice_utterance_id=choice.choice_utterance_id,
            )
            # After binding the route is already retired, so no resolution was
            # emitted above; the offer still finalizes, as a dismissal.
            learned = self._finalize_correction_learning(
                choice.offer, resolution="refused", chosen_indices=choice.indices,
                reason="execution_error", execution_id=execution_id,
            )
            if learned is not None:
                self._emit(learned)
            raise
        return self._with_correction_learning(choice, execution, execution_id)

    def _with_correction_learning(
        self, choice: CorrectionChoice, execution: _PlanExecution, execution_id: str,
    ) -> _PlanExecution:
        """Learn from a bound choice once its terminal result is known.

        The event is appended after `PlanExecuted`, so it prints after
        `executed` on both paths: voice terminal events are flushed later by the
        outer commit, while a click emits `execution.events` itself.
        """
        resolved = next(
            (value for value in execution.events
             if isinstance(value, PreviousDictationCommandResolved)),
            None,
        )
        receipt = execution.state_commit_receipt
        # Every gate must hold: a possible partial effect is not approval.
        success = (
            execution.result.status == "success"
            and resolved is not None and resolved.resolved
            and receipt is not None and receipt.committed
        )
        reason = ""
        if not success:
            reason = (
                resolved.reason_code
                if resolved is not None and resolved.reason_code
                else "receipt_unresolved" if receipt is None
                else execution.result.details or execution.result.status
            )
        learned = self._finalize_correction_learning(
            choice.offer, resolution="chosen", chosen_indices=choice.indices,
            mutation_success=success, reason=reason, execution_id=execution_id,
        )
        if learned is None:
            return execution
        return replace(execution, events=(*execution.events, learned))

    def _finalize_correction_learning(
        self,
        offer: CorrectionOffer,
        *,
        resolution: str,
        chosen_indices: tuple[int, ...] = (),
        mutation_success: bool = False,
        reason: str = "",
        execution_id: str | None = None,
    ) -> CorrectionLearningUpdated | None:
        """Apply one displayed offer's learning at most once; later calls are no-ops."""
        if self._correction_learning_pending is not offer:
            return None
        self._correction_learning_pending = None
        basis = self._correction_learning_basis
        store = self._lexicon_store
        if store is None:
            return None
        target = offer.target
        prepared = offer.pronunciations
        evidence = target.retained_evidence
        provenance = (
            f"retained:{evidence.scoring_context.source}"
            if evidence is not None
            else f"correction_capture:{target.scoring_context.source}"
        )
        prepared_ok = prepared.status == "ok"
        resolved = ResolvedOffer(
            offer_id=target.offer_id,
            owner_utterance_id=target.owner_utterance_id,
            rows=tuple(
                OfferRow(candidate.kind, candidate.final_span, candidate.learning)
                for candidate in offer.result.candidates
            ),
            resolution=resolution,
            chosen_indices=chosen_indices,
            mutation_success=mutation_success,
            reason=reason,
            execution_id=execution_id,
            counting_basis=basis,
            prepared_phones=prepared.phones if prepared_ok else {},
            prepared_identity=prepared.identity if prepared_ok else "",
            context_provenance=provenance,
            text=target.intrinsic_text,
        )
        try:
            outcome = store.apply_correction(
                resolved, debug_candidates=_correction_debug_candidates(offer),
            )
        except Exception as exc:
            # Learning is diagnostics-adjacent: it must never fail the edit.
            self._worker_errors.append(
                f"correction learning: {_exception_details(exc)}: {exc}"
            )
            return None
        return CorrectionLearningUpdated(
            offer_id=target.offer_id,
            owner_utterance_id=target.owner_utterance_id,
            resolution=resolution,
            mutation_success=mutation_success,
            learning=outcome.disposition,
            execution_id=execution_id,
            chosen_indices=chosen_indices,
            reason=reason,
            deltas=outcome.deltas,
            evicted=outcome.evicted,
            not_retained=outcome.not_retained,
            over_capacity=outcome.over_capacity,
            context_provenance=provenance,
            counting_basis=store.counting_basis.describe(),
            persistence_revision=outcome.revision,
            lexicon_generation=outcome.generation,
        )

    def _applications(self) -> ApplicationCatalog:
        """The application entries in force now; each capture and utterance reads anew."""

        store = self._application_store
        return self._builtin_applications if store is None else store.snapshot().catalog

    def _application_rules(self) -> tuple[AppContextRule, ...]:
        return self._applications().rules

    def _switch_names(self) -> ApplicationPreferenceSnapshot:
        store = self._application_store
        if store is None:
            return ApplicationPreferenceSnapshot(available=False)
        return store.snapshot().switch_names

    def _save_switch_name(self, entry: ApplicationPreference) -> None:
        store = self._application_store
        if store is None:
            raise RuntimeError("no application store: switch names cannot be saved")
        store.save_switch_name(entry)

    def _detach_application_store(self) -> None:
        # The store outlives the session; a stopped one stops claiming its notices.
        if self._application_store is not None:
            self._application_store.set_change_callback(None)

    def _publish_application_preferences(self) -> None:
        self._application_publish_pending.clear()
        snapshot = self._switch_names()
        for resolver in self._resolvers.values():
            resolver.application_preferences = snapshot
            resolver.application_resolution_observer = self._observe_application_resolution
        manager = self._recognition_manager
        if isinstance(manager, ModeAwareStreamingRecognitionManager):
            manager.set_application_words(snapshot.words)

    def _observe_application_resolution(
        self, result: ApplicationResolution, snapshot: ContextSnapshot,
    ) -> None:
        # Keep full failure evidence outside bounded command-rejection strings.
        self._emit(ApplicationSwitchResolved(
            snapshot.utterance_id, result.preference.phrase, result.stage, result.count,
            result.reason, result.preference.executable, result.preference.title,
            "" if result.window is None else result.window.title,
            ordinary_fallback=result.window is None,
        ))

    def _application_naming_available(self) -> bool:
        # Naming needs the modal route, which only the multi-source manager offers.
        return isinstance(self._recognition_manager, ModeAwareStreamingRecognitionManager)

    def _begin_application_remember(self, snapshot: ContextSnapshot) -> ExecutionResult:
        # The endpoint catalog supplies the target before any overlay can alter focus.
        target = snapshot.windows.active_info()
        current = self.backend.read_foreground_stamp()
        if (target is None or current is None
                or not self.backend.compare_window_refs(target.ref, current).matches):
            self._emit(ApplicationInteractionEvent("target_unavailable"))
            return ExecutionResult("unsupported", "application_target_unavailable", total_ops=0)
        if self._grid_controller.mode != "off":
            self._publish_grid_transition(self._grid_controller.transition(
                "off", reason="grid_replaced_by_application_prompt",
            ))
        if self.show_mode != "off":
            self._process_show_change(_QueuedShowChange(
                "off", "user_input", f"application:{snapshot.utterance_id}:show-off",
            ))
        if self._correction_controller.admission() is not None:
            self._dismiss_correction("cancelled", reason="application_prompt")
        reason = self._application_controller.begin(target)
        return ExecutionResult("success" if reason == "prompted" else "unsupported",
                               f"application_{reason}", total_ops=0)

    def _application_modal_decision(
        self, event: SpeechEnd, ticket: RecognitionTicket,
        capture: CaptureOutcome, candidate: RecognitionCandidate | None,
    ) -> _CommitDecision:
        text = "" if candidate is None else candidate.text
        current = self._application_controller.admission()
        if (current == ticket.routing_generation and candidate is not None
                and not candidate.contains_unknown
                and " ".join(text.casefold().split()) in self._microphone_controls):
            self._application_controller.cancel("microphone_control")
            return self._resolve_and_execute(event, text, capture, candidate=candidate)
        if candidate is None or not text.strip():
            # Endpoint noise without text is no attempt: the prompt stays as it is.
            reason = "no_speech"
        else:
            reason = self._application_controller.consume(
                text, ticket.routing_generation, unknown=candidate.contains_unknown,
            )
        return _CommitDecision(utterance=UtteranceOutcome(
            event.utterance_id, text, "success" if reason in
            {"saved", "cancelled", "confirming"} else "unmatched",
            capture.snapshot.snapshot_id, f"application_{reason}", terminal_stage="complete",
        ))

    def _correction_modal_decision(
        self, event: SpeechEnd, ticket: RecognitionTicket,
        capture: CaptureOutcome, candidate: RecognitionCandidate | None,
    ) -> _CommitDecision:
        offer = self._correction_controller.active_offer()
        current = self._correction_controller.admission()
        deadline = self._correction_controller.deadline()
        text = "" if candidate is None else candidate.text
        route_current = (
            offer is not None and current is not None and deadline is not None
            and current[1] == ticket.routing_generation
            and self._monotonic() < deadline
            and not self._correction_presses
            and not self._correction_wheels
        )
        if offer is not None and offer.result.view == "column":
            return self._correction_column_decision(
                event, ticket, capture, candidate, offer, route_current=route_current,
            )
        resolution = resolve_correction_number(
            text if candidate is not None else None,
            labels=() if offer is None else offer.labels,
            microphone_controls=self._microphone_controls,
            contains_unknown=False if candidate is None else candidate.contains_unknown,
            route_current=route_current,
            catalog=self.config.number_catalog,
        )
        self._emit(CorrectionRecognitionResolved(
            event.utterance_id, ticket.routing_generation,
            resolution.disposition, text,
            False if candidate is None else candidate.contains_unknown,
            "" if resolution.disposition == "choice" else resolution.disposition,
        ))
        if resolution.disposition == "mic_control" and candidate is not None:
            self._dismiss_correction(
                "cancelled", reason="microphone_control", input="voice",
                choice_utterance_id=event.utterance_id,
            )
            return self._resolve_and_execute(
                event, candidate.text, capture, candidate=candidate,
            )
        if resolution.disposition == "cancel":
            self._dismiss_correction(
                "cancelled", reason="voice_cancel", input="voice",
                choice_utterance_id=event.utterance_id,
            )
        if (resolution.disposition == "choice" and offer is not None
                and resolution.choice_index is not None):
            choice = self._correction_controller.consume(
                resolution.choice_index, origin="voice",
                generation=ticket.routing_generation,
                choice_utterance_id=event.utterance_id,
            )
            if choice is not None:
                return self._correction_choice_decision(event, capture, choice, text)
        disposition = resolution.disposition
        status: UtteranceStatus = "success" if disposition == "cancel" else "unmatched"
        return _CommitDecision(utterance=UtteranceOutcome(
            event.utterance_id, text, status, capture.snapshot.snapshot_id,
            f"correction_{disposition}", terminal_stage="complete",
        ))

    def _correction_choice_decision(
        self, event: SpeechEnd, capture: CaptureOutcome, choice: CorrectionChoice, text: str,
    ) -> _CommitDecision:
        """Apply a spoken choice through the last-dictation path; its outcome is the utterance's."""
        execution = self._execute_correction_choice(
            choice, execution_id=event.utterance_id, recognized_text=text,
        )
        outcome = UtteranceOutcome(
            event.utterance_id, text, execution.result.status,
            capture.snapshot.snapshot_id, execution.result.details,
            total_ops=execution.result.total_ops or 0,
            executed_ops=execution.result.executed_ops or 0,
            effect_evidence=execution.result.effect_evidence,
            terminal_stage=(
                "complete" if execution.result.status == "success" else "commands"
            ),
        )
        return _CommitDecision(
            utterance=outcome,
            plan=execution.plan_outcome,
            terminal_events=execution.events,
            state_commit_receipt=execution.state_commit_receipt,
            state_commit_attempted=execution.state_commit_attempted,
            state_publication_suppressed=execution.state_publication_suppressed,
        )

    def _correction_column_decision(
        self, event: SpeechEnd, ticket: RecognitionTicket, capture: CaptureOutcome,
        candidate: RecognitionCandidate | None, offer: CorrectionOffer, *, route_current: bool,
    ) -> _CommitDecision:
        """A column-view utterance: labels toggle picks in place; "done" applies them as one edit."""
        text = "" if candidate is None else candidate.text
        contains_unknown = False if candidate is None else candidate.contains_unknown
        utterance = resolve_correction_utterance(
            text if candidate is not None else None,
            labels=offer.labels,
            microphone_controls=self._microphone_controls,
            contains_unknown=contains_unknown,
            route_current=route_current,
            catalog=self.config.number_catalog,
        )
        accepted = utterance.disposition in {"picks", "done"}
        self._emit(CorrectionRecognitionResolved(
            event.utterance_id, ticket.routing_generation, utterance.disposition, text,
            contains_unknown,
            # The parser's reason for a refusal (C134); otherwise, as the list, the disposition.
            utterance.reason or ("" if accepted else utterance.disposition),
        ))

        def finished(status: UtteranceStatus, details: str) -> _CommitDecision:
            return _CommitDecision(utterance=UtteranceOutcome(
                event.utterance_id, text, status, capture.snapshot.snapshot_id,
                details, terminal_stage="complete",
            ))

        if utterance.disposition == "mic_control" and candidate is not None:
            self._dismiss_correction(
                "cancelled", reason="microphone_control", input="voice",
                choice_utterance_id=event.utterance_id,
            )
            return self._resolve_and_execute(event, candidate.text, capture, candidate=candidate)
        if utterance.disposition == "cancel":
            self._dismiss_correction(
                "cancelled", reason="voice_cancel", input="voice",
                choice_utterance_id=event.utterance_id,
            )
            return finished("success", "correction_cancel")
        if not accepted:
            # Refused whole: picks, deadline and document stay as they were (C98).
            return finished("unmatched", f"correction_{utterance.disposition}")
        # Labels apply in spoken order; a picked label clears (C99, kept as written).
        picks = self._correction_controller.picks()
        for label in utterance.labels:
            toggled = self._correction_controller.toggle(offer.labels.index(label))
            if toggled is not None:
                picks = toggled
        if utterance.labels:
            self._emit(CorrectionPicksChanged(
                offer.target.offer_id, offer.target.owner_utterance_id, "voice",
                event.utterance_id, utterance.labels,
                tuple(offer.labels[index] for index in picks), offer.target.renderer_epoch,
            ))
        if not utterance.done:
            self._correction_controller.touch(
                self._monotonic() + self.config.lexicon.chooser.timeout_s,
            )
            if not self._redraw_correction_picks(offer, picks):
                return finished("unmatched", "correction_renderer_update_failed")
            # Picks alone edit nothing and open no transaction (C135).
            return finished("success", "correction_picks")
        # No redraw before "done": the popup hides as soon as the picks bind (C140).
        choice = self._correction_controller.consume_done(
            origin="voice", generation=ticket.routing_generation,
            choice_utterance_id=event.utterance_id,
        )
        if choice is None:
            # "done" with no pick closes as cancel does, also when this
            # utterance's own toggles cleared the last pick (C100).
            self._dismiss_correction(
                "cancelled", reason="done_without_pick", input="voice",
                choice_utterance_id=event.utterance_id,
            )
            return finished("success", "correction_done_without_pick")
        return self._correction_choice_decision(event, capture, choice, text)

    def _redraw_correction_picks(self, offer: CorrectionOffer, picks: tuple[int, ...]) -> bool:
        """Redraw the open column view's picks in place; a failed redraw ends the session."""
        ack = self._correction_chooser_renderer.update(
            CorrectionChooserPicks(offer.target.renderer_epoch, picks),
        )
        if ack.status != "shown":
            # The popup no longer shows these picks, and "done" must never
            # apply picks the user cannot see.
            self._dismiss_correction("invalidated", reason="renderer_update_failed")
            return False
        return True

    def _apply_column_click(self, offer: CorrectionOffer, click: CorrectionChooserChoice) -> None:
        """A correlated column-view click: toggle its alternative, or apply the picks on Done."""
        target = offer.target
        if (click.epoch != target.renderer_epoch
                or click.window_handle != offer.presentation_handle):
            self._dismiss_correction("invalidated", reason="stale_click")
            return
        if click.target == "done":
            chosen = self._correction_controller.consume_done(
                origin="click", generation=target.routing_generation,
            )
            if chosen is None:
                self._dismiss_correction("cancelled", reason="done_without_pick", input="click")
                return
            self._execute_correction_click(chosen)
            return
        if (click.choice_index >= len(offer.labels)
                or offer.labels[click.choice_index] != click.label):
            self._dismiss_correction("invalidated", reason="stale_click")
            return
        picks = self._correction_controller.toggle(click.choice_index)
        if picks is None:
            self._dismiss_correction("invalidated", reason="stale_click")
            return
        self._correction_controller.touch(
            self._monotonic() + self.config.lexicon.chooser.timeout_s,
        )
        if not self._redraw_correction_picks(offer, picks):
            return
        self._emit(CorrectionPicksChanged(
            target.offer_id, target.owner_utterance_id, "click", None, (click.label,),
            tuple(offer.labels[index] for index in picks), target.renderer_epoch,
        ))

    def _execute_correction_click(self, chosen: CorrectionChoice) -> None:
        """Apply a clicked choice now: a click has no utterance commit to carry it."""
        execution_id = f"correction-click:{self._run_id}:{chosen.offer.target.offer_id}"
        execution = self._execute_correction_choice(
            chosen, execution_id=execution_id, recognized_text="",
        )
        self._last_state_commit_receipt = execution.state_commit_receipt
        # A voice choice ends continuity in its utterance commit; a click
        # has none, so the chain would keep the pre-correction text.
        if (execution.result.executed_ops > 0
                or execution.result.effect_evidence is EffectEvidence.INDETERMINATE):
            self._end_continuity_after_effect()
        for result_event in execution.events:
            self._emit(result_event)

    def _poll_correction(self) -> None:
        """Match native input to renderer observations before admitting one click."""
        offer = self._correction_controller.active_offer()
        if offer is None:
            self._correction_chooser_renderer.drain_choices()
            return
        target = offer.target
        # Stop comes first and teaches nothing: a poll between `stop()` setting
        # the flag and the teardown must not finalize learning (C127).
        if self._stop_requested.is_set():
            self._dismiss_correction("invalidated", reason="session_stopped", learn=False)
            return
        # Expiry wins over an already queued click on the next consumer tick.
        deadline = self._correction_controller.deadline()
        if deadline is None or self._monotonic() >= deadline:
            self._dismiss_correction("timed_out", reason="chooser_timeout")
            return
        renderer_state = self._correction_chooser_renderer.diagnostics()
        if (not renderer_state.available or not renderer_state.running
                or not renderer_state.visible
                or renderer_state.current_epoch != target.renderer_epoch
                or renderer_state.window_handle != offer.presentation_handle):
            self._dismiss_correction("invalidated", reason="renderer_lost")
            return
        if (target.source == "record" and self._last_dictation is not target.record
                or self._lexicon_store is None
                or self._lexicon_store.snapshot().validity_revision
                != target.lexicon_snapshot.validity_revision
                or self.config.configuration_generation != target.configuration_generation):
            # Dismissed before any queued click is accepted; the offer keeps its
            # captured rows through learning and phone refreshes (M132).
            self._dismiss_correction("invalidated", reason="target_changed")
            return
        pointer = self._generation.source_pointer_snapshot()
        if (pointer is None or pointer.source_id != target.native_source_id
                or pointer.overflow > self._correction_pointer_cursor):
            self._dismiss_correction("invalidated", reason="pointer_evidence_lost")
            return
        baseline = dict(target.native_counts)
        current = pointer.counts
        for name, reason in (
            ("foreground", "foreground_changed"),
            ("keyboard", "keyboard_changed"),
        ):
            if current.get(name, 0) != baseline.get(name, 0):
                self._dismiss_correction("invalidated", reason=reason)
                return
        events = tuple(
            event for event in pointer.events
            if event.sequence > self._correction_pointer_cursor
        )
        self._correction_seen_mouse_buttons += sum(event.kind == 1 for event in events)
        self._correction_seen_wheels += sum(event.kind == 3 for event in events)
        # Counts cover the entire offer; the bounded event ring only covers unread events.
        if (current.get("mouse_button", 0) - baseline.get("mouse_button", 0)
                != self._correction_seen_mouse_buttons
                or current.get("mouse_wheel", 0) - baseline.get("mouse_wheel", 0)
                != self._correction_seen_wheels):
            self._dismiss_correction("invalidated", reason="pointer_count_mismatch")
            return
        self._correction_pointer_cursor = pointer.sequence
        now = self._monotonic()
        correlation_s = CHOOSER_ACKNOWLEDGEMENT_TIMEOUT_MS / 1000.0
        self._correction_pending_observations.extend(
            (observed, now + correlation_s)
            for observed in self._correction_chooser_renderer.drain_input_observations()
            if observed.epoch == target.renderer_epoch
        )
        if any(now >= deadline for _, deadline in self._correction_pending_observations):
            self._dismiss_correction("invalidated", reason="renderer_input_unmatched")
            return

        def take_observation(
            kinds: tuple[str, ...], event: NativePointerEvent,
        ) -> CorrectionChooserInputObservation | None:
            # Sequence orders native events; time and point bind one renderer message.
            for index, (observed, _) in enumerate(self._correction_pending_observations):
                if (observed.kind in kinds
                        and observed.epoch == target.renderer_epoch
                        and observed.window_handle == offer.presentation_handle
                        and observed.input_timestamp_ms == event.timestamp_ms
                        and observed.screen_point == (event.x, event.y)):
                    return self._correction_pending_observations.pop(index)[0]
            return None

        column = offer.result.view == "column"
        for event in events:
            inside = (
                offer.popup_rect.x <= event.x < offer.popup_rect.x + offer.popup_rect.width
                and offer.popup_rect.y <= event.y < offer.popup_rect.y + offer.popup_rect.height
            )
            if event.kind == 3:
                if not inside or self._correction_presses:
                    self._dismiss_correction("invalidated", reason="wheel_changed")
                    return
                self._correction_wheels.append(_CorrectionWheel(event, now + correlation_s))
                continue
            if event.kind == 1:
                # The one-shot list closes on a second press while one awaits
                # correlation; the column view queues it (C124).
                if (event.button != 1 or not inside or self._correction_wheels
                        or (self._correction_presses and not column)):
                    self._dismiss_correction("invalidated", reason="unrelated_mouse_button")
                    return
                self._correction_presses.append(_CorrectionPress(
                    event, correlation_deadline=now + correlation_s,
                ))
            elif event.kind == 2:
                # A release pairs with the oldest press still held.
                held = next((position for position, value in enumerate(self._correction_presses)
                             if value.up is None), None)
                if held is None or event.button != self._correction_presses[held].down.button:
                    self._dismiss_correction("invalidated", reason="unmatched_mouse_release")
                    return
                press = self._correction_presses[held]
                self._correction_presses[held] = _CorrectionPress(
                    press.down, event, now + correlation_s, press.down_confirmed,
                )
        retained_wheels: list[_CorrectionWheel] = []
        for wheel in self._correction_wheels:
            if take_observation(("wheel",), wheel.event) is None:
                if now >= wheel.correlation_deadline:
                    self._dismiss_correction("invalidated", reason="wheel_unclaimed")
                    return
                retained_wheels.append(wheel)
        self._correction_wheels = retained_wheels
        for position, press in enumerate(self._correction_presses):
            down_confirmed = press.down_confirmed or take_observation(("down",), press.down) is not None
            up_kind = press.up_kind
            if press.up is not None and up_kind is None:
                up_observation = take_observation(
                    ("accepted_up", "scroll_up", "cancelled", "ignored_up"), press.up,
                )
                if up_observation is not None:
                    up_kind = cast(
                        Literal["accepted_up", "cancelled", "ignored_up", "scroll_up"],
                        up_observation.kind,
                    )
            press = _CorrectionPress(
                press.down, press.up, press.correlation_deadline, down_confirmed, up_kind,
            )
            self._correction_presses[position] = press
            if (not down_confirmed and press.correlation_deadline is not None
                    and now >= press.correlation_deadline):
                self._dismiss_correction("invalidated", reason="press_unclaimed")
                return
            if up_kind == "cancelled":
                self._dismiss_correction("invalidated", reason="press_cancelled")
                return
        self._correction_pending_choices.extend(
            (choice, now + correlation_s)
            for choice in self._correction_chooser_renderer.drain_choices()
        )
        if any(now >= deadline for _, deadline in self._correction_pending_choices):
            self._dismiss_correction("invalidated", reason="click_correlation_timeout")
            return

        def matches(choice: CorrectionChooserChoice, release: NativePointerEvent) -> bool:
            return (choice.epoch == target.renderer_epoch
                    and choice.window_handle == offer.presentation_handle
                    and choice.input_timestamp_ms == release.timestamp_ms
                    and choice.screen_point == (release.x, release.y))

        # Presses resolve strictly in native order; one still awaiting its
        # release or its choice holds the later ones back.
        while self._correction_presses:
            press = self._correction_presses[0]
            release = press.up
            if release is None:
                break
            pending = [choice for choice, _ in self._correction_pending_choices]
            matching = [choice for choice in pending if matches(choice, release)]
            # A scroll strip, or a column-view click on its text or dragged off
            # its target, changes no pick and keeps the chooser open (C139).
            if press.up_kind in {"scroll_up", "ignored_up"}:
                if matching or (pending and not column):
                    self._dismiss_correction("invalidated", reason="scroll_choice_conflict")
                    return
                self._correction_presses.pop(0)
                continue
            if len(matching) > 1 or (not column and len(pending) != len(matching)):
                self._dismiss_correction("invalidated", reason="click_correlation_mismatch")
                return
            if matching and press.down_confirmed and press.up_kind == "accepted_up":
                self._correction_presses.pop(0)
                self._correction_pending_choices = [
                    value for value in self._correction_pending_choices if value[0] is not matching[0]
                ]
                if column:
                    self._accept_column_click(offer, matching[0])
                    if self._correction_controller.active_offer() is not offer:
                        return
                    continue
                self._correction_pending_choices.clear()
                chosen = self._correction_controller.consume_click(matching[0])
                if chosen is None:
                    self._dismiss_correction("invalidated", reason="stale_click")
                    return
                self._execute_correction_click(chosen)
                return
            if (press.correlation_deadline is not None
                    and now >= press.correlation_deadline):
                self._dismiss_correction("invalidated", reason="click_release_unclaimed")
                return
            break
        # Renderer delivery can precede the global hook callback by one tick.

    def _accept_column_click(self, offer: CorrectionOffer, click: CorrectionChooserChoice) -> None:
        """One correlated column-view click; the second click of a double-click is dropped."""
        if click.target == "row":
            last = self._correction_last_click
            # Input times are 32-bit tick counts, so the gap is taken modulo 2^32.
            if (last is not None and last[0] == click.choice_index
                    and (click.input_timestamp_ms - last[1]) & 0xFFFFFFFF <= CHOOSER_DOUBLE_CLICK_MS):
                # A double-click is one pick, not a pick then a clear (C111, C129).
                # The chooser's window class has no CS_DBLCLKS, so the second
                # click arrives as an ordinary press and is dropped here.
                self._correction_double_clicks_dropped += 1
                return
            self._correction_last_click = (click.choice_index, click.input_timestamp_ms)
        self._apply_column_click(offer, click)

    def _correction_open_outcome(
        self, utterance_id: str, command_id: str, plan: ActionPlan,
        plan_ms: float, started: float, reason: LastDictationReasonCode | None,
        source: Literal["record", "selection", "unresolved"],
        stage: PhaseAGuardStage = "resolve",
        *, offered_event: CorrectionOffered | None = None,
        notice_event: CorrectionNotice | None = None,
    ) -> _PlanExecution:
        status: ExecutionStatus = "success" if reason is None else "precondition_failed"
        detail = "correction chooser shown" if reason is None else reason
        result = ExecutionResult(status, detail, executed_ops=0, total_ops=0,
                                 effect_evidence=EffectEvidence.NOT_APPLICABLE)
        plan_outcome = PlanOutcome(
            plan.plan_id, command_id, status, 0, 0, detail,
            EffectEvidence.NOT_APPLICABLE,
        )
        events: tuple[RuntimeEvent, ...] = ()
        if reason is not None and not (reason == "chooser_unavailable" and source == "unresolved"):
            events = (PreviousDictationCommandResolved(
                utterance_id, plan.plan_id, "correct", source, stage,
                reason, LAST_DICTATION_REASON_CLASSIFICATIONS[reason], False,
            ),)
        if notice_event is not None:
            events = (*events, notice_event)
        if offered_event is not None:
            events = (*events, offered_event)
        events = (*events, PlanExecuted(
            utterance_id, command_id, status, "correct_last_dictation",
            plan_ms, max(0.0, (self._perf_counter() - started) * 1000), detail,
            0, 0, EffectEvidence.NOT_APPLICABLE,
        ))
        return _PlanExecution(result, plan_outcome, None, None, events)

    def _execute_select_last_dictation(
        self,
        utterance_id: str,
        recognized_text: str,
        command_id: str,
        plan: ActionPlan,
        plan_ms: float,
        capture: CaptureOutcome,
        *,
        prepared: _PreparedExactAdmission | None = None,
        correction_choice: CorrectionChoice | None = None,
    ) -> _PlanExecution:
        execute_started = self._perf_counter()
        snapshot = capture.snapshot
        selection = snapshot.selection
        initial = (
            prepared.last_dictation_target
            if prepared is not None and prepared.last_dictation_target is not None
            else self._prepare_last_dictation_target(plan, capture)
        )
        if plan.last_dictation_verb == "correct":
            return self._execute_correct_last_dictation_open(
                utterance_id, command_id, plan, plan_ms, capture, initial,
            )
        if correction_choice is not None:
            mismatch = self._correction_identity_mismatch(
                initial, capture, correction_choice.offer.target,
            )
            if mismatch is not None:
                self._dismiss_correction(
                    "refused", reason="correction_target_changed",
                    input=correction_choice.origin,
                    choice_utterance_id=correction_choice.choice_utterance_id,
                    mismatch_field=mismatch,
                )
                initial = PhaseARefusal(
                    "correction_target_changed", "scope",
                    correction_choice.offer.target.source,
                )
        record = initial.record if isinstance(initial, RecordSelectionRequest) else self._last_dictation
        effect_evidence = EffectEvidence.NOT_APPLICABLE
        platform_ops_total = 0
        platform_ops_executed = 0
        target: VerifiedTarget | None = None
        refusal: PhaseARefusal | None = None
        diagnostic_readback_texts: list[str | None] = []

        if isinstance(initial, VerifiedTarget):
            target = initial
            diagnostic_readback_texts.append(initial.text)
        elif isinstance(initial, PhaseARefusal):
            refusal = initial
            if (
                initial.target_source == "selection"
                and selection is not None
                and selection.is_collapsed is False
            ):
                diagnostic_readback_texts.append(selection.text)
        else:
            assert isinstance(initial, RecordSelectionRequest)
            try:
                requirements = (
                    prepared.last_dictation_requirements
                    if prepared is not None and prepared.last_dictation_requirements is not None
                    else self._execution_observation_service.prepare(
                        frozenset({"windows", "focus", "selection"})
                    )
                )
            except (ObservationRequirementsError, TypeError, ValueError):
                refusal = PhaseARefusal(
                    "verification_unavailable",
                    "readability",
                    "record",
                )
            if (
                refusal is None
                and not self._backend_info.capabilities.can_send_keys
            ):
                refusal = PhaseARefusal(
                    "selection_failed",
                    "select",
                    "record",
                )
            if refusal is None:
                selection_plan = self._last_dictation_selection_plan(
                    plan,
                    initial.record,
                )
                selection_result = self._execute_backend_plan(selection_plan)
                (
                    selection_total,
                    selection_executed,
                ) = _normalized_execution_counts(selection_result, 1)
                platform_ops_total += selection_total
                platform_ops_executed += selection_executed
                effect_evidence = selection_result.effect_evidence
                if selection_result.status != "success":
                    if selection_executed:
                        restore = self._restore_last_dictation_caret(
                            plan,
                            initial.record,
                        )
                        restore_total, restore_executed = (
                            _normalized_execution_counts(restore, 1)
                        )
                        platform_ops_total += restore_total
                        platform_ops_executed += restore_executed
                    refusal = PhaseARefusal(
                        "selection_failed",
                        "select",
                        "record",
                    )
                else:
                    readback_deadline = (
                        self._monotonic()
                        + self.config.actions.semantic_timeout_ms / 1000.0
                    )
                    readback_attempt_limit = max(
                        2,
                        (
                            self.config.actions.semantic_timeout_ms
                            + _LAST_DICTATION_READBACK_RECHECK_MILLISECONDS
                            - 1
                        )
                        // _LAST_DICTATION_READBACK_RECHECK_MILLISECONDS
                        + 1,
                    )
                    (
                        readback,
                        diagnostic_readback_text,
                    ) = self._capture_last_dictation_readback(
                        utterance_id=utterance_id,
                        plan=plan,
                        parent_context_id=snapshot.snapshot_id,
                        requirements=requirements,
                        record=initial.record,
                    )
                    diagnostic_readback_texts.append(
                        diagnostic_readback_text
                    )
                    while (
                        isinstance(readback, PhaseARefusal)
                        and readback.reason_code
                        in {"selection_failed", "selection_mismatch"}
                        and len(diagnostic_readback_texts)
                        < readback_attempt_limit
                    ):
                        # SendInput completion means that the input records
                        # reached the system queue, not that the target and its
                        # UIA provider have both observed every key already. A
                        # proper partial backward selection is an exact suffix
                        # of the record, so keep polling while that suffix is
                        # growing. A non-suffix mismatch receives one delayed
                        # confirmation and then refuses without waiting out the
                        # whole semantic timeout.
                        if (
                            len(diagnostic_readback_texts) > 1
                            and not _readback_may_still_be_processing(
                                initial.record.visible_text,
                                diagnostic_readback_text,
                            )
                        ):
                            break
                        remaining = (
                            readback_deadline - self._monotonic()
                        )
                        if remaining <= 0:
                            break
                        wait_seconds = min(
                            _LAST_DICTATION_READBACK_RECHECK_SECONDS,
                            remaining,
                        )
                        if self._stop_requested.wait(wait_seconds):
                            break
                        (
                            readback,
                            diagnostic_readback_text,
                        ) = self._capture_last_dictation_readback(
                            utterance_id=utterance_id,
                            plan=plan,
                            parent_context_id=snapshot.snapshot_id,
                            requirements=requirements,
                            record=initial.record,
                        )
                        diagnostic_readback_texts.append(
                            diagnostic_readback_text
                        )
                    if isinstance(readback, PhaseARefusal):
                        refusal = (
                            PhaseARefusal("correction_target_changed", "readback", "record")
                            if correction_choice is not None
                            and readback.reason_code == "selection_mismatch"
                            else readback
                        )
                    else:
                        target = readback
                    if refusal is not None:
                        restore = self._restore_last_dictation_caret(
                            plan,
                            initial.record,
                        )
                        restore_total, restore_executed = (
                            _normalized_execution_counts(restore, 1)
                        )
                        platform_ops_total += restore_total
                        platform_ops_executed += restore_executed

        if target is not None and correction_choice is not None:
            transformed_choice, mismatch = bind_correction_choices(
                target, correction_choice.offer.target, correction_choice.candidates,
            )
            if mismatch is not None or transformed_choice is None:
                refusal = PhaseARefusal(
                    "correction_target_changed", "readback", target.source,
                )
                target = None
                if record is not None and correction_choice.offer.target.source == "record":
                    restore = self._restore_last_dictation_caret(plan, record)
                    restore_total, restore_executed = _normalized_execution_counts(restore, 1)
                    platform_ops_total += restore_total
                    platform_ops_executed += restore_executed
                    effect_evidence = _merge_effect_evidence(
                        effect_evidence, restore.effect_evidence,
                    )
                self._dismiss_correction(
                    "refused", reason="correction_target_changed",
                    input=correction_choice.origin,
                    choice_utterance_id=correction_choice.choice_utterance_id,
                    mismatch_field=mismatch,
                )
            else:
                # Only this verified, offered choice may bind a correction payload.
                plan = replace(
                    plan, correction_replacement=transformed_choice.intrinsic_text,
                )
                self._correction_controller.retire()
                self._correction_chooser_renderer.hide()
                self._emit(CorrectionResolved(
                    correction_choice.offer.target.offer_id,
                    correction_choice.offer.target.owner_utterance_id,
                    "chosen", correction_choice.origin,
                    correction_choice.choice_utterance_id, utterance_id,
                    correction_choice.indices, correction_choice.labels,
                    correlation=(
                        "native_down_up_renderer_ack"
                        if correction_choice.origin == "click" else ""
                    ),
                ))

        if target is not None:
            verb = plan.last_dictation_verb
            assert verb is not None
            if verb != "select":
                return self._execute_last_dictation_mutation(
                    utterance_id=utterance_id,
                    recognized_text=recognized_text,
                    command_id=command_id,
                    plan=plan,
                    plan_ms=plan_ms,
                    snapshot=snapshot,
                    target=target,
                    record=record,
                    platform_ops_total=platform_ops_total,
                    platform_ops_executed=platform_ops_executed,
                    effect_evidence=effect_evidence,
                    diagnostic_readback_texts=tuple(
                        diagnostic_readback_texts
                    ),
                    execute_started=execute_started,
                    correction_choice=correction_choice,
                )
            status: ExecutionStatus = "success"
            details = f"verified {target.source} target"
            diagnostic_expected_text = (
                record.visible_text
                if target.source == "record" and record is not None
                else None
            )
            resolved_event = PreviousDictationCommandResolved(
                utterance_id=utterance_id,
                program_id=plan.plan_id,
                verb="select",
                target_source=target.source,
                stage="verified",
                reason_code=None,
                reason_classification=None,
                resolved=True,
                diagnostic_expected_text=diagnostic_expected_text,
                diagnostic_readback_texts=tuple(
                    diagnostic_readback_texts
                ),
            )
        else:
            assert refusal is not None
            if correction_choice is not None:
                self._dismiss_correction(
                    "refused", reason=refusal.reason_code,
                    input=correction_choice.origin,
                    choice_utterance_id=correction_choice.choice_utterance_id,
                    mismatch_field=(
                        "visible_text" if refusal.reason_code == "correction_target_changed"
                        and refusal.stage == "readback" else None
                    ),
                )
            status = "precondition_failed"
            details = refusal.reason_code
            refusal_verb = cast(LastDictationVerb, plan.last_dictation_verb)
            diagnostic_expected_text = (
                record.visible_text
                if refusal.target_source == "record" and record is not None
                else None
            )
            before_edge, before_tail = before_tail_diagnostics(
                snapshot.surrounding_text
            )
            resolved_event = PreviousDictationCommandResolved(
                utterance_id=utterance_id,
                program_id=plan.plan_id,
                verb=refusal_verb,
                target_source=refusal.target_source,
                stage=refusal.stage,
                reason_code=refusal.reason_code,
                reason_classification=refusal.classification,
                resolved=False,
                diagnostic_expected_text=diagnostic_expected_text,
                diagnostic_readback_texts=tuple(
                    diagnostic_readback_texts
                ),
                diagnostic_before_edge=before_edge,
                diagnostic_before_tail=before_tail,
            )
        result = ExecutionResult(
            status,
            details,
            executed_ops=platform_ops_executed,
            total_ops=platform_ops_total,
            effect_evidence=effect_evidence,
        )
        execute_ms = max(
            0.0,
            (self._perf_counter() - execute_started) * 1000,
        )
        plan_outcome = PlanOutcome(
            plan_id=plan.plan_id,
            command_id=command_id,
            status=result.status,
            platform_ops_total=platform_ops_total,
            platform_ops_executed=platform_ops_executed,
            details=result.details,
            effect_evidence=result.effect_evidence,
        )
        executed_event = PlanExecuted(
            utterance_id=utterance_id,
            command_id=command_id,
            status=result.status,
            ops_summary=(
                "select_last_dictation"
                if plan.last_dictation_verb == "select"
                else "delete_last_dictation"
                if plan.last_dictation_verb == "delete"
                else f"transform_last_dictation({plan.last_dictation_verb})"
            ),
            plan_ms=plan_ms,
            execute_ms=execute_ms,
            details=result.details,
            platform_ops_total=platform_ops_total,
            platform_ops_executed=platform_ops_executed,
            effect_evidence=result.effect_evidence,
        )
        return _PlanExecution(
            result=result,
            plan_outcome=plan_outcome,
            mic_state=None,
            show_mode=None,
            events=(resolved_event, executed_event),
            state_publication_suppressed=True,
        )

    def _execute_last_dictation_mutation(
        self,
        *,
        utterance_id: str,
        recognized_text: str,
        command_id: str,
        plan: ActionPlan,
        plan_ms: float,
        snapshot: ContextSnapshot,
        target: VerifiedTarget,
        record: LastDictationRecord | None,
        platform_ops_total: int,
        platform_ops_executed: int,
        effect_evidence: EffectEvidence,
        diagnostic_readback_texts: tuple[str | None, ...],
        execute_started: float,
        correction_choice: CorrectionChoice | None = None,
    ) -> _PlanExecution:
        verb = cast(LastDictationVerb, plan.last_dictation_verb)
        transformed: TransformedTarget | None = None
        if verb != "delete":
            transformed_result = evaluate_phase_b_transform(
                target,
                cast(LastDictationTransform | Literal["correction"], verb),
                replacement=plan.correction_replacement,
            )
            if isinstance(transformed_result, PhaseBRefusal):
                if target.source == "record" and record is not None:
                    restore = self._restore_last_dictation_caret(plan, record)
                    restore_total, restore_executed = (
                        _normalized_execution_counts(restore, 1)
                    )
                    platform_ops_total += restore_total
                    platform_ops_executed += restore_executed
                    effect_evidence = _merge_effect_evidence(
                        effect_evidence,
                        restore.effect_evidence,
                    )
                return self._finish_last_dictation_mutation(
                    utterance_id=utterance_id,
                    command_id=command_id,
                    plan=plan,
                    plan_ms=plan_ms,
                    record=record,
                    target_source=target.source,
                    status="success",
                    details=transformed_result.reason_code,
                    stage=transformed_result.stage,
                    reason_code=transformed_result.reason_code,
                    resolved=False,
                    platform_ops_total=platform_ops_total,
                    platform_ops_executed=platform_ops_executed,
                    effect_evidence=effect_evidence,
                    diagnostic_readback_texts=diagnostic_readback_texts,
                    execute_started=execute_started,
                    state_publication_suppressed=True,
                )
            transformed = transformed_result

        update = self._prepare_last_dictation_mutation_update(
            utterance_id=utterance_id,
            plan=plan,
            snapshot=snapshot,
            target=target,
            transformed=transformed,
            deleting=verb == "delete",
        )
        success_details = (
            f"deleted {target.source} target"
            if verb == "delete"
            else f"applied {verb} to {target.source} target"
        )
        planned_total = platform_ops_total + 1
        planned_executed = platform_ops_executed + 1
        planned_evidence = _merge_effect_evidence(
            effect_evidence,
            EffectEvidence.INPUT_DELIVERED,
        )
        transaction = UtteranceStateTransaction(
            state_transaction_id=self._state_transaction_id(utterance_id),
            utterance_id=utterance_id,
            program_identity=None,
            configuration_generation=None,
            receipt_role=(
                "isolated_simulation"
                if self._backend_info.effect_mode == "simulated"
                else "failure_bookkeeping"
            ),
        )
        expected_plan = PlanOutcome(
            plan_id=plan.plan_id,
            command_id=command_id,
            status="success",
            platform_ops_total=planned_total,
            platform_ops_executed=planned_executed,
            details=success_details,
            effect_evidence=planned_evidence,
        )
        prepared = self._state_store.prepare_utterance_result(
            transaction=transaction,
            prior_utterance=(
                self._state_store.snapshot().voice_muffin.prior_utterance
                if correction_choice is not None and correction_choice.origin == "click"
                else _durable_utterance_outcome(
                UtteranceOutcome(
                    utterance_id=utterance_id,
                    text=recognized_text,
                    status="success",
                    snapshot_id=snapshot.snapshot_id,
                    details=success_details,
                    total_ops=planned_total,
                    executed_ops=planned_executed,
                    effect_evidence=planned_evidence,
                    terminal_stage="complete",
                )
            )),
            prior_command=(
                self._state_store.snapshot().voice_muffin.prior_command
                if correction_choice is not None and correction_choice.origin == "click"
                else _durable_command_history(
                CommandOutcome(
                    command_id=command_id,
                    status="success",
                    details=success_details,
                    total_ops=planned_total,
                    executed_ops=planned_executed,
                    effect_evidence=planned_evidence,
                )
            )),
            plan_outcome=_durable_plan_history(expected_plan),
            last_dictation_update=update.summary_update,
        )
        if isinstance(prepared, StatePrepareRejected):
            if target.source == "record" and record is not None:
                restore = self._restore_last_dictation_caret(plan, record)
                restore_total, restore_executed = (
                    _normalized_execution_counts(restore, 1)
                )
                platform_ops_total += restore_total
                platform_ops_executed += restore_executed
                effect_evidence = _merge_effect_evidence(
                    effect_evidence,
                    restore.effect_evidence,
                )
            return self._finish_last_dictation_mutation(
                utterance_id=utterance_id,
                command_id=command_id,
                plan=plan,
                plan_ms=plan_ms,
                record=record,
                target_source=target.source,
                status="internal_error",
                details=(
                    "state preparation failed before effect: "
                    f"{prepared.receipt.diagnostic_code}"
                ),
                stage="verified",
                reason_code=None,
                resolved=True,
                platform_ops_total=platform_ops_total,
                platform_ops_executed=platform_ops_executed,
                effect_evidence=effect_evidence,
                diagnostic_readback_texts=diagnostic_readback_texts,
                execute_started=execute_started,
                state_commit_receipt=prepared.receipt,
                state_commit_attempted=True,
                state_publication_suppressed=True,
            )
        assert isinstance(prepared, PreparedStateCommit)

        try:
            mutation_result = (
                self.backend.delete_selection()
                if verb == "delete"
                else self.backend.replace_selection_text(
                    cast(TransformedTarget, transformed).text
                )
            )
        except Exception as exc:
            mutation_result = ExecutionResult(
                "internal_error",
                _exception_details(exc),
                executed_ops=1,
                total_ops=1,
                effect_evidence=EffectEvidence.INDETERMINATE,
            )
        mutation_total, mutation_executed = _normalized_execution_counts(
            mutation_result,
            1,
        )
        platform_ops_total += mutation_total
        platform_ops_executed += mutation_executed
        effect_evidence = _merge_effect_evidence(
            effect_evidence,
            mutation_result.effect_evidence,
        )

        if mutation_result.status != "success":
            self._discard_prepared_state(prepared)
            self._last_dictation = None
            self._last_dictation_lexicon = None
            if target.source == "record" and record is not None:
                restore = self._restore_last_dictation_caret(plan, record)
                restore_total, restore_executed = (
                    _normalized_execution_counts(restore, 1)
                )
                platform_ops_total += restore_total
                platform_ops_executed += restore_executed
                effect_evidence = _merge_effect_evidence(
                    effect_evidence,
                    restore.effect_evidence,
                )
            record_event = self._last_dictation_mutation_event(
                utterance_id,
                plan,
                _LastDictationMutationUpdate(
                    None,
                    "cleared_post_effect_failure",
                ),
            )
            return self._finish_last_dictation_mutation(
                utterance_id=utterance_id,
                command_id=command_id,
                plan=plan,
                plan_ms=plan_ms,
                record=record,
                target_source=target.source,
                status="error",
                details=f"effect_failed: {mutation_result.details}",
                stage="effect",
                reason_code="effect_failed",
                resolved=False,
                platform_ops_total=platform_ops_total,
                platform_ops_executed=platform_ops_executed,
                effect_evidence=effect_evidence,
                diagnostic_readback_texts=diagnostic_readback_texts,
                execute_started=execute_started,
                record_event=record_event,
            )

        receipt = self._commit_prepared_with_receipt_resolution(prepared)
        if receipt is None or not receipt.committed:
            if receipt is None:
                self._discard_prepared_state(prepared)
            self._last_dictation = None
            self._last_dictation_lexicon = None
            record_event = self._last_dictation_mutation_event(
                utterance_id,
                plan,
                _LastDictationMutationUpdate(
                    None,
                    "cleared_post_effect_failure",
                ),
            )
            publication_details = (
                "receipt_unresolved"
                if receipt is None
                else receipt.diagnostic_code or receipt.disposition
            )
            return self._finish_last_dictation_mutation(
                utterance_id=utterance_id,
                command_id=command_id,
                plan=plan,
                plan_ms=plan_ms,
                record=record,
                target_source=target.source,
                status="error",
                details=(
                    "state_publication_failed: "
                    f"{publication_details}"
                ),
                stage="publish",
                reason_code="state_publication_failed",
                resolved=False,
                platform_ops_total=platform_ops_total,
                platform_ops_executed=platform_ops_executed,
                effect_evidence=effect_evidence,
                diagnostic_readback_texts=diagnostic_readback_texts,
                execute_started=execute_started,
                record_event=record_event,
                state_commit_receipt=receipt,
                state_commit_attempted=True,
                state_publication_suppressed=True,
            )

        self._last_dictation = update.record
        # The transform rewrote the text, so the evidence's spans no longer
        # hold; `correct that` falls back to text-only candidates.
        self._last_dictation_lexicon = None
        record_event = self._last_dictation_mutation_event(
            utterance_id,
            plan,
            update,
        )
        return self._finish_last_dictation_mutation(
            utterance_id=utterance_id,
            command_id=command_id,
            plan=plan,
            plan_ms=plan_ms,
            record=record,
            target_source=target.source,
            status="success",
            details=success_details,
            stage="publish",
            reason_code=None,
            resolved=True,
            platform_ops_total=platform_ops_total,
            platform_ops_executed=platform_ops_executed,
            effect_evidence=effect_evidence,
            diagnostic_readback_texts=diagnostic_readback_texts,
            execute_started=execute_started,
            record_event=record_event,
            state_commit_receipt=receipt,
            state_commit_attempted=True,
            state_publication_suppressed=True,
        )

    def _prepare_last_dictation_mutation_update(
        self,
        *,
        utterance_id: str,
        plan: ActionPlan,
        snapshot: ContextSnapshot,
        target: VerifiedTarget,
        transformed: TransformedTarget | None,
        deleting: bool,
    ) -> _LastDictationMutationUpdate:
        if deleting:
            return _LastDictationMutationUpdate(
                None,
                "cleared_after_delete",
            )
        assert transformed is not None
        retained = transcript_for_debug(
            transformed.text,
            self.config.debug.sensitive_policy,
            snapshot,
        )
        if retained != transformed.text:
            return _LastDictationMutationUpdate(
                None,
                "suppressed_privacy",
            )
        active_window = snapshot.windows.active_window
        if active_window is None:
            raise RuntimeError(
                "verified last-dictation mutation has no active window"
            )
        execution_mode = self._backend_info.effect_mode
        if execution_mode not in {"live", "simulated"}:
            raise RuntimeError(
                "last-dictation mutation requires an effect-capable backend"
            )
        previous = self._last_dictation
        if target.source == "record":
            disposition: LastDictationDisposition = (
                "replaced_from_record_transform"
            )
        elif previous is None:
            disposition = "created_from_selection_transform"
        else:
            disposition = "replaced_from_selection_transform"
        focus = snapshot.focus
        return _LastDictationMutationUpdate(
            LastDictationRecord(
                visible_text=transformed.text,
                intrinsic_start=transformed.intrinsic_start,
                intrinsic_end=transformed.intrinsic_end,
                visible_utf16_units=utf16_units(transformed.text),
                window_ref=active_window,
                element_ref=(
                    None if focus is None else focus.element_ref
                ),
                execution_mode=cast(ExecutionMode, execution_mode),
                source_utterance_id=utterance_id,
                source_program_id=plan.plan_id,
                created_at=self._monotonic(),
            ),
            disposition,
        )

    def _last_dictation_mutation_event(
        self,
        utterance_id: str,
        plan: ActionPlan,
        update: _LastDictationMutationUpdate,
    ) -> LastDictationRecorded:
        execution_mode = self._backend_info.effect_mode
        if execution_mode not in {"live", "simulated"}:
            execution_mode = "live"
        return LastDictationRecorded(
            utterance_id=utterance_id,
            source_program_id=plan.plan_id,
            disposition=update.disposition,
            record_present_after=update.record is not None,
            execution_mode=cast(ExecutionMode, execution_mode),
            diagnostic_visible_text=(
                None
                if update.record is None
                else update.record.visible_text
            ),
            diagnostic_intrinsic_text=(
                None
                if update.record is None
                else update.record.intrinsic_text
            ),
        )

    def _finish_last_dictation_mutation(
        self,
        *,
        utterance_id: str,
        command_id: str,
        plan: ActionPlan,
        plan_ms: float,
        record: LastDictationRecord | None,
        target_source: Literal["selection", "record"],
        status: ExecutionStatus,
        details: str,
        stage: PhaseAGuardStage | PhaseBGuardStage,
        reason_code: LastDictationReasonCode | None,
        resolved: bool,
        platform_ops_total: int,
        platform_ops_executed: int,
        effect_evidence: EffectEvidence,
        diagnostic_readback_texts: tuple[str | None, ...],
        execute_started: float,
        record_event: LastDictationRecorded | None = None,
        state_commit_receipt: StateCommitReceipt | None = None,
        state_commit_attempted: bool = False,
        state_publication_suppressed: bool = False,
    ) -> _PlanExecution:
        verb = cast(LastDictationVerb, plan.last_dictation_verb)
        resolved_event = PreviousDictationCommandResolved(
            utterance_id=utterance_id,
            program_id=plan.plan_id,
            verb=verb,
            target_source=target_source,
            stage=stage,
            reason_code=reason_code,
            reason_classification=(
                None
                if reason_code is None
                else LAST_DICTATION_REASON_CLASSIFICATIONS[reason_code]
            ),
            resolved=resolved,
            diagnostic_expected_text=(
                record.visible_text
                if target_source == "record" and record is not None
                else None
            ),
            diagnostic_readback_texts=diagnostic_readback_texts,
        )
        result = ExecutionResult(
            status,
            details,
            executed_ops=platform_ops_executed,
            total_ops=platform_ops_total,
            effect_evidence=effect_evidence,
        )
        execute_ms = max(
            0.0,
            (self._perf_counter() - execute_started) * 1000,
        )
        plan_outcome = PlanOutcome(
            plan_id=plan.plan_id,
            command_id=command_id,
            status=status,
            platform_ops_total=platform_ops_total,
            platform_ops_executed=platform_ops_executed,
            details=details,
            effect_evidence=effect_evidence,
        )
        executed_event = PlanExecuted(
            utterance_id=utterance_id,
            command_id=command_id,
            status=status,
            ops_summary=(
                "delete_last_dictation"
                if verb == "delete"
                else f"transform_last_dictation({verb})"
            ),
            plan_ms=plan_ms,
            execute_ms=execute_ms,
            details=details,
            platform_ops_total=platform_ops_total,
            platform_ops_executed=platform_ops_executed,
            effect_evidence=effect_evidence,
        )
        events: tuple[RuntimeEvent, ...] = (
            (resolved_event, executed_event)
            if record_event is None
            else (resolved_event, record_event, executed_event)
        )
        return _PlanExecution(
            result=result,
            plan_outcome=plan_outcome,
            mic_state=None,
            show_mode=None,
            events=events,
            state_commit_receipt=state_commit_receipt,
            state_commit_attempted=state_commit_attempted,
            state_publication_suppressed=state_publication_suppressed,
        )

    def _last_dictation_selection_plan(
        self,
        command_plan: ActionPlan,
        record: LastDictationRecord,
    ) -> ActionPlan:
        return ActionPlan(
            plan_id=f"{command_plan.plan_id}:record-selection",
            ops=(
                OpKeyTap(
                    Chord(
                        key="left",
                        mods=frozenset({"shift"}),
                    ),
                    repeat=record.visible_utf16_units,
                ),
            ),
            source_utterance_id=command_plan.source_utterance_id,
            risk="low",
            preconditions=ActionPreconditions(
                expected_active_window=record.window_ref
            ),
            endpoint_context_id=command_plan.endpoint_context_id,
            endpoint_generation=command_plan.endpoint_generation,
        )

    def _restore_last_dictation_caret(
        self,
        command_plan: ActionPlan,
        record: LastDictationRecord,
    ) -> ExecutionResult:
        restore_plan = ActionPlan(
            plan_id=f"{command_plan.plan_id}:caret-restore",
            ops=(OpKeyTap(Chord(key="right")),),
            source_utterance_id=command_plan.source_utterance_id,
            risk="low",
            preconditions=ActionPreconditions(
                expected_active_window=record.window_ref
            ),
            endpoint_context_id=command_plan.endpoint_context_id,
            endpoint_generation=command_plan.endpoint_generation,
        )
        return self._execute_backend_plan(restore_plan)

    def _capture_last_dictation_readback(
        self,
        *,
        utterance_id: str,
        plan: ActionPlan,
        parent_context_id: str,
        requirements: ObservationRequirements,
        record: LastDictationRecord,
    ) -> tuple[VerifiedTarget | PhaseARefusal, str | None]:
        try:
            observation_result = (
                self._execution_observation_service.capture_after_step(
                    utterance_id=utterance_id,
                    program_id=plan.plan_id,
                    parent_context_id=parent_context_id,
                    after_step_index=0,
                    requirements=requirements,
                    cancel=self._stop_requested,
                    allow_unknown_editability=True,
                )
            )
        except Exception:
            observation = None
        else:
            observation = observation_result.observation
        if observation is None:
            return (
                PhaseARefusal(
                    "selection_failed",
                    "readback",
                    "record",
                ),
                None,
            )
        selection = observation.platform.selection
        return (
            evaluate_phase_a_readback(record, selection),
            None if selection is None else selection.text,
        )

    def _execute_backend_plan(self, plan: ActionPlan) -> ExecutionResult:
        try:
            return self.backend.execute(
                plan,
                cancel=self._stop_requested,
            )
        except Exception as exc:
            return ExecutionResult(
                "internal_error",
                _exception_details(exc),
                executed_ops=0,
                total_ops=platform_effect_count(plan.ops),
            )

    def _prepare_guarded_spell(
        self,
        utterance_id: str,
        plan: ActionPlan,
        capture: CaptureOutcome,
        candidate: RecognitionCandidate | None,
    ) -> _PreparedGuardedSpell:
        # Prepare spelling identity and target evidence without calling the delivery service.
        intent = plan.guarded_text_intent
        refusal: str | None = None
        request: GuardedLiveTextRequest | None = None
        insertion_context: EffectiveInsertionContext | None = None
        if (
            validate_action_plan(plan) is not None
            or not isinstance(intent, GuardedTextIntent)
            or len(plan.ops) != 1
            or not isinstance(plan.ops[0], OpText)
        ):
            refusal = INVALID_SEMANTIC_PLAN
        elif (
            intent.identity.utterance_id != utterance_id
            or intent.identity.endpoint_context_id != capture.snapshot.snapshot_id
            or intent.identity.endpoint_generation != capture.snapshot.environment_generation
            or intent.endpoint_capture_id != capture.receipt.snapshot_id
            or plan.endpoint_context_id != capture.receipt.snapshot_id
            or plan.endpoint_generation != capture.receipt.environment_generation
        ):
            refusal = "guarded_spell_identity_mismatch"
        elif candidate is not None and (
            intent.identity.program_source != candidate.source
            or intent.identity.candidate_id
            != (candidate.candidate_id or recognition_candidate_id(utterance_id, candidate.source))
            or intent.identity.program_id
            != (
                f"{utterance_id}:program:{candidate.source}:"
                f"{candidate.candidate_id or recognition_candidate_id(utterance_id, candidate.source)}:"
                "closed"
            )
        ):
            refusal = "guarded_spell_candidate_mismatch"
        else:
            refusal = self._guarded_spell_state_refusal(intent, capture)

        if refusal is None:
            assert isinstance(intent, GuardedTextIntent)
            text_op = plan.ops[0]
            assert isinstance(text_op, OpText)
            try:
                final_context = build_final_context(
                    intent.identity,
                    capture.snapshot,
                    capture.receipt,
                    had_preceding_effects=False,
                    allow_unknown_editability=(self.config.insertion.allow_unknown_editability),
                )
                if isinstance(final_context, UnavailableFinalContext):
                    refusal = final_context.reason
                else:
                    insertion_context = derive_effective_insertion_context(final_context)
                    execution_mode = self._spell_execution_mode()
                    if execution_mode is None:
                        refusal = "text_backend_unsupported"
                    # Observe-only: password evidence never refuses a spell
                    # target (see AGENTS.md core design decision).
                    elif (
                        execution_mode == "recording"
                        and insertion_context.final_target.editable is False
                    ):
                        refusal = "known_noneditable_target"
                    else:
                        request = GuardedLiveTextRequest(
                            identity=intent.identity,
                            purpose="spell",
                            application_id=intent.intent_id,
                            text=text_op.text,
                            final_target=insertion_context.final_target,
                            final_target_evidence_id=(insertion_context.final_target_evidence_id),
                            endpoint_context=capture.snapshot,
                            execution_mode=execution_mode,
                            plan_id=plan.plan_id,
                            configuration_generation=(intent.configuration_generation),
                            insertion_policy_resolution_id=None,
                            guideline_resolution_id=None,
                            expected_state_epoch=intent.expected_state_epoch,
                            directive_state_fingerprint=(intent.directive_state_fingerprint),
                            mic_state="awake",
                        )
            except (TypeError, ValueError):
                refusal = "guarded_spell_preflight_failed"

        return _PreparedGuardedSpell(request, insertion_context, refusal)

    def _guarded_spell_state_refusal(
        self,
        intent: GuardedTextIntent,
        capture: CaptureOutcome,
    ) -> str | None:
        # Cached Q0 requests retain their binding but must still match current mutable state.
        if intent.configuration_generation != self.config.configuration_generation:
            return "guarded_spell_configuration_mismatch"
        if (
            capture.snapshot.voice_muffin_state_epoch != intent.expected_state_epoch
            or directive_state_fingerprint(capture.snapshot.voice_muffin.directive_state)
            != intent.directive_state_fingerprint
        ):
            return "guarded_spell_endpoint_state_mismatch"
        current = self._state_store.snapshot()
        if (
            current.voice_muffin_state_epoch != intent.expected_state_epoch
            or directive_state_fingerprint(current.voice_muffin.directive_state)
            != intent.directive_state_fingerprint
        ):
            return "guarded_spell_state_stale"
        if current.voice_muffin.mic_state != "awake":
            return "mic_asleep"
        if capture.snapshot.environment_generation != self._generation.generation():
            return "environment_generation_changed"
        return None

    def _execute_guarded_spell(
        self,
        utterance_id: str,
        command_id: str,
        plan: ActionPlan,
        plan_ms: float,
        capture: CaptureOutcome,
        candidate: RecognitionCandidate | None,
        *,
        prepared: _PreparedGuardedSpell | None = None,
    ) -> _PlanExecution:
        effect_total = platform_effect_count(plan.ops)
        execute_started = self._perf_counter()
        spell_text_length = (
            len(plan.ops[0].text)
            if len(plan.ops) == 1 and isinstance(plan.ops[0], OpText)
            else 0
        )
        preparation = prepared or self._prepare_guarded_spell(utterance_id, plan, capture, candidate)
        refusal = preparation.refusal
        insertion_context = preparation.insertion_context
        guarded: GuardedTextResult | None = None
        if prepared is not None and refusal is None:
            assert plan.guarded_text_intent is not None
            refusal = self._guarded_spell_state_refusal(plan.guarded_text_intent, capture)
        if refusal is None and preparation.request is not None:
            try:
                guarded = self._guarded_text_service.execute(
                    preparation.request, cancel=self._stop_requested
                )
            except (TypeError, ValueError):
                refusal = "guarded_spell_preflight_failed"

        if guarded is not None and guarded.delivery is not None:
            result = guarded.delivery.platform_result
        elif guarded is not None and guarded.disposition == "recorded_no_effect":
            result = ExecutionResult(
                "success",
                guarded.code,
                executed_ops=0,
                total_ops=effect_total,
                effect_evidence=EffectEvidence.NOT_APPLICABLE,
            )
        elif guarded is not None:
            result = ExecutionResult(
                (
                    "interrupted"
                    if guarded.code == "cancelled_before_text"
                    else "precondition_failed"
                ),
                guarded.details or guarded.code,
                executed_ops=0,
                total_ops=effect_total,
                effect_evidence=EffectEvidence.NOT_APPLICABLE,
            )
        else:
            result = ExecutionResult(
                "precondition_failed",
                refusal or "guarded_spell_preflight_failed",
                executed_ops=0,
                total_ops=effect_total,
                effect_evidence=EffectEvidence.NOT_APPLICABLE,
            )
        execute_ms = max(
            0.0,
            (self._perf_counter() - execute_started) * 1000,
        )
        platform_ops_total, executed_ops = _normalized_execution_counts(
            result,
            effect_total,
        )
        plan_outcome = PlanOutcome(
            plan_id=plan.plan_id,
            command_id=command_id,
            status=result.status,
            platform_ops_total=platform_ops_total,
            platform_ops_executed=executed_ops,
            details=result.details,
            effect_evidence=result.effect_evidence,
        )
        executed_event = PlanExecuted(
            utterance_id=utterance_id,
            command_id=command_id,
            status=result.status,
            ops_summary=f"text(<redacted length={spell_text_length}>)",
            plan_ms=plan_ms,
            execute_ms=execute_ms,
            details=result.details,
            platform_ops_total=platform_ops_total,
            platform_ops_executed=executed_ops,
            effect_evidence=result.effect_evidence,
        )
        return _PlanExecution(
            result=result,
            plan_outcome=plan_outcome,
            mic_state=None,
            show_mode=None,
            events=(
                *(
                    ()
                    if insertion_context is None
                    else (_effective_insertion_context_event(insertion_context),)
                ),
                executed_event,
            ),
        )

    def _spell_execution_mode(self) -> ExecutionMode | None:
        if (
            self._mixed_text_consumer is not None
            and consumer_identity(self._mixed_text_consumer) == "recording_mixed_text"
        ):
            return "recording"
        if self._backend_info.effect_mode == "live":
            return "live"
        if self._backend_info.effect_mode == "simulated":
            return "simulated"
        return None

    def _execute_plan(
        self,
        utterance_id: str,
        command_id: str,
        plan: ActionPlan,
        plan_ms: float,
        snapshot: ContextSnapshot,
        *,
        require_transaction_freshness: bool = False,
    ) -> _PlanExecution:
        effect_total = platform_effect_count(plan.ops)
        validation_error = validate_action_plan(plan)
        backend_ops = tuple(
            op
            for op in plan.ops
            if not isinstance(op, OpSetMicState | OpSetShowMode | OpSetGridMode | OpRememberApplication)
        )
        mic_ops = tuple(op for op in plan.ops if isinstance(op, OpSetMicState))
        show_ops = tuple(op for op in plan.ops if isinstance(op, OpSetShowMode))
        grid_ops = tuple(op for op in plan.ops if isinstance(op, OpSetGridMode))
        show_mode: ShowMode | None = None
        grid_mode: GridMode | None = None
        show_events: tuple[RuntimeEvent, ...] = ()
        grid_events: tuple[RuntimeEvent, ...] = ()

        execute_started = self._perf_counter()
        transaction_failure = (
            self._command_transaction_failure(snapshot, total_ops=effect_total)
            if require_transaction_freshness else None
        )
        if transaction_failure is not None:
            result = transaction_failure.result
        elif validation_error is not None:
            result = ExecutionResult(
                "internal_error",
                INVALID_SEMANTIC_PLAN,
                executed_ops=0,
                total_ops=effect_total,
            )
        elif plan.guarded_text_intent is not None:
            result = ExecutionResult(
                "internal_error",
                "guarded_text_service_required",
                executed_ops=0,
                total_ops=effect_total,
            )
        elif (
            continuity_failure := self._selection_continuity_lease_failure(plan)
        ) is not None:
            result = continuity_failure
        elif (
            contains_semantic_op(plan)
            and not _contains_continuity_selection(plan)
            and snapshot.environment_generation != self._generation.generation()
        ):
            result = ExecutionResult(
                "precondition_failed",
                "environment_generation_changed",
                executed_ops=0,
                total_ops=effect_total,
            )
        elif any(isinstance(op, OpRememberApplication) for op in plan.ops):
            result = self._begin_application_remember(snapshot)
        elif show_ops:
            if show_ops[0].mode != "off" and self._grid_controller.mode != "off":
                grid_transition = self._grid_controller.transition("off", reason="grid_replaced_by_show")
                grid_mode = grid_transition.mode
                grid_events = grid_transition_events(grid_transition, utterance_id)
            show_result, show_events = self._evaluate_show_transition(
                show_ops[0].mode,
                utterance_id=utterance_id,
            )
            if show_result.disposition == "changed":
                assert show_result.mode is not None
                if show_result.mode != "off" and self._correction_controller.admission() is not None:
                    self._dismiss_correction("invalidated", reason="show_activated")
                show_mode = show_result.mode
                result = ExecutionResult(
                    "success",
                    "show_mode_changed",
                    executed_ops=0,
                    total_ops=0,
                )
            elif show_result.disposition == "silent":
                result = ExecutionResult(
                    "success",
                    "show_cleanup_already_owned",
                    executed_ops=0,
                    total_ops=0,
                )
            else:
                assert show_result.refusal_reason is not None
                result = ExecutionResult(
                    "unsupported",
                    show_result.refusal_reason,
                    executed_ops=0,
                    total_ops=0,
                )
        elif grid_ops:
            can_show_grid = True
            if grid_ops[0].mode != "off" and self.show_mode != "off":
                show_result, show_events = self._evaluate_show_transition("off", utterance_id=utterance_id)
                can_show_grid = show_result.disposition != "refused"
                if show_result.disposition == "changed":
                    show_mode = show_result.mode
            if can_show_grid:
                grid_transition = self._grid_controller.transition(grid_ops[0].mode)
                if grid_transition.success and grid_ops[0].mode != "off" and self._correction_controller.admission() is not None:
                    self._dismiss_correction("invalidated", reason="grid_activated")
                grid_mode = grid_transition.mode
                grid_events = grid_transition_events(grid_transition, utterance_id)
                result = ExecutionResult("success" if grid_transition.success else "unsupported",
                                         grid_transition.reason, total_ops=0)
            else:
                result = ExecutionResult("unsupported", "grid_show_cleanup_failed", total_ops=0)
        elif backend_ops:
            platform_plan = replace(plan, ops=backend_ops)
            try:
                result = self.backend.execute(
                    platform_plan,
                    cancel=self._stop_requested,
                )
            except Exception as exc:
                result = ExecutionResult(
                    "internal_error",
                    _exception_details(exc),
                    executed_ops=0,
                    total_ops=effect_total,
                )
        else:
            result = ExecutionResult(
                "success",
                "executed internal ops",
                executed_ops=0,
                total_ops=0,
            )
        execute_ms = max(0.0, (self._perf_counter() - execute_started) * 1000)

        platform_ops_total, executed_ops = _normalized_execution_counts(
            result,
            effect_total,
        )
        plan_outcome = PlanOutcome(
            plan_id=plan.plan_id,
            command_id=command_id,
            status=result.status,
            platform_ops_total=platform_ops_total,
            platform_ops_executed=executed_ops,
            details=result.details,
            effect_evidence=result.effect_evidence,
        )

        mic_state: MicState | None = None
        mic_events: list[RuntimeEvent] = []
        mic_cleanup_events: tuple[RuntimeEvent, ...] = ()
        if result.status == "success" and mic_ops:
            current = snapshot.voice_muffin.mic_state
            for op in mic_ops:
                if current != op.state:
                    mic_events.append(
                        MicStateChanged(
                            current,
                            op.state,
                            utterance_id,
                            origin="command",
                        )
                    )
                current = op.state
            mic_state = current
            if mic_state == "asleep":
                cleanup_show_mode, cleanup_grid_mode, mic_cleanup_events = (
                    self._prepare_mic_sleep_cleanup(utterance_id=utterance_id)
                )
                if cleanup_show_mode is not None:
                    show_mode = cleanup_show_mode
                if cleanup_grid_mode is not None:
                    grid_mode = cleanup_grid_mode

        executed_event = PlanExecuted(
            utterance_id=utterance_id,
            command_id=command_id,
            status=result.status,
            ops_summary=summarize_ops(plan.ops),
            plan_ms=plan_ms,
            execute_ms=execute_ms,
            details=result.details,
            platform_ops_total=platform_ops_total,
            platform_ops_executed=executed_ops,
            effect_evidence=result.effect_evidence,
        )
        return _PlanExecution(
            result=result,
            plan_outcome=plan_outcome,
            mic_state=mic_state,
            show_mode=show_mode,
            grid_mode=grid_mode,
            events=(*show_events, *grid_events, *mic_cleanup_events, *mic_events, executed_event),
        )

    def _prepare_mic_sleep_cleanup(
        self,
        *,
        utterance_id: str | None,
    ) -> tuple[ShowMode | None, GridMode | None, tuple[RuntimeEvent, ...]]:
        """Dismiss overlays and stage their state for the same commit as microphone sleep."""

        show_mode: ShowMode | None = None
        grid_mode: GridMode | None = None
        events: tuple[RuntimeEvent, ...] = ()
        admission = self._controller_show_admission()
        # Include private capture work so a late completion cannot revive Show after sleep.
        if self.show_mode != "off" or (
            admission is not None
            and (admission.lifecycle != "off" or admission.target_epoch is not None)
        ):
            result, events = self._evaluate_show_transition(
                "off", utterance_id=utterance_id, cause="microphone_off",
            )
            if result.disposition == "changed":
                show_mode = result.mode
        if self._grid_controller.mode != "off":
            transition = self._grid_controller.transition("off", reason="grid_microphone_off")
            grid_mode = transition.mode
            events = (*events, *grid_transition_events(transition, utterance_id or ""))
        return show_mode, grid_mode, events

    def _evaluate_show_transition(
        self,
        requested: ShowMode,
        *,
        utterance_id: str | None,
        transition_id: str | None = None,
        cause: ShowModeChangeReason | None = None,
    ) -> tuple[ShowTransitionResult, tuple[RuntimeEvent, ...]]:
        """Ask the controller, then stage (but do not publish) its typed result."""

        current = self._state_store.snapshot().voice_muffin.show_mode
        request = ShowTransitionRequest(
            transition_id=transition_id or self._new_show_transition_id(),
            utterance_id=utterance_id,
            current_mode=current,
            requested=requested,
            cause=cause,
        )
        if current == "off" and requested != "off" and not self.config.show.enabled:
            result = ShowTransitionResult.refused("show_disabled")
        else:
            result = self._show_controller.request_transition(request)
            if not isinstance(result, ShowTransitionResult):
                raise TypeError("show controller must return ShowTransitionResult")

        return result, self._show_result_events(
            result,
            transition_id=request.transition_id,
            utterance_id=utterance_id,
            requested=requested,
            previous=current,
        )

    def _show_result_events(
        self,
        result: ShowTransitionResult,
        *,
        transition_id: str,
        utterance_id: str | None,
        requested: ShowMode,
        previous: ShowMode,
    ) -> tuple[RuntimeEvent, ...]:
        """Project one typed controller completion onto the runtime event channel."""

        if result.disposition == "refused":
            assert result.refusal_reason is not None
            return (
                *result.target_events,
                ShowTransitionRefused(
                    transition_id=transition_id,
                    utterance_id=utterance_id,
                    requested=requested,
                    reason=result.refusal_reason,
                ),
            )
        if result.disposition == "silent":
            return result.target_events

        assert result.mode is not None
        assert result.reason is not None
        return (
            *result.target_events,
            ShowModeChanged(
                transition_id=transition_id,
                utterance_id=utterance_id,
                previous=previous,
                mode=result.mode,
                reason=result.reason,
                mode_epoch=(
                    self.show_mode_epoch + 1
                    if result.mode_epoch is None
                    else result.mode_epoch
                ),
                target_epoch=result.target_epoch,
                target_revision=result.target_revision,
                routing_generation=(
                    self.recognition_routing_generation
                    if result.routing_generation is None
                    else result.routing_generation
                ),
            ),
        )

    def _new_show_transition_id(self) -> str:
        return f"show:{self._run_id}:{uuid4().hex}"

    def _selection_continuity_lease_failure(
        self,
        plan: ActionPlan,
    ) -> ExecutionResult | None:
        targets = tuple(
            op.target
            for op in plan.ops
            if isinstance(op, OpSelectText)
            and op.target.continuity_lease is not None
        )
        if not targets:
            return None
        target = targets[0]
        lease = target.continuity_lease
        assert lease is not None
        chain = self._dictation_context_chain
        current_counts, monitor_reason = self._sample_dictation_input_counts()
        reason: str | None = None
        if len(targets) != 1:
            reason = "continuity_multiple_leases"
        elif chain is None or chain.chain_id != lease.chain_id:
            reason = "continuity_stale_chain_identity"
        elif chain.source_utterance_id != lease.source_utterance_id:
            reason = "continuity_stale_source_utterance"
        elif plan.preconditions.expected_active_window != chain.window_ref:
            reason = "continuity_stale_window_identity"
        elif (
            target.focus_ref is not None
            and chain.element_ref is not None
            and target.focus_ref != chain.element_ref
        ):
            reason = "continuity_stale_focus_identity"
        elif chain.tail != lease.retained_tail:
            reason = "continuity_retained_tail_changed"
        elif chain.input_counts.relevant != lease.expected_counts:
            reason = "continuity_stale_chain_counters"
        elif current_counts is None:
            reason = "continuity_monitor_unavailable"
        else:
            expected = DictationInputCounts(
                lease.expected_foreground_count,
                lease.expected_keyboard_count,
                lease.expected_mouse_button_count,
            )
            reason = _continuity_counter_change_reason(expected, current_counts)
        if reason is None:
            return None

        current = (
            "unavailable"
            if current_counts is None
            else _dictation_count_summary(current_counts)
        )
        chain_tail = "" if chain is None else chain.tail
        return ExecutionResult(
            "precondition_failed",
            (
                f"{reason}; continuity_lease_failure_stage=session; "
                f"chain_id={lease.chain_id}; "
                f"source_utterance_id={lease.source_utterance_id}; "
                f"retained_tail={lease.retained_tail!r}; "
                f"current_tail={chain_tail!r}; "
                f"expected_counts={_continuity_lease_count_summary(lease)}; "
                f"current_counts={current}; "
                f"monitor_reason={monitor_reason or '-'}; "
                "fresh_preparation_disposition=not_attempted; "
                "input_emission_attempted=false"
            ),
            executed_ops=0,
            total_ops=platform_effect_count(plan.ops),
            effect_evidence=EffectEvidence.NOT_APPLICABLE,
        )

    def _attach_active_window_precondition(
        self,
        plan: ActionPlan,
        command: CommandSpec,
        capture: CaptureOutcome,
    ) -> ActionPlan:
        if not (
            self.config.context.enabled
            and self.config.context.attach_window_precondition
            and CaptureGroup.WINDOWS in self._supported_groups
            and self._backend_info.can_validate_active_window
            and command.window_precondition
            and (
                _has_platform_ops(plan.ops)
                or plan.last_dictation_verb is not None
            )
            and capture.has_reliable_active_window
        ):
            return plan

        active = capture.snapshot.windows.active_window
        assert active is not None
        return replace(
            plan,
            preconditions=replace(
                plan.preconditions,
                expected_active_window=active,
            ),
        )

    def _internal_error_decision(
        self,
        event: SpeechEnd,
        text: str,
        snapshot_id: str,
        exc: Exception,
        *,
        command_id: str | None = None,
        plan: ActionPlan | None = None,
        plan_ms: float = 0.0,
        prefix_events: tuple[RuntimeEvent, ...] = (),
    ) -> _CommitDecision:
        details = _exception_details(exc)
        platform_total = 0 if plan is None else platform_effect_count(plan.ops)
        command = (
            None
            if command_id is None
            else CommandOutcome(
                command_id,
                "internal_error",
                details,
                total_ops=platform_total,
            )
        )
        plan_outcome = None
        terminal: list[RuntimeEvent] = list(prefix_events)
        if plan is None or command_id is None:
            terminal.append(CommandRejected(event.utterance_id, text, "internal_error"))
        else:
            plan_outcome = PlanOutcome(
                plan.plan_id,
                command_id,
                "internal_error",
                platform_total,
                0,
                details,
            )
            terminal.append(
                PlanExecuted(
                    utterance_id=event.utterance_id,
                    command_id=command_id,
                    status="internal_error",
                    ops_summary=summarize_ops(plan.ops),
                    plan_ms=plan_ms,
                    execute_ms=0.0,
                    details=details,
                    platform_ops_total=platform_total,
                    platform_ops_executed=0,
                )
            )

        return _CommitDecision(
            utterance=UtteranceOutcome(
                event.utterance_id,
                text,
                "internal_error",
                snapshot_id,
                details,
                total_ops=platform_total,
                terminal_stage="commands",
                primary_failure_reason="command_internal_error",
            ),
            command=command,
            plan=plan_outcome,
            terminal_events=tuple(terminal),
        )

    def _run_producer(self) -> None:
        source = self._audio_source
        recognition = self._recognition_manager
        quality = self._quality_manager
        quality_admitted: set[str] = set()
        show_admissions: dict[str, ShowUtteranceAdmission] = {}
        grid_admissions: dict[str, GridAdmission] = {}
        assert source is not None
        assert recognition is not None
        try:
            for event in source:
                if self._stop_requested.is_set():
                    break
                if isinstance(event, SpeechStart):
                    sampler = self._context_status_sampler
                    if sampler is not None:
                        sampler.pause(HOLD_SPEECH)
                    show_admission = self._sample_show_admission()
                    routing_mode = show_admission.routing_mode
                    routing_generation = show_admission.routing_generation
                    # A routing-managing Show controller answers without consulting
                    # the correction offer, so stamp it here; it outranks Grid.
                    correction_admission = self._correction_controller.admission()
                    grid_admission = (None if correction_admission is not None
                                      else self._grid_controller.admission())
                    if correction_admission is not None:
                        routing_mode, routing_generation = "correct_transient", correction_admission[1]
                    elif grid_admission is not None:
                        routing_mode, routing_generation = grid_admission.routing_mode, grid_admission.epoch
                        grid_admissions[event.utterance_id] = grid_admission
                    application_epoch = self._application_controller.admission()
                    if application_epoch is not None:
                        routing_mode, routing_generation = "remember_application", application_epoch
                    ticket = recognition.begin_utterance(
                        event,
                        routing_mode=routing_mode,
                        routing_generation=routing_generation,
                    )
                    show_admissions[event.utterance_id] = show_admission
                    if quality is not None and ticket.regular_fallback_allowed:
                        quality.begin_utterance(event)
                        quality_admitted.add(event.utterance_id)
                elif isinstance(event, SpeechFrame):
                    # Fast routing lanes always receive first refusal. Every
                    # offer is nonblocking and Q0 failure is independently scoped.
                    recognition.accept_frame(event)
                    if quality is not None and event.utterance_id in quality_admitted:
                        quality.accept_frame(event)
                elif isinstance(event, HangoverStarted):
                    self._handle_hangover(event)
                elif isinstance(event, SpeechEnd):
                    ticket = recognition.finalize_utterance(event)
                    if quality is not None and event.utterance_id in quality_admitted:
                        quality.finalize_utterance(event)
                        quality_admitted.discard(event.utterance_id)
                    enqueued = self._enqueue_speech_end(
                        event,
                        ticket,
                        show_admission=show_admissions.pop(
                            event.utterance_id,
                            None,
                        ),
                        grid_admission=grid_admissions.pop(event.utterance_id, None),
                    )
                    # The pending lease (when enqueued) is already held, so the
                    # sampler's pending hold takes over without a gap.
                    sampler = self._context_status_sampler
                    if sampler is not None:
                        sampler.resume(HOLD_SPEECH)
                    if not enqueued:
                        break
        except Exception as exc:
            self._worker_errors.append(f"audio producer: {type(exc).__name__}: {exc}")
        finally:
            try:
                self._stop_audio_source_once()
            except Exception as exc:
                self._worker_errors.append(f"audio source stop: {_exception_details(exc)}")
            finally:
                self._signal_worker()

    def _sample_recognition_routing(
        self,
    ) -> tuple[RecognitionRoutingMode, int]:
        """Atomically stamp the public route in force at SpeechStart."""

        application_epoch = self._application_controller.admission()
        if application_epoch is not None:
            return "remember_application", application_epoch
        correction_admission = self._correction_controller.admission()
        if correction_admission is not None:
            return "correct_transient", correction_admission[1]
        grid_admission = self._grid_controller.admission()
        if grid_admission is not None:
            return grid_admission.routing_mode, grid_admission.epoch
        return self._sample_show_recognition_routing()

    def _sample_show_recognition_routing(self) -> tuple[RecognitionRoutingMode, int]:
        """Sample only Show state; other modal routes cannot inhabit a Show admission."""
        admission = self._controller_show_admission()
        if admission is not None:
            return admission.routing_mode, admission.routing_generation

        with self._show_epoch_lock:
            if self._recognition_routing_mode is None:
                self._recognition_routing_mode = _routing_mode_for_show_mode(
                    self._state_store.snapshot().voice_muffin.show_mode
                )
            return (
                self._recognition_routing_mode,
                self._recognition_routing_generation,
            )

    def _sample_show_admission(self) -> ShowUtteranceAdmission:
        admission = self._controller_show_admission()
        if admission is not None:
            return admission
        routing_mode, routing_generation = self._sample_show_recognition_routing()
        mode = self._state_store.snapshot().voice_muffin.show_mode
        return ShowUtteranceAdmission(
            mode=mode,
            mode_epoch=self.show_mode_epoch,
            target_epoch=None,
            lifecycle="off" if mode == "off" else "active",
            routing_mode=routing_mode,
            routing_generation=routing_generation,
        )

    def _controller_show_admission(self) -> ShowUtteranceAdmission | None:
        controller_extension = cast(Any, self._show_controller)
        if (
            not hasattr(controller_extension, "manages_recognition_routing")
            or not controller_extension.manages_recognition_routing
            or not hasattr(controller_extension, "current_admission")
        ):
            return None
        admission = controller_extension.current_admission()
        if not isinstance(admission, ShowUtteranceAdmission):
            raise TypeError("show controller must return ShowUtteranceAdmission")
        return admission

    def _show_admission_for_ticket(
        self,
        ticket: RecognitionTicket,
    ) -> ShowUtteranceAdmission:
        current = self._controller_show_admission()
        if (
            current is not None
            and current.routing_mode == ticket.routing_mode
            and current.routing_generation == ticket.routing_generation
        ):
            return current
        mode: ShowMode = (
            "transient"
            if ticket.routing_mode == "show_transient"
            else "sticky"
        )
        return ShowUtteranceAdmission(
            mode=mode,
            mode_epoch=self.show_mode_epoch,
            target_epoch=None,
            lifecycle="active",
            routing_mode=ticket.routing_mode,
            routing_generation=ticket.routing_generation,
        )

    def _handle_hangover(self, event: HangoverStarted) -> None:
        del event
        if self._pending_counter.count == 0:
            self._prefetcher.maybe_start()

    def _enqueue_speech_end(
        self,
        event: SpeechEnd,
        ticket: RecognitionTicket,
        *,
        show_admission: ShowUtteranceAdmission | None = None,
        grid_admission: GridAdmission | None = None,
    ) -> bool:
        counter = self._pending_counter
        with counter._lock:
            lease = counter._acquire_locked(self._run_id)
            if lease is None:
                ticket.fail("stopped", detail="session handoff admission is closed")
                return False
            retained = False
            try:
                retained = self._canonical_audio_store.try_retain_speech_end(event)
                payload = _QueuedSpeechEnd(
                    event,
                    ticket,
                    lease,
                    show_admission,
                    grid_admission,
                    enqueued_monotonic=self._monotonic(),
                )
                while True:
                    try:
                        self._handoff.put_nowait(payload)
                        return True
                    except queue.Full:
                        try:
                            dropped = self._handoff.get_nowait()
                        except queue.Empty:
                            continue
                        if isinstance(dropped, _QueuedSpeechEnd):
                            counter._release_locked(dropped.lease)
                            dropped.ticket.fail(
                                "cancelled",
                                detail="completed-utterance handoff was superseded",
                            )
                            self._release_dropped_utterance(
                                dropped,
                                "handoff_superseded",
                            )
                            self.dropped_speech_events += 1
            except BaseException:
                counter._release_locked(lease)
                if retained:
                    self._canonical_audio_store.release_retained(
                        event.utterance_id,
                        "handoff_error",
                    )
                raise

    def _signal_worker(self) -> None:
        with self._show_stop_signal_lock:
            if self._worker_stop_enqueued:
                return
            if not self._show_stop_enqueued:
                deadline = self._stop_deadline
                if deadline is None:
                    deadline = self._monotonic() + self._stop_timeout_seconds
                # The producer is finished (or stop admission is closed).
                # Removing only the size bound reserves non-droppable tail space
                # without reordering or evicting ordinary items already ahead.
                self._handoff.maxsize = 0
                acknowledged = threading.Event()
                timed_out = threading.Event()
                self._show_stop_acknowledged = acknowledged
                self._show_stop_timed_out = timed_out
                self._handoff.put_nowait(
                    _QueuedShowStop(
                        transition_id=self._new_show_transition_id(),
                        deadline_monotonic=deadline,
                        acknowledged=acknowledged,
                        timed_out=timed_out,
                    )
                )
                self._show_stop_enqueued = True
            self._handoff.put_nowait(_WORKER_STOP)
            self._worker_stop_enqueued = True

    def _drain_handoff(self) -> None:
        counter = self._pending_counter
        drained_worker_stop = False
        with counter._lock:
            while True:
                try:
                    item = self._handoff.get_nowait()
                except queue.Empty:
                    break
                if isinstance(item, _WorkerStop):
                    drained_worker_stop = True
                    continue
                if isinstance(item, _QueuedSpeechEnd):
                    counter._release_locked(item.lease)
                    item.ticket.fail(
                        "stopped",
                        detail="session stopped before recognition handoff",
                    )
                    self._release_dropped_utterance(item, "session_stopped")
        if drained_worker_stop:
            # A worker that outlived the stop deadline still needs the stop
            # sentinel once it finishes its current item; consuming it here
            # would leave the non-daemon worker blocked on the queue forever.
            # A redundant sentinel behind an already-stopped worker is inert.
            self._handoff.put_nowait(_WORKER_STOP)

    def _run_worker(self) -> None:
        while True:
            self._flush_show_completion_overflow()
            try:
                if self._application_publish_pending.is_set():
                    self._publish_application_preferences()
                self._application_controller.poll(asleep=self.mic_state == "asleep")
                self._poll_correction()
            except Exception as exc:
                self._worker_errors.append(f"Correction chooser update: {_exception_details(exc)}")
            try:
                self._poll_grid()
            except Exception as exc:
                self._worker_errors.append(f"Grid display update: {_exception_details(exc)}")
            try:
                item = self._handoff.get(timeout=0.2)
            except queue.Empty:
                continue
            if isinstance(item, _WorkerStop):
                return

            if isinstance(item, _QueuedShowStop):
                try:
                    if self._monotonic() > item.deadline_monotonic:
                        item.timed_out.set()
                        continue
                    if self._grid_controller.mode != "off":
                        self._publish_grid_transition(self._grid_controller.transition("off", reason="grid_session_stop"))
                    admission = self._controller_show_admission()
                    if (
                        self.show_mode != "off"
                        or (
                            admission is not None
                            and (
                                admission.lifecycle != "off"
                                or admission.target_epoch is not None
                            )
                        )
                    ):
                        self._process_show_change(
                            _QueuedShowChange(
                                requested="off",
                                reason="session_stop",
                                transition_id=item.transition_id,
                            ),
                            deadline_monotonic=item.deadline_monotonic,
                        )
                except TimeoutError as exc:
                    item.timed_out.set()
                    self._worker_errors.append(
                        "Show session stop "
                        f"{item.transition_id}: {_exception_details(exc)}"
                    )
                except Exception as exc:
                    self._worker_errors.append(
                        "Show session stop "
                        f"{item.transition_id}: {_exception_details(exc)}"
                    )
                finally:
                    item.acknowledged.set()
                continue

            if isinstance(item, _QueuedMicChange):
                if self._stop_requested.is_set():
                    continue
                try:
                    self._process_mic_change(item)
                except Exception as exc:
                    self._worker_errors.append(
                        f"mic change {item.request_id}: {_exception_details(exc)}"
                    )
                continue

            if isinstance(item, _QueuedShowChange):
                if self._stop_requested.is_set():
                    continue
                try:
                    self._process_show_change(item)
                except Exception as exc:
                    self._worker_errors.append(
                        f"Show change {item.transition_id}: {_exception_details(exc)}"
                    )
                continue

            if isinstance(item, _QueuedShowCaptureCompletion):
                if self._stop_requested.is_set():
                    continue
                try:
                    controller = cast(Any, self._show_controller)
                    if not hasattr(controller, "complete_capture_extension"):
                        continue
                    result = controller.complete_capture_extension(
                        item.continuation_id
                    )
                    if not isinstance(result, ShowTransitionResult):
                        raise TypeError(
                            "show controller must return ShowTransitionResult"
                        )
                    if result.disposition != "silent":
                        raise RuntimeError(
                            "Show capture continuation changed public mode"
                        )
                    for event in result.target_events:
                        self._emit(event)
                except Exception as exc:
                    self._worker_errors.append(
                        "Show capture continuation "
                        f"{item.continuation_id}: {_exception_details(exc)}"
                    )
                continue

            lease = item.lease
            try:
                if self._stop_requested.is_set():
                    continue
                with self._coordinator.resolve_utterance(item.event.utterance_id):
                    self._process_transaction(
                        item.event,
                        item.ticket,
                        show_admission=item.show_admission,
                        grid_admission=item.grid_admission,
                        enqueued_monotonic=item.enqueued_monotonic,
                    )
            except Exception as exc:
                self._worker_errors.append(
                    f"utterance {item.event.utterance_id}: {_exception_details(exc)}"
                )
            finally:
                self._canonical_audio_store.release_retained(
                    item.event.utterance_id,
                    "session_stopped",
                )
                manager = self._recognition_manager
                if manager is not None:
                    manager.release_ticket(item.event.utterance_id)
                quality = self._quality_manager
                if quality is not None:
                    quality.release_ticket(item.event.utterance_id)
                lease.release()

    def _process_mic_change(self, item: _QueuedMicChange) -> None:
        snapshot = self._state_store.snapshot()
        current = snapshot.voice_muffin.mic_state
        if item.action == "toggle":
            target: MicState = "asleep" if current == "awake" else "awake"
        else:
            target = item.action
        if target == current:
            return

        show_mode: ShowMode | None = None
        grid_mode: GridMode | None = None
        cleanup_events: tuple[RuntimeEvent, ...] = ()
        if target == "asleep":
            show_mode, grid_mode, cleanup_events = self._prepare_mic_sleep_cleanup(
                utterance_id=None,
            )

        # External control retains the prior-utterance/history projections and
        # uses the same atomic StateStore commit path as a voice transition.
        transaction = UtteranceStateTransaction(
            state_transaction_id=(
                f"state-transaction:{self._run_id}:mic-control:{item.request_id}"
            ),
            utterance_id=f"mic-control:{item.request_id}",
            program_identity=None,
            configuration_generation=None,
        )
        receipt = self._state_store.commit_utterance_result(
            transaction=transaction,
            prior_utterance=snapshot.voice_muffin.prior_utterance,
            prior_command=snapshot.voice_muffin.prior_command,
            mic_state=target,
            show_mode=show_mode,
            grid_mode=grid_mode,
        )
        self._last_state_commit_receipt = receipt
        if not receipt.committed:
            if show_mode is not None:
                self._compensate_show_state_commit_failure()
            if grid_mode is not None:
                self._grid_controller.transition("off", reason="grid_state_commit_failed")
            raise RuntimeError(
                "external mic-state commit rejected: "
                f"{receipt.diagnostic_code or receipt.disposition}"
            )
        self._commit_show_mode_epoch(cleanup_events)
        for event in cleanup_events:
            self._emit(event)
        self._emit(
            MicStateChanged(
                current,
                target,
                "",
                origin=item.origin,
            )
        )

    def _process_show_change(
        self,
        item: _QueuedShowChange,
        *,
        deadline_monotonic: float | None = None,
    ) -> None:
        result, events = self._evaluate_show_transition(
            item.requested,
            utterance_id=None,
            transition_id=item.transition_id,
            cause=item.reason,
        )
        if result.disposition == "refused":
            for event in events:
                self._emit(event)
            return
        if result.disposition == "silent":
            for event in events:
                self._emit(event)
            return

        assert result.mode is not None
        if result.mode != "off" and self._correction_controller.admission() is not None:
            self._dismiss_correction("invalidated", reason="show_activated")
        snapshot = self._state_store.snapshot()
        if (
            deadline_monotonic is not None
            and self._monotonic() > deadline_monotonic
        ):
            self._compensate_show_state_commit_failure()
            raise TimeoutError("Show cleanup exceeded the session stop deadline")
        # A control has no public utterance, but it still uses the one atomic
        # StateStore root swap and retains all utterance/history projections.
        synthetic_id = f"show-control:{item.transition_id}"
        transaction = UtteranceStateTransaction(
            state_transaction_id=synthetic_id,
            utterance_id=synthetic_id,
            program_identity=None,
            configuration_generation=None,
        )
        receipt = self._state_store.commit_utterance_result(
            transaction=transaction,
            prior_utterance=snapshot.voice_muffin.prior_utterance,
            prior_command=snapshot.voice_muffin.prior_command,
            show_mode=result.mode,
        )
        self._last_state_commit_receipt = receipt
        if not receipt.committed:
            self._compensate_show_state_commit_failure()
            raise RuntimeError(
                "external Show-state commit rejected: "
                f"{receipt.diagnostic_code or receipt.disposition}"
            )
        self._commit_show_mode_epoch(events)
        for event in events:
            self._emit(event)

    def _release_dropped_utterance(
        self,
        item: _QueuedSpeechEnd,
        reason: str,
    ) -> None:
        self._canonical_audio_store.release_retained(item.event.utterance_id, reason)
        manager = self._recognition_manager
        if manager is not None:
            manager.abort_utterance(
                item.event.utterance_id,
                status="stopped" if reason == "session_stopped" else "cancelled",
                detail=f"completed utterance released during {reason}",
            )
            manager.release_ticket(item.event.utterance_id)
        quality = self._quality_manager
        if quality is not None:
            quality.abort_utterance(
                item.event.utterance_id,
                detail=f"completed utterance released during {reason}",
            )
            quality.release_ticket(item.event.utterance_id)

    def _emit(self, event: RuntimeEvent) -> None:
        # On a transaction thread, publication cost is its own ledger span.
        with timing_ledger.span("emit"):
            self._publish_event(event)

    def _publish_event(self, event: RuntimeEvent) -> None:
        utterance_id = getattr(event, "utterance_id", "")
        with self._privacy_lock:
            snapshot = self._diagnostic_contexts.get(utterance_id)
        public_event = (
            replace(event, error_details=())
            if isinstance(event, ContextCaptured)
            else event
        )
        safe_event = _privacy_safe_runtime_event(
            public_event,
            policy=self._public_event_policy,
            snapshot=snapshot,
        )
        self.events.put(safe_event)
        sink = self._diagnostic_event_sink
        diagnostic_event = _privacy_safe_runtime_event(
            event,
            policy=self.config.debug.sensitive_policy,
            snapshot=snapshot,
        )
        # Session-scoped Show, status, and lexicon events have no utterance
        # bucket and must not create a record that can never receive
        # UtteranceOutcome.
        if not (
            isinstance(
                diagnostic_event,
                GridEvent
                | ContextStatusChanged
                | LexiconChanged
                | LexiconProposalDiscarded
                | LexiconPersistenceFailed,
            )
            and not diagnostic_event.utterance_id
        ) and not (
            isinstance(
                diagnostic_event,
                ShowModeChanged | ShowTargetsChanged | ShowTransitionRefused,
            )
            and diagnostic_event.utterance_id is None
        ):
            try:
                self._explanation_collector.submit(diagnostic_event)
            except Exception as exc:
                self._worker_errors.append(
                    f"explanation collector: {_exception_details(exc)}"
                )
        if sink is None:
            return
        try:
            sink(diagnostic_event)
        except Exception as exc:
            self._worker_errors.append(f"diagnostic event sink: {_exception_details(exc)}")


class _AudioEndpointSource:
    def __init__(self, config: AppConfig, selection: CaptureSelection | None = None) -> None:
        audio = config.audio
        endpointing = config.endpointing
        self.capture = AudioCaptureService(
            sample_rate=audio.sample_rate,
            block_ms=audio.block_ms,
            channels=audio.channels,
            queue_max_chunks=audio.queue_max_chunks,
            selection=selection,
        )
        self.detector = EndpointDetector(
            sample_rate=audio.sample_rate,
            channels=audio.channels,
            sample_width_bytes=audio.sample_width_bytes,
            sample_format=audio.sample_format,
            frame_ms=audio.block_ms,
            vad_aggressiveness=endpointing.vad_aggressiveness,
            pre_roll_ms=endpointing.pre_roll_ms,
            min_speech_ms=endpointing.min_speech_ms,
            end_silence_ms=endpointing.end_silence_ms,
            max_utterance_ms=endpointing.max_utterance_ms,
        )
        self._running = False
        self._state_lock = threading.Lock()
        self.status_frames = 0
        self.pause = threading.Event()
        self.paused = threading.Event()

    def start(self) -> None:
        with self._state_lock:
            self.capture.start()
            self._running = True

    def stop(self) -> None:
        with self._state_lock:
            self._running = False
        self.capture.stop()

    def __iter__(self) -> Iterator[ProducerEvent]:
        while self._running:
            chunk = self.capture.read_chunk(timeout=0.1)
            # A normal stop may close the stream during the blocking read.
            # Serialize the running/active check with stop's state transition.
            with self._state_lock:
                if not self._running:
                    break
                if chunk is None and not self.capture.active:
                    raise RuntimeError("Selected microphone capture stopped or was unplugged")
            if chunk is None:
                continue
            if chunk.status is not None:
                self.status_frames += 1
            # Acknowledge only after the producer consumed every event from the last chunk.
            if self.pause.is_set() and not self.detector.in_speech:
                self.paused.set()
                continue
            self.paused.clear()
            yield from self.detector.accept(chunk)

        final = self.detector.finish()
        if final is not None:
            yield final


def _is_startable_source(
    source: SpeechEndSource | None,
) -> TypeGuard[StartableSpeechEndSource]:
    return source is not None and hasattr(source, "start") and hasattr(source, "stop")


def _sample_supported_groups(backend: PlatformBackend) -> frozenset[CaptureGroup]:
    try:
        return frozenset(backend.supported_capture_groups())
    except (AttributeError, NotImplementedError):
        return frozenset()


def _sample_backend_info(backend: PlatformBackend) -> BackendInfo:
    try:
        return backend.info()
    except (AttributeError, NotImplementedError):
        return BackendInfo()


def _text_target_resolution_event(
    utterance_id: str,
    resolution: TextResolution,
    capture: CaptureOutcome,
    program_resolution: ProgramResolution | None,
    candidate: RecognitionCandidate | None,
) -> TextTargetResolutionObserved | None:
    """Attach capture provenance only when it belongs to the recorded lookup."""

    diagnostics = resolution.text_target_diagnostics
    if diagnostics is None:
        return None
    program = None if program_resolution is None else program_resolution.program
    identity_status: Literal["matched", "missing", "mismatch"] = (
        "missing"
        if not diagnostics.snapshot_id
        else "matched"
        if diagnostics.snapshot_id == capture.snapshot.snapshot_id
        else "mismatch"
    )
    # Never substitute the current capture for a different lookup snapshot.
    return TextTargetResolutionObserved(
        utterance_id=utterance_id,
        diagnostics=diagnostics,
        capture_source=capture.source if identity_status == "matched" else "unknown",
        capture_identity_status=identity_status,
        program_id=None if program is None else program.program_id,
        candidate_id=None if candidate is None else candidate.candidate_id,
        requested_groups=capture.requested_groups if identity_status == "matched" else frozenset(),
        obtained_groups=capture.obtained_groups if identity_status == "matched" else frozenset(),
    )


def _timed_q0_selection(
    select: Callable[[str, str | None], QualityRecognitionOutcome | None],
    utterance_id: str,
    general_fallback_text: str | None,
) -> QualityRecognitionOutcome | None:
    """Select Q0, timing the session's wait and marking when it returned."""

    with timing_ledger.span("q0_wait"):
        outcome = select(utterance_id, general_fallback_text)
    timing_ledger.mark("q0_consumed")
    return outcome


def _context_captured_event(
    outcome: CaptureOutcome,
    *,
    invalidation_status: str = "not_started",
    invalidation_running: bool = False,
    invalidation_counts: tuple[tuple[str, int], ...] = (),
) -> ContextCaptured:
    snapshot = outcome.snapshot
    return ContextCaptured(
        utterance_id=snapshot.utterance_id,
        source=outcome.source,
        snapshot_id=snapshot.snapshot_id,
        requested_groups=outcome.requested_groups,
        obtained_groups=outcome.obtained_groups,
        capture_duration_ms=snapshot.capture_duration_ms,
        barrier_wait_ms=outcome.wait_ms,
        environment_generation=snapshot.environment_generation,
        voice_muffin_state_epoch=snapshot.voice_muffin_state_epoch,
        consistency=replace(
            snapshot.consistency,
            details=tuple(_stable_detail_code(value) for value in snapshot.consistency.details),
        ),
        unavailable_fields=snapshot.quality.unavailable_fields,
        permission_denied_fields=snapshot.quality.permission_denied_fields,
        approximate_fields=snapshot.quality.approximate_fields,
        truncated_fields=_truncated_fields(snapshot),
        errors=tuple(_stable_detail_code(value) for value in snapshot.quality.errors),
        error_details=snapshot.quality.errors,
        hints=snapshot.quality.hints,
        invalidation_status=invalidation_status,
        invalidation_running=invalidation_running,
        invalidation_counts=invalidation_counts,
        recognition_strategy=snapshot.voice_muffin.recognition_strategy,
        mic_state=snapshot.voice_muffin.mic_state,
        caret=snapshot.quality.caret,
        # Password classification is evidence only and never controls capture,
        # projection, redaction, or execution (AGENTS.md observe-only rule).
        is_password=(
            None if snapshot.focus is None else snapshot.focus.is_password
        ),
    )


def _truncated_fields(snapshot: ContextSnapshot) -> tuple[str, ...]:
    fields: list[str] = []
    if snapshot.selection is not None and snapshot.selection.text_truncated:
        fields.append("selection.text")
    if snapshot.document is not None and snapshot.document.full_text_truncated:
        fields.append("document.full_text")
    if snapshot.surrounding_text is not None:
        if snapshot.surrounding_text.before_truncated:
            fields.append("surrounding_text.before")
        if snapshot.surrounding_text.after_truncated:
            fields.append("surrounding_text.after")
    return tuple(fields)


def _execution_observation_event(
    result: ExecutionObservationResult,
    program: UtteranceProgram,
    endpoint_context: ContextSnapshot,
) -> ExecutionObservationCaptured:
    observation = result.observation
    return ExecutionObservationCaptured(
        utterance_id=program.utterance_id,
        program_id=program.program_id,
        parent_context_id=endpoint_context.snapshot_id,
        status=result.status,
        requested_fields=tuple(sorted(result.requirements.fields)),
        requested_groups=result.requirements.groups,
        required_fields=tuple(sorted(result.requirements.required_fields)),
        advisory_fields=tuple(sorted(result.requirements.advisory_fields)),
        obtained_fields=tuple(sorted(result.obtained_fields)),
        unavailable_required_fields=tuple(sorted(result.unavailable_required_fields)),
        unavailable_advisory_fields=tuple(sorted(result.unavailable_advisory_fields)),
        observed_after_step_index=(
            program.closed_commands[-1].index
            if observation is None
            else observation.observed_after_step_index
        ),
        environment_generation=(
            None if observation is None else observation.environment_generation
        ),
        directive_epoch=None if observation is None else observation.directive_epoch,
        captured_monotonic=(None if observation is None else observation.captured_monotonic),
        details=result.details,
        hints=result.hints,
    )


def _normalized_execution_counts(
    result: ExecutionResult,
    fallback_total_ops: int,
) -> tuple[int, int]:
    if result.total_ops is not None:
        return result.total_ops, result.executed_ops
    if result.status == "success":
        return fallback_total_ops, fallback_total_ops
    return (
        fallback_total_ops,
        min(fallback_total_ops, max(0, result.executed_ops)),
    )


def _program_effect_evidence(
    step_outcomes: Iterable[CommandProgramStepOutcome],
) -> EffectEvidence:
    evidence = {
        outcome.plan.effect_evidence
        for outcome in step_outcomes
        if outcome.plan is not None
        and outcome.plan.effect_evidence is not EffectEvidence.NOT_APPLICABLE
    }
    if not evidence:
        return EffectEvidence.NOT_APPLICABLE
    if len(evidence) == 1:
        return next(iter(evidence))
    return EffectEvidence.INDETERMINATE


def _merge_effect_evidence(
    existing: EffectEvidence,
    added: EffectEvidence,
) -> EffectEvidence:
    if existing is EffectEvidence.NOT_APPLICABLE:
        return added
    if added is EffectEvidence.NOT_APPLICABLE:
        return existing
    if existing is added:
        return existing
    return EffectEvidence.INDETERMINATE


def _mixed_text_plan_event(
    application: PreparedMixedTextApplication,
    delivery: TextDeliveryResult,
) -> PlanExecuted:
    request = application.guarded_text_request
    assert request is not None
    result = delivery.platform_result
    return PlanExecuted(
        utterance_id=application.identity.utterance_id,
        command_id="mixed_text",
        status=result.status,
        ops_summary="text(<redacted>)",
        plan_ms=0.0,
        execute_ms=0.0,
        details=result.details,
        platform_ops_total=(1 if result.total_ops is None else result.total_ops),
        platform_ops_executed=result.executed_ops,
        effect_evidence=result.effect_evidence,
    )


def _effective_insertion_context_event(
    context: EffectiveInsertionContext,
    resolution: DictationContextResolution | None = None,
) -> EffectiveInsertionContextResolved:
    """Freeze the exact renderer context before later runtime state can move."""

    target = context.final_target
    return EffectiveInsertionContextResolved(
        utterance_id=context.identity.utterance_id,
        program_id=context.identity.program_id,
        final_target_evidence_id=context.final_target_evidence_id,
        source=context.source,
        left_text=context.left_text,
        right_text=context.right_text,
        left_quote_role=context.left_quote_role,
        left_edge=context.left_edge,
        right_edge=context.right_edge,
        left_object_barrier_applied=context.left_object_barrier_applied,
        right_object_barrier_applied=context.right_object_barrier_applied,
        replacing_selection=context.replacing_selection,
        left_context_source=context.left_context_source,
        right_context_source=context.right_context_source,
        left_text_reaches_document_start=(
            context.left_text_reaches_document_start
        ),
        right_text_reaches_document_end=(
            context.right_text_reaches_document_end
        ),
        left_text_truncated=context.left_text_truncated,
        right_text_truncated=context.right_text_truncated,
        is_password=target.password,
        editable=target.editable,
        target_reliability=target.reliability,
        capture_diagnostics=context.capture_diagnostics,
        resolution_mode=None if resolution is None else resolution.mode,
        resolution_reason=None if resolution is None else resolution.reason,
        continuity_unavailable_reason=(
            None if resolution is None else resolution.unavailable_reason
        ),
        continuity_chain_id=None if resolution is None else resolution.chain_id,
        continuity_source_utterance_id=(
            None if resolution is None else resolution.source_utterance_id
        ),
    )


def _replace_mixed_text_terminal_events(
    events: tuple[RuntimeEvent, ...],
    mixed_event: MixedTextConsumed,
    program_event: CommandProgramOutcome,
    *,
    insertion_context: EffectiveInsertionContext | None,
    dictation_context_resolution: DictationContextResolution | None,
    text_plan_event: PlanExecuted | None,
) -> tuple[RuntimeEvent, ...]:
    replaced: list[RuntimeEvent] = []
    for event in events:
        if isinstance(event, MixedTextConsumed):
            if text_plan_event is not None:
                replaced.append(text_plan_event)
            replaced.append(mixed_event)
        elif (
            isinstance(event, EffectiveInsertionContextResolved)
            and insertion_context is not None
        ):
            # A stale continuity lease can select a separately rendered
            # fallback after this event was first assembled.
            replaced.append(
                _effective_insertion_context_event(insertion_context, dictation_context_resolution)
            )
        elif isinstance(event, CommandProgramOutcome):
            replaced.append(program_event)
        else:
            replaced.append(event)
    return tuple(replaced)


def _has_platform_ops(ops: Iterable[ExecutionOp]) -> bool:
    return any(_is_platform_affecting(op) for op in ops)


def _pointer_action_name(action: PointerAction | GridAction) -> str:
    """Name an overlay pointer effect the way GridEvent already spells it."""
    return "move" if action.kind == "move" else f"{action.button}:{action.click_count}"


def _show_click_status(
    preparation: ShowClickPreparation,
    execution: ExecutionResult | None,
) -> Literal["success", "refused", "partial_failure", "error"]:
    if preparation.preflight.status != "valid" or execution is None:
        return "refused"
    if (
        execution.status == "success"
        and execution.executed_ops == 1
        and execution.total_ops in {None, 1}
    ):
        return "success"
    if (
        execution.executed_ops > 0
        or execution.effect_evidence is EffectEvidence.INDETERMINATE
    ):
        return "partial_failure"
    if execution.status in {
        "precondition_failed",
        "unsupported",
        "interrupted",
        "permission_denied",
        "target_disappeared",
    }:
        return "refused"
    return "error"


class _SessionSamplerHost:
    """Sampler view of the session: chain evidence, holds, and publication."""

    def __init__(self, session: CommandSession) -> None:
        self._session = session
        self._chain: DictationContextChain | None = None

    def chain_state(self) -> ChainState:
        chain = self._session._dictation_context_chain
        self._chain = chain
        return self._session._context_status_chain_state(chain)

    def last_status_event(self) -> ContextStatusChanged | None:
        with self._session._context_status_lock:
            return self._session._last_context_status_event

    def publish(self, event: ContextStatusChanged) -> None:
        # A generation notice carries no evidence and is never the last status.
        if event.source in RECORDED_SOURCES:
            self._session._record_context_status(event, self._chain)
        self._session._emit(event)

    def holds(self) -> tuple[str, ...]:
        """Read every non-speech hold from live session state (M123 refinement)."""

        session = self._session
        holds: list[str] = []
        if session._pending_counter.count > 0:
            holds.append("pending")
        voice_muffin = session._state_store.snapshot().voice_muffin
        if voice_muffin.show_mode != "off":
            holds.append("show")
        if session._grid_controller.admission() is not None:
            holds.append("grid")
        if voice_muffin.mic_state != "awake":
            holds.append("asleep")
        return tuple(holds)


def _privacy_safe_runtime_event(
    event: RuntimeEvent,
    *,
    policy: SensitiveDebugPolicy,
    snapshot: ContextSnapshot | None,
) -> RuntimeEvent:
    if isinstance(event, FormattingDisputeResolved):
        # Explicit transcript preferences apply; password signals remain observe-only.
        if _transcript_text_allowed(policy, snapshot):
            return event
        return replace(event, general_text="", bias_text="", quality_text=None, payload_text=None)
    if isinstance(event, QualityCommandFallbackResolved):
        # Match the explicit transcript opt-out; password classification never hides evidence.
        if _transcript_text_allowed(policy, snapshot):
            return event
        return replace(event, fast_text="", quality_text=None, payload_text=None)
    if isinstance(event, TextTargetResolutionObserved):
        # Password classification is observe-only; only an explicit text opt-out applies.
        return (
            event
            if _transcript_text_allowed(policy, snapshot)
            else replace(event, diagnostics=event.diagnostics.without_text())
        )
    if isinstance(event, UtteranceRecognized):
        metadata = transcript_metadata(event.text)
        debug_text = transcript_for_debug(event.text, policy, snapshot) or ""
        trace = event.text_trace
        return replace(
            event,
            text=debug_text,
            text_length=metadata.length,
            text_character_classes=metadata.character_classes,
            detail=(event.detail if _transcript_text_allowed(policy, snapshot)
                    else event.status if event.detail else None),
            model_options=(event.model_options if _transcript_text_allowed(policy, snapshot) else ()),
            text_trace=(
                trace
                if trace is None or _transcript_text_allowed(policy, snapshot)
                else trace.redacted_copy()
            ),
        )
    if isinstance(event, QualityRecognitionResolved):
        metadata = transcript_metadata(event.text)
        trace = event.provider_text_trace
        return replace(
            event,
            text=transcript_for_debug(event.text, policy, snapshot),
            text_length=metadata.length,
            text_character_classes=metadata.character_classes,
            detail=(event.detail if _transcript_text_allowed(policy, snapshot)
                    else f"{event.status}:{event.use}" if event.detail else None),
            provider_text_trace=(
                trace
                if trace is None or _transcript_text_allowed(policy, snapshot)
                else trace.redacted_copy()
            ),
        )
    if isinstance(event, QualityRecognitionSuppressed):
        trace = event.provider_text_trace
        return replace(
            event,
            detail=(event.detail if _transcript_text_allowed(policy, snapshot)
                    else event.status if event.detail else None),
            provider_text_trace=(
                trace
                if trace is None or _transcript_text_allowed(policy, snapshot)
                else trace.redacted_copy()
            ),
        )
    if isinstance(event, CommandRejected):
        metadata = transcript_metadata(event.text)
        rejected_value_metadata = transcript_metadata(
            event.rejected_slot_value
        )
        diagnostic_text_allowed = _transcript_text_allowed(policy, snapshot)
        return replace(
            event,
            text=transcript_for_debug(event.text, policy, snapshot) or "",
            text_length=metadata.length,
            text_character_classes=metadata.character_classes,
            # Rejection details contain the resolver's actual decision evidence;
            # keep it in opted-in local diagnostics instead of reducing it to the code.
            details=(
                event.details
                if diagnostic_text_allowed
                else event.reason if event.details else ""
            ),
            rejected_slot_value=transcript_for_debug(
                event.rejected_slot_value,
                policy,
                snapshot,
            ),
            rejected_slot_value_length=rejected_value_metadata.length,
        )
    if isinstance(event, CommandMatched):
        return replace(
            event,
            diagnostic_repaired_text=transcript_for_debug(
                event.diagnostic_repaired_text,
                policy,
                snapshot,
            ),
            slot_values=_privacy_safe_slot_values(
                event.slot_values,
                policy=policy,
                snapshot=snapshot,
            ),
            ranked_alternatives=tuple(
                replace(
                    match,
                    slot_values=_privacy_safe_slot_values(
                        match.slot_values,
                        policy=policy,
                        snapshot=snapshot,
                    ),
                    repairs=_privacy_safe_repairs(
                        match.repairs,
                        policy=policy,
                        snapshot=snapshot,
                    ),
                )
                for match in event.ranked_alternatives
            ),
            repairs=_privacy_safe_repairs(
                event.repairs,
                policy=policy,
                snapshot=snapshot,
            ),
        )
    if isinstance(event, CommandProgramResolved):
        return replace(
            event,
            steps=tuple(
                replace(
                    step,
                    slot_values=_privacy_safe_slot_values(
                        step.slot_values,
                        policy=policy,
                        snapshot=snapshot,
                    ),
                    repairs=_privacy_safe_repairs(
                        step.repairs,
                        policy=policy,
                        snapshot=snapshot,
                    ),
                )
                for step in event.steps
            ),
            directives=tuple(
                replace(
                    step,
                    repairs=_privacy_safe_repairs(
                        step.repairs,
                        policy=policy,
                        snapshot=snapshot,
                    ),
                )
                for step in event.directives
            ),
            details=(event.details if _transcript_text_allowed(policy, snapshot)
                     else event.reason if event.details else ""),
        )
    if isinstance(event, ExecutionObservationCaptured):
        return replace(
            event,
            details=(
                event.details
                if _transcript_text_allowed(policy, snapshot)
                else event.status if event.details else ""
            ),
        )
    if isinstance(event, EffectiveInsertionContextResolved):
        expose_text = _transcript_text_allowed(policy, snapshot)
        diagnostics = event.capture_diagnostics
        if diagnostics is not None and not expose_text:
            diagnostics = replace(
                diagnostics,
                quality=replace(
                    diagnostics.quality,
                    errors=tuple(_stable_detail_code(value) for value in diagnostics.quality.errors),
                ),
            )
        return replace(
            event,
            capture_diagnostics=diagnostics,
            left_text=transcript_for_debug(
                event.left_text,
                policy,
                snapshot,
            )
            or "",
            right_text=transcript_for_debug(
                event.right_text,
                policy,
                snapshot,
            )
            or "",
            text_redacted=not expose_text,
        )
    if isinstance(event, PlanExecuted):
        # A status alone cannot distinguish incomplete input from an exception;
        # retain the backend's reason in local mixed-text diagnostics.
        if _transcript_text_allowed(policy, snapshot):
            return event
        # Selection diagnostics retain exact local evidence so counter races
        # and semantic target mismatches remain diagnosable (see AGENTS.md).
        if (
            "operation=select_text_range" in event.details
            or "continuity_" in event.details
        ):
            return event
        return replace(event, details=event.status if event.details else "")
    if isinstance(event, CommandProgramStepOutcome):
        return replace(event, details=(event.details if _transcript_text_allowed(policy, snapshot)
                                       else event.status if event.details else ""))
    if isinstance(event, CommandProgramOutcome):
        return replace(
            event,
            details=(event.details if _transcript_text_allowed(policy, snapshot)
                     else event.failure_reason or event.status if event.details else ""),
        )
    if isinstance(event, RecognitionArbitrated):
        return replace(
            event,
            candidate_directive_repairs=tuple(
                (
                    source,
                    _privacy_safe_repairs(
                        repairs,
                        policy=policy,
                        snapshot=snapshot,
                    ),
                )
                for source, repairs in event.candidate_directive_repairs
            ),
        )
    if isinstance(event, MixedTextConsumed):
        expose_text = _transcript_text_allowed(policy, snapshot)
        return replace(
            event,
            details=event.details if expose_text else event.status if event.details else "",
            # Exception messages may contain text; an explicit diagnostic opt-out
            # still keeps the structured termination reason, not the message.
            text_delivery_details=event.text_delivery_details if expose_text else "",
            diagnostic_rendered_text=transcript_for_debug(
                event.diagnostic_rendered_text,
                policy,
                snapshot,
            ),
            directive_timeline_steps=tuple(
                (
                    step
                    if expose_text
                    else replace(
                        step,
                        matched_phrase="redacted",
                        repairs=tuple(
                            ("redacted", "repaired")
                            for _ in step.repairs
                        ),
                    )
                )
                for step in event.directive_timeline_steps
            ),
            directive_timeline_segments=tuple(
                (
                    segment
                    if expose_text
                    else replace(
                        segment,
                        diagnostic_text="redacted",
                        escaped_tokens=tuple(
                            (index, "redacted")
                            for index, _ in segment.escaped_tokens
                        ),
                    )
                )
                for segment in event.directive_timeline_segments
            ),
        )
    if isinstance(event, LastDictationRecorded):
        return replace(
            event,
            diagnostic_visible_text=transcript_for_debug(
                event.diagnostic_visible_text,
                policy,
                snapshot,
            ),
            diagnostic_intrinsic_text=transcript_for_debug(
                event.diagnostic_intrinsic_text,
                policy,
                snapshot,
            ),
        )
    if isinstance(event, DictationContinuity):
        expose_text = _transcript_text_allowed(policy, snapshot)
        return replace(
            event,
            tail_before=transcript_for_debug(
                event.tail_before,
                policy,
                snapshot,
            )
            or "",
            effective_left=transcript_for_debug(
                event.effective_left,
                policy,
                snapshot,
            )
            or "",
            rendered=transcript_for_debug(
                event.rendered,
                policy,
                snapshot,
            )
            or "",
            tail_after=transcript_for_debug(
                event.tail_after,
                policy,
                snapshot,
            )
            or "",
            text_redacted=not expose_text,
        )
    if isinstance(event, PreviousDictationCommandResolved):
        return replace(
            event,
            diagnostic_expected_text=transcript_for_debug(
                event.diagnostic_expected_text,
                policy,
                snapshot,
            ),
            diagnostic_readback_texts=tuple(
                transcript_for_debug(value, policy, snapshot)
                for value in event.diagnostic_readback_texts
            ),
            diagnostic_before_tail=transcript_for_debug(
                event.diagnostic_before_tail,
                policy,
                snapshot,
            ),
        )
    if isinstance(event, UtteranceOutcome):
        metadata = transcript_metadata(event.text)
        return replace(
            event,
            text=transcript_for_debug(event.text, policy, snapshot) or "",
            text_length=metadata.length,
            text_character_classes=metadata.character_classes,
            details=(event.details if _transcript_text_allowed(policy, snapshot)
                     else event.status if event.details else ""),
        )
    return event


def _privacy_safe_slot_values(
    values: object,
    *,
    policy: SensitiveDebugPolicy,
    snapshot: ContextSnapshot | None,
) -> MappingProxyType[str, object]:
    if not hasattr(values, "items"):
        return MappingProxyType({})
    items = values.items()
    return MappingProxyType(
        {
            str(name): _privacy_safe_slot_value(
                value,
                policy=policy,
                snapshot=snapshot,
            )
            for name, value in items
        }
    )


def _privacy_safe_slot_value(
    value: object,
    *,
    policy: SensitiveDebugPolicy,
    snapshot: ContextSnapshot | None,
) -> object:
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        # Literal choice outputs must stay visible when exact-text diagnostics are enabled.
        if _transcript_text_allowed(policy, snapshot):
            return value
        metadata = transcript_metadata(value)
        return ("redacted_text", metadata.length, metadata.character_classes)
    if isinstance(value, tuple):
        text_values = tuple(item for item in value if isinstance(item, str))
        if len(text_values) == len(value):
            if _transcript_text_allowed(policy, snapshot):
                return value
            metadata = transcript_metadata(" ".join(text_values))
            return (
                "redacted_token_sequence",
                len(value),
                metadata.length,
                metadata.character_classes,
            )
    if isinstance(value, CharacterSequence):
        letters = sum(character.isalpha() for character in value.characters)
        digits = sum(character.isdigit() for character in value.characters)
        symbols = len(value.characters) - letters - digits
        local_modifiers = sum(item.kind == "local_modifier" for item in value.items)
        safe: dict[str, object] = {
            "kind": "character_sequence",
            "item_count": len(value.items),
            "character_count": len(value.characters),
            "local_modifier_count": local_modifiers,
            "letter_count": letters,
            "digit_count": digits,
            "symbol_count": symbols,
            "output_length": len(value.characters),
        }
        if transcript_for_debug("ordered-items", policy, snapshot):
            safe["ordered_item_ids"] = tuple(item.stable_id for item in value.items)
            safe["characters"] = value.characters
        return MappingProxyType(safe)
    if isinstance(value, ResolvedTextTarget):
        source_length = max(value.source_text_length, value.end_offset)
        text_metadata = transcript_metadata(value.text)
        signature = value.signature
        lease = value.continuity_lease
        # Keep the bounded text/signature alongside offsets, so Copy can explain
        # a relocation or read-back mismatch without relying on another event.
        text_fields: dict[str, object] = {}
        if _transcript_text_allowed(policy, snapshot):
            text_fields = {
                "target_text": value.text,
                "context_before": value.context_before,
                "context_after": value.context_after,
                "signature_raw_text": None if signature is None else signature.raw_text,
                "signature_normalized_text": None if signature is None else signature.normalized_text,
            }
        return MappingProxyType(
            {
                **text_fields,
                "kind": "resolved_text_target",
                "source": value.source,
                "source_segment": value.source_segment,
                "evidence": value.evidence,
                "captured_continuity_decision": (
                    "continuity"
                    if value.source == "dictation_continuity"
                    else "captured"
                ),
                "overlap_status": value.overlap_status,
                "target_start": value.start_offset,
                "target_end": value.end_offset,
                "target_text_length": text_metadata.length,
                "target_character_classes": text_metadata.character_classes,
                "occurrence_index": value.occurrence_index,
                "total_occurrences": value.total_occurrences,
                "anchor_start": value.anchor_start_offset,
                "anchor_end": value.anchor_end_offset,
                "anchor_collapsed": value.anchor_collapsed,
                "anchor_edge": value.anchor_edge,
                "direction": value.direction,
                "boundary_distance": value.boundary_distance,
                "match_strategy": value.match_strategy,
                "source_text_length": value.source_text_length,
                "context_before_length": len(value.context_before),
                "context_after_length": len(value.context_after),
                "context_before_truncated": (value.start_offset > len(value.context_before)),
                "context_after_truncated": (
                    source_length - value.end_offset > len(value.context_after)
                ),
                "gap_before": value.gap_before,
                "gap_after": value.gap_after,
                "focus_ref_backend": (None if value.focus_ref is None else value.focus_ref.backend),
                "focus_ref_id": (None if value.focus_ref is None else value.focus_ref.opaque_id),
                "signature_present": value.signature is not None,
                "signature_left_complete": (
                    None if signature is None else signature.left_complete
                ),
                "signature_right_complete": (
                    None if signature is None else signature.right_complete
                ),
                "chain_id": None if lease is None else lease.chain_id,
                "source_utterance_id": (
                    None if lease is None else lease.source_utterance_id
                ),
                "retained_tail": None if lease is None else lease.retained_tail,
                "expected_foreground_count": (
                    None if lease is None else lease.expected_foreground_count
                ),
                "expected_keyboard_count": (
                    None if lease is None else lease.expected_keyboard_count
                ),
                "expected_mouse_button_count": (
                    None if lease is None else lease.expected_mouse_button_count
                ),
                "estimated_target_start": value.estimated_target_start,
                "estimated_target_end": value.estimated_target_end,
                "estimated_anchor_start": value.estimated_anchor_start,
                "estimated_anchor_end": value.estimated_anchor_end,
            }
        )
    if isinstance(value, ResolvedWindowTarget):
        app_metadata = transcript_metadata(value.app_name)
        title_metadata = transcript_metadata(value.title)
        return MappingProxyType(
            {
                **({"title": value.title, "app_name": value.app_name,
                    "spoken_tokens": value.spoken_tokens,
                    "spoken_form_provenance": value.spoken_form_provenance}
                   if _transcript_text_allowed(policy, snapshot) else {}),
                "kind": "resolved_window_target",
                "ref_backend": value.ref.backend,
                "ref_id": value.ref.opaque_id,
                "app_name_length": app_metadata.length,
                "app_name_character_classes": app_metadata.character_classes,
                "title_length": title_metadata.length,
                "title_character_classes": title_metadata.character_classes,
                "score": value.score,
                "spoken_token_count": len(value.spoken_tokens),
                "spoken_form_provenance_count": len(value.spoken_form_provenance),
                "tie_break_class": value.tie_break_class,
                "preference_details": value.preference_details,
            }
        )
    return ("redacted_value", type(value).__name__)


def _privacy_safe_repairs(
    repairs: tuple[InterpretationRepair, ...],
    *,
    policy: SensitiveDebugPolicy,
    snapshot: ContextSnapshot | None,
) -> tuple[InterpretationRepair, ...]:
    if _transcript_text_allowed(policy, snapshot):
        return repairs
    return tuple(
        replace(
            repair,
            observed_tokens=("redacted",) * len(repair.observed_tokens),
            canonical_tokens=tuple(
                "redacted" if observed == canonical else "repaired"
                for observed, canonical in zip(
                    repair.observed_tokens,
                    repair.canonical_tokens,
                    strict=True,
                )
            ),
        )
        for repair in repairs
    )


def _transcript_text_allowed(
    policy: SensitiveDebugPolicy,
    snapshot: ContextSnapshot | None,
) -> bool:
    # Only the explicit output setting controls visibility. Missing snapshots
    # and observe-only password classification do not erase existing evidence.
    return transcript_for_debug("allowed", policy, snapshot) == "allowed"


def _stable_detail_code(value: str) -> str:
    if not isinstance(value, str):
        return "invalid_detail"
    code = value.split(":", 1)[0].strip()
    bounded = code[:96]
    if (
        bounded
        and bounded.isascii()
        and bounded[0].islower()
        and all(
            character.islower() or character.isdigit() or character in {"_", ".", "-"}
            for character in bounded
        )
    ):
        return bounded
    return "redacted_detail"


def _readback_may_still_be_processing(
    expected: str,
    observed: str | None,
) -> bool:
    return observed is not None and expected.endswith(observed)


def _durable_utterance_outcome(
    outcome: UtteranceOutcome,
) -> UtteranceOutcome:
    metadata = transcript_metadata(outcome.text)
    return replace(
        outcome,
        text="",
        text_length=metadata.length,
        text_character_classes=metadata.character_classes,
        details=outcome.status if outcome.details else "",
    )


def _durable_command_history(
    outcome: CommandOutcome | CommandProgramOutcome | None,
) -> CommandOutcome | CommandProgramOutcome | None:
    if isinstance(outcome, CommandOutcome):
        return replace(
            outcome,
            details=outcome.status if outcome.details else "",
        )
    if isinstance(outcome, CommandProgramOutcome):
        return _durable_program_outcome(outcome)
    return None


def _durable_plan_history(
    outcome: PlanOutcome | CommandProgramOutcome | None,
) -> PlanOutcome | CommandProgramOutcome | None:
    if isinstance(outcome, PlanOutcome):
        return replace(
            outcome,
            details=outcome.status if outcome.details else "",
        )
    if isinstance(outcome, CommandProgramOutcome):
        return _durable_program_outcome(outcome)
    return None


def _durable_program_outcome(
    outcome: CommandProgramOutcome,
) -> CommandProgramOutcome:
    return replace(
        outcome,
        step_outcomes=tuple(
            replace(
                step,
                details=step.status if step.details else "",
                plan=(
                    None
                    if step.plan is None
                    else replace(
                        step.plan,
                        details=(step.plan.status if step.plan.details else ""),
                    )
                ),
            )
            for step in outcome.step_outcomes
        ),
        details=(outcome.failure_reason or outcome.status if outcome.details else ""),
    )


def _dictation_relevant_counts(
    counts: DictationInputCounts | None,
) -> tuple[tuple[str, int], ...]:
    if counts is None:
        return ()
    return (
        ("foreground", counts.foreground),
        ("keyboard", counts.keyboard),
        ("mouse_button", counts.mouse_button),
    )


def _continuity_counter_change_reason(
    expected: DictationInputCounts,
    current: DictationInputCounts,
) -> str | None:
    if expected.foreground != current.foreground:
        return "continuity_foreground_counter_changed"
    if expected.keyboard != current.keyboard:
        return "continuity_keyboard_counter_changed"
    if expected.mouse_button != current.mouse_button:
        return "continuity_mouse_button_counter_changed"
    return None


def _dictation_count_summary(counts: DictationInputCounts) -> str:
    return (
        f"foreground:{counts.foreground},keyboard:{counts.keyboard},"
        f"mouse_button:{counts.mouse_button}"
    )


def _continuity_lease_count_summary(lease: DictationContinuityLease) -> str:
    return (
        f"foreground:{lease.expected_foreground_count},"
        f"keyboard:{lease.expected_keyboard_count},"
        f"mouse_button:{lease.expected_mouse_button_count}"
    )


def _contains_continuity_selection(plan: ActionPlan) -> bool:
    return any(
        isinstance(op, OpSelectText) and op.target.continuity_lease is not None
        for op in plan.ops
    )


def _program_step_may_have_affected_platform(
    outcome: CommandProgramStepOutcome,
) -> bool:
    return (
        outcome.platform_ops_executed > 0
        or (
            outcome.plan is not None
            and outcome.plan.effect_evidence
            is EffectEvidence.INDETERMINATE
        )
    )


def _dictation_wheel_delta(
    before: DictationInputCounts | None,
    after: DictationInputCounts | None,
) -> int:
    if before is None or after is None:
        return 0
    return after.mouse_wheel - before.mouse_wheel


def _exception_details(exc: BaseException) -> str:
    return stable_exception_code(exc)


def _correction_chooser_rows(
    text: str, result: CorrectionCandidates,
) -> tuple[tuple[str, ...], tuple[CorrectionChooserRow, ...], CorrectionChooserColumnView | None]:
    """Labels and rows for the chooser: numbered sentences, or whole-column alternatives (C93)."""
    if result.view != "column":
        labels = numbered_labels(len(result.candidates))
        return labels, tuple(
            CorrectionChooserRow(index, label, candidate.resulting_text,
                                 candidate.resulting_span,
                                 _correction_row_source(candidate.kind))
            for index, (label, candidate) in enumerate(zip(labels, result.candidates, strict=True))
        ), None
    rows: list[CorrectionChooserRow] = []
    for column in result.columns:
        for index in column.rows:
            candidate = result.candidates[index]
            display = column_row_display(text, column, candidate)
            rows.append(CorrectionChooserRow(
                index, result.labels[index], display.text, display.changed_span,
                _correction_row_source(candidate.kind),
            ))
    view = CorrectionChooserColumnView(
        text, tuple(CorrectionChooserColumn(column.span, column.rows) for column in result.columns),
    )
    return result.labels, tuple(rows), view


def _correction_row_source(kind: CandidateKind) -> CorrectionSource:
    # The one kind-to-tag mapping: a catalog `variant` reads as "spelling" to
    # the user and a shipped `sound_alike` as "sound-alike"; every other kind
    # is its own tag.
    if kind == "variant":
        return "spelling"
    if kind == "sound_alike":
        return "sound-alike"
    return kind


def _correction_capture_context(
    surrounding: SurroundingTextContext | None,
    source: Literal["record", "selection"],
    visible_text: str,
    intrinsic_start: int,
    intrinsic_end: int,
) -> LexiconScoringContext:
    """Surrounding text for a `correct that` without retained evidence (M132).

    Used only when the text must be anchored exactly: a standing selection the
    provider reports as selected, or a record the caret still sits right after.
    Anything less certain yields no context rather than misplaced words.
    """

    if surrounding is None:
        return LexiconScoringContext()
    inner_before = visible_text[:intrinsic_start]
    inner_after = visible_text[intrinsic_end:]
    if source == "selection":
        if surrounding.selected != visible_text:
            return LexiconScoringContext()
        before = surrounding.before + inner_before
        after = inner_after + surrounding.after
    else:
        if surrounding.selected or not surrounding.before.endswith(visible_text):
            return LexiconScoringContext()
        before = surrounding.before[: len(surrounding.before) - len(visible_text)] + inner_before
        after = inner_after + surrounding.after
    if not before and not after:
        return LexiconScoringContext()
    return LexiconScoringContext.bounded(before, after, "captured")


def _correction_debug_candidates(offer: CorrectionOffer) -> tuple[dict[str, object], ...]:
    """Displayed rows for one `corrections-debug.jsonl` line, with exact texts."""

    return tuple(
        {
            "index": index,
            "label": label,
            "kind": candidate.kind,
            "final_span": list(candidate.final_span),
            "expected_visible": candidate.expected_visible,
            "applied_text": candidate.applied_text,
            "score": candidate.score,
            "learning": [
                {
                    "key": identity.key,
                    "heard": identity.heard,
                    "heard_source": identity.heard_source,
                    "replacement": identity.replacement,
                    "span": list(identity.source_span),
                    "context": {
                        "near": list(identity.context.near),
                        "sentence": list(identity.context.sentence),
                        "far": list(identity.context.far),
                    },
                }
                for identity in candidate.learning
            ],
        }
        for index, (label, candidate) in enumerate(
            zip(offer.labels, offer.result.candidates, strict=True)
        )
    )


def _preferred_transcription_candidate(
    candidates: tuple[RecognitionCandidate, ...],
) -> RecognitionCandidate:
    if not candidates:
        raise ValueError("a transcription candidate is required")
    return next(
        (candidate for candidate in candidates if candidate.source == "general"),
        candidates[0],
    )


def _consume_mixed_text_handoff(
    *,
    consumer: MixedTextConsumer,
    consumer_id: str,
    directive_interpreter: DirectiveStateInterpreter,
    configuration_generation: str,
    state_transaction_id: str,
    identity: ProgramExecutionIdentity,
    program_form: Literal[
        "closed_commands",
        "open_tail_command_payload",
        "directive_prefix",
        "directive_prefix_payload",
        "plain_payload",
    ],
    endpoint_context: ContextSnapshot,
    endpoint_capture: ContextCaptureReceipt,
    execution_observation: ExecutionObservation | None,
    directives: tuple[DirectiveStep, ...],
    payload: PayloadRecognition | None,
    handoff_kind: Literal[
        "complete_program",
        "persistent_after_payload_failure",
    ],
    discarded_one_shot_directive_ids: tuple[str, ...],
    fallback_reason: PayloadFallbackReason | None = None,
    fallback_disposition: PayloadFallbackDisposition | None = None,
    dictation_context_candidate: DictationContextCandidate | None = None,
) -> tuple[
    MixedTextOutcome | None,
    MixedTextConsumed | None,
    DirectiveTransitionProposal | None,
    PreparedMixedTextApplication | None,
]:
    directive_transition: DirectiveTransitionProposal | None = None
    directive_timeline: DirectiveTimeline | None = None
    prepared_application: PreparedMixedTextApplication | None = None
    failure_code: str | None = None
    number_decisions: tuple[NumberRenderDecision, ...] = ()
    try:
        directive_timeline = directive_interpreter.build_timeline(
            payload_text=None if payload is None else payload.text,
            leading=directives,
            before=endpoint_context.voice_muffin.directive_state,
            allow_inline=(
                payload is None
                or payload.declared_payload.owner
                in {"plain", "directive_prefix"}
            ),
        )
        handoff = MixedTextHandoff(
            identity=identity,
            endpoint_context=endpoint_context,
            endpoint_capture=endpoint_capture,
            execution_observation=execution_observation,
            directives=directives,
            payload=payload,
            handoff_kind=handoff_kind,
            directive_timeline=directive_timeline,
            state_transaction_id=state_transaction_id,
            dictation_context_candidate=dictation_context_candidate,
        )
        directive_transition = directive_interpreter.prepare_handoff(
            handoff,
            configuration_generation=configuration_generation,
        )
        handoff = replace(
            handoff,
            directive_transition=directive_transition,
        )
        prepare_method = getattr(consumer, "prepare_application", None)
        preparation_enabled = getattr(
            consumer,
            "application_preparation_enabled",
            True,
        )
        if callable(prepare_method) and preparation_enabled:
            preparation = prepare_method(handoff)
            if isinstance(preparation, PreparedMixedTextApplication):
                prepared_application = preparation
                if isinstance(preparation.proposal, TextInsertionProposal):
                    number_decisions = preparation.proposal.number_decisions
                outcome = MixedTextOutcome(
                    "success",
                    consumed=True,
                    committed=False,
                    details="mixed-text application prepared; commit pending",
                    transition_id=directive_transition.transition_id,
                    state_proposed=True,
                )
            elif isinstance(preparation, MixedTextPreparationFailure):
                failure_code = preparation.code
                number_decisions = preparation.number_decisions
                outcome = preparation.as_outcome()
            else:
                raise TypeError("consumer prepare_application returned an invalid result")
        else:
            outcome = consumer.consume(handoff)
            if not isinstance(outcome, MixedTextOutcome):
                raise TypeError("consumer returned a non-MixedTextOutcome value")
    except Exception as exc:
        failure_code = "consumer_exception"
        outcome = MixedTextOutcome(
            "error",
            consumed=False,
            committed=False,
            details=_exception_details(exc),
            terminal_stage="consumer",
            failure_code=failure_code,
        )
    failure_code = failure_code or outcome.failure_code
    # At preparation this is the primary variant; the terminal event replaces
    # these with whichever variant was actually inserted.
    prepared_basis = (
        None if prepared_application is None else prepared_application.render_basis
    )
    prepared_lexicon = None if prepared_basis is None else prepared_basis.lexicon_proposal
    event = MixedTextConsumed(
        utterance_id=identity.utterance_id,
        program_id=identity.program_id,
        consumer_id=consumer_id,
        status=outcome.status,
        directive_ids=tuple(step.directive_id for step in directives),
        payload_present=payload is not None,
        payload_source=None if payload is None else payload.source,
        execution_observation_present=execution_observation is not None,
        consumed=outcome.consumed,
        committed=outcome.committed,
        terminal_stage=outcome.terminal_stage,
        handoff_kind=handoff_kind,
        discarded_one_shot_directive_ids=discarded_one_shot_directive_ids,
        details=outcome.details,
        candidate_id=identity.candidate_id,
        program_source=identity.program_source,
        endpoint_context_id=identity.endpoint_context_id,
        endpoint_generation=identity.endpoint_generation,
        program_form=program_form,
        payload_owner=(None if payload is None else payload.declared_payload.owner),
        payload_text_policy=(None if payload is None else payload.declared_payload.text_policy),
        payload_text_length=0 if payload is None else len(payload.text),
        quality_status=(
            None
            if payload is None or payload.quality_outcome is None
            else payload.quality_outcome.status
        ),
        quality_use=(
            None
            if payload is None or payload.quality_outcome is None
            else payload.quality_outcome.use
        ),
        payload_fallback_reason=(fallback_reason if payload is None else payload.fallback_reason),
        payload_fallback_disposition=(
            fallback_disposition if payload is None else payload.fallback_disposition
        ),
        transition_id=(
            None if directive_transition is None else directive_transition.transition_id
        ),
        transition_proposed=directive_transition is not None,
        changed_directive_axes=(
            () if directive_transition is None else tuple(sorted(directive_transition.changed_axes))
        ),
        pending_one_shot_slots=(
            ()
            if directive_transition is None
            else tuple(sorted(directive_transition.pending_one_shot_slots))
        ),
        catalog_schema_version=(
            None
            if directive_transition is None
            else directive_transition.catalog_identity.schema_version
        ),
        catalog_locale=(
            None if directive_transition is None else directive_transition.catalog_identity.locale
        ),
        configuration_generation=(
            None if directive_transition is None else directive_transition.configuration_generation
        ),
        directive_state_before=(
            None
            if directive_transition is None
            else _directive_state_evidence(directive_transition.before)
        ),
        directive_state_effective=(
            None
            if directive_transition is None
            else _directive_state_evidence(directive_transition.effective_for_text)
        ),
        directive_timeline_steps=_directive_timeline_step_evidence(
            directive_timeline
        ),
        directive_timeline_segments=(
            _directive_timeline_segment_evidence(
                directive_timeline,
                directive_transition,
                payload,
            )
        ),
        render_status=(
            "failed"
            if outcome.terminal_stage == "render"
            and outcome.status != "success"
            else "not_requested"
        ),
        number_decisions=number_decisions,
        lexicon_status=None if prepared_lexicon is None else prepared_lexicon.status,
        lexicon_generation=(
            None if prepared_lexicon is None else prepared_lexicon.lexicon_generation or None
        ),
        lexicon_context_source=(
            None if prepared_lexicon is None else prepared_lexicon.context_source
        ),
        lexicon_elapsed_ms=None if prepared_lexicon is None else prepared_lexicon.elapsed_ms,
        lexicon_detail="" if prepared_lexicon is None else prepared_lexicon.detail,
        lexicon_decisions=(
            () if prepared_basis is None else prepared_basis.proposal.lexicon_decisions
        ),
        primary_failure_reason=(
            None
            if failure_code is None
            else f"mixed_text_{failure_code}"
        ),
        failure_code=failure_code,
    )
    return outcome, event, directive_transition, prepared_application


def _directive_state_evidence(state: DirectiveState) -> DirectiveStateEvidence:
    return DirectiveStateEvidence(
        schema_version=DIRECTIVE_STATE_SCHEMA_VERSION,
        caps=state.caps,
        next_token_case=state.next_token_case,
        word_join=state.word_join,
        suppress_next_boundary=state.suppress_next_boundary,
        next_number_style=state.next_number_style,
        literal_next=state.literal_next,
        active_origins=tuple(
            DirectiveStateOriginEvidence(
                state_slot=origin.state_slot,
                kind=origin.kind,
                origin_id=origin.origin_id,
            )
            for origin in state.provenance
        ),
    )


def _directive_timeline_step_evidence(
    timeline: DirectiveTimeline | None,
) -> tuple[DirectiveTimelineStepEvidence, ...]:
    if timeline is None:
        return ()
    evidence: list[DirectiveTimelineStepEvidence] = []
    for step in timeline.leading:
        evidence.append(
            _directive_step_evidence(
                step,
                position="leading",
                entry_index=None,
            )
        )
    for entry in timeline.entries:
        if not isinstance(entry, InlineDirectiveChain):
            continue
        for step in entry.steps:
            evidence.append(
                _directive_step_evidence(
                    step,
                    position="inline",
                    entry_index=entry.entry_index,
                )
            )
    return tuple(evidence)


def _directive_step_evidence(
    step: DirectiveStep,
    *,
    position: Literal["leading", "inline"],
    entry_index: int | None,
) -> DirectiveTimelineStepEvidence:
    return DirectiveTimelineStepEvidence(
        position=position,
        entry_index=entry_index,
        step_index=step.index,
        token_start=step.token_span.start,
        token_end=step.token_span.end,
        directive_id=step.directive_id,
        matched_phrase=step.matched_phrase or step.directive_id,
        repairs=tuple(
            (
                " ".join(repair.observed_tokens),
                " ".join(repair.canonical_tokens),
            )
            for repair in step.repairs
        ),
    )


def _directive_timeline_segment_evidence(
    timeline: DirectiveTimeline | None,
    transition: DirectiveTransitionProposal | None,
    payload: PayloadRecognition | None,
) -> tuple[DirectiveTimelineSegmentEvidence, ...]:
    if timeline is None or transition is None or payload is None:
        return ()
    tokens = payload.text.split(" ")
    states = {
        segment.entry_index: segment
        for segment in transition.effective_for_segments
    }
    evidence: list[DirectiveTimelineSegmentEvidence] = []
    for entry in timeline.entries:
        if not isinstance(entry, PayloadTextSegment):
            continue
        segment = states[entry.entry_index]
        evidence.append(
            DirectiveTimelineSegmentEvidence(
                entry_index=entry.entry_index,
                token_start=entry.token_span.start,
                token_end=entry.token_span.end,
                diagnostic_text=" ".join(
                    tokens[entry.token_span.start : entry.token_span.end]
                ),
                escaped_tokens=tuple(
                    (index, tokens[index])
                    for index in entry.escaped_token_indices
                ),
                effective_state_fingerprint=(
                    segment.effective_state_fingerprint
                ),
                effective_state=_directive_state_evidence(
                    segment.effective
                ),
            )
        )
    return tuple(evidence)


def _reject_quality_required_open_tail(
    resolution: TextResolution,
    program_resolution: ProgramResolution,
    payload_recognition: PayloadSelection,
) -> tuple[TextResolution, ProgramResolution]:
    program = program_resolution.program
    if (
        program is None
        or program.source != "command_bias"
        or program.open_tail_command is None
        or program.payload is None
    ):
        raise ValueError("quality-required rejection needs a command-bias open tail")
    if (
        isinstance(payload_recognition, PayloadRecognition)
        and payload_recognition.source == "quality"
    ):
        raise ValueError("a successful quality payload cannot take the fallback route")

    fallback = payload_recognition.fallback_reason or "quality_unavailable"
    details = (
        "command-bias open-tail routing requires a timely quality payload; "
        f"fallback_reason={fallback}"
    )
    step = replace(program.open_tail_command, action_plan=None)
    program = replace(program, open_tail_command=step)
    target_diagnostics = resolution.text_target_diagnostics
    if target_diagnostics is not None:
        # The fast phrase was never the final lookup query when quality admission failed.
        target_diagnostics = replace(
            target_diagnostics,
            query=None,
            query_length=0,
            normalized_query=None,
            search_status="not_attempted",
            search_scope="none",
            segments=(),
            target_source=None,
            target_start=None,
            target_end=None,
            detail_code="quality_payload_required",
            details=details,
        )
    return (
        replace(
            resolution,
            plan=None,
            rejection_reason="quality_payload_required",
            rejection_details=details,
            target_resolution_deferred=False,
            text_target_diagnostics=target_diagnostics,
        ),
        replace(
            program_resolution,
            program=program,
            reason="quality_payload_required",
            rejection_details=details,
        ),
    )


def _immediate_payload_selection(
    declared_payload: DeclaredPayload,
    fallback_reason: PayloadFallbackReason,
    identity: ProgramExecutionIdentity,
) -> PayloadSelection:
    disposition = _fallback_disposition(fallback_reason)
    if declared_payload.text_policy == "quality_required":
        return UnavailablePayload(
            declared_payload=declared_payload,
            fallback_reason=fallback_reason,
            quality_outcome=None,
            fallback_disposition=disposition,
        )
    return PayloadRecognition(
        text=declared_payload.fallback_text,
        source="general_fallback",
        quality_outcome=None,
        declared_payload=declared_payload,
        identity=identity,
        fallback_reason=fallback_reason,
        fallback_disposition=disposition,
    )


def _fallback_disposition(
    fallback_reason: PayloadFallbackReason,
) -> PayloadFallbackDisposition:
    if fallback_reason in {"timing_unavailable", "invalid_boundary"}:
        return "boundary_unavailable"
    if fallback_reason == "provider_unavailable":
        return "provider_absent"
    if fallback_reason == "q0_not_releasable":
        return "ticket_unavailable"
    if fallback_reason == "quality_deadline":
        return "late_suppressed"
    if fallback_reason == "cancelled":
        return "cancelled_before_selection"
    return "selection_error"


def _quality_fallback_reason(status: QualityStatus) -> PayloadFallbackReason:
    if status == "overflow":
        return "quality_overflow"
    if status == "no_text":
        return "quality_no_text"
    if status == "deadline_exceeded":
        return "quality_deadline"
    if status == "provider_error":
        return "quality_error"
    if status in {"disabled", "not_permitted", "stopped"}:
        return "provider_unavailable"
    return "cancelled"


def _candidate_directive_repairs(
    arbitration: ArbitrationResult,
) -> tuple[
    tuple[RecognitionSource, tuple[InterpretationRepair, ...]],
    ...,
]:
    evidence: list[tuple[RecognitionSource, tuple[InterpretationRepair, ...]]] = []
    for evaluation in arbitration.evaluations:
        program = evaluation.classified_program
        repairs = (
            ()
            if program is None
            else tuple(repair for step in program.directives for repair in step.repairs)
        )
        evidence.append((evaluation.candidate.source, repairs))
    return tuple(evidence)


def _program_resolution_event(
    utterance_id: str,
    candidate: RecognitionCandidate | None,
    resolution: ProgramResolution,
    *,
    endpoint_context_id: str = "",
    endpoint_generation: int = 0,
) -> CommandProgramResolved:
    program = resolution.program
    if program is not None:
        source = program.source
        selected_candidate_id = program.candidate_id
        endpoint_context_id = program.endpoint_context_id
        endpoint_generation = program.endpoint_generation
        command_steps = (
            program.closed_commands
            if program.open_tail_command is None
            else (program.open_tail_command,)
        )
        steps = tuple(
            CommandProgramStepSelected(
                step_index=step.index,
                command_id=step.command_id,
                token_start=step.token_span.start,
                token_end=step.token_span.end,
                risk=step.risk,
                plan_id=(None if step.action_plan is None else step.action_plan.plan_id),
                slot_values=step.slot_values,
                repairs=step.repairs,
            )
            for step in command_steps
        )
        directives = tuple(
            DirectiveProgramStepSelected(
                step_index=step.index,
                directive_id=step.directive_id,
                token_start=step.token_span.start,
                token_end=step.token_span.end,
                axis=step.axis,
                lifetime=step.lifetime,
                repairs=step.repairs,
            )
            for step in program.directives
        )
        payload = program.payload
    else:
        if candidate is None:
            raise ValueError("a rejected program event needs candidate provenance")
        source = candidate.source
        selected_candidate_id = candidate.candidate_id or recognition_candidate_id(
            utterance_id,
            candidate.source,
        )
        steps = ()
        directives = ()
        payload = None

    parsed = resolution.parse
    refusal = resolution.reserved_refusal
    return CommandProgramResolved(
        utterance_id=utterance_id,
        candidate_id=selected_candidate_id,
        source=source,
        status="selected" if program is not None else "rejected",
        reason=resolution.reason,
        program_id=None if program is None else program.program_id,
        endpoint_context_id=endpoint_context_id,
        endpoint_generation=endpoint_generation,
        step_count=0 if program is None else program.control_count,
        steps=steps,
        program_form=None if program is None else program.form,
        directives=directives,
        payload_owner=None if payload is None else payload.owner,
        payload_slot_name=None if payload is None else payload.slot_name,
        payload_token_start=(None if payload is None else payload.token_span.start),
        payload_token_end=None if payload is None else payload.token_span.end,
        payload_boundary_status=(None if payload is None else payload.boundary_status),
        payload_word_start_sample=(
            None
            if payload is None or payload.payload_word_span is None
            else payload.payload_word_span.start_sample
        ),
        payload_word_end_sample=(
            None
            if payload is None or payload.payload_word_span is None
            else payload.payload_word_span.end_sample
        ),
        recognizer_input_start_sample=(
            None
            if payload is None or payload.recognizer_input_span is None
            else payload.recognizer_input_span.start_sample
        ),
        recognizer_input_end_sample=(
            None
            if payload is None or payload.recognizer_input_span is None
            else payload.recognizer_input_span.end_sample
        ),
        payload_text_policy=(None if payload is None else payload.text_policy),
        directive_consumer_required=resolution.directive_consumer_required,
        directive_consumer_available=resolution.directive_consumer_available,
        mixed_text_consumer_required=(resolution.mixed_text_consumer_required),
        mixed_text_consumer_available=(resolution.mixed_text_consumer_available),
        full_coverage=(program is not None or parsed.minimum_complete_steps is not None),
        complete_segmentations=parsed.complete_segmentations,
        resolved_programs=resolution.resolved_programs,
        equivalence_classes=resolution.equivalence_classes,
        parser_states_explored=parsed.states_explored,
        parser_path_high_water=parsed.path_high_water,
        parser_work_units=parsed.work_units,
        reserved_refusal_command_id=(
            None if refusal is None else refusal.command_id
        ),
        reserved_refusal_detail_code=(
            None if refusal is None else refusal.detail_code
        ),
        reserved_refusal_token_count=(
            0 if refusal is None else refusal.token_count
        ),
        reserved_refusal_item_count=(
            0 if refusal is None else refusal.item_count
        ),
        reserved_refusal_output_count=(
            0 if refusal is None else refusal.output_count
        ),
        details=resolution.rejection_details,
    )


def _program_step_outcome(
    program: UtteranceProgram,
    step: ClosedCommandStep,
    status: ProgramStepStatus,
    plan: PlanOutcome | None,
    details: str,
) -> CommandProgramStepOutcome:
    return CommandProgramStepOutcome(
        utterance_id=program.utterance_id,
        program_id=program.program_id,
        step_index=step.index,
        command_id=step.command_id,
        token_start=step.token_span.start,
        token_end=step.token_span.end,
        risk=step.risk,
        status=status,
        plan=plan,
        details=details,
    )


def _canonical_sample_count(event: SpeechEnd) -> int:
    frame_bytes = event.format.channels * event.format.sample_width_bytes
    if frame_bytes <= 0 or len(event.pcm) % frame_bytes:
        return 0
    return len(event.pcm) // frame_bytes


def _routing_mode_for_show_mode(mode: ShowMode) -> RecognitionRoutingMode:
    if mode == "off":
        return "normal"
    if mode == "transient":
        return "show_transient"
    if mode == "sticky":
        return "show_sticky"
    raise ValueError(f"unsupported Show mode: {mode!r}")


__all__ = [
    "CommandSession",
    "MicChangeAction",
    "PendingUtteranceCounter",
    "PendingUtteranceLease",
    "RecognizerAdapterFactory",
    "RecognizerFactory",
    "RecognizerLike",
    "SessionAlreadyStarted",
    "SessionStartCancelled",
    "SessionState",
    "SessionStopResult",
    "SpeechEndSource",
    "SpeechEventSource",
    "StartableSpeechEndSource",
    "StartableSpeechEventSource",
]
