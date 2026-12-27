# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import math
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol, TypeAlias

from voice_muffin.audio.spans import CanonicalUtteranceAudio
from voice_muffin.core.events import SpeechEnd, SpeechFrame, SpeechStart
from voice_muffin.recognition.casing import CasingRepair, emits_caseless_text
from voice_muffin.recognition.model import (
    TIMING_UNAVAILABLE_REASONS,
    AdapterFinalResult,
    AdapterTiming,
    BiasVocabularyMode,
    CandidateTiming,
    ImmediateSource,
    RecognitionCandidate,
    RecognitionCasingRepair,
    RecognitionOption,
    RecognitionRoutingMode,
    RecognitionStatus,
    RecognitionTextTrace,
    RecognitionTicket,
    RecognizerProfile,
    SourceRecognitionOutcome,
    StreamingRecognitionOutcome,
    TimedWord,
    TimingUnavailableReason,
    candidate_id,
    canonicalize_recognition_text,
    failed_recognition_outcome,
    unavailable_candidate_timing,
)
from voice_muffin.recognition.window_vocabulary import (
    DEFAULT_BIAS_CONTEXT_MAX_DYNAMIC_WORDS,
    ModelLexicon,
    PreparedBiasVocabulary,
    WindowVocabularyInput,
    initial_prepared_bias_vocabulary,
    prepare_bias_vocabulary,
    prepared_source_matches,
    prioritize_application_words,
)


class StreamingRecognizerAdapter(Protocol):
    """Recognizer-specific state owned exclusively by the streaming worker."""

    def start_utterance(self, profile: RecognizerProfile) -> None: ...

    def accept_audio(self, pcm: bytes) -> None: ...

    def finish_utterance(self) -> AdapterFinalResult: ...

    def abort_utterance(self) -> None: ...

    def close(self) -> None: ...


class BiasStreamingRecognizerAdapter(StreamingRecognizerAdapter, Protocol):
    """Optional bias operations invoked only by the command-bias worker."""

    @property
    def model_lexicon(self) -> ModelLexicon: ...

    def apply_bias_vocabulary(self, vocabulary: PreparedBiasVocabulary) -> None: ...


@dataclass(frozen=True)
class StreamingRecognitionDiagnostics:
    source: ImmediateSource
    queue_capacity: int
    queue_high_water_mark: int
    pending_frames: int
    accepted_frames: int
    frame_admission_failures: int
    # Callback-to-admission age for live frames only; intentional pre-roll is
    # tracked separately so it cannot masquerade as producer contention.
    producer_delay_ms_max: float
    pre_roll_frame_age_ms_max: float
    late_results_suppressed: int
    quarantined: bool
    worker_error: str | None
    bias_vocabulary_mode: BiasVocabularyMode | None = None
    bias_vocabulary_version: int | None = None
    bias_source_window_count: int = 0
    bias_dynamic_word_count: int = 0
    bias_omitted_oov_count: int = 0
    bias_truncated_count: int = 0
    bias_provider_locale: str | None = None
    bias_literal_candidate_count: int = 0
    bias_generated_candidate_count: int = 0
    bias_provenance_counts: tuple[tuple[str, int], ...] = ()
    bias_dynamic_cap_reached: bool = False
    bias_preparation_error: str | None = None

    @property
    def live_frame_delay_ms_max(self) -> float:
        return self.producer_delay_ms_max


@dataclass(frozen=True)
class MultiSourceFrameAdmission:
    results: tuple[tuple[ImmediateSource, bool], ...]

    @property
    def general_admitted(self) -> bool:
        return next(
            (admitted for source, admitted in self.results if source == "general"),
            False,
        )

    @property
    def any_admitted(self) -> bool:
        return any(admitted for _source, admitted in self.results)


@dataclass(frozen=True)
class MultiSourceRecognitionDiagnostics:
    configured_sources: tuple[ImmediateSource, ...]
    enabled_sources: tuple[ImmediateSource, ...]
    bias_vocabulary_mode: BiasVocabularyMode
    source_diagnostics: tuple[StreamingRecognitionDiagnostics, ...]
    transient_general_safety_veto: bool = False

    @property
    def queue_high_water_mark(self) -> int:
        return max(
            (value.queue_high_water_mark for value in self.source_diagnostics),
            default=0,
        )

    @property
    def frame_admission_failures(self) -> int:
        return sum(value.frame_admission_failures for value in self.source_diagnostics)

    @property
    def producer_delay_ms_max(self) -> float:
        return max(
            (value.producer_delay_ms_max for value in self.source_diagnostics),
            default=0.0,
        )

    @property
    def live_frame_delay_ms_max(self) -> float:
        return self.producer_delay_ms_max

    @property
    def pre_roll_frame_age_ms_max(self) -> float:
        return max(
            (value.pre_roll_frame_age_ms_max for value in self.source_diagnostics),
            default=0.0,
        )

    def for_source(
        self,
        source: ImmediateSource,
    ) -> StreamingRecognitionDiagnostics | None:
        return next(
            (value for value in self.source_diagnostics if value.source == source),
            None,
        )


@dataclass(frozen=True)
class _Begin:
    ticket: RecognitionTicket
    grammar: tuple[str, ...] | None = None


@dataclass(frozen=True)
class _Frame:
    event: SpeechFrame


@dataclass(frozen=True)
class _Finalize:
    event: SpeechEnd
    ticket: RecognitionTicket


@dataclass(frozen=True)
class _Abort:
    utterance_id: str
    status: RecognitionStatus
    detail: str


@dataclass(frozen=True)
class _Stop:
    pass


@dataclass(frozen=True)
class _PrepareVocabulary:
    pass


_STOP = _Stop()
_PREPARE_VOCABULARY = _PrepareVocabulary()
_Message: TypeAlias = _Begin | _Frame | _Finalize | _Abort | _Stop | _PrepareVocabulary


@dataclass
class _Admission:
    ticket: RecognitionTicket
    admitted_frames: int = 0
    admitted_audio_ms: float = 0.0
    terminal_enqueued: bool = False
    poisoned: RecognitionStatus | None = None


@dataclass
class _WorkerUtterance:
    ticket: RecognitionTicket
    frame_count: int = 0
    audio_duration_ms: float = 0.0
    decode_duration_ms: float = 0.0
    audio_bytes: int = 0


@dataclass
class _MultiSourceAdmission:
    ticket: RecognitionTicket
    lane_tickets: dict[ImmediateSource, RecognitionTicket]
    outcomes: dict[ImmediateSource, SourceRecognitionOutcome]


_ManagerState: TypeAlias = Literal["new", "running", "stopping", "stopped"]
_ADAPTER_RESULT_STATUSES = frozenset(
    {"success", "no_speech", "no_text", "recognizer_error"}
)


class StreamingRecognitionManager:
    """Bounded, nonblocking producer seam for one streaming recognition source."""

    def __init__(
        self,
        adapter: StreamingRecognizerAdapter,
        profile: RecognizerProfile,
        *,
        finalize_timeout_ms: int = 500,
        frame_queue_capacity: int = 64,
        bias_vocabulary_mode: BiasVocabularyMode | None = None,
        fixed_bias_words: tuple[str, ...] = (),
        bias_context_max_dynamic_words: int = (
            DEFAULT_BIAS_CONTEXT_MAX_DYNAMIC_WORDS
        ),
        overflow_status: Literal["overflow", "source_overloaded"] = "overflow",
        casing_repair: CasingRepair | None = None,
        overlay_grammars: tuple[tuple[str, ...], tuple[str, ...]] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        perf_counter: Callable[[], float] = time.perf_counter,
        thread_factory: Callable[..., threading.Thread] = threading.Thread,
    ) -> None:
        if not isinstance(finalize_timeout_ms, int) or isinstance(finalize_timeout_ms, bool):
            raise TypeError("finalize_timeout_ms must be an integer")
        if finalize_timeout_ms <= 0:
            raise ValueError("finalize_timeout_ms must be positive")
        if not isinstance(frame_queue_capacity, int) or isinstance(
            frame_queue_capacity, bool
        ):
            raise TypeError("frame_queue_capacity must be an integer")
        if frame_queue_capacity <= 0:
            raise ValueError("frame_queue_capacity must be positive")
        if bias_vocabulary_mode not in {None, "command", "command_plus_context"}:
            raise ValueError("a source lane cannot use bias_vocabulary_mode='off'")
        if bias_vocabulary_mode is not None and profile.source != "command_bias":
            raise ValueError("bias vocabulary requires the command_bias lane")
        if not isinstance(bias_context_max_dynamic_words, int) or isinstance(
            bias_context_max_dynamic_words, bool
        ):
            raise TypeError("bias_context_max_dynamic_words must be an integer")
        if bias_context_max_dynamic_words <= 0:
            raise ValueError("bias_context_max_dynamic_words must be positive")
        if overflow_status not in {"overflow", "source_overloaded"}:
            raise ValueError("unsupported overflow status")
        if casing_repair is not None and not isinstance(casing_repair, CasingRepair):
            raise TypeError("casing_repair must be a CasingRepair")

        self.adapter = adapter
        self.profile = profile
        self.finalize_timeout_ms = finalize_timeout_ms
        self.frame_queue_capacity = frame_queue_capacity
        self.bias_vocabulary_mode = bias_vocabulary_mode
        self.fixed_bias_words = tuple(fixed_bias_words)
        self._overlay_grammars = overlay_grammars
        self.bias_context_max_dynamic_words = bias_context_max_dynamic_words
        # A recognizer that restores case itself must never be recased again.
        self._casing_repair = (
            casing_repair
            if emits_caseless_text(getattr(adapter, "capabilities", None))
            else None
        )
        self._overflow_status = overflow_status
        self._monotonic = monotonic
        self._perf_counter = perf_counter
        self._thread_factory = thread_factory

        # Data admission is bounded by the semaphore. The FIFO itself is not
        # capacity-limited so terminal control is always deliverable and remains
        # ordered after every previously admitted frame.
        self._messages: queue.Queue[_Message] = queue.Queue()
        self._frame_slots = threading.BoundedSemaphore(frame_queue_capacity)
        self._condition = threading.Condition()
        self._state: _ManagerState = "new"
        self._accepting = False
        self._thread: threading.Thread | None = None
        self._admissions: dict[str, _Admission] = {}
        self._active_utterance_id: str | None = None
        self._pending_frames = 0
        self._queue_high_water_mark = 0
        self._accepted_frames = 0
        self._frame_admission_failures = 0
        self._producer_delay_ms_max = 0.0
        self._pre_roll_frame_age_ms_max = 0.0
        self._late_results_suppressed = 0
        self._quarantined = False
        self._worker_error: str | None = None
        self._prepared_bias_vocabulary = (
            None
            if bias_vocabulary_mode is None
            else initial_prepared_bias_vocabulary(self.fixed_bias_words)
        )
        self._pending_vocabulary_input: WindowVocabularyInput | None = None
        self._vocabulary_wake_enqueued = False
        self._bias_preparation_error: str | None = None

    @property
    def state(self) -> _ManagerState:
        with self._condition:
            return self._state

    def diagnostics(self) -> StreamingRecognitionDiagnostics:
        with self._condition:
            return StreamingRecognitionDiagnostics(
                source=self.profile.source,
                queue_capacity=self.frame_queue_capacity,
                queue_high_water_mark=self._queue_high_water_mark,
                pending_frames=self._pending_frames,
                accepted_frames=self._accepted_frames,
                frame_admission_failures=self._frame_admission_failures,
                producer_delay_ms_max=self._producer_delay_ms_max,
                pre_roll_frame_age_ms_max=self._pre_roll_frame_age_ms_max,
                late_results_suppressed=self._late_results_suppressed,
                quarantined=self._quarantined,
                worker_error=self._worker_error,
                bias_vocabulary_mode=self.bias_vocabulary_mode,
                bias_vocabulary_version=(
                    None
                    if self._prepared_bias_vocabulary is None
                    else self._prepared_bias_vocabulary.version
                ),
                bias_source_window_count=(
                    0
                    if self._prepared_bias_vocabulary is None
                    else self._prepared_bias_vocabulary.source_window_count
                ),
                bias_dynamic_word_count=(
                    0
                    if self._prepared_bias_vocabulary is None
                    else len(self._prepared_bias_vocabulary.dynamic_words)
                ),
                bias_omitted_oov_count=(
                    0
                    if self._prepared_bias_vocabulary is None
                    else self._prepared_bias_vocabulary.omitted_oov_count
                ),
                bias_truncated_count=(
                    0
                    if self._prepared_bias_vocabulary is None
                    else self._prepared_bias_vocabulary.truncated_count
                ),
                bias_provider_locale=(
                    None
                    if self._prepared_bias_vocabulary is None
                    else self._prepared_bias_vocabulary.provider_locale
                ),
                bias_literal_candidate_count=(
                    0
                    if self._prepared_bias_vocabulary is None
                    else self._prepared_bias_vocabulary.literal_candidate_count
                ),
                bias_generated_candidate_count=(
                    0
                    if self._prepared_bias_vocabulary is None
                    else self._prepared_bias_vocabulary.generated_candidate_count
                ),
                bias_provenance_counts=(
                    ()
                    if self._prepared_bias_vocabulary is None
                    else self._prepared_bias_vocabulary.provenance_counts
                ),
                bias_dynamic_cap_reached=(
                    False
                    if self._prepared_bias_vocabulary is None
                    else self._prepared_bias_vocabulary.dynamic_cap_reached
                ),
                bias_preparation_error=self._bias_preparation_error,
            )

    @property
    def prepared_bias_vocabulary(self) -> PreparedBiasVocabulary | None:
        with self._condition:
            return self._prepared_bias_vocabulary

    def offer_window_vocabulary(self, source: WindowVocabularyInput) -> bool:
        """Replace the pending passive input and wake the bias worker once."""

        if self.bias_vocabulary_mode not in {"command", "command_plus_context"}:
            return False
        with self._condition:
            if not self._accepting:
                return False
            current = self._prepared_bias_vocabulary
            if (
                current is not None
                and prepared_source_matches(source, current)
            ):
                return True
            self._pending_vocabulary_input = source
            if not self._vocabulary_wake_enqueued:
                self._vocabulary_wake_enqueued = True
                self._messages.put_nowait(_PREPARE_VOCABULARY)
            return True

    def wait_for_window_vocabulary(
        self,
        source_candidate_words: tuple[str, ...],
        deadline_monotonic: float,
    ) -> bool:
        with self._condition:
            return self._condition.wait_for(
                lambda: (
                    self._prepared_bias_vocabulary is not None
                    and self._prepared_bias_vocabulary.source_candidate_words
                    == source_candidate_words
                )
                or self._state == "stopped",
                timeout=max(0.0, deadline_monotonic - self._monotonic()),
            ) and (
                self._prepared_bias_vocabulary is not None
                and self._prepared_bias_vocabulary.source_candidate_words
                == source_candidate_words
            )

    def start(self) -> None:
        with self._condition:
            if self._state == "running":
                return
            if self._state != "new":
                raise RuntimeError("streaming recognition manager is one-shot")
            thread = self._thread_factory(
                target=self._run_worker,
                name=f"voice-muffin-recognition-{self.profile.source}",
                daemon=True,
            )
            self._thread = thread
            self._state = "running"
            self._accepting = True
        try:
            thread.start()
        except BaseException:
            with self._condition:
                self._state = "stopped"
                self._accepting = False
                self._condition.notify_all()
            raise

    def begin_utterance(
        self,
        event: SpeechStart,
        *,
        routing_mode: RecognitionRoutingMode = "normal",
        routing_generation: int = 0,
        sticky_overlay: bool = False,
    ) -> RecognitionTicket:
        with self._condition:
            vocabulary = (
                self._prepared_bias_vocabulary
                if self.profile.source == "command_bias"
                else None
            )
        ticket = RecognitionTicket(
            event.utterance_id,
            (self.profile,),
            created_monotonic=event.timestamp_monotonic,
            bias_vocabulary=vocabulary,
            routing_mode=routing_mode,
            routing_generation=routing_generation,
            monotonic=self._monotonic,
        )
        if routing_mode != "normal":
            # A legacy one-lane manager cannot silently reinterpret Show speech.
            ticket.fail(
                "recognizer_error",
                detail="the recognition manager has no show_number route",
            )
            return ticket
        with self._condition:
            if not self._accepting:
                ticket.fail("stopped", detail="recognition admission is closed")
                return ticket

            previous_id = self._active_utterance_id
            if previous_id is not None:
                previous = self._admissions[previous_id]
                previous.poisoned = "cancelled"
                previous.terminal_enqueued = True
                previous.ticket.fail(
                    "cancelled",
                    detail=f"superseded by utterance {event.utterance_id}",
                    frame_count=previous.admitted_frames,
                    audio_duration_ms=previous.admitted_audio_ms,
                )
                self._messages.put_nowait(
                    _Abort(previous_id, "cancelled", "superseded by a new utterance")
                )

            admission = _Admission(ticket)
            self._admissions[event.utterance_id] = admission
            self._active_utterance_id = event.utterance_id
            # Ticket publication above happens before the begin can be observed.
            grammar = (
                None if self._overlay_grammars is None
                else self._overlay_grammars[int(sticky_overlay)]
            )
            self._messages.put_nowait(_Begin(ticket, grammar))
            return ticket

    handle_speech_start = begin_utterance

    def accept_frame(self, event: SpeechFrame) -> bool:
        abort: _Abort | None = None
        with self._condition:
            admission = self._admissions.get(event.utterance_id)
            frame_age_ms = max(
                0.0,
                (self._monotonic() - event.chunk.timestamp_monotonic) * 1000.0,
            )
            if event.is_pre_roll:
                self._pre_roll_frame_age_ms_max = max(
                    self._pre_roll_frame_age_ms_max,
                    frame_age_ms,
                )
            else:
                self._producer_delay_ms_max = max(
                    self._producer_delay_ms_max,
                    frame_age_ms,
                )
            if (
                not self._accepting
                or admission is None
                or self._active_utterance_id != event.utterance_id
                or admission.poisoned is not None
                or admission.terminal_enqueued
                or admission.ticket.done
            ):
                return False

            format_matches = (
                event.chunk.format.sample_rate == self.profile.sample_rate
                and event.chunk.format.channels == self.profile.channels
                and event.chunk.format.sample_width_bytes
                == self.profile.sample_width_bytes
            )
            if not format_matches:
                detail = "speech frame format does not match recognizer profile"
                admission.poisoned = "recognizer_error"
                admission.terminal_enqueued = True
                admission.ticket.fail("recognizer_error", detail=detail)
                abort = _Abort(event.utterance_id, "recognizer_error", detail)
            elif not self._frame_slots.acquire(blocking=False):
                detail = "streaming frame queue capacity exceeded"
                admission.poisoned = self._overflow_status
                admission.terminal_enqueued = True
                admission.ticket.fail(
                    self._overflow_status,
                    detail=detail,
                    frame_count=admission.admitted_frames,
                    audio_duration_ms=admission.admitted_audio_ms,
                )
                self._frame_admission_failures += 1
                abort = _Abort(event.utterance_id, self._overflow_status, detail)
            else:
                duration_ms = (
                    len(event.chunk.pcm) / self.profile.bytes_per_second * 1000.0
                )
                admission.admitted_frames += 1
                admission.admitted_audio_ms += duration_ms
                self._pending_frames += 1
                self._queue_high_water_mark = max(
                    self._queue_high_water_mark, self._pending_frames
                )
                self._messages.put_nowait(_Frame(event))
                return True

            assert abort is not None
            self._messages.put_nowait(abort)
            return False

    handle_speech_frame = accept_frame

    def finalize_utterance(self, event: SpeechEnd) -> RecognitionTicket:
        deadline = event.ended_at_monotonic + self.finalize_timeout_ms / 1000.0
        with self._condition:
            admission = self._admissions.get(event.utterance_id)
            if admission is None:
                ticket = RecognitionTicket(
                    event.utterance_id,
                    (self.profile,),
                    created_monotonic=event.started_at_monotonic,
                    deadline_monotonic=deadline,
                    monotonic=self._monotonic,
                )
                ticket.fail(
                    "recognizer_error",
                    detail="SpeechEnd arrived without a published SpeechStart ticket",
                )
                return ticket

            ticket = admission.ticket
            ticket.set_deadline(deadline)
            if self._active_utterance_id == event.utterance_id:
                self._active_utterance_id = None
            if admission.terminal_enqueued:
                return ticket
            admission.terminal_enqueued = True
            self._messages.put_nowait(_Finalize(event, ticket))
            return ticket

    handle_speech_end = finalize_utterance

    def abort_utterance(
        self,
        utterance_id: str,
        *,
        status: RecognitionStatus = "cancelled",
        detail: str = "utterance aborted",
    ) -> bool:
        if status == "success":
            raise ValueError("abort status cannot be success")
        with self._condition:
            admission = self._admissions.get(utterance_id)
            if admission is None:
                return False
            if self._active_utterance_id == utterance_id:
                self._active_utterance_id = None
            admission.poisoned = status
            if not admission.terminal_enqueued:
                admission.terminal_enqueued = True
                self._messages.put_nowait(_Abort(utterance_id, status, detail))
            return admission.ticket.fail(
                status,
                detail=detail,
                frame_count=admission.admitted_frames,
                audio_duration_ms=admission.admitted_audio_ms,
            )

    def expire_ticket(self, ticket: RecognitionTicket) -> StreamingRecognitionOutcome:
        with self._condition:
            admission = self._admissions.get(ticket.utterance_id)
            frame_count = 0 if admission is None else admission.admitted_frames
            audio_ms = 0.0 if admission is None else admission.admitted_audio_ms
            ticket.fail(
                "deadline_exceeded",
                detail="stream finalization deadline exceeded",
                frame_count=frame_count,
                audio_duration_ms=audio_ms,
            )
            outcome = ticket.outcome
            assert outcome is not None
            return outcome

    def ticket_for(self, utterance_id: str) -> RecognitionTicket | None:
        with self._condition:
            admission = self._admissions.get(utterance_id)
            return None if admission is None else admission.ticket

    def release_ticket(self, utterance_id: str) -> None:
        with self._condition:
            admission = self._admissions.get(utterance_id)
            if admission is not None and admission.ticket.done:
                self._admissions.pop(utterance_id, None)

    def stop(self, deadline_monotonic: float | None = None) -> bool:
        start_worker = False
        thread: threading.Thread | None = None
        with self._condition:
            if self._state == "stopped":
                return True
            if self._state == "new":
                thread = self._thread_factory(
                    target=self._run_worker,
                    name=f"voice-muffin-recognition-{self.profile.source}",
                    daemon=True,
                )
                self._thread = thread
                self._state = "stopping"
                self._accepting = False
                self._messages.put_nowait(_STOP)
                start_worker = True
            elif self._state == "running":
                self._state = "stopping"
                self._accepting = False
                self._active_utterance_id = None
                for admission in self._admissions.values():
                    if not admission.ticket.done:
                        admission.ticket.fail(
                            "stopped",
                            detail="recognition manager stopped",
                            frame_count=admission.admitted_frames,
                            audio_duration_ms=admission.admitted_audio_ms,
                        )
                self._messages.put_nowait(_STOP)
            thread = self._thread

        if start_worker:
            assert thread is not None
            try:
                thread.start()
            except BaseException:
                with self._condition:
                    self._state = "stopped"
                    self._condition.notify_all()
                raise
        if thread is None or thread is threading.current_thread():
            return self.state == "stopped"
        deadline = (
            self._monotonic() + 2.0
            if deadline_monotonic is None
            else deadline_monotonic
        )
        thread.join(timeout=max(0.0, deadline - self._monotonic()))
        return not thread.is_alive()

    def join(self, timeout: float | None = None) -> None:
        with self._condition:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)

    def _run_worker(self) -> None:
        active: _WorkerUtterance | None = None
        try:
            while True:
                message = self._messages.get()
                if isinstance(message, _Frame):
                    with self._condition:
                        self._pending_frames -= 1
                        self._accepted_frames += 1
                    self._frame_slots.release()

                if isinstance(message, _Stop):
                    active = self._abort_active(active)
                    return
                if isinstance(message, _Begin):
                    active = self._handle_begin(active, message)
                elif isinstance(message, _Frame):
                    active = self._handle_frame(active, message)
                elif isinstance(message, _Finalize):
                    active = self._handle_finalize(active, message)
                elif isinstance(message, _Abort):
                    if active is not None and active.ticket.utterance_id == message.utterance_id:
                        active.ticket.fail(
                            message.status,
                            detail=message.detail,
                            frame_count=active.frame_count,
                            audio_duration_ms=active.audio_duration_ms,
                            decode_duration_ms=active.decode_duration_ms,
                        )
                        active = self._abort_active(active)
                elif isinstance(message, _PrepareVocabulary):
                    active = self._handle_prepare_vocabulary(active)

                if active is None:
                    self._schedule_pending_vocabulary()
        except BaseException as exc:
            detail = f"recognition worker failed: {_exception_detail(exc)}"
            with self._condition:
                self._worker_error = detail
                self._quarantined = True
                admissions = tuple(self._admissions.values())
            for admission in admissions:
                admission.ticket.fail("recognizer_error", detail=detail)
        finally:
            try:
                self.adapter.close()
            except Exception as exc:
                with self._condition:
                    if self._worker_error is None:
                        self._worker_error = f"adapter close failed: {_exception_detail(exc)}"
                    self._quarantined = True
            with self._condition:
                self._accepting = False
                self._state = "stopped"
                self._condition.notify_all()

    def _handle_begin(
        self,
        active: _WorkerUtterance | None,
        message: _Begin,
    ) -> _WorkerUtterance | None:
        if active is not None:
            active.ticket.fail(
                "cancelled",
                detail=f"superseded by utterance {message.ticket.utterance_id}",
                frame_count=active.frame_count,
                audio_duration_ms=active.audio_duration_ms,
                decode_duration_ms=active.decode_duration_ms,
            )
            active = self._abort_active(active)
        if message.ticket.done:
            return None
        with self._condition:
            quarantined = self._quarantined
        if quarantined:
            message.ticket.fail(
                "recognizer_error",
                detail="recognition worker is quarantined after a reset/start failure",
            )
            return None
        try:
            vocabulary = message.ticket.bias_vocabulary
            if message.grammar is not None:
                # Apply the SpeechStart grammar on the lane worker, after any prior decoder ends.
                apply_grammar = getattr(self.adapter, "apply_grammar", None)
                if not callable(apply_grammar):
                    raise RuntimeError("overlay adapter does not support per-utterance grammar")
                apply_grammar(message.grammar)
            if vocabulary is not None:
                apply_vocabulary = getattr(self.adapter, "apply_bias_vocabulary", None)
                if not callable(apply_vocabulary):
                    raise RuntimeError(
                        "command-bias adapter does not support bias vocabulary"
                    )
                apply_vocabulary(vocabulary)
            self.adapter.start_utterance(self.profile)
        except Exception as exc:
            detail = f"adapter start/reset failed: {_exception_detail(exc)}"
            with self._condition:
                self._quarantined = True
                self._worker_error = detail
            message.ticket.fail("recognizer_error", detail=detail)
            return None
        return _WorkerUtterance(message.ticket)

    def _handle_prepare_vocabulary(
        self,
        active: _WorkerUtterance | None,
    ) -> _WorkerUtterance | None:
        with self._condition:
            self._vocabulary_wake_enqueued = False
            if active is not None:
                return active
            source = self._pending_vocabulary_input
            self._pending_vocabulary_input = None
            previous = self._prepared_bias_vocabulary

        if source is None or previous is None:
            return active
        lexicon = getattr(self.adapter, "model_lexicon", None)
        if lexicon is None or not callable(getattr(lexicon, "contains", None)):
            with self._condition:
                self._bias_preparation_error = (
                    "command-bias adapter does not expose a model lexicon"
                )
                self._condition.notify_all()
            return active
        try:
            prepared = prepare_bias_vocabulary(
                source,
                previous,
                self.fixed_bias_words,
                lexicon,
                mode="command_plus_context",
                max_dynamic_words=self.bias_context_max_dynamic_words,
            )
        except Exception as exc:
            with self._condition:
                self._bias_preparation_error = (
                    f"bias vocabulary preparation failed: {_exception_detail(exc)}"
                )
                self._condition.notify_all()
            return active

        with self._condition:
            self._prepared_bias_vocabulary = prepared
            self._bias_preparation_error = None
            self._condition.notify_all()
        return active

    def _schedule_pending_vocabulary(self) -> None:
        with self._condition:
            if (
                self._pending_vocabulary_input is not None
                and not self._vocabulary_wake_enqueued
                and self._accepting
            ):
                self._vocabulary_wake_enqueued = True
                self._messages.put_nowait(_PREPARE_VOCABULARY)

    def _handle_frame(
        self,
        active: _WorkerUtterance | None,
        message: _Frame,
    ) -> _WorkerUtterance | None:
        if active is None or active.ticket.utterance_id != message.event.utterance_id:
            return active
        if active.ticket.done:
            return active

        active.frame_count += 1
        active.audio_bytes += len(message.event.chunk.pcm)
        active.audio_duration_ms += (
            len(message.event.chunk.pcm) / self.profile.bytes_per_second * 1000.0
        )
        started = self._perf_counter()
        try:
            self.adapter.accept_audio(message.event.chunk.pcm)
        except Exception as exc:
            active.decode_duration_ms += max(
                0.0, (self._perf_counter() - started) * 1000.0
            )
            detail = f"adapter audio decode failed: {_exception_detail(exc)}"
            active.ticket.fail(
                "recognizer_error",
                detail=detail,
                frame_count=active.frame_count,
                audio_duration_ms=active.audio_duration_ms,
                decode_duration_ms=active.decode_duration_ms,
            )
            return self._abort_active(active)
        active.decode_duration_ms += max(0.0, (self._perf_counter() - started) * 1000.0)
        return active

    def _handle_finalize(
        self,
        active: _WorkerUtterance | None,
        message: _Finalize,
    ) -> _WorkerUtterance | None:
        if active is None or active.ticket.utterance_id != message.event.utterance_id:
            return active
        if active.ticket.done:
            return self._abort_active(active)

        deadline = active.ticket.deadline_monotonic
        if deadline is not None and self._monotonic() >= deadline:
            active.ticket.fail(
                "deadline_exceeded",
                detail="stream finalization deadline exceeded before final decode",
                frame_count=active.frame_count,
                audio_duration_ms=active.audio_duration_ms,
                decode_duration_ms=active.decode_duration_ms,
            )
            return self._abort_active(active)

        if active.frame_count == 0:
            active.ticket.fail("no_speech", detail="utterance contained no audio frames")
            return self._abort_active(active)

        started = self._perf_counter()
        try:
            result = self.adapter.finish_utterance()
        except Exception as exc:
            finalize_ms = max(0.0, (self._perf_counter() - started) * 1000.0)
            active.ticket.fail(
                "recognizer_error",
                detail=f"adapter finalization failed: {_exception_detail(exc)}",
                frame_count=active.frame_count,
                audio_duration_ms=active.audio_duration_ms,
                decode_duration_ms=active.decode_duration_ms,
                finalize_duration_ms=finalize_ms,
            )
            return self._abort_active(active)

        finalize_ms = max(0.0, (self._perf_counter() - started) * 1000.0)
        outcome = self._outcome_from_adapter(active, result, message.event, finalize_ms)
        if deadline is not None and self._monotonic() >= deadline:
            active.ticket.fail(
                "deadline_exceeded",
                detail="stream finalization deadline exceeded",
                frame_count=active.frame_count,
                audio_duration_ms=active.audio_duration_ms,
                decode_duration_ms=active.decode_duration_ms,
                finalize_duration_ms=finalize_ms,
            )
        if not active.ticket.complete(outcome):
            with self._condition:
                self._late_results_suppressed += 1
        return None

    def _outcome_from_adapter(
        self,
        active: _WorkerUtterance,
        result: object,
        event: SpeechEnd,
        finalize_ms: float,
    ) -> StreamingRecognitionOutcome:
        detail: str | None = None
        status: RecognitionStatus
        candidate: RecognitionCandidate | None = None
        raw_text = ""
        canonical_text = ""
        published_text = ""
        published_alternatives: tuple[str, ...] = ()
        published_model_options: tuple[RecognitionOption, ...] = ()
        casing_repairs = 0
        text_trace: RecognitionTextTrace | None = None
        if (
            isinstance(result, AdapterFinalResult)
            and isinstance(result.text, str)
            and all(isinstance(value, str) for value in result.alternatives)
            and isinstance(result.model_options, tuple)
            and all(
                isinstance(value, RecognitionOption)
                for value in result.model_options
            )
        ):
            raw_text = result.text
            published_text = canonicalize_recognition_text(result.text)
            published_alternatives = tuple(
                canonicalize_recognition_text(value)
                for value in result.alternatives
            )
            published_model_options = tuple(
                RecognitionOption(
                    canonicalize_recognition_text(value.text),
                    value.weight,
                )
                for value in result.model_options
            )
        if not isinstance(result, AdapterFinalResult):
            status = "recognizer_error"
            detail = "adapter returned a malformed final result object"
        elif result.status not in _ADAPTER_RESULT_STATUSES:
            status = "recognizer_error"
            detail = f"adapter returned unsupported status {result.status!r}"
        elif (
            not isinstance(result.text, str)
            or not all(
                isinstance(value, str) for value in result.alternatives
            )
            or not isinstance(result.model_options, tuple)
            or not all(
                isinstance(value, RecognitionOption)
                for value in result.model_options
            )
        ):
            status = "recognizer_error"
            detail = "adapter returned malformed text, alternatives, or model options"
        elif result.confidence is not None and (
            not isinstance(result.confidence, int | float)
            or isinstance(result.confidence, bool)
            or not math.isfinite(float(result.confidence))
        ):
            status = "recognizer_error"
            detail = "adapter returned malformed confidence metadata"
        elif result.detail is not None and not isinstance(result.detail, str):
            status = "recognizer_error"
            detail = "adapter returned malformed detail metadata"
        elif not isinstance(result.contains_unknown, bool):
            status = "recognizer_error"
            detail = "adapter returned malformed unknown-token metadata"
        elif result.status == "success" and not published_text:
            status = "no_text"
            detail = result.detail or "adapter returned an empty final transcript"
        elif result.status != "success" and (
            result.text
            or result.alternatives
            or result.confidence is not None
            or result.timing is not None
            or result.model_options
        ):
            status = "recognizer_error"
            detail = "failed adapter result unexpectedly included candidate metadata"
        else:
            status = result.status
            detail = result.detail
            if status == "success":
                canonical_text = published_text
                if any(not value for value in published_alternatives):
                    return failed_recognition_outcome(
                        active.ticket.utterance_id,
                        (self.profile,),
                        "recognizer_error",
                        detail="adapter returned an empty normalized alternative",
                        frame_count=active.frame_count,
                        audio_duration_ms=active.audio_duration_ms,
                        decode_duration_ms=active.decode_duration_ms,
                        finalize_duration_ms=finalize_ms,
                    )
                expected_option_texts = (
                    published_text,
                    *published_alternatives,
                )
                if published_model_options and tuple(
                    option.text for option in published_model_options
                ) != expected_option_texts:
                    return failed_recognition_outcome(
                        active.ticket.utterance_id,
                        (self.profile,),
                        "recognizer_error",
                        detail=(
                            "adapter model options do not align with selected text "
                            "and alternatives"
                        ),
                        frame_count=active.frame_count,
                        audio_duration_ms=active.audio_duration_ms,
                        decode_duration_ms=active.decode_duration_ms,
                        finalize_duration_ms=finalize_ms,
                    )
                if not published_model_options:
                    published_model_options = (
                        RecognitionOption(published_text, result.confidence),
                        *(
                            RecognitionOption(value)
                            for value in published_alternatives
                        ),
                    )
                selected_candidate_id = candidate_id(
                    active.ticket.utterance_id,
                    self.profile.source,
                )
                adapter_timing: object = result.timing
                casing_evidence: tuple[RecognitionCasingRepair, ...] = ()
                if self._casing_repair is not None:
                    repaired = self._casing_repair.repair(
                        published_text,
                        alternatives=published_alternatives,
                    )
                    published_text = repaired.text
                    published_alternatives = repaired.alternatives
                    published_model_options = tuple(
                        RecognitionOption(text, option.weight)
                        for text, option in zip(
                            (published_text, *published_alternatives),
                            published_model_options,
                            strict=True,
                        )
                    )
                    casing_repairs = repaired.repaired_tokens
                    casing_evidence = repaired.repairs
                    adapter_timing = self._casing_repair.repair_timing(
                        adapter_timing,
                        published_text,
                    )
                text_trace = RecognitionTextTrace(
                    raw_text=raw_text,
                    canonical_text=canonical_text,
                    published_text=published_text,
                    casing_repairs=casing_evidence,
                )
                timing = _bind_candidate_timing(
                    adapter_timing,
                    event,
                    self.profile,
                    active.audio_bytes,
                    tuple(published_text.split(" ")),
                )
                candidate = RecognitionCandidate(
                    source=self.profile.source,
                    text=published_text,
                    tokens=tuple(published_text.split(" ")),
                    confidence=result.confidence,
                    alternatives=published_alternatives,
                    bias_vocabulary_mode=(
                        self.bias_vocabulary_mode
                        if self.profile.source == "command_bias"
                        else None
                    ),
                    bias_vocabulary_version=(
                        None
                        if active.ticket.bias_vocabulary is None
                        else active.ticket.bias_vocabulary.version
                    ),
                    contains_unknown=result.contains_unknown,
                    candidate_id=selected_candidate_id,
                    utterance_id=active.ticket.utterance_id,
                    timing=timing,
                    model_options=published_model_options,
                )

        source = SourceRecognitionOutcome(
            source=self.profile.source,
            status=status,
            candidate=candidate,
            frame_count=active.frame_count,
            audio_duration_ms=active.audio_duration_ms,
            decode_duration_ms=active.decode_duration_ms,
            finalize_duration_ms=finalize_ms,
            detail=detail,
            casing_repairs=casing_repairs,
            text_trace=text_trace,
        )
        candidates = () if candidate is None else (candidate,)
        return StreamingRecognitionOutcome(active.ticket.utterance_id, (source,), candidates)

    def _abort_active(
        self,
        active: _WorkerUtterance | None,
    ) -> _WorkerUtterance | None:
        if active is None:
            return None
        try:
            self.adapter.abort_utterance()
        except Exception as exc:
            detail = f"adapter abort/reset failed: {_exception_detail(exc)}"
            with self._condition:
                self._quarantined = True
                self._worker_error = detail
            active.ticket.fail(
                "recognizer_error",
                detail=detail,
                frame_count=active.frame_count,
                audio_duration_ms=active.audio_duration_ms,
                decode_duration_ms=active.decode_duration_ms,
            )
        return None


class ModeAwareStreamingRecognitionManager:
    """Route one immutable source topology and aggregate it under one deadline."""

    def __init__(
        self,
        lanes: tuple[StreamingRecognitionManager, ...],
        *,
        bias_vocabulary_mode: BiasVocabularyMode = "command_plus_context",
        transient_general_safety_veto: bool = False,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if not lanes:
            raise ValueError("a multi-source manager needs at least one lane")
        by_source = {lane.profile.source: lane for lane in lanes}
        if len(by_source) != len(lanes):
            raise ValueError("multi-source recognition lanes must have unique sources")
        if "general" not in by_source:
            raise ValueError("multi-source recognition requires the general lane")
        expected_bias = bias_vocabulary_mode != "off"
        if expected_bias != ("command_bias" in by_source):
            raise ValueError("bias mode and command_bias lane topology disagree")
        if not isinstance(transient_general_safety_veto, bool):
            raise TypeError("transient_general_safety_veto must be a boolean")
        timeouts = {lane.finalize_timeout_ms for lane in lanes}
        if len(timeouts) != 1:
            raise ValueError("all immediate sources must share one finalize timeout")

        ordered_sources: tuple[ImmediateSource, ...] = (
            "general",
            *(("command_bias",) if expected_bias else ()),
            *(("show_number",) if "show_number" in by_source else ()),
            *(("grid_label",) if "grid_label" in by_source else ()),
            *(("correction_number",) if "correction_number" in by_source else ()),
        )
        self._lanes = tuple(by_source[source] for source in ordered_sources)
        self._by_source = by_source
        self._application_words: tuple[str, ...] = ()
        self._last_window_vocabulary = WindowVocabularyInput((), 0, 0)
        self.bias_vocabulary_mode = bias_vocabulary_mode
        self.transient_general_safety_veto = transient_general_safety_veto
        self.finalize_timeout_ms = next(iter(timeouts))
        self._monotonic = monotonic
        self._condition = threading.Condition()
        self._admissions: dict[str, _MultiSourceAdmission] = {}
        self._active_utterance_id: str | None = None
        self._disabled_sources: set[ImmediateSource] = set()

    @property
    def state(self) -> _ManagerState:
        states = tuple(lane.state for lane in self._lanes)
        if all(state == "new" for state in states):
            return "new"
        if all(state == "stopped" for state in states):
            return "stopped"
        if any(state == "running" for state in states):
            return "running"
        return "stopping"

    @property
    def configured_sources(self) -> tuple[ImmediateSource, ...]:
        return tuple(lane.profile.source for lane in self._lanes)

    @property
    def enabled_sources(self) -> tuple[ImmediateSource, ...]:
        with self._condition:
            return tuple(
                source
                for source in self.configured_sources
                if source not in self._disabled_sources
            )

    @property
    def prepared_bias_vocabulary(self) -> PreparedBiasVocabulary | None:
        lane = self._by_source.get("command_bias")
        return None if lane is None else lane.prepared_bias_vocabulary

    @property
    def bias_context_max_dynamic_words(self) -> int:
        lane = self._by_source.get("command_bias")
        return (
            DEFAULT_BIAS_CONTEXT_MAX_DYNAMIC_WORDS
            if lane is None
            else lane.bias_context_max_dynamic_words
        )

    def set_application_words(self, words: tuple[str, ...]) -> None:
        self._application_words = words
        self.offer_window_vocabulary(self._last_window_vocabulary)

    def diagnostics(self) -> MultiSourceRecognitionDiagnostics:
        return MultiSourceRecognitionDiagnostics(
            configured_sources=self.configured_sources,
            enabled_sources=self.enabled_sources,
            bias_vocabulary_mode=self.bias_vocabulary_mode,
            source_diagnostics=tuple(lane.diagnostics() for lane in self._lanes),
            transient_general_safety_veto=self.transient_general_safety_veto,
        )

    def start(self) -> None:
        started: list[StreamingRecognitionManager] = []
        try:
            for lane in self._lanes:
                lane.start()
                started.append(lane)
        except BaseException:
            deadline = self._monotonic() + 2.0
            for lane in started:
                lane.stop(deadline)
            raise

    def begin_utterance(
        self,
        event: SpeechStart,
        *,
        routing_mode: RecognitionRoutingMode = "normal",
        routing_generation: int = 0,
    ) -> RecognitionTicket:
        with self._condition:
            disabled = frozenset(self._disabled_sources)
        route_sources = self._route_sources(routing_mode, disabled)
        lane_tickets = {
            source: self._by_source[source].begin_utterance(
                event, sticky_overlay=routing_mode in {"grid_sticky", "show_sticky"},
            )
            for source in route_sources
            if source not in disabled
        }
        profiles = tuple(self._by_source[source].profile for source in route_sources)
        bias_ticket = lane_tickets.get("command_bias")
        ticket = RecognitionTicket(
            event.utterance_id,
            profiles,
            created_monotonic=event.timestamp_monotonic,
            bias_vocabulary=(
                None if bias_ticket is None else bias_ticket.bias_vocabulary
            ),
            routing_mode=routing_mode,
            routing_generation=routing_generation,
            regular_fallback_allowed=routing_mode not in {
                "show_transient",
                "show_sticky",
                "grid_transient",
                "grid_sticky",
                "correct_transient",
                "remember_application",
            },
            # Both Show routes are hard-modal; the legacy safety probe must not
            # re-admit general ASR alongside the bounded recognizer.
            transient_general_safety_veto=False,
            monotonic=self._monotonic,
        )
        disabled_outcomes = {
            source: failed_recognition_outcome(
                event.utterance_id,
                (self._by_source[source].profile,),
                "recognizer_error",
                detail=f"required recognition source {source} is disabled",
            ).sources[0]
            for source in route_sources
            if source in disabled
        }
        admission = _MultiSourceAdmission(ticket, lane_tickets, disabled_outcomes)
        with self._condition:
            previous_id = self._active_utterance_id
            self._active_utterance_id = event.utterance_id
            self._admissions[event.utterance_id] = admission
            previous = (
                None if previous_id is None else self._admissions.get(previous_id)
            )
        if previous is not None and not previous.ticket.done:
            previous.ticket.fail(
                "cancelled",
                detail=f"superseded by utterance {event.utterance_id}",
            )

        for source, lane_ticket in lane_tickets.items():
            lane_ticket.add_done_callback(
                self._source_callback(ticket, source)
            )
        self._complete_if_ready(ticket)
        return ticket

    handle_speech_start = begin_utterance

    def admit_frame(self, event: SpeechFrame) -> MultiSourceFrameAdmission:
        results = tuple(
            (lane.profile.source, lane.accept_frame(event))
            for lane in self._admitted_lanes(event.utterance_id)
        )
        return MultiSourceFrameAdmission(results)

    def accept_frame(self, event: SpeechFrame) -> bool:
        admission = self.admit_frame(event)
        if any(source == "general" for source, _admitted in admission.results):
            return admission.general_admitted
        return admission.any_admitted

    handle_speech_frame = accept_frame

    def finalize_utterance(self, event: SpeechEnd) -> RecognitionTicket:
        deadline = event.ended_at_monotonic + self.finalize_timeout_ms / 1000.0
        with self._condition:
            admission = self._admissions.get(event.utterance_id)
            if self._active_utterance_id == event.utterance_id:
                self._active_utterance_id = None
        if admission is None:
            with self._condition:
                disabled = frozenset(self._disabled_sources)
            profiles = tuple(
                self._by_source[source].profile
                for source in self._route_sources("normal", disabled)
            )
            ticket = RecognitionTicket(
                event.utterance_id,
                profiles,
                created_monotonic=event.started_at_monotonic,
                deadline_monotonic=deadline,
                monotonic=self._monotonic,
            )
            ticket.fail(
                "recognizer_error",
                detail="SpeechEnd arrived without a published SpeechStart ticket",
            )
            return ticket

        admission.ticket.set_deadline(deadline)
        for source in admission.lane_tickets:
            self._by_source[source].finalize_utterance(event)
        return admission.ticket

    handle_speech_end = finalize_utterance

    def abort_utterance(
        self,
        utterance_id: str,
        *,
        status: RecognitionStatus = "cancelled",
        detail: str = "utterance aborted",
    ) -> bool:
        changed = False
        with self._condition:
            admission = self._admissions.get(utterance_id)
            if self._active_utterance_id == utterance_id:
                self._active_utterance_id = None
        if admission is None:
            return False
        for source in admission.lane_tickets:
            changed = (
                self._by_source[source].abort_utterance(
                    utterance_id,
                    status=status,
                    detail=detail,
                )
                or changed
            )
        return changed

    def expire_ticket(self, ticket: RecognitionTicket) -> StreamingRecognitionOutcome:
        with self._condition:
            admission = self._admissions.get(ticket.utterance_id)
            if admission is None or admission.ticket is not ticket:
                ticket.fail(
                    "deadline_exceeded",
                    detail="stream finalization deadline exceeded",
                )
                outcome = ticket.outcome
                assert outcome is not None
                return outcome
            missing = tuple(
                source
                for source, lane_ticket in admission.lane_tickets.items()
                if not lane_ticket.done
            )
            for source in missing:
                if source != "general":
                    # Optional lanes stay quarantined, but the active ticket keeps
                    # its original topology and receives an explicit failure.
                    self._disabled_sources.add(source)

        for source in missing:
            self._by_source[source].expire_ticket(admission.lane_tickets[source])
        outcome = ticket.outcome
        if outcome is None:
            ticket.wait(timeout=0)
            outcome = ticket.outcome
        assert outcome is not None
        return outcome

    def ticket_for(self, utterance_id: str) -> RecognitionTicket | None:
        with self._condition:
            admission = self._admissions.get(utterance_id)
            return None if admission is None else admission.ticket

    def release_ticket(self, utterance_id: str) -> None:
        with self._condition:
            admission = self._admissions.get(utterance_id)
            if admission is None or not admission.ticket.done:
                return
            self._admissions.pop(utterance_id, None)
        for source in admission.lane_tickets:
            self._by_source[source].release_ticket(utterance_id)

    def offer_window_vocabulary(self, source: WindowVocabularyInput) -> bool:
        lane = self._by_source.get("command_bias")
        if lane is None or "command_bias" in self._disabled_sources:
            return False
        self._last_window_vocabulary = source
        return lane.offer_window_vocabulary(prioritize_application_words(source, self._application_words))

    def wait_for_window_vocabulary(
        self,
        source_candidate_words: tuple[str, ...],
        deadline_monotonic: float,
    ) -> bool:
        lane = self._by_source.get("command_bias")
        if lane is None:
            return False
        return lane.wait_for_window_vocabulary(
            tuple(dict.fromkeys((*self._application_words, *source_candidate_words))),
            deadline_monotonic,
        )

    def stop(self, deadline_monotonic: float | None = None) -> bool:
        deadline = (
            self._monotonic() + 2.0
            if deadline_monotonic is None
            else deadline_monotonic
        )
        stopped = True
        for lane in self._lanes:
            stopped = lane.stop(deadline) and stopped
        return stopped

    def join(self, timeout: float | None = None) -> None:
        deadline = None if timeout is None else self._monotonic() + timeout
        for lane in self._lanes:
            remaining = None if deadline is None else max(0.0, deadline - self._monotonic())
            lane.join(timeout=remaining)

    def _admitted_lanes(
        self,
        utterance_id: str,
    ) -> tuple[StreamingRecognitionManager, ...]:
        with self._condition:
            admission = self._admissions.get(utterance_id)
            if admission is None:
                return ()
            return tuple(
                self._by_source[source] for source in admission.lane_tickets
            )

    def _route_sources(
        self,
        routing_mode: RecognitionRoutingMode,
        disabled: frozenset[ImmediateSource],
    ) -> tuple[ImmediateSource, ...]:
        """Select one route without consulting mutable state again."""

        if routing_mode == "normal":
            return (
                "general",
                *(
                    ("command_bias",)
                    if "command_bias" in self._by_source
                    and "command_bias" not in disabled
                    else ()
                ),
            )
        if routing_mode in {"grid_transient", "grid_sticky"}:
            if "grid_label" not in self._by_source:
                raise RuntimeError("grid_label recognition is not configured")
            # Grid is exclusively modal for either lifetime.
            return ("grid_label",)
        if routing_mode == "remember_application":
            # A switch name may be any alias, so naming listens with the open
            # vocabulary; nothing else receives the audio meanwhile.
            return ("general",)
        if routing_mode == "correct_transient":
            if "correction_number" not in self._by_source:
                raise RuntimeError("correction_number recognition is not configured")
            return ("correction_number",)
        if "show_number" not in self._by_source:
            raise RuntimeError("show_number recognition is not configured")
        if routing_mode in {"show_transient", "show_sticky"}:
            # Show stays modal in both forms: only its bounded grammar receives audio.
            return ("show_number",)
        raise ValueError(f"unsupported recognition routing mode: {routing_mode!r}")

    def _source_done(
        self,
        aggregate: RecognitionTicket,
        source: ImmediateSource,
        lane_ticket: RecognitionTicket,
    ) -> None:
        outcome = lane_ticket.outcome
        if outcome is None or len(outcome.sources) != 1:
            return
        with self._condition:
            admission = self._admissions.get(aggregate.utterance_id)
            if admission is None or admission.ticket is not aggregate or aggregate.done:
                return
            admission.outcomes[source] = outcome.sources[0]
        self._complete_if_ready(aggregate)

    def _complete_if_ready(self, aggregate: RecognitionTicket) -> None:
        publish: StreamingRecognitionOutcome | None = None
        with self._condition:
            admission = self._admissions.get(aggregate.utterance_id)
            if admission is None or admission.ticket is not aggregate or aggregate.done:
                return
            ordered_sources = tuple(profile.source for profile in aggregate.source_profiles)
            if all(value in admission.outcomes for value in ordered_sources):
                sources = tuple(admission.outcomes[value] for value in ordered_sources)
                candidates = tuple(
                    value.candidate for value in sources if value.candidate is not None
                )
                publish = StreamingRecognitionOutcome(
                    aggregate.utterance_id,
                    sources,
                    candidates,
                )
        if publish is not None:
            aggregate.complete(publish)

    def _source_callback(
        self,
        aggregate: RecognitionTicket,
        source: ImmediateSource,
    ) -> Callable[[RecognitionTicket], None]:
        def callback(completed: RecognitionTicket) -> None:
            self._source_done(aggregate, source, completed)

        return callback


def _exception_detail(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _bind_candidate_timing(
    adapter_timing: object,
    event: SpeechEnd,
    profile: RecognizerProfile,
    admitted_audio_bytes: int,
    tokens: tuple[str, ...],
) -> CandidateTiming:
    if adapter_timing is None:
        return unavailable_candidate_timing(
            event.utterance_id,
            profile.source,
            profile.sample_rate,
            "adapter_unsupported",
        )
    if not isinstance(adapter_timing, AdapterTiming):
        return unavailable_candidate_timing(
            event.utterance_id,
            profile.source,
            profile.sample_rate,
            "invalid_word_metadata",
        )

    reason = adapter_timing.unavailable_reason
    if not isinstance(adapter_timing.complete, bool):
        return unavailable_candidate_timing(
            event.utterance_id,
            profile.source,
            profile.sample_rate,
            "invalid_word_metadata",
        )
    if not adapter_timing.complete:
        selected_reason: TimingUnavailableReason = (
            reason
            if isinstance(reason, str) and reason in TIMING_UNAVAILABLE_REASONS
            else "invalid_word_metadata"
        )  # type: ignore[assignment]
        return unavailable_candidate_timing(
            event.utterance_id,
            profile.source,
            profile.sample_rate,
            selected_reason,
        )
    if (
        reason is not None
        or adapter_timing.sample_rate != profile.sample_rate
        or not isinstance(adapter_timing.words, tuple)
        or not all(isinstance(word, TimedWord) for word in adapter_timing.words)
    ):
        return unavailable_candidate_timing(
            event.utterance_id,
            profile.source,
            profile.sample_rate,
            "invalid_word_metadata",
        )
    if tuple(
        word.normalized_token.casefold() for word in adapter_timing.words
    ) != tuple(token.casefold() for token in tokens):
        return unavailable_candidate_timing(
            event.utterance_id,
            profile.source,
            profile.sample_rate,
            "text_word_mismatch",
        )

    if (
        event.format.sample_rate != profile.sample_rate
        or event.format.channels != profile.channels
        or event.format.sample_width_bytes != profile.sample_width_bytes
        or admitted_audio_bytes != len(event.pcm)
    ):
        return unavailable_candidate_timing(
            event.utterance_id,
            profile.source,
            profile.sample_rate,
            "audio_format_mismatch",
        )
    frame_bytes = profile.channels * profile.sample_width_bytes
    if len(event.pcm) % frame_bytes:
        return unavailable_candidate_timing(
            event.utterance_id,
            profile.source,
            profile.sample_rate,
            "audio_format_mismatch",
        )
    try:
        audio = CanonicalUtteranceAudio(
            utterance_id=event.utterance_id,
            format=event.format,
            pcm=event.pcm,
            sample_count=len(event.pcm) // frame_bytes,
        )
    except (TypeError, ValueError):
        return unavailable_candidate_timing(
            event.utterance_id,
            profile.source,
            profile.sample_rate,
            "audio_format_mismatch",
        )
    try:
        timing = CandidateTiming(
            utterance_id=event.utterance_id,
            source=profile.source,
            sample_rate=profile.sample_rate,
            words=adapter_timing.words,
            complete=True,
        )
    except (TypeError, ValueError):
        return unavailable_candidate_timing(
            event.utterance_id,
            profile.source,
            profile.sample_rate,
            "invalid_word_order",
        )
    try:
        timing.validate_audio(audio)
    except (TypeError, ValueError):
        return unavailable_candidate_timing(
            event.utterance_id,
            profile.source,
            profile.sample_rate,
            "outside_canonical_audio",
        )
    return timing


# Keep the established import name while making the mode-aware contract explicit.
MultiSourceStreamingRecognitionManager = ModeAwareStreamingRecognitionManager

RecognitionManager: TypeAlias = (
    StreamingRecognitionManager | ModeAwareStreamingRecognitionManager
)


__all__ = [
    "BiasStreamingRecognizerAdapter",
    "ModeAwareStreamingRecognitionManager",
    "MultiSourceFrameAdmission",
    "MultiSourceRecognitionDiagnostics",
    "MultiSourceStreamingRecognitionManager",
    "RecognitionManager",
    "StreamingRecognitionDiagnostics",
    "StreamingRecognitionManager",
    "StreamingRecognizerAdapter",
]
