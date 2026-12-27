# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Per-utterance timing ledger: where one session transaction spent its time.

Diagnostics only. A stopwatch never takes a lock, never waits, and never
changes routing; the session reports a failure to build a ledger instead of
raising it.

Clock model: `SpeechEnd.ended_at_monotonic` comes from `time.monotonic`, which
is coarse on some platforms (15.6 ms on Windows before Python 3.13). The
stopwatch reads the monotonic clock once to anchor itself to the endpoint and
measures everything after that on a high-resolution counter, so session-thread
spans are precise relative to each other and share one anchor error. Quality
worker stamps arrive on the ticket's monotonic clock and are converted against
the endpoint directly.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass

from voice_muffin.lexicon.proposal import LexiconProposalStatus
from voice_muffin.recognition.quality import QualityRecognitionOutcome
from voice_muffin.runtime.events import (
    TIMING_LEDGER_SPANS,
    CaptureEventSource,
    TimingLedgerRoute,
    UtteranceTimingLedger,
)

_SPAN_NAMES = frozenset(TIMING_LEDGER_SPANS)


@dataclass
class _OpenSpan:
    name: str
    started: float
    nested_ms: float = 0.0


class UtteranceStopwatch:
    """Endpoint-relative marks and exclusive spans for one session transaction.

    Owned by the one thread that runs the transaction and never shared, so it
    needs no lock. Other code reaches it only through the thread-local
    `active()`, which returns None on every other thread.
    """

    def __init__(
        self,
        utterance_id: str,
        ended_at_monotonic: float,
        *,
        monotonic: Callable[[], float],
        perf_counter: Callable[[], float],
        enqueued_monotonic: float | None = None,
    ) -> None:
        self.utterance_id = utterance_id
        self._ended_at = ended_at_monotonic
        self._perf_counter = perf_counter
        anchor_monotonic = monotonic()
        self._anchor_perf = perf_counter()
        self._start_ms = (anchor_monotonic - ended_at_monotonic) * 1000.0
        self._enqueued_ms = self.from_monotonic(enqueued_monotonic)
        self._marks: dict[str, float] = {}
        self._spans: dict[str, float] = {}
        self._open: list[_OpenSpan] = []
        self._capture_source: CaptureEventSource | None = None
        self._program_form: str | None = None
        self._quality: QualityRecognitionOutcome | None = None
        self._lexicon_status: LexiconProposalStatus | None = None
        self._lexicon_decision_count: int | None = None

    @property
    def program_form(self) -> str | None:
        return self._program_form

    def now_ms(self) -> float:
        return self._start_ms + (self._perf_counter() - self._anchor_perf) * 1000.0

    def from_monotonic(self, value: float | None) -> float | None:
        """Convert another component's monotonic stamp to endpoint-relative ms."""

        return None if value is None else (value - self._ended_at) * 1000.0

    def mark(self, name: str) -> None:
        """Record when a waypoint is first reached; later calls keep the first."""

        self._marks.setdefault(name, self.now_ms())

    def mark_monotonic(self, name: str, value: float | None) -> None:
        converted = self.from_monotonic(value)
        if converted is not None:
            self._marks.setdefault(name, converted)

    @contextmanager
    def span(self, name: str) -> Iterator[None]:
        """Accumulate exclusive time: a nested span's time belongs only to it."""

        if name not in _SPAN_NAMES:
            raise ValueError(f"unknown timing ledger span: {name!r}")
        frame = _OpenSpan(name, self._perf_counter())
        self._open.append(frame)
        try:
            yield
        finally:
            elapsed_ms = max(0.0, (self._perf_counter() - frame.started) * 1000.0)
            self._open.pop()
            self._spans[name] = self._spans.get(name, 0.0) + max(
                0.0, elapsed_ms - frame.nested_ms
            )
            if self._open:
                self._open[-1].nested_ms += elapsed_ms

    def note_capture_source(self, source: CaptureEventSource) -> None:
        self._capture_source = source

    def note_program_form(self, form: str) -> None:
        # The first selected program owns the route; later probes never do.
        if self._program_form is None:
            self._program_form = form

    def note_quality(self, outcome: QualityRecognitionOutcome) -> None:
        if outcome.purpose == "whole_utterance":
            self._quality = outcome

    def note_lexicon(
        self,
        status: LexiconProposalStatus | None,
        decision_count: int,
    ) -> None:
        self._lexicon_status = status
        self._lexicon_decision_count = decision_count

    def to_event(self, route: TimingLedgerRoute) -> UtteranceTimingLedger:
        """Freeze the ledger now; `terminal_ms` is this call's own instant."""

        terminal_ms = self.now_ms()
        spans = self._spans
        quality = self._quality
        decode_known = quality is not None and quality.decode_duration_known
        return UtteranceTimingLedger(
            utterance_id=self.utterance_id,
            route=route,
            enqueued_ms=self._enqueued_ms,
            transaction_start_ms=self._start_ms,
            capture_wait_ms=spans.get("capture_wait"),
            capture_source=self._capture_source,
            window_vocabulary_offer_ms=spans.get("window_vocabulary_offer"),
            fast_wait_ms=spans.get("fast_wait"),
            fast_final_available_ms=self._marks.get("fast_final_available"),
            fast_final_consumed_ms=self._marks.get("fast_final_consumed"),
            immediate_arbitration_ms=spans.get("immediate_arbitration"),
            q0_provider_id=None if quality is None else quality.provider_id,
            q0_requested_ms=(
                None
                if quality is None
                else self.from_monotonic(quality.finish_requested_monotonic)
            ),
            q0_worker_started_ms=(
                None
                if quality is None
                else self.from_monotonic(quality.finish_started_monotonic)
            ),
            q0_decode_ms=(
                quality.decode_duration_ms if quality is not None and decode_known else None
            ),
            q0_casing_repair_ms=None if quality is None else quality.casing_repair_ms,
            # Only a recorded provider result has a completion stamp of its own.
            q0_result_ready_ms=(
                self.from_monotonic(quality.completed_monotonic)
                if quality is not None and decode_known
                else None
            ),
            q0_wait_ms=spans.get("q0_wait"),
            q0_consumed_ms=self._marks.get("q0_consumed"),
            q0_status=None if quality is None else quality.status,
            q0_use=None if quality is None else quality.use,
            quality_arbitration_ms=spans.get("quality_arbitration"),
            qpayload_wait_ms=spans.get("qpayload_wait"),
            render_ms=spans.get("render"),
            lexicon_wait_ms=spans.get("lexicon_wait"),
            lexicon_status=self._lexicon_status,
            lexicon_decision_count=self._lexicon_decision_count,
            execution_start_ms=self._marks.get("execution_start"),
            delivery_ms=spans.get("delivery"),
            state_commit_ms=spans.get("state_commit"),
            terminal_ms=terminal_ms,
            emit_ms_total=spans.get("emit", 0.0),
            unattributed_ms=(terminal_ms - self._start_ms) - sum(spans.values()),
        )


_ACTIVE = threading.local()


@contextmanager
def activated(stopwatch: UtteranceStopwatch) -> Iterator[UtteranceStopwatch]:
    """Make `stopwatch` this thread's ambient ledger for one transaction."""

    previous = getattr(_ACTIVE, "stopwatch", None)
    _ACTIVE.stopwatch = stopwatch
    try:
        yield stopwatch
    finally:
        _ACTIVE.stopwatch = previous


def active() -> UtteranceStopwatch | None:
    stopwatch = getattr(_ACTIVE, "stopwatch", None)
    return stopwatch if isinstance(stopwatch, UtteranceStopwatch) else None


def span(name: str) -> AbstractContextManager[None]:
    """Time `name` on this thread's active ledger; a no-op without one."""

    stopwatch = active()
    return nullcontext() if stopwatch is None else stopwatch.span(name)


def mark(name: str) -> None:
    stopwatch = active()
    if stopwatch is not None:
        stopwatch.mark(name)


def ledger_summary(fields: Mapping[str, str]) -> str:
    """One compact line from projected ledger fields; `None` parts are omitted.

    The parts partition the transaction in pipeline order, so they add up to
    the headline apart from rounding and the endpoint anchor.
    """

    def number(name: str) -> float | None:
        try:
            return float(fields[name])
        except (KeyError, ValueError):
            return None

    def ms(value: float) -> str:
        return f"{value:.0f}"

    def difference(end: str, start: str) -> float | None:
        later, earlier = number(end), number(start)
        return None if later is None or earlier is None else later - earlier

    parts: list[str] = []

    def add(label: str, value: float | None, detail: str = "") -> None:
        if value is not None:
            parts.append(f"{label} {ms(value)}{f' ({detail})' if detail else ''}")

    route = fields.get("route", "")
    execution = number("execution_start_ms")
    terminal = number("terminal_ms")
    total: float | None
    if execution is not None:
        headline = "endpoint→text" if route == "plain_dictation" else "endpoint→execution"
        total = execution
    else:
        headline, total = "endpoint→outcome", terminal
    add("handoff", number("enqueued_ms"))
    add("queue", difference("transaction_start_ms", "enqueued_ms"))
    capture_source = fields.get("capture_source")
    add(
        "capture",
        number("capture_wait_ms"),
        "" if capture_source in {None, "unavailable"} else str(capture_source),
    )
    add("window vocabulary", number("window_vocabulary_offer_ms"))
    final = number("fast_final_available_ms")
    add("fast wait", number("fast_wait_ms"), "" if final is None else f"final at {ms(final)}")
    add("arbitration", number("immediate_arbitration_ms"))
    q0_details: list[str] = []
    status = fields.get("q0_status")
    if status not in {None, "unavailable", "success"}:
        q0_details.append(str(status))
    for label, value in (
        ("pickup", difference("q0_worker_started_ms", "q0_requested_ms")),
        ("decode", number("q0_decode_ms")),
        ("casing", number("q0_casing_repair_ms")),
    ):
        if value is not None:
            q0_details.append(f"{label} {ms(value)}")
    provider = fields.get("q0_provider_id")
    add(
        f"{'Q0' if provider in {None, 'unavailable'} else provider} wait",
        number("q0_wait_ms"),
        ", ".join(q0_details),
    )
    add("quality arbitration", number("quality_arbitration_ms"))
    add("payload wait", number("qpayload_wait_ms"))
    lexicon_status = fields.get("lexicon_status")
    decisions = fields.get("lexicon_decision_count")
    lexicon_detail = ", ".join(
        value
        for value in (
            None if lexicon_status in {None, "unavailable"} else lexicon_status,
            None if decisions in {None, "unavailable"} else f"{decisions} decisions",
        )
        if value is not None
    )
    add("vocabulary/learning", number("lexicon_wait_ms"), lexicon_detail)
    add("render", number("render_ms"))
    add("deliver", number("delivery_ms"))
    add("commit", number("state_commit_ms"))
    add("emit", number("emit_ms_total"))
    add("unattributed", number("unattributed_ms"))
    lead = headline if total is None else f"{headline} {ms(total)} ms"
    return f"{lead}: {' · '.join(parts)}" if parts else lead


__all__ = [
    "UtteranceStopwatch",
    "activated",
    "active",
    "ledger_summary",
    "mark",
    "span",
]
