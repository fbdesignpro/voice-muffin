# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Immutable correction offers and one-shot chooser ownership."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Literal, TypeAlias

from voice_muffin.context.model import ElementRef, Rect, WindowRef
from voice_muffin.lexicon.correction_candidates import CorrectionCandidate, CorrectionCandidates
from voice_muffin.lexicon.model import LexiconSnapshot
from voice_muffin.lexicon.pronunciation_prep import PreparedPronunciations
from voice_muffin.lexicon.scoring import LexiconScoringContext
from voice_muffin.platform.correction_chooser import CorrectionChooserChoice
from voice_muffin.runtime.last_dictation import (
    LastDictationLexiconEvidence,
    LastDictationRecord,
    TransformedTarget,
    VerifiedTarget,
    is_tappable_record_text,
)

CorrectionLifecycle: TypeAlias = Literal[
    "idle", "preparing", "presenting", "offered", "resolving"
]


@dataclass(frozen=True)
class CorrectionOfferTarget:
    offer_id: str
    session_token: str
    renderer_epoch: int
    routing_generation: int
    owner_utterance_id: str
    command_id: str
    source: Literal["record", "selection"]
    window_ref: WindowRef
    element_ref: ElementRef | None
    visible_text: str
    intrinsic_start: int
    intrinsic_end: int
    record: LastDictationRecord | None
    lexicon_snapshot: LexiconSnapshot
    configuration_generation: str
    scoring_context: LexiconScoringContext
    retained_evidence: LastDictationLexiconEvidence | None
    native_counts: tuple[tuple[str, int], ...]
    native_source_id: int
    native_pointer_sequence: int
    native_pointer_overflow: int

    @property
    def intrinsic_text(self) -> str:
        return self.visible_text[self.intrinsic_start : self.intrinsic_end]


@dataclass(frozen=True)
class CorrectionOffer:
    """One shown offer; immutable, so `is` identifies it as the learning slot (C131)."""

    target: CorrectionOfferTarget
    result: CorrectionCandidates
    labels: tuple[str, ...]
    shown_at: float
    presentation_handle: int
    popup_rect: Rect
    # What the engine pronounced for this offer; learning fills missing entry
    # phones from it rather than asking the provider again (M132).
    pronunciations: PreparedPronunciations = field(
        default_factory=lambda: PreparedPronunciations(status="provider_unavailable")
    )

    def __post_init__(self) -> None:
        if len(self.labels) != len(self.result.candidates):
            raise ValueError("correction labels must map every candidate")


@dataclass(frozen=True)
class CorrectionChoice:
    """The rows one edit applies: one for the numbered list, the picks for the column view."""

    offer: CorrectionOffer
    indices: tuple[int, ...]
    labels: tuple[str, ...]
    origin: Literal["voice", "click"]
    choice_utterance_id: str | None = None

    def __post_init__(self) -> None:
        if not self.indices or len(self.indices) != len(self.labels):
            raise ValueError("a correction choice names its rows and their labels")
        if list(self.indices) != sorted(set(self.indices)):
            raise ValueError("a correction choice lists distinct rows in column order")

    @property
    def candidates(self) -> tuple[CorrectionCandidate, ...]:
        return tuple(self.offer.result.candidates[index] for index in self.indices)


class CorrectionController:
    """Thread-safe route publication; the session consumer owns all effects.

    The column view's picks and the session deadline live here, beside the
    offer, never on it: replacing the frozen offer would orphan its learning
    slot (C131).
    """

    def __init__(self, session_token: str) -> None:
        self._session_token = session_token
        self._lock = threading.RLock()
        self._lifecycle: CorrectionLifecycle = "idle"
        self._next_epoch = 0
        self._routing_generation = 0
        self._target: CorrectionOfferTarget | None = None
        self._offer: CorrectionOffer | None = None
        self._picks: dict[int, int] = {}  # column -> row
        self._deadline: float | None = None

    def begin(self, target: CorrectionOfferTarget) -> None:
        with self._lock:
            if self._lifecycle != "idle" or target.session_token != self._session_token:
                raise ValueError("correction session already owns an offer")
            if target.renderer_epoch != self._next_epoch + 1:
                raise ValueError("correction renderer epoch must increase once")
            if target.routing_generation != self._routing_generation + 1:
                raise ValueError("correction routing generation must increase once")
            self._next_epoch = target.renderer_epoch
            self._routing_generation = target.routing_generation
            self._target = target
            self._lifecycle = "preparing"

    def presenting(self) -> None:
        with self._lock:
            if self._lifecycle != "preparing":
                raise ValueError("only a preparing correction may present")
            self._lifecycle = "presenting"

    def shown(self, offer: CorrectionOffer, deadline: float) -> None:
        with self._lock:
            if self._lifecycle != "presenting" or offer.target is not self._target:
                raise ValueError("stale correction presentation acknowledgement")
            if deadline <= offer.shown_at:
                raise ValueError("correction deadline must follow presentation")
            self._offer = offer
            self._picks = {}
            self._deadline = deadline
            self._lifecycle = "offered"

    def admission(self) -> tuple[CorrectionLifecycle, int] | None:
        with self._lock:
            if self._lifecycle == "idle":
                return None
            return self._lifecycle, self._routing_generation

    def active_offer(self) -> CorrectionOffer | None:
        with self._lock:
            return self._offer if self._lifecycle == "offered" else None

    def deadline(self) -> float | None:
        """When the open offer times out; the only deadline, moved by `touch`."""
        with self._lock:
            return self._deadline if self._lifecycle == "offered" else None

    def touch(self, deadline: float) -> None:
        """Restart the timeout after an accepted utterance or click (C102)."""
        with self._lock:
            if self._lifecycle == "offered":
                self._deadline = deadline

    def picks(self) -> tuple[int, ...]:
        """The picked rows in column order; candidates are listed column by column."""
        with self._lock:
            return tuple(sorted(self._picks.values()))

    def toggle(self, index: int) -> tuple[int, ...] | None:
        """Pick a column-view row, replacing its column's pick; a picked row clears (C99)."""
        with self._lock:
            offer = self._offer
            if (self._lifecycle != "offered" or offer is None or offer.result.view != "column"
                    or not 0 <= index < len(offer.labels)):
                return None
            column = next(number for number, value in enumerate(offer.result.columns)
                          if index in value.rows)
            if self._picks.get(column) == index:
                del self._picks[column]
            else:
                self._picks[column] = index
            return tuple(sorted(self._picks.values()))

    def consume(
        self, index: int, *, origin: Literal["voice", "click"],
        generation: int, choice_utterance_id: str | None = None,
    ) -> CorrectionChoice | None:
        """The numbered list's one choice, which ends the offer."""
        with self._lock:
            offer = self._offer
            if (self._lifecycle != "offered" or offer is None
                    or generation != self._routing_generation
                    or not 0 <= index < len(offer.labels)):
                return None
            self._lifecycle = "resolving"
            return CorrectionChoice(
                offer, (index,), (offer.labels[index],), origin, choice_utterance_id,
            )

    def consume_click(self, click: CorrectionChooserChoice) -> CorrectionChoice | None:
        with self._lock:
            offer = self._offer
            if (offer is None or self._lifecycle != "offered"
                    or click.target != "row"
                    or click.epoch != offer.target.renderer_epoch
                    or click.window_handle != offer.presentation_handle
                    or click.choice_index >= len(offer.labels)
                    or offer.labels[click.choice_index] != click.label):
                return None
            return self.consume(
                click.choice_index, origin="click",
                generation=offer.target.routing_generation,
            )

    def consume_done(
        self, *, origin: Literal["voice", "click"], generation: int,
        choice_utterance_id: str | None = None,
    ) -> CorrectionChoice | None:
        """The column view's picks as one choice, ending the offer; None without a pick (C100)."""
        with self._lock:
            offer = self._offer
            if (self._lifecycle != "offered" or offer is None
                    or generation != self._routing_generation or not self._picks):
                return None
            self._lifecycle = "resolving"
            indices = tuple(sorted(self._picks.values()))
            return CorrectionChoice(
                offer, indices, tuple(offer.labels[index] for index in indices),
                origin, choice_utterance_id,
            )

    def retire(self) -> CorrectionOffer | None:
        with self._lock:
            offer = self._offer
            self._offer = None
            self._target = None
            self._picks = {}
            self._deadline = None
            self._lifecycle = "idle"
            self._routing_generation += 1
            return offer

    @property
    def next_epoch(self) -> int:
        with self._lock:
            return self._next_epoch + 1

    @property
    def next_generation(self) -> int:
        with self._lock:
            return self._routing_generation + 1


def bind_correction_choices(
    target: VerifiedTarget, offer: CorrectionOfferTarget,
    candidates: tuple[CorrectionCandidate, ...],
) -> tuple[TransformedTarget | None, str | None]:
    """Verify every chosen row against the frozen text and splice them into one replacement.

    Each row is checked exactly as a single choice is; their spans must be
    ascending and disjoint, which one pick per column guarantees. No combined
    replay runs: the result is the rows' own text, as shown (C115, C132).
    """
    if not candidates:
        return None, "candidate_span"
    if target.source != offer.source:
        return None, "target_source"
    if target.text != offer.visible_text:
        return None, "visible_text"
    if (target.intrinsic_start, target.intrinsic_end) != (
        offer.intrinsic_start, offer.intrinsic_end
    ):
        return None, "intrinsic_span"
    intrinsic = offer.intrinsic_text
    pieces: list[str] = []
    previous_end = 0
    for candidate in candidates:
        start, end = candidate.final_span
        if not 0 <= start <= end <= len(intrinsic):
            return None, "candidate_span"
        if start < previous_end:
            return None, "candidate_overlap"
        if intrinsic[start:end] != candidate.expected_visible:
            return None, "candidate_text"
        if intrinsic[:start] + candidate.applied_text + intrinsic[end:] != candidate.resulting_text:
            return None, "candidate_result"
        pieces.extend((intrinsic[previous_end:start], candidate.applied_text))
        previous_end = end
    replacement = "".join((*pieces, intrinsic[previous_end:]))
    text = (
        target.text[:target.intrinsic_start]
        + replacement
        + target.text[target.intrinsic_end:]
    )
    if not is_tappable_record_text(text):
        return None, "replacement_tappability"
    return TransformedTarget(
        target.source, text, target.intrinsic_start,
        target.intrinsic_start + len(replacement),
    ), None
