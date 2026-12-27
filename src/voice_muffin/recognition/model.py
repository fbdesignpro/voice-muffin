# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypeAlias

from voice_muffin.audio.spans import CanonicalUtteranceAudio, SampleSpan

if TYPE_CHECKING:
    from voice_muffin.recognition.window_vocabulary import PreparedBiasVocabulary


ImmediateSource: TypeAlias = Literal[
    "general", "command_bias", "show_number", "grid_label", "correction_number"
]
RecognitionSource: TypeAlias = ImmediateSource | Literal["quality"]
RecognitionRoutingMode: TypeAlias = Literal[
    "normal",
    "show_transient",
    "show_sticky",
    "grid_transient",
    "grid_sticky",
    "correct_transient",
    "remember_application",
]
IMMEDIATE_SOURCES: tuple[ImmediateSource, ...] = (
    "general",
    "command_bias",
    "show_number",
    "grid_label",
    "correction_number",
)
RECOGNITION_ROUTING_MODES: tuple[RecognitionRoutingMode, ...] = (
    "normal",
    "show_transient",
    "show_sticky",
    "grid_transient",
    "grid_sticky",
    "correct_transient",
    "remember_application",
)
CommandShape: TypeAlias = Literal["closed", "open_window", "free_text"]
ArbitrationStatus: TypeAlias = Literal[
    "selected",
    "no_action",
    "recognition_ambiguous",
    "recognition_context_stale",
    "program_rejected",
]
ARBITRATION_STATUSES: tuple[ArbitrationStatus, ...] = (
    "selected",
    "no_action",
    "recognition_ambiguous",
    "recognition_context_stale",
    "program_rejected",
)
COMMAND_SHAPES: tuple[CommandShape, ...] = (
    "closed",
    "open_window",
    "free_text",
)
BiasVocabularyMode: TypeAlias = Literal["off", "command", "command_plus_context"]
RecognitionStatus: TypeAlias = Literal[
    "success",
    "no_speech",
    "no_text",
    "overflow",
    "deadline_exceeded",
    "recognizer_error",
    "cancelled",
    "stopped",
    "source_overloaded",
]
AdapterResultStatus: TypeAlias = Literal[
    "success",
    "no_speech",
    "no_text",
    "recognizer_error",
]
RecognitionTextTransformStage: TypeAlias = Literal[
    "punctuation_guard",
]
TimingUnavailableReason: TypeAlias = Literal[
    "adapter_unsupported",
    "missing_word_results",
    "non_finite_time",
    "invalid_word_order",
    "text_word_mismatch",
    "outside_canonical_audio",
    "audio_format_mismatch",
    "invalid_word_metadata",
]
TIMING_UNAVAILABLE_REASONS: frozenset[str] = frozenset(
    {
        "adapter_unsupported",
        "missing_word_results",
        "non_finite_time",
        "invalid_word_order",
        "text_word_mismatch",
        "outside_canonical_audio",
        "audio_format_mismatch",
        "invalid_word_metadata",
    }
)


def canonicalize_recognition_text(text: str) -> str:
    """Publish Voice Muffin's one canonical recognition-text representation."""

    if not isinstance(text, str):
        raise TypeError("recognition text must be a string")
    return " ".join(text.strip().split())


def is_canonical_recognition_text(text: str) -> bool:
    """Validate canonical recognition text without normalizing or rebuilding it."""

    if not isinstance(text, str) or not text:
        return False
    previous_was_space = False
    for character in text:
        if character.isspace():
            if character != " " or previous_was_space:
                return False
            previous_was_space = True
        else:
            previous_was_space = False
    return not text[0].isspace() and not text[-1].isspace()


@dataclass(frozen=True)
class RecognitionCasingRepair:
    """One exact, token-preserving intrinsic casing edit."""

    token_index: int
    before: str
    after: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.token_index, int)
            or isinstance(self.token_index, bool)
            or self.token_index < 0
        ):
            raise ValueError("recognition casing token_index must be non-negative")
        if (
            not isinstance(self.before, str)
            or not self.before
            or not isinstance(self.after, str)
            or not self.after
        ):
            raise ValueError("recognition casing repair tokens must not be empty")
        if (
            self.before == self.after
            or self.before.casefold() != self.after.casefold()
            or len(self.before) != len(self.after)
        ):
            raise ValueError(
                "recognition casing repairs may only change token case"
            )


@dataclass(frozen=True)
class RecognitionPositionalCaseCandidate:
    """One recognizer-leading capital that smart insertion may lowercase."""

    token_index: int
    before: str
    continuation: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.token_index, int)
            or isinstance(self.token_index, bool)
            or self.token_index < 0
        ):
            raise ValueError(
                "recognition positional-case token_index must be non-negative"
            )
        if (
            not isinstance(self.before, str)
            or not self.before
            or self.before.split() != [self.before]
            or not isinstance(self.continuation, str)
            or not self.continuation
            or self.continuation.split() != [self.continuation]
        ):
            raise ValueError(
                "recognition positional-case forms must be nonempty tokens"
            )
        if (
            self.before == self.continuation
            or self.before.casefold() != self.continuation.casefold()
            or len(self.before) != len(self.continuation)
        ):
            raise ValueError(
                "recognition positional-case forms may only change token case"
            )
        first_cased = next(
            (
                index
                for index, character in enumerate(self.before)
                if character.lower() != character.upper()
            ),
            None,
        )
        if first_cased is None or not self.before[first_cased].isupper():
            raise ValueError(
                "recognition positional-case input must start with an uppercase "
                "cased character"
            )
        expected = (
            self.before[:first_cased]
            + self.before[first_cased].lower()
            + self.before[first_cased + 1 :]
        )
        if len(expected) != len(self.before) or self.continuation != expected:
            raise ValueError(
                "recognition positional-case continuation must lowercase only "
                "the first cased character"
            )


@dataclass(frozen=True)
class RecognitionTextRemoval:
    """One exact character removed at its pre-transform index."""

    character_index: int
    character: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.character_index, int)
            or isinstance(self.character_index, bool)
            or self.character_index < 0
        ):
            raise ValueError("recognition text removal index must be non-negative")
        if not isinstance(self.character, str) or len(self.character) != 1:
            raise ValueError(
                "recognition text removal must retain exactly one character"
            )


@dataclass(frozen=True)
class RecognitionTextTransform:
    """One typed provider transform with exact before/after edit evidence."""

    stage: RecognitionTextTransformStage
    before: str
    after: str
    removed_characters: tuple[RecognitionTextRemoval, ...] = ()

    def __post_init__(self) -> None:
        if self.stage != "punctuation_guard":
            raise ValueError(f"unsupported recognition text transform: {self.stage!r}")
        if not isinstance(self.before, str) or not isinstance(self.after, str):
            raise TypeError("recognition text transform stages must be strings")
        if self.before == self.after:
            raise ValueError("recognition text transforms must change text")
        if not is_canonical_recognition_text(self.before) or not is_canonical_recognition_text(
            self.after
        ):
            raise ValueError(
                "recognition text transform stages must be nonempty and canonical"
            )
        if not isinstance(self.removed_characters, tuple) or not all(
            isinstance(removal, RecognitionTextRemoval)
            for removal in self.removed_characters
        ):
            raise TypeError(
                "recognition text transform removals must be immutable removal values"
            )
        if not self.removed_characters:
            raise ValueError(
                "punctuation guard transforms require character removals"
            )
        if (
            apply_recognition_text_removals(
                self.before,
                self.removed_characters,
            )
            != self.after
        ):
            raise ValueError(
                "recognition text removals do not produce the transform output"
            )


@dataclass(frozen=True)
class RecognitionTextTrace:
    """Producer-owned raw, canonical, and casing-published text evidence."""

    raw_text: str
    canonical_text: str
    published_text: str
    casing_repairs: tuple[RecognitionCasingRepair, ...] = ()
    raw_length: int | None = None
    canonical_length: int | None = None
    published_length: int | None = None
    casing_repair_count: int | None = None
    redacted: bool = False
    transforms: tuple[RecognitionTextTransform, ...] = ()
    positional_case_candidate: RecognitionPositionalCaseCandidate | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.redacted, bool):
            raise TypeError("recognition trace redacted must be a boolean")
        if not isinstance(self.casing_repairs, tuple) or not all(
            isinstance(repair, RecognitionCasingRepair)
            for repair in self.casing_repairs
        ):
            raise TypeError(
                "recognition trace casing repairs must be immutable repair values"
            )
        if not isinstance(self.transforms, tuple) or not all(
            isinstance(transform, RecognitionTextTransform)
            for transform in self.transforms
        ):
            raise TypeError(
                "recognition trace transforms must be immutable transform values"
            )
        if self.positional_case_candidate is not None and not isinstance(
            self.positional_case_candidate,
            RecognitionPositionalCaseCandidate,
        ):
            raise TypeError(
                "recognition trace positional case must be a typed candidate"
            )

        lengths = (
            ("raw_length", self.raw_length, len(self.raw_text)),
            ("canonical_length", self.canonical_length, len(self.canonical_text)),
            ("published_length", self.published_length, len(self.published_text)),
        )
        for name, configured, observed in lengths:
            if configured is None:
                object.__setattr__(self, name, observed)
                continue
            if (
                not isinstance(configured, int)
                or isinstance(configured, bool)
                or configured < 0
            ):
                raise ValueError(f"recognition trace {name} must be non-negative")
            if not self.redacted and configured != observed:
                raise ValueError(
                    f"recognition trace {name} differs from its text stage"
                )

        repair_count = self.casing_repair_count
        if repair_count is None:
            repair_count = len(self.casing_repairs)
            object.__setattr__(self, "casing_repair_count", repair_count)
        elif (
            not isinstance(repair_count, int)
            or isinstance(repair_count, bool)
            or repair_count < 0
        ):
            raise ValueError(
                "recognition trace casing_repair_count must be non-negative"
            )

        if self.redacted:
            if (
                self.raw_text
                or self.canonical_text
                or self.published_text
                or self.casing_repairs
                or self.transforms
                or self.positional_case_candidate is not None
            ):
                raise ValueError(
                    "a redacted recognition trace cannot retain text or repair tokens"
                )
            return

        if not all(
            isinstance(value, str)
            for value in (
                self.raw_text,
                self.canonical_text,
                self.published_text,
            )
        ):
            raise TypeError("recognition trace stages must be strings")
        canonical_raw = canonicalize_recognition_text(self.raw_text)
        if self.transforms:
            if canonical_raw != self.transforms[0].before:
                raise ValueError(
                    "recognition trace raw text differs from its first transform"
                )
            previous = self.transforms[0]
            for transform in self.transforms[1:]:
                if previous.after != transform.before:
                    raise ValueError(
                        "recognition text transform chain has mismatched stages"
                    )
                previous = transform
            if previous.after != self.canonical_text:
                raise ValueError(
                    "recognition text transform chain does not produce its canonical stage"
                )
        elif canonical_raw != self.canonical_text:
            raise ValueError(
                "recognition trace raw text does not produce its canonical stage"
            )
        if not is_canonical_recognition_text(self.canonical_text):
            raise ValueError(
                "recognition trace canonical text must be nonempty and canonical"
            )
        if not is_canonical_recognition_text(self.published_text):
            raise ValueError(
                "recognition trace published text must be nonempty and canonical"
            )
        if repair_count != len(self.casing_repairs):
            raise ValueError(
                "recognition trace repair count differs from its edit evidence"
            )
        if (
            apply_recognition_casing_repairs(
                self.canonical_text,
                self.casing_repairs,
            )
            != self.published_text
        ):
            raise ValueError(
                "recognition trace casing edits do not produce its published stage"
            )
        candidate = self.positional_case_candidate
        if candidate is not None and (
            candidate.token_index != 0
            or self.published_text.split(" ")[0] != candidate.before
        ):
            raise ValueError(
                "recognition positional-case candidate differs from the published "
                "first token"
            )

    def redacted_copy(self) -> RecognitionTextTrace:
        """Remove all text stages together while retaining structural evidence."""

        return RecognitionTextTrace(
            raw_text="",
            canonical_text="",
            published_text="",
            raw_length=self.raw_length,
            canonical_length=self.canonical_length,
            published_length=self.published_length,
            casing_repair_count=self.casing_repair_count,
            redacted=True,
        )


def apply_recognition_casing_repairs(
    canonical_text: str,
    repairs: tuple[RecognitionCasingRepair, ...],
) -> str:
    """Apply validated ordered token edits without consulting a casing lexicon."""

    if not is_canonical_recognition_text(canonical_text):
        raise ValueError("casing repair application requires canonical text")
    if not isinstance(repairs, tuple):
        raise TypeError("recognition casing repairs must be a tuple")
    tokens = canonical_text.split(" ")
    previous_index = -1
    for repair in repairs:
        if not isinstance(repair, RecognitionCasingRepair):
            raise TypeError("recognition casing repair value is invalid")
        if repair.token_index <= previous_index:
            raise ValueError(
                "recognition casing repairs must be unique and ordered"
            )
        if repair.token_index >= len(tokens):
            raise ValueError("recognition casing repair index is outside the text")
        if tokens[repair.token_index] != repair.before:
            raise ValueError(
                "recognition casing repair before-token differs from canonical text"
            )
        tokens[repair.token_index] = repair.after
        previous_index = repair.token_index
    return " ".join(tokens)


def apply_recognition_text_removals(
    canonical_text: str,
    removals: tuple[RecognitionTextRemoval, ...],
) -> str:
    """Apply exact indexed removals and restore canonical whitespace."""

    if not is_canonical_recognition_text(canonical_text):
        raise ValueError("text removal application requires canonical text")
    if not isinstance(removals, tuple):
        raise TypeError("recognition text removals must be a tuple")
    removed_indexes: set[int] = set()
    previous_index = -1
    for removal in removals:
        if not isinstance(removal, RecognitionTextRemoval):
            raise TypeError("recognition text removal value is invalid")
        if removal.character_index <= previous_index:
            raise ValueError(
                "recognition text removals must be unique and ordered"
            )
        if removal.character_index >= len(canonical_text):
            raise ValueError("recognition text removal index is outside the text")
        if canonical_text[removal.character_index] != removal.character:
            raise ValueError(
                "recognition text removal character differs from transform input"
            )
        removed_indexes.add(removal.character_index)
        previous_index = removal.character_index
    return canonicalize_recognition_text(
        "".join(
            character
            for index, character in enumerate(canonical_text)
            if index not in removed_indexes
        )
    )


@dataclass(frozen=True)
class TimedWord:
    """One normalized token and its half-open canonical sample span."""

    text: str
    normalized_token: str
    span: SampleSpan
    confidence: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text:
            raise ValueError("timed word text must not be empty")
        if self.text != " ".join(self.text.split()):
            raise ValueError("timed word text must be normalized")
        if (
            not isinstance(self.normalized_token, str)
            or not self.normalized_token
            or self.normalized_token != " ".join(self.normalized_token.split())
            or " " in self.normalized_token
        ):
            raise ValueError("normalized_token must contain one normalized token")
        if not isinstance(self.span, SampleSpan):
            raise TypeError("timed word span must be a SampleSpan")
        if self.confidence is not None and (
            not isinstance(self.confidence, int | float)
            or isinstance(self.confidence, bool)
            or not math.isfinite(float(self.confidence))
        ):
            raise ValueError("timed word confidence must be finite")


@dataclass(frozen=True)
class RecognitionOption:
    """One ordered recognizer hypothesis and its uncalibrated native weight."""

    text: str
    weight: float | None = None

    def __post_init__(self) -> None:
        if not is_canonical_recognition_text(self.text):
            raise ValueError("recognition option text must be nonempty and canonical")
        if self.weight is not None and (
            not isinstance(self.weight, int | float)
            or isinstance(self.weight, bool)
            or not math.isfinite(float(self.weight))
        ):
            raise ValueError("recognition option weight must be finite")


@dataclass(frozen=True)
class AdapterTiming:
    """Recognizer-neutral integer timing before utterance/source binding."""

    sample_rate: int
    words: tuple[TimedWord, ...]
    complete: bool
    unavailable_reason: TimingUnavailableReason | None = None


@dataclass(frozen=True)
class CandidateTiming:
    """Final word timing bound to exactly one immediate candidate provenance."""

    utterance_id: str
    source: ImmediateSource
    sample_rate: int
    words: tuple[TimedWord, ...]
    complete: bool
    unavailable_reason: TimingUnavailableReason | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.utterance_id, str) or not self.utterance_id:
            raise ValueError("candidate timing utterance_id must not be empty")
        if self.source not in IMMEDIATE_SOURCES:
            raise ValueError(f"unsupported recognition source: {self.source!r}")
        if not isinstance(self.sample_rate, int) or isinstance(self.sample_rate, bool):
            raise TypeError("candidate timing sample_rate must be an integer")
        if self.sample_rate <= 0:
            raise ValueError("candidate timing sample_rate must be positive")
        if not isinstance(self.words, tuple) or not all(
            isinstance(word, TimedWord) for word in self.words
        ):
            raise TypeError("candidate timing words must be a tuple of TimedWord")
        if not isinstance(self.complete, bool):
            raise TypeError("candidate timing complete must be a boolean")
        if self.complete:
            if not self.words:
                raise ValueError("complete candidate timing must contain words")
            if self.unavailable_reason is not None:
                raise ValueError("complete candidate timing cannot have a failure reason")
        else:
            if self.words:
                raise ValueError("unavailable candidate timing cannot expose partial words")
            if self.unavailable_reason is None:
                raise ValueError("unavailable candidate timing needs a bounded reason")
            if self.unavailable_reason not in TIMING_UNAVAILABLE_REASONS:
                raise ValueError("unsupported timing-unavailable reason")

        previous_end = 0
        for word in self.words:
            if word.span.start_sample < previous_end:
                raise ValueError("timed word spans must be monotonic and non-overlapping")
            previous_end = word.span.end_sample

    def validate_audio(self, audio: CanonicalUtteranceAudio) -> None:
        """Fail closed unless these spans belong to the supplied canonical audio."""

        if not isinstance(audio, CanonicalUtteranceAudio):
            raise TypeError("audio must be CanonicalUtteranceAudio")
        if audio.utterance_id != self.utterance_id:
            raise ValueError("candidate timing and canonical audio utterance ids differ")
        if audio.format.sample_rate != self.sample_rate:
            raise ValueError("candidate timing and canonical audio sample rates differ")
        for word in self.words:
            audio.validate_span(word.span)


@dataclass(frozen=True)
class RecognizerProfile:
    """Recognizer-neutral audio and source configuration for one worker lane."""

    source: ImmediateSource = "general"
    sample_rate: int = 16000
    channels: int = 1
    sample_width_bytes: int = 2

    def __post_init__(self) -> None:
        if self.source not in IMMEDIATE_SOURCES:
            raise ValueError(f"unsupported recognition source: {self.source!r}")
        for name in ("sample_rate", "channels", "sample_width_bytes"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"recognizer profile {name} must be an integer")
            if value <= 0:
                raise ValueError(f"recognizer profile {name} must be positive")

    @property
    def bytes_per_second(self) -> int:
        return self.sample_rate * self.channels * self.sample_width_bytes


@dataclass(frozen=True)
class AdapterFinalResult:
    """The bounded, Vosk-free final result returned by an adapter."""

    status: AdapterResultStatus
    text: str = ""
    confidence: float | None = None
    alternatives: tuple[str, ...] = ()
    detail: str | None = None
    contains_unknown: bool = False
    timing: AdapterTiming | None = None
    model_options: tuple[RecognitionOption, ...] = ()


@dataclass(frozen=True)
class RecognizerSourceCapabilities:
    """Recognizer-neutral features available to one immediate source."""

    unconstrained_decoding: bool
    fixed_command_bias: bool
    dynamic_context_bias: bool
    model_lexicon: bool
    emits_cased_text: bool


@dataclass(frozen=True)
class RecognitionCandidate:
    source: RecognitionSource
    text: str
    tokens: tuple[str, ...]
    confidence: float | None = None
    alternatives: tuple[str, ...] = ()
    bias_vocabulary_mode: BiasVocabularyMode | None = None
    bias_vocabulary_version: int | None = None
    contains_unknown: bool = False
    candidate_id: str = ""
    utterance_id: str = ""
    timing: CandidateTiming | None = None
    model_options: tuple[RecognitionOption, ...] = ()

    def __post_init__(self) -> None:
        if self.source not in (*IMMEDIATE_SOURCES, "quality"):
            raise ValueError(f"unsupported recognition source: {self.source!r}")
        if not isinstance(self.text, str):
            raise TypeError("recognition candidate text must be a string")
        if not is_canonical_recognition_text(self.text):
            raise ValueError("recognition candidate text must be nonempty and canonical")
        if (
            not isinstance(self.tokens, tuple)
            or not all(isinstance(token, str) and token for token in self.tokens)
            or self.tokens != tuple(self.text.split(" "))
        ):
            raise ValueError(
                "recognition candidate tokens must exactly partition canonical text"
            )
        if (
            not isinstance(self.alternatives, tuple)
            or not all(
                is_canonical_recognition_text(alternative)
                for alternative in self.alternatives
            )
        ):
            raise ValueError(
                "recognition candidate alternatives must be canonical text"
            )
        if (
            not isinstance(self.model_options, tuple)
            or not all(
                isinstance(option, RecognitionOption)
                for option in self.model_options
            )
        ):
            raise TypeError(
                "recognition candidate model_options must be RecognitionOption values"
            )
        if self.model_options and tuple(
            option.text for option in self.model_options
        ) != (self.text, *self.alternatives):
            raise ValueError(
                "recognition candidate model options must align with selected text "
                "and alternatives"
            )
        if self.timing is None:
            return
        if not self.candidate_id or not self.utterance_id:
            raise ValueError("a timed candidate needs candidate and utterance identity")
        if self.timing.utterance_id != self.utterance_id:
            raise ValueError("candidate and timing utterance ids must match")
        if self.timing.source != self.source:
            raise ValueError("candidate and timing sources must match")
        if self.timing.complete and tuple(
            word.normalized_token.casefold() for word in self.timing.words
        ) != tuple(token.casefold() for token in self.tokens):
            raise ValueError("candidate tokens and timed words must align one-to-one")


@dataclass(frozen=True)
class SourceRecognitionOutcome:
    source: ImmediateSource
    status: RecognitionStatus
    candidate: RecognitionCandidate | None
    frame_count: int
    audio_duration_ms: float
    decode_duration_ms: float
    finalize_duration_ms: float
    detail: str | None = None
    casing_repairs: int = 0
    text_trace: RecognitionTextTrace | None = None

    def __post_init__(self) -> None:
        # Quality candidates enter routing separately, never worker completion accounting.
        if self.source not in IMMEDIATE_SOURCES:
            raise ValueError(f"unsupported immediate source: {self.source!r}")
        if self.candidate is not None and self.candidate.source == "quality":
            raise ValueError("quality candidates cannot complete an immediate source")


@dataclass(frozen=True)
class StreamingRecognitionOutcome:
    utterance_id: str
    sources: tuple[SourceRecognitionOutcome, ...]
    candidates: tuple[RecognitionCandidate, ...]


class RecognitionTicket:
    """One-shot publication boundary between streaming recognition and a session."""

    def __init__(
        self,
        utterance_id: str,
        source_profiles: tuple[RecognizerProfile, ...],
        *,
        created_monotonic: float | None = None,
        deadline_monotonic: float | None = None,
        bias_vocabulary: PreparedBiasVocabulary | None = None,
        routing_mode: RecognitionRoutingMode = "normal",
        routing_generation: int = 0,
        regular_fallback_allowed: bool | None = None,
        transient_general_safety_veto: bool = False,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if not utterance_id:
            raise ValueError("utterance_id must not be empty")
        if not source_profiles:
            raise ValueError("a recognition ticket needs at least one source profile")
        if len({profile.source for profile in source_profiles}) != len(source_profiles):
            raise ValueError("recognition ticket source profiles must be unique")
        if deadline_monotonic is not None:
            _validate_deadline(deadline_monotonic)
        if routing_mode not in RECOGNITION_ROUTING_MODES:
            raise ValueError(f"unsupported recognition routing mode: {routing_mode!r}")
        if (
            not isinstance(routing_generation, int)
            or isinstance(routing_generation, bool)
            or routing_generation < 0
        ):
            raise ValueError("recognition routing generation must be non-negative")
        if not isinstance(transient_general_safety_veto, bool):
            raise TypeError("transient general safety-veto flag must be a boolean")
        if transient_general_safety_veto and routing_mode not in {"show_transient", "grid_transient"}:
            raise ValueError(
                "the transient general safety veto requires show_transient routing"
            )
        expected_regular_fallback = routing_mode not in {
            "show_transient",
            "show_sticky",
            "grid_transient",
            "grid_sticky",
            "correct_transient",
            "remember_application",
        }
        if regular_fallback_allowed is None:
            regular_fallback_allowed = expected_regular_fallback
        elif not isinstance(regular_fallback_allowed, bool):
            raise TypeError("regular_fallback_allowed must be a boolean")
        elif regular_fallback_allowed != expected_regular_fallback:
            raise ValueError(
                "regular fallback does not match the recognition routing mode"
            )

        self.utterance_id = utterance_id
        self.source_profiles = source_profiles
        self.created_monotonic = (
            monotonic() if created_monotonic is None else created_monotonic
        )
        self._monotonic = monotonic
        self._condition = threading.Condition()
        self._deadline_monotonic = deadline_monotonic
        self.bias_vocabulary = bias_vocabulary
        self.routing_mode = routing_mode
        self.routing_generation = routing_generation
        self.regular_fallback_allowed = regular_fallback_allowed
        self.transient_general_safety_veto = transient_general_safety_veto
        self._outcome: StreamingRecognitionOutcome | None = None
        self._completed_monotonic: float | None = None
        self._done_callbacks: list[Callable[[RecognitionTicket], None]] = []

    @property
    def deadline_monotonic(self) -> float | None:
        with self._condition:
            return self._deadline_monotonic

    @property
    def deadline(self) -> float | None:
        return self.deadline_monotonic

    @property
    def profiles(self) -> tuple[RecognizerProfile, ...]:
        return self.source_profiles

    @property
    def outcome(self) -> StreamingRecognitionOutcome | None:
        with self._condition:
            return self._outcome

    @property
    def result(self) -> StreamingRecognitionOutcome | None:
        return self.outcome

    @property
    def completed_monotonic(self) -> float | None:
        with self._condition:
            return self._completed_monotonic

    @property
    def done(self) -> bool:
        with self._condition:
            return self._outcome is not None

    @property
    def is_terminal(self) -> bool:
        return self.done

    @property
    def terminal_status(self) -> RecognitionStatus | None:
        with self._condition:
            if self._outcome is None or not self._outcome.sources:
                return None
            return self._outcome.sources[0].status

    def set_deadline(self, deadline_monotonic: float) -> bool:
        """Publish the SpeechEnd-based absolute deadline exactly once."""

        _validate_deadline(deadline_monotonic)
        with self._condition:
            if self._deadline_monotonic is not None:
                return self._deadline_monotonic == deadline_monotonic
            self._deadline_monotonic = deadline_monotonic
            self._condition.notify_all()
            return True

    def complete(self, outcome: StreamingRecognitionOutcome) -> bool:
        """Publish an immutable outcome; the first terminal transition wins."""

        if outcome.utterance_id != self.utterance_id:
            raise ValueError("ticket and outcome utterance ids must match")
        callbacks: tuple[Callable[[RecognitionTicket], None], ...]
        with self._condition:
            if self._outcome is not None:
                return False
            self._outcome = outcome
            self._completed_monotonic = self._monotonic()
            callbacks = tuple(self._done_callbacks)
            self._done_callbacks.clear()
            self._condition.notify_all()
        for callback in callbacks:
            callback(self)
        return True

    def add_done_callback(self, callback: Callable[[RecognitionTicket], None]) -> None:
        """Invoke ``callback`` once after publication, including late registration."""

        call_now = False
        with self._condition:
            if self._outcome is None:
                self._done_callbacks.append(callback)
            else:
                call_now = True
        if call_now:
            callback(self)

    def fail(
        self,
        status: RecognitionStatus,
        *,
        detail: str | None = None,
        frame_count: int = 0,
        audio_duration_ms: float = 0.0,
        decode_duration_ms: float = 0.0,
        finalize_duration_ms: float = 0.0,
    ) -> bool:
        if status == "success":
            raise ValueError("RecognitionTicket.fail cannot publish success")
        return self.complete(
            failed_recognition_outcome(
                self.utterance_id,
                self.source_profiles,
                status,
                detail=detail,
                frame_count=frame_count,
                audio_duration_ms=audio_duration_ms,
                decode_duration_ms=decode_duration_ms,
                finalize_duration_ms=finalize_duration_ms,
            )
        )

    def wait(self, timeout: float | None = None) -> StreamingRecognitionOutcome | None:
        if timeout is not None and timeout < 0:
            raise ValueError("ticket wait timeout must be non-negative")
        with self._condition:
            if self._outcome is None:
                self._condition.wait_for(lambda: self._outcome is not None, timeout=timeout)
            return self._outcome

    def wait_until_deadline(self) -> StreamingRecognitionOutcome | None:
        outcome = self.outcome
        if outcome is not None:
            return outcome
        deadline = self.deadline_monotonic
        if deadline is None:
            raise RuntimeError("recognition ticket deadline has not been published")
        return self.wait(timeout=max(0.0, deadline - self._monotonic()))


def successful_recognition_outcome(
    utterance_id: str,
    profile: RecognizerProfile,
    text: str,
    *,
    confidence: float | None = None,
    alternatives: tuple[str, ...] = (),
    model_options: tuple[RecognitionOption, ...] = (),
    frame_count: int = 0,
    audio_duration_ms: float = 0.0,
    decode_duration_ms: float = 0.0,
    finalize_duration_ms: float = 0.0,
    bias_vocabulary_mode: BiasVocabularyMode | None = None,
    bias_vocabulary_version: int | None = None,
    contains_unknown: bool = False,
    candidate_id: str | None = None,
    timing: CandidateTiming | None = None,
) -> StreamingRecognitionOutcome:
    canonical_text = canonicalize_recognition_text(text)
    if not canonical_text:
        raise ValueError("successful recognition text must not be empty")
    canonical_alternatives = tuple(
        canonicalize_recognition_text(alternative)
        for alternative in alternatives
    )
    published_options = model_options or (
        RecognitionOption(canonical_text, confidence),
        *(
            RecognitionOption(alternative)
            for alternative in canonical_alternatives
        ),
    )
    selected_candidate_id = candidate_id or _candidate_id(utterance_id, profile.source)
    candidate = RecognitionCandidate(
        source=profile.source,
        text=canonical_text,
        tokens=tuple(canonical_text.split(" ")),
        confidence=confidence,
        alternatives=canonical_alternatives,
        bias_vocabulary_mode=bias_vocabulary_mode,
        bias_vocabulary_version=bias_vocabulary_version,
        contains_unknown=contains_unknown,
        candidate_id=selected_candidate_id,
        utterance_id=utterance_id,
        timing=timing,
        model_options=published_options,
    )
    source = SourceRecognitionOutcome(
        source=profile.source,
        status="success",
        candidate=candidate,
        frame_count=frame_count,
        audio_duration_ms=audio_duration_ms,
        decode_duration_ms=decode_duration_ms,
        finalize_duration_ms=finalize_duration_ms,
        text_trace=RecognitionTextTrace(
            raw_text=text,
            canonical_text=canonical_text,
            published_text=canonical_text,
        ),
    )
    return StreamingRecognitionOutcome(utterance_id, (source,), (candidate,))


def completed_recognition_ticket(
    utterance_id: str,
    text: str,
    *,
    profile: RecognizerProfile | None = None,
    confidence: float | None = None,
    alternatives: tuple[str, ...] = (),
    model_options: tuple[RecognitionOption, ...] = (),
    routing_mode: RecognitionRoutingMode = "normal",
    routing_generation: int = 0,
    regular_fallback_allowed: bool | None = None,
    transient_general_safety_veto: bool = False,
    monotonic: Callable[[], float] = time.monotonic,
) -> RecognitionTicket:
    """Create a completed fake ticket for direct session and integration tests."""

    selected_profile = profile or RecognizerProfile()
    ticket = RecognitionTicket(
        utterance_id,
        (selected_profile,),
        routing_mode=routing_mode,
        routing_generation=routing_generation,
        regular_fallback_allowed=regular_fallback_allowed,
        transient_general_safety_veto=transient_general_safety_veto,
        monotonic=monotonic,
    )
    ticket.complete(
        successful_recognition_outcome(
            utterance_id,
            selected_profile,
            text,
            confidence=confidence,
            alternatives=alternatives,
            model_options=model_options,
        )
    )
    return ticket


def failed_recognition_outcome(
    utterance_id: str,
    profiles: tuple[RecognizerProfile, ...],
    status: RecognitionStatus,
    *,
    detail: str | None = None,
    frame_count: int = 0,
    audio_duration_ms: float = 0.0,
    decode_duration_ms: float = 0.0,
    finalize_duration_ms: float = 0.0,
) -> StreamingRecognitionOutcome:
    if status == "success":
        raise ValueError("failed recognition outcome cannot use success status")
    sources = tuple(
        SourceRecognitionOutcome(
            source=profile.source,
            status=status,
            candidate=None,
            frame_count=frame_count,
            audio_duration_ms=audio_duration_ms,
            decode_duration_ms=decode_duration_ms,
            finalize_duration_ms=finalize_duration_ms,
            detail=detail,
        )
        for profile in profiles
    )
    return StreamingRecognitionOutcome(utterance_id, sources, ())


def _validate_deadline(value: float) -> None:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise TypeError("recognition ticket deadline must be numeric")
    if not math.isfinite(value):
        raise ValueError("recognition ticket deadline must be finite")


def unavailable_candidate_timing(
    utterance_id: str,
    source: ImmediateSource,
    sample_rate: int,
    reason: TimingUnavailableReason,
) -> CandidateTiming:
    return CandidateTiming(
        utterance_id=utterance_id,
        source=source,
        sample_rate=sample_rate,
        words=(),
        complete=False,
        unavailable_reason=reason,
    )


def candidate_id(utterance_id: str, source: RecognitionSource) -> str:
    return _candidate_id(utterance_id, source)


def _candidate_id(utterance_id: str, source: RecognitionSource) -> str:
    if not utterance_id:
        raise ValueError("utterance_id must not be empty")
    if source not in (*IMMEDIATE_SOURCES, "quality"):
        raise ValueError(f"unsupported recognition source: {source!r}")
    return f"{utterance_id}:{source}:top"


__all__ = [
    "IMMEDIATE_SOURCES",
    "RECOGNITION_ROUTING_MODES",
    "TIMING_UNAVAILABLE_REASONS",
    "AdapterFinalResult",
    "AdapterResultStatus",
    "AdapterTiming",
    "BiasVocabularyMode",
    "CandidateTiming",
    "ImmediateSource",
    "RecognitionCandidate",
    "RecognitionCasingRepair",
    "RecognitionOption",
    "RecognitionPositionalCaseCandidate",
    "RecognitionRoutingMode",
    "RecognitionSource",
    "RecognitionStatus",
    "RecognitionTextRemoval",
    "RecognitionTextTrace",
    "RecognitionTextTransform",
    "RecognitionTextTransformStage",
    "RecognitionTicket",
    "RecognizerProfile",
    "RecognizerSourceCapabilities",
    "SourceRecognitionOutcome",
    "StreamingRecognitionOutcome",
    "TimedWord",
    "TimingUnavailableReason",
    "apply_recognition_casing_repairs",
    "apply_recognition_text_removals",
    "candidate_id",
    "canonicalize_recognition_text",
    "completed_recognition_ticket",
    "failed_recognition_outcome",
    "is_canonical_recognition_text",
    "successful_recognition_outcome",
    "unavailable_candidate_timing",
]
