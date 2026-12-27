# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import pytest

from voice_muffin.recognition.case_normalization import analyze_positional_case
from voice_muffin.recognition.casing import CasingRepair, load_default_casing_lexicon
from voice_muffin.recognition.model import (
    RecognitionCasingRepair,
    RecognitionPositionalCaseCandidate,
    RecognitionTextTrace,
    RecognizerProfile,
)
from voice_muffin.recognition.quality import (
    QualityAdapterResult,
    QualityProviderInfo,
)
from voice_muffin.recognition.quality_manager import QualityRecognitionManager
from voice_muffin.runtime.explanation import _trace_fields


@pytest.mark.parametrize(
    ("source", "expected_text", "expected_candidate"),
    (
        ("What's next", "What's next", ("What's", "what's")),
        ("Worker recovered", "Worker recovered", ("Worker", "worker")),
        ("A result", "A result", ("A", "a")),
        ("Paris in spring", "Paris in spring", ("Paris", "paris")),
        ("I agree", "I agree", None),
        ("Monday meeting", "Monday meeting", None),
        ("NASA launched", "NASA launched", None),
        ("OpenAI shipped", "OpenAI shipped", None),
        ("McDonald arrived", "McDonald arrived", None),
        ("hello there", "hello there", None),
        ("visit Paris today", "visit Paris today", None),
        ("monday meeting", "Monday meeting", None),
        ("İstanbul visit", "İstanbul visit", None),
    ),
)
def test_positional_case_analysis_preserves_text_and_finds_only_ambiguous_initials(
    source: str,
    expected_text: str,
    expected_candidate: tuple[str, str] | None,
) -> None:
    published, repairs, candidate = analyze_positional_case(
        source,
        load_default_casing_lexicon(),
    )

    assert published == expected_text
    if expected_candidate is None:
        assert candidate is None
    else:
        assert candidate == RecognitionPositionalCaseCandidate(
            0,
            *expected_candidate,
        )
    if source == "monday meeting":
        assert repairs == (RecognitionCasingRepair(0, "monday", "Monday"),)
    else:
        assert repairs == ()


def test_trace_retains_raw_whitespace_and_a_candidate_without_recasing_text() -> None:
    candidate = RecognitionPositionalCaseCandidate(0, "What's", "what's")

    trace = RecognitionTextTrace(
        raw_text="  What's   next  ",
        canonical_text="What's next",
        published_text="What's next",
        positional_case_candidate=candidate,
    )

    assert trace.raw_text == "  What's   next  "
    assert trace.canonical_text == "What's next"
    assert trace.published_text == "What's next"
    assert trace.transforms == ()
    assert trace.positional_case_candidate is candidate
    assert dict(_trace_fields(trace))["positional_case_candidate"] == (
        'token 0 "What\'s" -> "what\'s"'
    )


@pytest.mark.parametrize(
    "candidate",
    (
        RecognitionPositionalCaseCandidate(1, "What's", "what's"),
        RecognitionPositionalCaseCandidate(0, "Worker", "worker"),
    ),
)
def test_trace_rejects_noninitial_or_text_mismatched_candidates(
    candidate: RecognitionPositionalCaseCandidate,
) -> None:
    with pytest.raises(ValueError, match="published first token"):
        RecognitionTextTrace(
            "What's next",
            "What's next",
            "What's next",
            positional_case_candidate=candidate,
        )


def test_candidate_rejects_malformed_or_length_changing_forms() -> None:
    with pytest.raises(ValueError, match="only change token case"):
        RecognitionPositionalCaseCandidate(0, "Worker", "walker")
    with pytest.raises(ValueError, match="only change token case"):
        RecognitionPositionalCaseCandidate(0, "İ", "i̇")
    with pytest.raises(ValueError, match="uppercase cased character"):
        RecognitionPositionalCaseCandidate(0, "worker", "Worker")


def test_quality_manager_preserves_a_provider_positional_case_candidate() -> None:
    candidate = RecognitionPositionalCaseCandidate(0, "Worker", "worker")
    trace = RecognitionTextTrace(
        raw_text=" Worker recovered ",
        canonical_text="Worker recovered",
        published_text="Worker recovered",
        positional_case_candidate=candidate,
    )
    result = QualityAdapterResult(
        "success",
        "Worker recovered",
        raw_text=" Worker recovered ",
        text_trace=trace,
    )
    manager = QualityRecognitionManager(
        _Provider(emits_cased_text=True),
        RecognizerProfile(),
        casing_repair=CasingRepair(load_default_casing_lexicon()),
    )

    repaired = manager._repair_casing(result)

    assert repaired is result
    assert repaired.text_trace is trace
    assert repaired.text_trace.positional_case_candidate is candidate


def test_quality_manager_keeps_the_existing_traceless_vosk_path() -> None:
    manager = QualityRecognitionManager(
        _Provider(emits_cased_text=False),
        RecognizerProfile(),
        casing_repair=CasingRepair(load_default_casing_lexicon()),
    )

    repaired = manager._repair_casing(
        QualityAdapterResult("success", "  i   left monday  ")
    )

    assert repaired.text == "I left Monday"
    assert repaired.text_trace is not None
    assert repaired.text_trace.raw_text == "  i   left monday  "
    assert repaired.text_trace.transforms == ()
    assert repaired.text_trace.positional_case_candidate is None


class _Provider:
    def __init__(self, *, emits_cased_text: bool) -> None:
        self.info = QualityProviderInfo(
            "fake",
            "fake-model",
            "local",
            True,
            True,
            True,
            emits_cased_text,
        )

    def start_session(self, **kwargs: object) -> object:
        del kwargs
        raise AssertionError("not used")

    def close(self) -> None:
        return None
