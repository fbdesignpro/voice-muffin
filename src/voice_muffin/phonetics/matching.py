# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, replace
from typing import Literal

from voice_muffin.phonetics.pronunciation import Phones, PronunciationService


@dataclass(frozen=True)
class Word:
    text: str
    start: int
    end: int
    run: int


@dataclass(frozen=True)
class PhoneticCandidate:
    source_index: int
    start: int
    end: int
    text: str
    phones: Phones
    score: float
    caret_distance_chars: int = 0
    phone_edit_distance: int | None = None
    direction: str = ""
    disposition: str = "qualifying"


@dataclass(frozen=True)
class PhoneticEvidence:
    status: Literal[
        "disabled", "unavailable", "over_limit", "below_threshold", "matched", "no_context"
    ]
    query_phones: Phones = ()
    backend: str = ""
    error: str = ""
    candidates_scored: int = 0
    best_score: float | None = None
    elapsed_ms: float = 0
    shortlist: tuple[PhoneticCandidate, ...] = ()
    candidates: tuple[PhoneticCandidate, ...] = ()
    minimum_similarity: float | None = None
    proximity_band: float | None = None


def lexical_words(text: str, *, trim_left: bool = False, trim_right: bool = False) -> tuple[Word, ...]:
    """Keep Unicode lexical boundaries and prevent spans crossing structural barriers."""
    words: list[Word] = []
    index = 0
    run = 0
    while index < len(text):
        char = text[index]
        if char in "\r\n\u2028\u2029\ufffc":
            run += 1
        if not char.isalnum():
            index += 1
            continue
        start = index
        index += 1
        while index < len(text):
            char = text[index]
            if (char.isalnum() or unicodedata.category(char).startswith("M")
                    or (char in "'’" and index + 1 < len(text) and text[index + 1].isalnum())):
                index += 1
            else:
                break
        if (trim_left and start == 0) or (trim_right and index == len(text)):
            continue
        words.append(Word(text[start:index], start, index, run))
    return tuple(words)


def score_candidates(
    query: tuple[Word, ...], sources: tuple[tuple[str, tuple[Word, ...]], ...],
    service: PronunciationService,
) -> tuple[tuple[PhoneticCandidate, ...], PhoneticEvidence]:
    """Batch cache misses once; score bounded word spans over whole phone tokens."""
    from rapidfuzz.distance import Levenshtein

    all_words = (*query, *(word for _, words in sources for word in words))
    pronunciations = service.pronounce(tuple(word.text for word in all_words))
    query_parts = pronunciations[:len(query)]
    query_phones = tuple(phone for part in query_parts for phone in part)
    if not query_phones or any(not part for part in query_parts):
        return (), PhoneticEvidence("below_threshold", backend=service.provider.identity)
    offset = len(query)
    candidates: list[PhoneticCandidate] = []
    compared: dict[tuple[int, int, int], PhoneticCandidate] = {}
    count = 0
    best = 0.0
    minimum = service.config.minimum_similarity
    for source_index, (text, words) in enumerate(sources):
        parts = pronunciations[offset:offset + len(words)]
        offset += len(words)
        for start, word in enumerate(words):
            # Include every searchable word in diagnostics, even when the length
            # bound can reject it without a ranking comparison. Spans stay bounded.
            word_phones = parts[start]
            word_score = float(Levenshtein.normalized_similarity(query_phones, word_phones))
            count += 1
            best = max(best, word_score)
            compared[source_index, word.start, word.end] = PhoneticCandidate(
                source_index, word.start, word.end, word.text, word_phones, word_score,
                phone_edit_distance=int(Levenshtein.distance(query_phones, word_phones)),
                disposition="below_threshold" if word_phones else "no_pronunciation",
            )
            phones: Phones = ()
            for end in range(start, min(len(words), start + service.config.max_tokens)):
                if words[end].run != word.run or not parts[end]:
                    break
                phones += parts[end]
                # Unit-cost Levenshtein cannot overcome a larger length difference.
                if len(phones) > len(query_phones) / minimum:
                    break
                if len(phones) < len(query_phones) * minimum:
                    continue
                score = word_score if end == start else float(Levenshtein.normalized_similarity(query_phones, phones))
                if end != start:
                    count += 1
                best = max(best, score)
                candidate = PhoneticCandidate(
                    source_index, word.start, words[end].end,
                    text[word.start:words[end].end], phones, score,
                    phone_edit_distance=int(Levenshtein.distance(query_phones, phones)),
                    disposition="qualifying" if score >= minimum else "below_threshold",
                )
                compared[source_index, word.start, words[end].end] = candidate
                if score >= minimum:
                    candidates.append(candidate)
    # Only examine contained qualifying spans in the same bounded word window.
    # A closer endpoint must not reward gratuitous extra words.
    by_start: dict[tuple[int, int], list[PhoneticCandidate]] = {}
    for candidate in candidates:
        by_start.setdefault((candidate.source_index, candidate.start), []).append(candidate)
    retained: list[PhoneticCandidate] = []
    for candidate in candidates:
        contained = (other for start in range(candidate.start, candidate.end)
                     for other in by_start.get((candidate.source_index, start), ()))
        if not any(other != candidate and other.end <= candidate.end
                   and other.score >= candidate.score for other in contained):
            retained.append(candidate)
        else:
            compared[candidate.source_index, candidate.start, candidate.end] = replace(
                candidate, disposition="encloses_equal_or_better_match",
            )
    return tuple(retained), PhoneticEvidence(
        "below_threshold", query_phones, service.provider.identity,
        candidates_scored=count, best_score=best,
        candidates=tuple(compared[key] for key in sorted(compared)),
    )
