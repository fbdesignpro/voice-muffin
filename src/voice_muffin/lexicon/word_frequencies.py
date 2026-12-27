# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The shipped per-locale spoken word-frequency list (M132B).

One file answers two questions. Is a word ordinary speech? It is when its
count reaches `[lexicon.scoring] common_word_min_count`; that derived
`WordList` is what the common-word guard reads. And how likely is one
homophone compared with another? Their two counts say.

A word absent from the list takes the smallest listed count, because absence
only proves it is at most that common. That floor applies to rarity alone: a
word must be listed to be common.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

from voice_muffin.lexicon.common_words import (
    WORD_LIST_MAX_ENTRIES,
    WORD_LIST_MAX_WORD_CHARS,
    WordList,
    fold_word,
    is_folded,
    locate_shipped_word_list,
    read_list_entries,
)
from voice_muffin.phonetics.matching import lexical_words
from voice_muffin.transcription.replacements import reject_noninline_characters

WORD_FREQUENCIES_SCHEMA_VERSION = 1
# Counts are summed subtitle occurrences; 2^53 keeps every one exact as a
# JSON number in diagnostics.
WORD_FREQUENCY_MAX_COUNT = 2**53

_LOCALE_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})+$")


def word_frequencies_path(locale: str) -> Path:
    """Where a locale's shipped list lives, relative to the repository or install root."""

    return Path(f"config/transcription/word-frequencies.{locale}.txt")


@dataclass(frozen=True)
class WordFrequencies:
    """An immutable, identified `word -> count` table for one locale."""

    locale: str
    # Identity is the digest, so the table itself stays out of comparison and
    # repr: it holds tens of thousands of entries.
    counts: Mapping[str, int] = field(repr=False, compare=False)
    schema_version: int = WORD_FREQUENCIES_SCHEMA_VERSION
    floor: int = field(init=False, default=0)
    semantic_digest: str = field(init=False, default="")
    _common: dict[int, WordList] = field(
        init=False, repr=False, compare=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        if not isinstance(self.locale, str) or _LOCALE_RE.fullmatch(self.locale) is None:
            raise ValueError("word frequency locale is invalid")
        if type(self.schema_version) is not int:
            raise TypeError("word frequency schema_version must be an integer")
        if self.schema_version != WORD_FREQUENCIES_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported word frequency schema version: {self.schema_version}"
            )
        if not isinstance(self.counts, Mapping):
            raise TypeError("word frequency counts must be a mapping")
        if not self.counts:
            # The floor is the smallest count, so an empty list has none.
            raise ValueError("word frequency list must not be empty")
        if len(self.counts) > WORD_LIST_MAX_ENTRIES:
            raise ValueError("word frequency list exceeds the entry bound")
        counts = dict(self.counts)
        _validate_words(counts)
        values = counts.values()
        if not all(type(value) is int for value in values):
            raise TypeError("word frequency counts must be integers")
        if min(values) < 1 or max(values) > WORD_FREQUENCY_MAX_COUNT:
            raise ValueError(
                f"word frequency counts must be between 1 and {WORD_FREQUENCY_MAX_COUNT}"
            )
        object.__setattr__(self, "counts", MappingProxyType(counts))
        object.__setattr__(self, "floor", min(values))
        object.__setattr__(self, "semantic_digest", _digest(self))

    def __len__(self) -> int:
        return len(self.counts)

    def count(self, word: str) -> int:
        """The word's count, or the floor when the list does not hold it."""

        return self.counts.get(fold_word(word), self.floor)

    def common_words(self, min_count: int) -> WordList:
        """The listed words counted at least `min_count` times, as common-word membership.

        Only listed words can be common: the floor answers rarity, not
        membership. The result is an ordinary `WordList`, so English
        contractions and possessives still derive from their base word.
        """

        cached = self._common.get(min_count)
        if cached is None:
            cached = WordList(
                locale=self.locale,
                words=frozenset(
                    word for word, count in self.counts.items() if count >= min_count
                ),
            )
            self._common[min_count] = cached
        return cached


def _validate_words(words: Mapping[str, int]) -> None:
    """Check folding and length for the whole list at once, then each word's shape.

    The shipped list holds tens of thousands of words and is validated at every
    process start, so the happy path folds one joined string and tokenizes only
    the few words that are not plain alphanumerics ("o'clock").
    """

    if not all(isinstance(word, str) for word in words):
        raise ValueError("a word frequency entry must be a nonempty string")
    bulk_ok = (
        is_folded("\n".join(words))
        and max(map(len, words)) <= WORD_LIST_MAX_WORD_CHARS
    )
    for word in words:
        if not (bulk_ok and word.isalnum()):
            _validate_word(word)


def _validate_word(word: object) -> None:
    if not isinstance(word, str) or not word:
        raise ValueError("a word frequency entry must be a nonempty string")
    if len(word) > WORD_LIST_MAX_WORD_CHARS:
        raise ValueError(f"word frequency entry exceeds the character bound: {word!r}")
    if fold_word(word) != word:
        raise ValueError(
            f"word frequency entries must be case-folded with ASCII apostrophes: {word!r}"
        )
    reject_noninline_characters(word, "word frequency entry")
    tokens = lexical_words(word)
    if len(tokens) != 1 or tokens[0].start != 0 or tokens[0].end != len(word):
        # Counts are looked up one lexical word at a time, so any other entry
        # could never be found.
        raise ValueError(f"a word frequency entry must be one lexical word: {word!r}")


def _digest(value: WordFrequencies) -> str:
    header = json.dumps(
        {"schema_version": value.schema_version, "locale": value.locale},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    # A validated word holds no whitespace, so the sorted words and their
    # counts in the same order are unambiguous, and far cheaper to build than
    # tens of thousands of serialized pairs.
    words = sorted(value.counts)
    numbers = " ".join(map(str, map(value.counts.__getitem__, words)))
    encoded = "\n".join((header, " ".join(words), numbers)).encode()
    return sha256(b"voice-muffin.lexicon.word-frequencies.v1\0" + encoded).hexdigest()


def parse_word_frequencies(
    text: str, *, description: str = "word frequencies"
) -> WordFrequencies:
    """Read the shipped format: a `# key: value` header, then one `word count` line per word."""

    locale, schema_version, lines, numbers = read_list_entries(
        text,
        description=description,
        entry="an entry",
        entries="the entries",
        blank_after_entries=False,
    )
    counts: dict[str, int] = {}
    for number, line in zip(numbers, lines, strict=True):
        fields = line.split(" ")
        if len(fields) != 2 or not fields[0] or not fields[1]:
            raise ValueError(
                f"{description} line {number}: an entry is a word, one space, and a count"
            )
        word, raw_count = fields
        # A generated count has no sign, separator, or leading zero; anything
        # else is a hand edit or a damaged file.
        if not (raw_count.isascii() and raw_count.isdigit()) or raw_count[0] == "0":
            raise ValueError(
                f"{description} line {number}: a count must be a positive integer"
            )
        if word in counts:
            raise ValueError(
                f"{description} line {number}: duplicate word: {word!r}"
            )
        counts[word] = int(raw_count)
    # Word validation is left to WordFrequencies so the list is walked once;
    # only a failure is traced back to its line.
    try:
        return WordFrequencies(
            locale=locale, counts=counts, schema_version=schema_version
        )
    except ValueError as exc:
        for number, word in zip(numbers, counts, strict=True):
            try:
                _validate_word(word)
            except ValueError as word_error:
                raise ValueError(
                    f"{description} line {number}: {word_error}"
                ) from word_error
        raise ValueError(f"{description}: {exc}") from exc


def load_word_frequencies(
    path: Path, *, description: str = "word frequencies"
) -> WordFrequencies:
    return parse_word_frequencies(
        path.read_text(encoding="utf-8"), description=f"{description} {path}"
    )


def locate_default_word_frequencies(locale: str = "en-US") -> Path:
    return locate_shipped_word_list(word_frequencies_path(locale))


# The list is by far the largest shipped file, and every AppConfig construction
# would otherwise re-read, re-validate, and re-digest all of it. The cached
# value is checked against the file's identity, so a regenerated list is still
# picked up within the same process.
_DEFAULT_CACHE: dict[str, tuple[int, int, WordFrequencies]] = {}


def load_default_word_frequencies(locale: str = "en-US") -> WordFrequencies:
    path = locate_default_word_frequencies(locale)
    stat = path.stat()
    key = str(path.resolve())
    cached = _DEFAULT_CACHE.get(key)
    if cached is None or cached[:2] != (stat.st_mtime_ns, stat.st_size):
        cached = (stat.st_mtime_ns, stat.st_size, load_word_frequencies(path))
        _DEFAULT_CACHE[key] = cached
    return cached[2]


__all__ = [
    "WORD_FREQUENCIES_SCHEMA_VERSION",
    "WORD_FREQUENCY_MAX_COUNT",
    "WordFrequencies",
    "load_default_word_frequencies",
    "load_word_frequencies",
    "locate_default_word_frequencies",
    "parse_word_frequencies",
    "word_frequencies_path",
]
