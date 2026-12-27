# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate a shipped word-frequency list from a FrequencyWords source file.

Run once, by hand, when the list needs regenerating; the product never
downloads or generates anything at runtime, and the source file never enters
the repository. Download it first, for en-US:

    https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/en/en_50k.txt

Each source line is `word count`, most frequent first, counted over
OpenSubtitles 2018 subtitles.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from voice_muffin.lexicon.common_words import fold_word
from voice_muffin.lexicon.word_frequencies import (
    WORD_FREQUENCIES_SCHEMA_VERSION,
    parse_word_frequencies,
    word_frequencies_path,
)
from voice_muffin.phonetics.matching import lexical_words

# Ranks whose counts the summary prints; the common-word threshold sweep
# (M132B section 3) picks its cut points from them.
SUMMARY_RANKS = (1_000, 2_000, 5_000, 10_000, 20_000, 30_000, 40_000)
DROPPED_EXAMPLES = 20

_HEADER = """\
# Voice Muffin word frequencies. Generated; do not edit by hand.
#
# schema_version: {schema_version}
# locale: {locale}
# source: hermitdave/FrequencyWords content/2018/{language}/{source_name} (OpenSubtitles 2018)
# url: https://github.com/hermitdave/FrequencyWords
# licence: CC-BY-SA-4.0. This file only, not the rest of Voice Muffin, is shared under that licence.
# attribution: Hermit Dave, FrequencyWords; counts derived from OpenSubtitles.org subtitles.
# selection: folded with fold_word; one lexical word of letters; folded duplicates summed
# generated_by: python -m voice_muffin.devtools.build_word_frequencies
# words: {words}
# floor: {floor}
#
# Known distortions, recorded rather than corrected:
{distortions}#
"""

# Written for every locale: FrequencyWords splits at the apostrophe in every
# language, so no elided or contracted form is ever counted.
_GENERAL_DISTORTIONS = (
    "The source splits every word at an apostrophe, so no contraction or elided",
    "form has a count of its own; a catalog pair holding one scores neutral.",
    "Proper names are lowercased, so frequent names count as common words.",
)
_ENGLISH_DISTORTIONS = (
    "Split contractions inflate their base word (\"won\" includes \"won't\") and",
    "leave stems such as \"don\", \"didn\" and \"isn\" listed as words.",
)


@dataclass(frozen=True)
class FrequencySelection:
    """What one source file contributes: the kept counts and the dropped source words."""

    counts: dict[str, int]
    dropped: tuple[str, ...]


def select_frequencies(lines: Iterable[str]) -> FrequencySelection:
    """Fold each source word, keep single lexical words of letters, and sum folded duplicates."""

    counts: dict[str, int] = {}
    dropped: list[str] = []
    for number, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        fields = raw.split()
        if len(fields) != 2 or not fields[1].isascii() or not fields[1].isdigit():
            raise ValueError(f"source line {number} is not 'word count': {raw!r}")
        word = fold_word(fields[0])
        count = int(fields[1])
        if count < 1:
            raise ValueError(f"source line {number} has no positive count: {raw!r}")
        tokens = lexical_words(word)
        # The source's split suffixes ("'t", "'re"), hyphenated compounds and
        # numbers are not words a homophone set or the common-word guard can hold.
        if (
            len(tokens) != 1
            or tokens[0].start != 0
            or tokens[0].end != len(word)
            or any(character.isdigit() for character in word)
        ):
            dropped.append(fields[0])
            continue
        counts[word] = counts.get(word, 0) + count
    return FrequencySelection(counts, tuple(dropped))


def ranked(counts: dict[str, int]) -> tuple[tuple[str, int], ...]:
    """Entries by count descending, then by word, the order the file is written in."""

    return tuple(sorted(counts.items(), key=lambda entry: (-entry[1], entry[0])))


def render(counts: dict[str, int], *, locale: str, source_name: str) -> str:
    language = locale.split("-", 1)[0].lower()
    notes = _GENERAL_DISTORTIONS + (_ENGLISH_DISTORTIONS if language == "en" else ())
    header = _HEADER.format(
        schema_version=WORD_FREQUENCIES_SCHEMA_VERSION,
        locale=locale,
        language=language,
        source_name=source_name,
        words=len(counts),
        floor=min(counts.values()),
        distortions="".join(f"#   {note}\n" for note in notes),
    )
    return header + "".join(f"{word} {count}\n" for word, count in ranked(counts))


def main(argv: tuple[str, ...] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Path to a downloaded FrequencyWords list."
    )
    parser.add_argument("--locale", default="en-US")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Where to write the generated list; defaults to the locale's shipped path.",
    )
    arguments = parser.parse_args(argv)
    if not arguments.source.is_file():
        print(f"error: no such file: {arguments.source}", file=sys.stderr)
        return 2
    output = (
        word_frequencies_path(arguments.locale)
        if arguments.output is None
        else arguments.output
    )
    try:
        selection = select_frequencies(
            arguments.source.read_text(encoding="utf-8").splitlines()
        )
        if not selection.counts:
            raise ValueError("the selection produced no words")
        text = render(
            selection.counts, locale=arguments.locale, source_name=arguments.source.name
        )
        # Prove the artifact parses before it lands, so a bad generation cannot
        # reach the repository and fail later at application start.
        parse_word_frequencies(text, description="generated word frequencies")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8", newline="\n")
    entries = ranked(selection.counts)
    print(f"wrote {len(entries)} words to {output}")
    print(f"dropped {len(selection.dropped)} source words")
    if selection.dropped:
        print("  e.g. " + " ".join(selection.dropped[:DROPPED_EXAMPLES]))
    print(f"floor {entries[-1][1]}")
    for rank in SUMMARY_RANKS:
        if rank <= len(entries):
            print(f"count at rank {rank}: {entries[rank - 1][1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
