# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate a homophone catalog proposal for human review.

Groups every word of the configured locale's frequency list, plus the forms
that list cannot supply (contractions, from the extra-words file), by identical
provider phones. Each set is annotated with its members' counts and filed under
a flag, so review starts with the sets that most need a decision. The output is
a proposal: review decides membership and which groups are spelling variants,
and nothing here is shipped as is.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from voice_muffin.core.config import DEFAULT_CONFIG_PATH, load_config
from voice_muffin.lexicon.common_words import (
    WordList,
    load_word_list,
    locate_shipped_word_list,
)
from voice_muffin.lexicon.word_frequencies import WordFrequencies, word_frequencies_path
from voice_muffin.phonetics.matching import lexical_words
from voice_muffin.phonetics.pronunciation import Phones, PronunciationService
from voice_muffin.transcription.homophones import (
    HOMOPHONE_MAX_MEMBERS,
    HOMOPHONE_MAX_SETS,
    locate_default_homophone_catalog,
)

PREPARATION_BATCH_SIZE = 256
DEFAULT_RARE_RATIO = 0.01
# A set with more members than this is flagged for a closer look.
LARGE_SET_MEMBERS = 3
# The order the buckets are written in. `uncommon_set` holds the sets no common
# word belongs to; it comes last so review can judge it as a class.
FLAG_ORDER = ("uncounted_member", "rare_member", "large_set", "ok", "uncommon_set")


def homophone_extra_words_path(locale: str) -> Path:
    """Where a locale's extra proposal words live, relative to the repository or install root."""

    return Path(f"config/transcription/homophone-extra-words.{locale}.txt")


@dataclass(frozen=True)
class ProposedSet:
    """One phone group as the proposal writes it: ordered members, their flag, and its rank."""

    members: tuple[str, ...]
    flag: str
    # The most common member's count; orders sets within a flag.
    top_count: int


def propose_sets(words: Iterable[str], service: PronunciationService) -> tuple[tuple[str, ...], ...]:
    """Group equal nonempty phones using bounded provider batches, never native global state."""
    groups: dict[Phones, list[str]] = {}
    ordered = sorted(word for word in set(words)
                     if len(tokens := lexical_words(word)) == 1
                     and tokens[0].start == 0 and tokens[0].end == len(word))
    for offset in range(0, len(ordered), PREPARATION_BATCH_SIZE):
        batch = ordered[offset:offset + PREPARATION_BATCH_SIZE]
        phones = service.pronounce(batch)
        for word, pronunciation in zip(batch, phones, strict=True):
            if pronunciation:
                groups.setdefault(pronunciation, []).append(word)
    # Oversized groups need review as a whole; splitting would invent disjoint sets.
    return tuple(sorted(tuple(group) for group in groups.values() if 2 <= len(group) <= HOMOPHONE_MAX_MEMBERS))


def _own_count(word: str, frequencies: WordFrequencies) -> int | None:
    """The count the list holds for this word itself; the floor is never substituted."""

    return frequencies.counts.get(word)


def set_flag(
    members: Iterable[str], frequencies: WordFrequencies, common_words: WordList, rare_ratio: float,
) -> str:
    """The first flag that applies to a set, in the order review needs them."""

    words = tuple(members)
    # A contraction has no count to compare: the source list splits it at the
    # apostrophe. It is exempt from every count-based flag.
    plain = tuple(word for word in words if "'" not in word)
    if any(_own_count(word, frequencies) is None for word in plain):
        return "uncounted_member"
    # The stored common words exactly, with no contraction derivation. A set
    # holding a contraction is never filed here, because nothing says how
    # common that member is.
    if len(plain) == len(words) and not any(word in common_words.words for word in words):
        return "uncommon_set"
    counts = [frequencies.counts[word] for word in plain]
    if counts and min(counts) < rare_ratio * max(counts):
        return "rare_member"
    if len(words) > LARGE_SET_MEMBERS:
        return "large_set"
    return "ok"


def flagged_sets(
    groups: Iterable[tuple[str, ...]], frequencies: WordFrequencies, common_words: WordList,
    rare_ratio: float,
) -> tuple[ProposedSet, ...]:
    """Order each set's members by count and file the set under its flag."""

    result: list[ProposedSet] = []
    for group in groups:
        # Most common first; uncounted words, then contractions, at the end.
        members = tuple(sorted(group, key=lambda word: (
            "'" in word, -(_own_count(word, frequencies) or 0), word,
        )))
        top = max((_own_count(word, frequencies) or 0 for word in members), default=0)
        result.append(ProposedSet(members, set_flag(members, frequencies, common_words, rare_ratio), top))
    # The most consequential sets of each flag are reviewed first.
    return tuple(sorted(result, key=lambda value: (
        FLAG_ORDER.index(value.flag), -value.top_count, value.members,
    )))


def _annotation(word: str, frequencies: WordFrequencies) -> str:
    if "'" in word:
        # Scored neutral at runtime (C5), so it is never shown with a count.
        return f"{word} neutral"
    count = _own_count(word, frequencies)
    return f"{word} uncounted" if count is None else f"{word} {count}"


def render_proposal(
    sets: tuple[ProposedSet, ...], *, frequencies: WordFrequencies, common_words: WordList,
    common_word_min_count: int, provider_identity: str, extra_words: str, rare_ratio: float,
) -> str:
    """The proposal as YAML the catalog loader reads after review, with its comments."""

    locale = frequencies.locale
    lines = [
        "# Voice Muffin homophone proposal: review only; never shipped as is.",
        f"# locale: {locale}",
        f"# provider: {json.dumps(provider_identity)}",
        (
            f"# frequencies: {word_frequencies_path(locale).name} "
            f"{frequencies.semantic_digest} ({len(frequencies)} words)"
        ),
        (
            f"# common_word_min_count: {common_word_min_count} "
            f"({len(common_words)} common words; uncommon_set flag only)"
        ),
        f"# extra_words: {extra_words}",
        f"# rare_ratio: {rare_ratio}",
        "schema_version: 1",
        f"locale: {locale}",
        # An empty block sequence would parse as null, which the loader refuses.
        "sets:" if sets else "sets: []",
    ]
    for flag in FLAG_ORDER:
        filed = [value for value in sets if value.flag == flag]
        lines.append(f"  # flag: {flag} ({len(filed)} sets)")
        for value in filed:
            # Written by hand, not by a YAML dumper, so the comments survive.
            # A JSON string is a valid YAML scalar, which keeps apostrophes safe.
            members = ", ".join(json.dumps(word, ensure_ascii=False) for word in value.members)
            counts = " · ".join(_annotation(word, frequencies) for word in value.members)
            lines.append(f"  - [{members}]  # {counts}")
    # The phones cannot tell a spelling variant from a different word, so every
    # group is proposed as a set and review moves variants across.
    lines.append("variants: []")
    return "\n".join(lines) + "\n"


def _load_extra_words(path: Path | None, locale: str) -> tuple[WordList | None, str]:
    """The locale's extra words and how the proposal header names them."""

    if path is None:
        try:
            path = locate_shipped_word_list(homophone_extra_words_path(locale))
        except FileNotFoundError:
            # The file is optional: a locale whose frequency list already
            # holds every form needs none.
            return None, "none"
    words = load_word_list(path, description="homophone extra words")
    if words.locale.casefold() != locale.casefold():
        raise ValueError(
            f"homophone extra words locale {words.locale} differs from the configured locale {locale}"
        )
    return words, f"{path.name} {words.semantic_digest}"


def _is_shipped_catalog(output: Path, locale: str) -> bool:
    # Compared against the located catalog, not a relative path, so the
    # refusal does not depend on the working directory.
    try:
        shipped = locate_default_homophone_catalog(locale)
    except FileNotFoundError:
        return False
    return output.resolve() == shipped.resolve()


def _rare_ratio(value: str) -> float:
    ratio = float(value)
    if not 0.0 < ratio < 1.0:
        raise argparse.ArgumentTypeError("--rare-ratio must be between 0 and 1, exclusive")
    return ratio


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output", type=Path, required=True, help="New proposal file; never overwrites an existing file.")
    parser.add_argument("--extra-words", type=Path, default=None, help=(
        "Word list of forms the frequency list cannot supply. Default: the "
        "locale's shipped homophone-extra-words file, when it exists."
    ))
    parser.add_argument("--rare-ratio", type=_rare_ratio, default=DEFAULT_RARE_RATIO, help=(
        "File a set under rare_member when a member's count is below this "
        "fraction of the set's most common member."
    ))
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        # Every word of the locale's frequency list is a candidate (M132B C66):
        # the common-word threshold is tuned for the guard, not for this, and
        # decides only the `uncommon_set` flag.
        frequencies = config.word_frequencies
        if _is_shipped_catalog(args.output, frequencies.locale):
            parser.error("output must be a proposal, not the shipped catalog")
        if args.output.exists():
            parser.error("proposal output already exists")
        extra, extra_label = _load_extra_words(args.extra_words, frequencies.locale)
        service = PronunciationService(config.phonetics)
        words = (*frequencies.counts, *(extra.words if extra is not None else ()))
        sets = flagged_sets(
            propose_sets(words, service), frequencies, config.common_words, args.rare_ratio,
        )
        text = render_proposal(
            sets, frequencies=frequencies, common_words=config.common_words,
            common_word_min_count=config.lexicon.scoring.common_word_min_count,
            provider_identity=service.provider.identity, extra_words=extra_label,
            rare_ratio=args.rare_ratio,
        )
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"prepare_homophones: {str(exc)!r}\n")
    counts = ", ".join(
        f"{flag} {sum(1 for value in sets if value.flag == flag)}" for flag in FLAG_ORDER
    )
    print(f"{len(sets)} sets written to {args.output}: {counts}")
    if len(sets) > HOMOPHONE_MAX_SETS:
        # The bound limits the reviewed catalog; the whole list leaves no
        # smaller input to fall back on, so the proposal is written anyway.
        print(
            f"The proposal holds more than the catalog bound of {HOMOPHONE_MAX_SETS} sets; "
            "review must reduce it before it can load."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
