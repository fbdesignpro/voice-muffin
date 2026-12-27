# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate the shipped sound-alike lists (M200).

Every word of the locale's frequency list, plus the contractions that list
lacks (the homophone extra words), gets its closest-sounding ordinary words:
targets counted at least `--target-min-count` times, minus the reviewed
exclusions, within two unit phone edits and at least `--min-similarity` under
the locale's phone-distance table. Identical phones are left to the homophone
catalog. The file is generated, never hand-edited, so the tool rewrites the
shipped file in place.
"""

from __future__ import annotations

import argparse
import json
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from voice_muffin.core.config import DEFAULT_CONFIG_PATH, load_config
from voice_muffin.devtools.prepare_homophones import (
    PREPARATION_BATCH_SIZE,
    homophone_extra_words_path,
)
from voice_muffin.lexicon.common_words import WordList, load_word_list, locate_shipped_word_list
from voice_muffin.lexicon.sound_alikes import (
    SOUND_ALIKES_SCHEMA_VERSION,
    sound_alike_exclusions_path,
    sound_alikes_path,
)
from voice_muffin.lexicon.word_frequencies import WordFrequencies
from voice_muffin.phonetics.matching import lexical_words
from voice_muffin.phonetics.pronunciation import Phones, PronunciationService
from voice_muffin.phonetics.sound_distance import (
    SOUND_ALIKE_MAX_UNIT_EDITS,
    PhoneDistances,
    weighted_similarity,
)

DEFAULT_MIN_SIMILARITY = 0.65  # tuned in M200 step 5
DEFAULT_MAX_PER_WORD = 20
_PRIVATE_USE_START = 0xE000


@dataclass(frozen=True)
class Generated:
    """Each heard word's kept targets, best first, with similarities in hundredths."""

    lists: Mapping[str, tuple[tuple[str, int], ...]]

    @property
    def entries(self) -> int:
        return sum(len(value) for value in self.lists.values())


def _single_word(word: str) -> bool:
    tokens = lexical_words(word)
    return len(tokens) == 1 and tokens[0].start == 0 and tokens[0].end == len(word)


def pronounce_words(words: Iterable[str], service: PronunciationService) -> dict[str, Phones]:
    """Phones for every single lexical word, in bounded provider batches; unpronounceable words are left out."""

    ordered = sorted(word for word in set(words) if _single_word(word))
    phones: dict[str, Phones] = {}
    for offset in range(0, len(ordered), PREPARATION_BATCH_SIZE):
        batch = ordered[offset:offset + PREPARATION_BATCH_SIZE]
        for word, value in zip(batch, service.pronounce(batch), strict=True):
            if value:
                phones[word] = value
    return phones


def _hundredths(similarity: float) -> int:
    # Rounded once, half up, so the written value is the one filtered and sorted on.
    return int(similarity * 100 + 0.5 + 1e-9)


def generate(
    phones: Mapping[str, Phones], targets: Mapping[str, int], table: PhoneDistances, *,
    min_similarity: float, max_per_word: int,
) -> Generated:
    """Each heard word's closest targets: within two unit edits, never identical phones.

    `phones` holds every heard word; `targets` maps each target word to the
    count that orders ties. A target without phones cannot be compared.
    """

    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein

    codes: dict[str, str] = {}

    def intern(value: Phones) -> str:
        return "".join(codes.setdefault(phone, chr(_PRIVATE_USE_START + len(codes))) for phone in value)

    # Ordered by phone count so each query compares only the lengths two unit
    # edits can bridge.
    ordered = sorted((len(phones[word]), word) for word in targets if word in phones)
    lengths = [length for length, _ in ordered]
    words = [word for _, word in ordered]
    strings = [intern(phones[word]) for word in words]
    floor = _hundredths(min_similarity)
    lists: dict[str, tuple[tuple[str, int], ...]] = {}
    for heard in sorted(phones):
        heard_phones = phones[heard]
        query = intern(heard_phones)
        low = bisect_left(lengths, len(heard_phones) - SOUND_ALIKE_MAX_UNIT_EDITS)
        high = bisect_right(lengths, len(heard_phones) + SOUND_ALIKE_MAX_UNIT_EDITS)
        kept: list[tuple[int, int, str]] = []
        for _, distance, offset in process.extract(
            query, strings[low:high], scorer=Levenshtein.distance,
            score_cutoff=SOUND_ALIKE_MAX_UNIT_EDITS, limit=None,
        ):
            target = words[low + offset]
            # Identical phones are the reviewed homophone catalog's business.
            if distance == 0 or target == heard:
                continue
            hundredths = _hundredths(weighted_similarity(heard_phones, phones[target], table))
            if hundredths >= floor:
                kept.append((hundredths, targets[target], target))
        if kept:
            kept.sort(key=lambda value: (-value[0], -value[1], value[2]))
            lists[heard] = tuple((target, hundredths) for hundredths, _, target in kept[:max_per_word])
    return Generated(lists)


def render_body(generated: Generated) -> str:
    return "".join(
        heard + "".join(f" {target}:{hundredths // 100}.{hundredths % 100:02d}" for target, hundredths in value) + "\n"
        for heard, value in sorted(generated.lists.items())
    )


def render(
    generated: Generated, *, locale: str, provider: str, frequencies: WordFrequencies,
    table: PhoneDistances, extra_words: WordList | None, exclusions: WordList | None,
    target_min_count: int, min_similarity: float, max_per_word: int,
) -> str:
    """The whole file: identifying header, licence notice, then the body its digest covers."""

    body = render_body(generated)
    header = [
        "# Voice Muffin sound-alikes. Generated; do not edit by hand.",
        "#",
        f"# schema_version: {SOUND_ALIKES_SCHEMA_VERSION}",
        f"# locale: {locale}",
        f"# provider: {json.dumps(provider)}",
        f"# frequencies: {frequencies.semantic_digest}",
        f"# phone_distances: {table.semantic_digest}",
        f"# extra_words: {extra_words.semantic_digest if extra_words is not None else 'none'}",
        f"# exclusions: {exclusions.semantic_digest if exclusions is not None else 'none'}",
        f"# target_min_count: {target_min_count}",
        f"# min_similarity: {min_similarity:.2f}",
        f"# max_per_word: {max_per_word}",
        # The word selection and ordering derive from the frequency list (P9).
        "# licence: CC-BY-SA-4.0. This file only, not the rest of Voice Muffin, is shared under that licence.",
        "# attribution: derived from Hermit Dave, FrequencyWords (OpenSubtitles.org counts).",
        "# generated_by: python -m voice_muffin.devtools.prepare_sound_alikes",
        f"# words: {len(generated.lists)}",
        f"# entries: {generated.entries}",
        f"# body: {sha256(body.encode('utf-8')).hexdigest()}",
    ]
    return "\n".join(header) + "\n" + body


def target_counts(
    frequencies: WordFrequencies, extra_words: WordList | None, exclusions: WordList | None,
    target_min_count: int,
) -> dict[str, int]:
    """Common listed words plus the extra words, minus the exclusions (exact membership)."""

    excluded = exclusions.words if exclusions is not None else frozenset()
    targets = {word: count for word, count in frequencies.counts.items() if count >= target_min_count}
    # The extra words are contractions the list cannot count; they order last on ties.
    for word in extra_words.words if extra_words is not None else ():
        targets.setdefault(word, 0)
    return {word: count for word, count in targets.items() if word not in excluded}


def report_targets(generated: Generated, limit: int) -> list[tuple[str, int]]:
    """The targets that appear in the most lists: the input to the exclusion review."""

    counts: dict[str, int] = {}
    for value in generated.lists.values():
        for target, _ in value:
            counts[target] = counts.get(target, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]


def _optional_list(path: Path | None, relative: Path, locale: str, description: str) -> WordList | None:
    if path is None:
        try:
            path = locate_shipped_word_list(relative)
        except FileNotFoundError:
            return None
    words = load_word_list(path, description=description)
    if words.locale.casefold() != locale.casefold():
        raise ValueError(f"{description} locale {words.locale} differs from the configured locale {locale}")
    return words


def _similarity(value: str) -> float:
    similarity = float(value)
    # The run-time score divides by 1 - min_similarity.
    if not 0.0 < similarity < 1.0:
        raise argparse.ArgumentTypeError("--min-similarity must lie strictly between 0 and 1")
    return similarity


def _positive(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _default_output(locale: str) -> Path:
    try:
        return locate_shipped_word_list(sound_alikes_path(locale))
    except FileNotFoundError:
        # The first generation: the source tree's location.
        return Path(__file__).resolve().parents[3] / sound_alikes_path(locale)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=None,
                        help="Default: the locale's shipped sound-alikes file, rewritten in place.")
    parser.add_argument("--extra-words", type=Path, default=None,
                        help="Default: the locale's shipped homophone-extra-words file, when it exists.")
    parser.add_argument("--exclusions", type=Path, default=None,
                        help="Default: the locale's shipped sound-alike-exclusions file, when it exists.")
    parser.add_argument("--target-min-count", type=_positive, default=None,
                        help="Default: [lexicon.scoring] common_word_min_count.")
    parser.add_argument("--min-similarity", type=_similarity, default=DEFAULT_MIN_SIMILARITY)
    parser.add_argument("--max-per-word", type=_positive, default=DEFAULT_MAX_PER_WORD)
    parser.add_argument("--report", type=_positive, default=None, metavar="N",
                        help="Print the N targets that appear in the most lists.")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        frequencies = config.word_frequencies
        locale = frequencies.locale
        table = config.phone_distances
        if table is None:
            raise ValueError(f"no phone-distance table for locale {locale}")
        extra = _optional_list(args.extra_words, homophone_extra_words_path(locale), locale,
                               "homophone extra words")
        exclusions = _optional_list(args.exclusions, sound_alike_exclusions_path(locale), locale,
                                    "sound-alike exclusions")
        target_min_count = (config.lexicon.scoring.common_word_min_count
                            if args.target_min_count is None else args.target_min_count)
        service = PronunciationService(config.phonetics)
        phones = pronounce_words((*frequencies.counts, *(extra.words if extra is not None else ())), service)
        generated = generate(
            phones, target_counts(frequencies, extra, exclusions, target_min_count), table,
            min_similarity=args.min_similarity, max_per_word=args.max_per_word,
        )
        text = render(
            generated, locale=locale, provider=service.provider.identity, frequencies=frequencies,
            table=table, extra_words=extra, exclusions=exclusions, target_min_count=target_min_count,
            min_similarity=args.min_similarity, max_per_word=args.max_per_word,
        )
        output = args.output if args.output is not None else _default_output(locale)
        output.write_bytes(text.encode("utf-8"))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"prepare_sound_alikes: {str(exc)!r}\n")
    size = len(text.encode("utf-8"))
    print(f"{len(generated.lists)} words, {generated.entries} entries, {size} bytes written to {output}")
    if args.report is not None:
        for target, lists in report_targets(generated, args.report):
            print(f"{lists:>7}  {target}  count={frequencies.counts.get(target, 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
