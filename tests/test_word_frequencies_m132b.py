# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M132B step 1: the per-locale word-frequency list, its builder, and the derived common words."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest

from voice_muffin.core.config import (
    LexiconScoringConfig,
    load_config,
    load_config_text,
)
from voice_muffin.devtools import build_word_frequencies
from voice_muffin.devtools.build_word_frequencies import (
    ranked,
    render,
    select_frequencies,
)
from voice_muffin.lexicon.common_words import WORD_LIST_MAX_WORD_CHARS
from voice_muffin.lexicon.learning import counting_basis_for
from voice_muffin.lexicon.matcher import build_lexicon_index, match_segment
from voice_muffin.lexicon.model import (
    LexiconSnapshot,
    Pronunciation,
    VocabularyEntry,
    lexicon_generation_for,
)
from voice_muffin.lexicon.word_frequencies import (
    WORD_FREQUENCY_MAX_COUNT,
    WordFrequencies,
    load_default_word_frequencies,
    locate_default_word_frequencies,
    parse_word_frequencies,
    word_frequencies_path,
)


def frequency_text(*entries: str, locale: str = "en-US", version: int = 1) -> str:
    header = f"# schema_version: {version}\n# locale: {locale}\n"
    return header + "".join(f"{entry}\n" for entry in entries)


def frequencies(locale: str = "en-US", **counts: int) -> WordFrequencies:
    return WordFrequencies(locale=locale, counts=counts)


# ---------------------------------------------------------------------------
# Parser and model
# ---------------------------------------------------------------------------


def test_the_parser_reads_directives_and_ignores_informational_lines() -> None:
    parsed = parse_word_frequencies(
        "# Voice Muffin word frequencies. Generated; do not edit by hand.\n"
        "#\n"
        "# schema_version: 1\n"
        "# locale: en-US\n"
        "# source: some/source file.txt (a corpus)\n"
        "# words: 2\n"
        "# floor: 3\n"
        "#\n"
        "#   A note: with a colon in it.\n"
        "alpha 12\n"
        "beta 3\n"
    )
    assert parsed.locale == "en-US"
    assert dict(parsed.counts) == {"alpha": 12, "beta": 3}
    assert len(parsed) == 2
    assert parsed.floor == 3


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("alpha 1\n", "missing its schema_version"),
        ("# schema_version: 1\nalpha 1\n", "missing its locale"),
        ("﻿" + frequency_text("alpha 1"), "byte-order mark"),
        (frequency_text("alpha 1") + "# trailing\n", "may not follow the entries"),
        (frequency_text("alpha 1", "", "beta 1"), "blank line may not follow"),
        (frequency_text(" alpha 1"), "must not be padded"),
        (frequency_text("alpha  1"), "a word, one space, and a count"),
        (frequency_text("alpha 1 2"), "a word, one space, and a count"),
        (frequency_text("alpha"), "a word, one space, and a count"),
        (frequency_text("alpha 0"), "positive integer"),
        (frequency_text("alpha 01"), "positive integer"),
        (frequency_text("alpha -1"), "positive integer"),
        (frequency_text("alpha 1.5"), "positive integer"),
        (frequency_text("alpha 1", "alpha 2"), "duplicate word"),
        (frequency_text("Alpha 1"), "line 3: .*case-folded"),
        (frequency_text("they’re 1"), "case-folded with ASCII apostrophes"),
        (frequency_text("a" * (WORD_LIST_MAX_WORD_CHARS + 1) + " 1"), "character bound"),
        (frequency_text("buddy-buddy 1"), "line 3: .*one lexical word"),
        (frequency_text("'t 1"), "one lexical word"),
        (frequency_text(f"alpha {WORD_FREQUENCY_MAX_COUNT + 1}"), "between 1 and"),
        (frequency_text(), "must not be empty"),
        ("# schema_version: 2\n# locale: en-US\nalpha 1\n", "unsupported word frequency"),
        ("# schema_version: 1\n# locale: english\nalpha 1\n", "locale is invalid"),
    ],
)
def test_the_parser_refuses_every_specified_failure(text: str, message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        parse_word_frequencies(text)


def test_an_absent_word_takes_the_floor_and_lookups_fold() -> None:
    table = frequencies(their=600, there=3000, zebra=7)
    assert table.floor == 7
    assert table.count("there") == 3000
    assert table.count("THERE") == 3000
    # Absence only proves a word is at most as common as the rarest listed one.
    assert table.count("mete") == 7
    # No contraction is listed, typographic apostrophe or not.
    assert table.count("they’re") == table.count("they're") == 7


def test_common_words_are_the_listed_words_at_or_above_the_threshold() -> None:
    table = frequencies(the=900, would=50, mete=3)
    assert table.common_words(50).words == frozenset({"the", "would"})
    assert table.common_words(51).words == frozenset({"the"})
    assert table.common_words(1).words == frozenset({"the", "would", "mete"})
    # The floor answers rarity, never membership: an unlisted word is not common.
    assert "absent" not in table.common_words(1)
    # Built once per threshold; every AppConfig for that threshold shares it.
    assert table.common_words(50) is table.common_words(50)
    assert table.common_words(50) is not table.common_words(51)


def test_the_derived_list_keeps_the_english_contraction_rule_only_for_english() -> None:
    english = frequencies(it=10, does=10).common_words(1)
    assert "it's" in english
    assert "doesn't" in english
    assert "it’s" in english
    french = frequencies("fr-FR", it=10, does=10).common_words(1)
    assert french.locale == "fr-FR"
    assert "it's" not in french
    assert "doesn't" not in french


def test_the_digest_ignores_entry_order_and_follows_words_counts_and_locale() -> None:
    first = parse_word_frequencies(frequency_text("alpha 5", "beta 2"))
    reordered = parse_word_frequencies(frequency_text("beta 2", "alpha 5"))
    recounted = parse_word_frequencies(frequency_text("alpha 5", "beta 3"))
    renamed = parse_word_frequencies(frequency_text("alpha 5", "gamma 2"))
    french = parse_word_frequencies(frequency_text("alpha 5", "beta 2", locale="fr-FR"))
    assert first.semantic_digest == reordered.semantic_digest
    assert first == reordered
    assert len({
        first.semantic_digest,
        recounted.semantic_digest,
        renamed.semantic_digest,
        french.semantic_digest,
    }) == 4


def test_the_model_refuses_counts_and_words_the_parser_would_not_produce() -> None:
    with pytest.raises(TypeError, match="must be integers"):
        WordFrequencies("en-US", {"alpha": True})
    with pytest.raises(ValueError, match="between 1 and"):
        WordFrequencies("en-US", {"alpha": 0})
    with pytest.raises(ValueError, match="one lexical word"):
        WordFrequencies("en-US", {"two words": 1})
    with pytest.raises(ValueError, match="must not be empty"):
        WordFrequencies("en-US", {})
    # The table is read-only once built.
    table = frequencies(alpha=1)
    with pytest.raises(TypeError):
        table.counts["beta"] = 2  # type: ignore[index]


def test_the_per_locale_path_is_built_from_the_locale() -> None:
    assert word_frequencies_path("en-US") == Path(
        "config/transcription/word-frequencies.en-US.txt"
    )
    assert word_frequencies_path("fr-FR").name == "word-frequencies.fr-FR.txt"


def test_the_shipped_list_is_cached_but_a_regenerated_file_is_picked_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Re-reading and re-digesting tens of thousands of entries on every
    # AppConfig would dominate config load, so the list is cached by file identity.
    path = tmp_path / "word-frequencies.en-US.txt"
    path.write_text(frequency_text("alpha 4"), encoding="utf-8")
    monkeypatch.setattr(
        "voice_muffin.lexicon.word_frequencies.locate_default_word_frequencies",
        lambda locale="en-US": path,
    )
    first = load_default_word_frequencies()
    assert load_default_word_frequencies() is first
    path.write_text(frequency_text("alpha 4", "beta 2"), encoding="utf-8")
    # Windows timestamps are coarse enough that a rewrite inside one tick can
    # keep the old mtime; forcing it proves the key, not the clock.
    os.utime(path, ns=(0, 0))
    reloaded = load_default_word_frequencies()
    assert reloaded is not first
    assert reloaded.count("beta") == 2


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def test_the_builder_folds_sums_and_drops_what_is_not_one_word_of_letters() -> None:
    selection = select_frequencies(
        (
            "you 100",
            "You 5",
            "'t 90",
            "don 40",
            "they’re 7",
            "o'clock 6",
            "buddy-buddy 3",
            "mr. 3",
            "2nd 2",
            "42 2",
            "",
            "ólafur 1",
        )
    )
    # "You" folds onto "you"; the typographic apostrophe folds to ASCII.
    assert selection.counts == {
        "you": 105,
        "don": 40,
        "they're": 7,
        "o'clock": 6,
        "ólafur": 1,
    }
    assert selection.dropped == ("'t", "buddy-buddy", "mr.", "2nd", "42")
    assert ranked(selection.counts)[0] == ("you", 105)


@pytest.mark.parametrize("line", ["you", "you 1 2", "you ten", "you 0", "you -3"])
def test_the_builder_names_the_line_of_a_malformed_source_entry(line: str) -> None:
    with pytest.raises(ValueError, match="source line 2"):
        select_frequencies(("the 9", line))


def test_the_rendered_file_parses_and_orders_entries_by_count_then_word() -> None:
    text = render({"beta": 2, "alpha": 2, "the": 9}, locale="en-US", source_name="en_50k.txt")
    assert not text.startswith("﻿")
    lines = text.splitlines()
    assert lines[-3:] == ["the 9", "alpha 2", "beta 2"]
    # Licence, attribution and the known distortions travel with the data.
    assert any(line.startswith("# licence: CC-BY-SA-4.0") for line in lines)
    assert any(line.startswith("# attribution:") for line in lines)
    assert "# words: 3" in lines
    assert "# floor: 2" in lines
    assert any("\"won\" includes \"won't\"" in line for line in lines)
    parsed = parse_word_frequencies(text)
    assert dict(parsed.counts) == {"the": 9, "alpha": 2, "beta": 2}
    # The English-only note is left out of another language's file.
    french = render({"le": 3}, locale="fr-FR", source_name="fr_50k.txt")
    assert "content/2018/fr/fr_50k.txt" in french
    assert "won't" not in french
    assert parse_word_frequencies(french).locale == "fr-FR"


def test_the_builder_writes_the_output_and_prints_a_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "en_50k.txt"
    source.write_text("you 30\ni 20\n't 9\nthe 8\n", encoding="utf-8")
    output = tmp_path / "out" / "word-frequencies.en-US.txt"
    assert build_word_frequencies.main((str(source), "--output", str(output))) == 0
    written = output.read_bytes()
    assert b"\r" not in written
    assert not written.startswith(b"\xef\xbb\xbf")
    assert dict(parse_word_frequencies(written.decode("utf-8")).counts) == {
        "you": 30,
        "i": 20,
        "the": 8,
    }
    printed = capsys.readouterr().out
    assert "wrote 3 words" in printed
    assert "dropped 1 source words" in printed
    assert "'t" in printed
    assert "floor 8" in printed


def test_the_builder_reports_a_missing_or_malformed_source(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "out.txt"
    assert build_word_frequencies.main((str(tmp_path / "absent.txt"), "--output", str(output))) == 2
    source = tmp_path / "bad.txt"
    source.write_text("you thirty\n", encoding="utf-8")
    assert build_word_frequencies.main((str(source), "--output", str(output))) == 2
    assert "source line 1" in capsys.readouterr().err
    assert not output.exists()


# ---------------------------------------------------------------------------
# Configuration wiring
# ---------------------------------------------------------------------------


def test_the_configured_locale_selects_the_frequency_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested: list[str] = []
    shipped = load_default_word_frequencies("en-US")

    def record(locale: str = "en-US") -> WordFrequencies:
        requested.append(locale)
        return shipped

    monkeypatch.setattr(
        "voice_muffin.lexicon.word_frequencies.load_default_word_frequencies", record
    )
    config = load_config_text('[directives]\nlocale = "en-US"\n')
    assert requested == ["en-US"]
    assert config.word_frequencies is shipped


def test_a_missing_frequency_list_fails_the_load_naming_the_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert locate_default_word_frequencies("en-US").is_file()
    with pytest.raises(FileNotFoundError, match=r"word-frequencies\.fr-FR\.txt"):
        locate_default_word_frequencies("fr-FR")
    # Through a real configuration load: the shipped directive catalog serves
    # en-US only, so the missing file is simulated for that locale.
    monkeypatch.setattr(
        "voice_muffin.lexicon.word_frequencies.word_frequencies_path",
        lambda locale: Path(f"config/transcription/absent-frequencies.{locale}.txt"),
    )
    with pytest.raises(FileNotFoundError, match=r"absent-frequencies\.en-US\.txt"):
        load_config_text("")


def test_a_locale_the_directive_catalog_does_not_serve_reports_that_first() -> None:
    # A mistyped locale should name the mismatch, not a missing data file.
    with pytest.raises(ValueError, match="differs from the loaded catalog locale"):
        load_config_text('[directives]\nlocale = "fr-FR"\n')


def test_a_frequency_list_for_another_locale_is_refused() -> None:
    config = load_config_text("")
    with pytest.raises(ValueError, match="word frequency list locale"):
        replace(config, word_frequencies=frequencies("fr-FR", le=3))
    with pytest.raises(TypeError, match="word_frequencies must be"):
        replace(config, word_frequencies={"the": 1})  # type: ignore[arg-type]


def test_the_common_words_are_derived_and_cannot_be_set_apart_from_the_counts() -> None:
    config = load_config_text("[lexicon.scoring]\ncommon_word_min_count = 40\n")
    altered = replace(config, word_frequencies=frequencies(the=900, would=50, mete=3))
    assert altered.common_words.words == frozenset({"the", "would"})
    assert altered.common_words is altered.word_frequencies.common_words(40)
    # A list that could disagree with the counts would defeat the single source.
    with pytest.raises(ValueError, match="init=False"):
        replace(config, common_words=altered.common_words)


def test_the_frequency_list_and_threshold_join_the_generation_not_the_counting_basis() -> None:
    config = load_config_text("")
    recounted = replace(config, word_frequencies=frequencies(the=900, would=50))
    # The list changes which candidates apply, so two builds that would match
    # differently must never share one generation.
    assert recounted.configuration_generation != config.configuration_generation
    moved = load_config_text("[lexicon.scoring]\ncommon_word_min_count = 100000\n")
    assert moved.configuration_generation != config.configuration_generation
    assert len(moved.common_words) < len(config.common_words)
    # Learned context statistics depend on neither, so neither may reset them.
    for other in (recounted, moved):
        assert counting_basis_for(
            other.lexicon.scoring, other.stopwords
        ) == counting_basis_for(config.lexicon.scoring, config.stopwords)


@pytest.mark.parametrize("value", [0, -5, 2.5, True, "235"])
def test_the_threshold_must_be_a_positive_integer(value: object) -> None:
    with pytest.raises((TypeError, ValueError), match="common_word_min_count"):
        LexiconScoringConfig(common_word_min_count=value)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# The shipped list
# ---------------------------------------------------------------------------


def test_the_shipped_list_loads_for_its_locale_and_is_a_generated_file() -> None:
    path = locate_default_word_frequencies("en-US")
    assert path.name == word_frequencies_path("en-US").name
    raw = path.read_bytes()
    # Shipped text is LF-only and BOM-free so the wheel and the portable
    # bundle carry byte-identical copies.
    assert b"\r" not in raw
    assert not raw.startswith(b"\xef\xbb\xbf")
    shipped = load_default_word_frequencies("en-US")
    assert shipped.locale == "en-US"
    # Regenerating from the same counts must reproduce the file's entry order.
    entries = [line for line in raw.decode("utf-8").splitlines() if not line.startswith("#")]
    assert entries == [f"{word} {count}" for word, count in ranked(dict(shipped.counts))]
    # CC-BY-SA requires the licence and attribution to travel with the data.
    header = raw.decode("utf-8").split("\nyou ", 1)[0]
    assert "CC-BY-SA-4.0" in header
    assert "Hermit Dave" in header


def test_the_shipped_threshold_protects_core_spoken_words() -> None:
    config = load_config()
    common = config.common_words
    # Material requirement, not a preference: these are among the most frequent
    # spoken words, and the list this one replaced left them unguarded.
    for word in ("is", "was", "would", "I", "yeah", "okay", "the", "it's", "doesn't"):
        assert word in common, word
    # A custom-vocabulary word must stay uncommon or it could never apply.
    for word in ("kubernetes", "grafana", "terraform"):
        assert word not in common, word


def test_a_sound_alike_vocabulary_entry_no_longer_rewrites_would() -> None:
    config = load_config()
    wood = VocabularyEntry(
        id="v_wood",
        written="Wood",
        pronunciations=(Pronunciation("auto", "Wood", phones=tuple("wUd")),),
    )
    snapshot = LexiconSnapshot(
        locale="en-US",
        generation=lexicon_generation_for(
            locale="en-US", vocabulary=(wood,), replacements=()
        ),
        vocabulary=(wood,),
    )
    result = match_segment(
        "I would like that",
        build_lexicon_index(snapshot),
        {"would": tuple("wUd")},
        config=config.lexicon,
        common_words=config.common_words,
    )
    (candidate,) = [value for value in result.candidates if value.entry_id == "v_wood"]
    assert candidate.heard == "would"
    assert candidate.p == 1.0
    # The would->Wood regression (M132B C6): identical phones scored 0.982 and
    # applied while "would" was missing from the common-word list. It must be
    # held back by the guard and offered, never applied.
    assert candidate.disposition == "common_word_guard"
    assert candidate in result.offered
    assert result.applied == ()
