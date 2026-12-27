# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M132B step 4: the homophone proposal over the whole frequency list, with counts and flags."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from voice_muffin.devtools import prepare_homophones
from voice_muffin.devtools.prepare_homophones import (
    FLAG_ORDER,
    ProposedSet,
    flagged_sets,
    homophone_extra_words_path,
    set_flag,
)
from voice_muffin.lexicon.common_words import WordList, load_word_list, locate_shipped_word_list
from voice_muffin.lexicon.word_frequencies import WordFrequencies, load_default_word_frequencies
from voice_muffin.phonetics.pronunciation import PronunciationService
from voice_muffin.transcription.homophones import (
    load_homophone_catalog,
    locate_default_homophone_catalog,
)

# ---------------------------------------------------------------------------
# Fixture: a frequency list, the phones of each word, and an extra-words file.
# Every expected flag below follows from these numbers alone.
# ---------------------------------------------------------------------------

COUNTS = {
    "meet": 80_000, "meat": 9_000, "mete": 100,
    "its": 5_000,
    "weave": 40,
    "hear": 600, "here": 500,
    "to": 9_000, "too": 800, "two": 700, "tu": 600,
    "ewe": 20, "yew": 15,
    "night": 4_000,
    "alone": 3_000,
}
PHONES = {
    "meet": "mit", "meat": "mit", "mete": "mit",
    "its": "its", "it's": "its",
    "weave": "wiv", "we've": "wiv",
    "hear": "hir", "here": "hir",
    "to": "tu", "too": "tu", "two": "tu", "tu": "tu",
    "ewe": "ju", "yew": "ju",
    "night": "nait", "nite": "nait",
    "alone": "alon",
}
EXTRA_WORDS = ("it's", "we've", "nite")
FREQUENCIES = WordFrequencies("en-US", COUNTS)


def extra_words_file(path: Path, words: tuple[str, ...] = EXTRA_WORDS, locale: str = "en-US") -> Path:
    path.write_text(
        f"# Fixture. Hand-authored.\n# schema_version: 1\n# locale: {locale}\n" + "".join(
            f"{word}\n" for word in words
        ),
        encoding="utf-8",
    )
    return path


def config_file(path: Path, min_count: int) -> Path:
    path.write_text(f"[lexicon.scoring]\ncommon_word_min_count = {min_count}\n", encoding="utf-8")
    return path


@pytest.fixture
def fixture_world(monkeypatch: pytest.MonkeyPatch) -> None:
    """The configured locale's frequency list and the provider, replaced by the fixture."""

    monkeypatch.setattr(
        "voice_muffin.lexicon.word_frequencies.load_default_word_frequencies",
        lambda locale="en-US": FREQUENCIES,
    )
    monkeypatch.setattr(
        PronunciationService, "pronounce",
        lambda self, words: tuple(tuple(PHONES.get(word, "")) for word in words),
    )


def run(tmp_path: Path, *, min_count: int = 550, name: str = "proposal.yaml", extra: tuple[str, ...] = ()) -> Path:
    output = tmp_path / name
    arguments = [
        "--config", str(config_file(tmp_path / f"{name}.toml", min_count)),
        "--extra-words", str(extra_words_file(tmp_path / "extra.txt")),
        "--output", str(output), *extra,
    ]
    assert prepare_homophones.main(arguments) == 0
    return output


def filed(output: Path) -> dict[tuple[str, ...], tuple[str, str]]:
    """Each set of a written proposal with the flag it is filed under and its annotation."""

    result: dict[tuple[str, ...], tuple[str, str]] = {}
    flag = ""
    for line in output.read_text(encoding="utf-8").splitlines():
        if line.startswith("  # flag: "):
            flag = line.removeprefix("  # flag: ").split(" ")[0]
        elif line.startswith("  - "):
            members, annotation = line.removeprefix("  - ").split("  # ")
            result[tuple(json.loads(members))] = (flag, annotation)
    return result


# ---------------------------------------------------------------------------
# Flags (C67)
# ---------------------------------------------------------------------------


def common(*words: str) -> WordList:
    return WordList(locale="en-US", words=frozenset(words))


@pytest.mark.parametrize(
    ("members", "common_words", "expected"),
    [
        (("meet", "meat"), ("meet",), "ok"),
        # One member below a hundredth of the most common one.
        (("meet", "meat", "mete"), ("meet",), "rare_member"),
        (("to", "too", "two", "tu"), ("to",), "large_set"),
        (("ewe", "yew"), ("meet",), "uncommon_set"),
        (("night", "nite"), ("night",), "uncounted_member"),
        # Precedence: uncounted, then uncommon, then rare, then large.
        (("night", "nite", "ewe", "yew"), (), "uncounted_member"),
        (("meet", "meat", "mete", "ewe"), (), "uncommon_set"),
        (("meet", "meat", "mete", "ewe"), ("meat",), "rare_member"),
        # A contraction has no count: never uncounted, never rare, and its set
        # is never filed as uncommon, whatever the other members are.
        (("its", "it's"), ("its",), "ok"),
        (("weave", "we've"), (), "ok"),
        (("meet", "mete", "it's"), (), "rare_member"),
        (("it's", "we've"), (), "ok"),
    ],
)
def test_the_first_flag_that_applies_is_the_sets_flag(
    members: tuple[str, ...], common_words: tuple[str, ...], expected: str
) -> None:
    assert set_flag(members, FREQUENCIES, common(*common_words), 0.01) == expected


def test_common_membership_is_the_stored_words_without_derivation() -> None:
    # "it's" derives from "it" for the guard; for this flag only stored words count.
    derived = WordFrequencies("en-US", {"it": 9_000, "its": 10, "itz": 9})
    listed = derived.common_words(1_000)
    assert "it's" in listed and "its" not in listed.words
    assert set_flag(("its", "itz"), derived, listed, 0.01) == "uncommon_set"


def test_the_rare_ratio_is_the_given_one() -> None:
    assert set_flag(("meet", "meat"), FREQUENCIES, common("meet"), 0.2) == "rare_member"
    assert set_flag(("meet", "meat"), FREQUENCIES, common("meet"), 0.1) == "ok"


def test_sets_are_ordered_by_flag_then_by_their_most_common_member() -> None:
    groups = (("ewe", "yew"), ("hear", "here"), ("it's", "its"), ("meat", "meet", "mete"))
    result = flagged_sets(groups, FREQUENCIES, common("meet", "its", "hear"), 0.01)
    assert result == (
        ProposedSet(("meet", "meat", "mete"), "rare_member", 80_000),
        # Members by count, the contraction last; sets by their top count.
        ProposedSet(("its", "it's"), "ok", 5_000),
        ProposedSet(("hear", "here"), "ok", 600),
        ProposedSet(("ewe", "yew"), "uncommon_set", 20),
    )
    assert FLAG_ORDER[-1] == "uncommon_set"


# ---------------------------------------------------------------------------
# The written proposal (V3, V26)
# ---------------------------------------------------------------------------


def test_the_proposal_annotates_counts_and_files_every_set_under_its_flag(
    tmp_path: Path, fixture_world: None, capsys: pytest.CaptureFixture[str]
) -> None:
    output = run(tmp_path)
    assert filed(output) == {
        ("night", "nite"): ("uncounted_member", "night 4000 · nite uncounted"),
        ("meet", "meat", "mete"): ("rare_member", "meet 80000 · meat 9000 · mete 100"),
        ("to", "too", "two", "tu"): ("large_set", "to 9000 · too 800 · two 700 · tu 600"),
        # Extra words are enumerated and grouped; a contraction shows no count.
        ("its", "it's"): ("ok", "its 5000 · it's neutral"),
        ("hear", "here"): ("ok", "hear 600 · here 500"),
        ("weave", "we've"): ("ok", "weave 40 · we've neutral"),
        ("ewe", "yew"): ("uncommon_set", "ewe 20 · yew 15"),
    }
    text = output.read_text(encoding="utf-8")
    # Every bucket is announced, in review order, with `uncommon_set` last.
    assert [line.split(" ")[4] for line in text.splitlines() if line.startswith("  # flag: ")] == list(FLAG_ORDER)
    assert text.index("# flag: ok (3 sets)") < text.index("# flag: uncommon_set (1 sets)") < text.index('"ewe"')
    assert text.endswith("variants: []\n")
    # The reviewed file is what the catalog loader reads, comments and all.
    catalog = load_homophone_catalog(output)
    assert catalog.locale == "en-US" and catalog.variants == ()
    assert catalog.sets == tuple(filed(output))
    assert "7 sets written" in capsys.readouterr().out


def test_the_header_records_what_the_proposal_was_built_from(
    tmp_path: Path, fixture_world: None
) -> None:
    lines = run(tmp_path).read_text(encoding="utf-8").splitlines()
    extra = load_word_list(tmp_path / "extra.txt")
    assert lines[:2] == [
        "# Voice Muffin homophone proposal: review only; never shipped as is.",
        "# locale: en-US",
    ]
    # The provider identity is the live one, so only its shape is checked.
    assert lines[2].startswith('# provider: "') and lines[2].endswith('"')
    common_count = len(FREQUENCIES.common_words(550))
    assert lines[3:7] == [
        f"# frequencies: word-frequencies.en-US.txt {FREQUENCIES.semantic_digest} ({len(COUNTS)} words)",
        f"# common_word_min_count: 550 ({common_count} common words; uncommon_set flag only)",
        f"# extra_words: extra.txt {extra.semantic_digest}",
        "# rare_ratio: 0.01",
    ]


def test_the_threshold_moves_flags_but_never_membership(
    tmp_path: Path, fixture_world: None
) -> None:
    low = filed(run(tmp_path, min_count=10, name="low.yaml"))
    high = filed(run(tmp_path, min_count=1_000, name="high.yaml"))
    # A word below the threshold still reaches its set, with its count.
    assert high[("meet", "meat", "mete")][1] == "meet 80000 · meat 9000 · mete 100"
    assert {members: note for members, (_, note) in low.items()} == {
        members: note for members, (_, note) in high.items()
    }
    moved = {members for members in low if low[members][0] != high[members][0]}
    assert moved == {("hear", "here"), ("ewe", "yew")}
    assert (low[("ewe", "yew")][0], high[("ewe", "yew")][0]) == ("ok", "uncommon_set")
    assert (low[("hear", "here")][0], high[("hear", "here")][0]) == ("ok", "uncommon_set")
    # A set holding a contraction is never filed as uncommon, at any threshold.
    assert high[("weave", "we've")][0] == "ok"


def test_the_rare_ratio_option_is_validated_and_applied(
    tmp_path: Path, fixture_world: None
) -> None:
    strict = filed(run(tmp_path, extra=("--rare-ratio", "0.2")))
    assert strict[("to", "too", "two", "tu")][0] == "rare_member"
    for value in ("0", "1", "1.5", "-0.1", "many"):
        with pytest.raises(SystemExit):
            prepare_homophones.main(
                ["--output", str(tmp_path / "refused.yaml"), "--rare-ratio", value]
            )
    assert not (tmp_path / "refused.yaml").exists()


def test_an_existing_output_is_never_overwritten(tmp_path: Path, fixture_world: None) -> None:
    output = run(tmp_path)
    original = output.read_bytes()
    with pytest.raises(SystemExit):
        prepare_homophones.main(["--output", str(output)])
    assert output.read_bytes() == original


def test_the_shipped_catalog_is_refused_from_any_working_directory(
    tmp_path: Path, fixture_world: None, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = config_file(tmp_path / "config.toml", 550)
    # Away from the repository the relative path finds nothing, and the tool
    # still refuses the catalog it locates. Located from here, because an
    # installed wheel (CI) then finds its own data copy, not the checkout.
    monkeypatch.chdir(tmp_path)
    shipped = locate_default_homophone_catalog("en-US").resolve()
    assert not shipped.is_relative_to(tmp_path)
    original = shipped.read_bytes()
    with pytest.raises(SystemExit):
        prepare_homophones.main(["--config", str(config), "--output", str(shipped)])
    assert "not the shipped catalog" in capsys.readouterr().err
    assert shipped.read_bytes() == original


def test_a_proposal_past_the_catalog_bound_is_still_written(
    tmp_path: Path, fixture_world: None, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The bound limits the reviewed catalog; the whole list has no smaller input.
    monkeypatch.setattr(prepare_homophones, "HOMOPHONE_MAX_SETS", 2)
    output = run(tmp_path)
    assert len(filed(output)) == 7
    assert "more than the catalog bound of 2 sets" in capsys.readouterr().out


def test_no_sets_still_writes_a_loadable_proposal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "voice_muffin.lexicon.word_frequencies.load_default_word_frequencies",
        lambda locale="en-US": WordFrequencies("en-US", {"alone": 5}),
    )
    monkeypatch.setattr(
        PronunciationService, "pronounce", lambda self, words: tuple(tuple(word) for word in words)
    )
    output = tmp_path / "empty.yaml"
    empty = extra_words_file(tmp_path / "none.txt", ())
    assert prepare_homophones.main(["--extra-words", str(empty), "--output", str(output)]) == 0
    assert load_homophone_catalog(output).sets == ()


# ---------------------------------------------------------------------------
# The extra-words file (C52)
# ---------------------------------------------------------------------------


def test_the_extra_words_file_is_optional_but_must_match_the_locale(
    tmp_path: Path, fixture_world: None, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A locale with no shipped file proposes from the frequency list alone.
    monkeypatch.setattr(
        prepare_homophones, "homophone_extra_words_path",
        lambda locale: Path(f"config/transcription/absent-extra-words.{locale}.txt"),
    )
    output = tmp_path / "without.yaml"
    assert prepare_homophones.main(["--output", str(output)]) == 0
    assert "# extra_words: none" in output.read_text(encoding="utf-8")
    assert ("its", "it's") not in filed(output)
    capsys.readouterr()
    french = extra_words_file(tmp_path / "french.txt", ("c'est",), locale="fr-FR")
    refused = tmp_path / "refused.yaml"
    with pytest.raises(SystemExit) as mismatch:
        prepare_homophones.main(["--extra-words", str(french), "--output", str(refused)])
    assert mismatch.value.code == 1
    assert "differs from the configured locale" in capsys.readouterr().err
    assert not refused.exists()
    # A path the user named must exist.
    with pytest.raises(SystemExit) as missing:
        prepare_homophones.main(
            ["--extra-words", str(tmp_path / "missing.txt"), "--output", str(refused)]
        )
    assert missing.value.code == 1
    assert not refused.exists()


def test_the_shipped_extra_words_are_forms_the_frequency_list_cannot_hold() -> None:
    path = locate_shipped_word_list(homophone_extra_words_path("en-US"))
    extra = load_word_list(path, description="homophone extra words")
    counted = load_default_word_frequencies("en-US").counts
    assert extra.locale == "en-US"
    assert extra.words
    # The file exists for what the source list splits at the apostrophe; a
    # word it could count would be listed twice.
    assert all("'" in word and word not in counted for word in extra.words)
    # The contractions behind the groups the plan expects (C52).
    assert {"it's", "who's", "let's", "we've", "he'd", "you're"} <= extra.words
