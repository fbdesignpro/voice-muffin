# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M200 step 2: the generated sound-alike lists, their generator, and their lazy loading."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from voice_muffin.core.config import load_config
from voice_muffin.devtools import prepare_sound_alikes
from voice_muffin.devtools.prepare_homophones import homophone_extra_words_path
from voice_muffin.devtools.prepare_sound_alikes import (
    Generated,
    generate,
    render,
    target_counts,
)
from voice_muffin.lexicon import sound_alikes as sound_alikes_module
from voice_muffin.lexicon.common_words import WordList, load_word_list, locate_shipped_word_list
from voice_muffin.lexicon.sound_alikes import (
    SoundAlike,
    SoundAlikesLoadError,
    load_sound_alikes,
    locate_default_sound_alikes,
    read_sound_alikes_header,
    sound_alike_exclusions_path,
)
from voice_muffin.lexicon.word_frequencies import WordFrequencies
from voice_muffin.phonetics.pronunciation import Phones
from voice_muffin.phonetics.sound_distance import InsertionClass, PhoneDistances, SubstitutionGroup

TABLE = PhoneDistances(
    locale="en-US",
    groups=(SubstitutionGroup(0.3, (("b", "p"), ("t", "d"))),),
    weak=InsertionClass(0.5, ("ə",)),
    word_final=InsertionClass(0.6, ("s",)),
)
PHONES: dict[str, Phones] = {
    "beach": ("b", "iː", "tʃ"),
    "peach": ("p", "iː", "tʃ"),
    "beech": ("b", "iː", "tʃ"),  # identical phones: the homophone catalog's business
    "pitch": ("p", "ɪ", "tʃ"),
    "beaches": ("b", "iː", "tʃ", "ə", "s"),
    "isn": ("ɪ", "z", "ən"),
    "isn't": ("ɪ", "z", "ən", "t"),
    "is": ("ɪ", "z"),
    "zebra": ("z", "iː", "b", "ɹ", "ə"),
}


def isolated_file(tmp_path: Path, generated: Generated | None = None, *, min_similarity: float = 0.7) -> Path:
    frequencies = WordFrequencies(locale="en-US", counts={"beach": 10, "peach": 5, "pitch": 3})
    text = render(
        generated or Generated({"beach": (("peach", 90), ("pitch", 77))}),
        locale="en-US", provider="fake:1", frequencies=frequencies, table=TABLE,
        extra_words=None, exclusions=None, target_min_count=1, min_similarity=min_similarity,
        max_per_word=20,
    )
    path = tmp_path / "sound-alikes.en-US.txt"
    path.write_bytes(text.encode("utf-8"))
    return path


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


def test_generation_keeps_close_targets_best_first_and_drops_identical_phones() -> None:
    generated = generate(PHONES, {"peach": 5, "pitch": 9, "beech": 1, "beaches": 2, "beach": 50},
                         TABLE, min_similarity=0.7, max_per_word=20)
    # peach (0.90) before beaches (1 - 1.1/5 = 0.78) before pitch (1 - 1.3/3 = 0.57, dropped).
    assert generated.lists["beach"] == (("peach", 90), ("beaches", 78))
    assert all(target != "beech" for target, _ in generated.lists["beach"])
    # Ties order by target count, then spelling.
    tied = generate({"a": ("x", "b"), "c": ("x", "p"), "d": ("x", "p")}, {"c": 1, "d": 1},
                    TABLE, min_similarity=0.7, max_per_word=20)
    assert tied.lists["a"] == (("c", 85), ("d", 85))
    assert generate(PHONES, {"peach": 5, "beaches": 2}, TABLE, min_similarity=0.7,
                    max_per_word=1).lists["beach"] == (("peach", 90),)


def test_exclusions_are_exact_so_a_stem_never_removes_its_contraction() -> None:
    frequencies = WordFrequencies(locale="en-US", counts={"isn": 400, "is": 900, "zebra": 2})
    extra = WordList(locale="en-US", words=frozenset({"isn't"}))
    exclusions = WordList(locale="en-US", words=frozenset({"isn"}))
    targets = target_counts(frequencies, extra, exclusions, target_min_count=100)
    assert "isn" not in targets
    assert targets["isn't"] == 0
    assert "is" in targets
    assert "zebra" not in targets  # under the count


def test_the_header_names_every_input_and_digests_the_body(tmp_path: Path) -> None:
    path = isolated_file(tmp_path)
    header = read_sound_alikes_header(path)
    text = path.read_bytes().decode("utf-8")
    body = text[text.index("beach "):]
    assert header.body == sha256(body.encode("utf-8")).hexdigest()
    assert header.phone_distances == TABLE.semantic_digest
    assert (header.words, header.entries) == (1, 2)
    assert header.min_similarity == 0.7
    assert "\r" not in text
    assert "licence: CC-BY-SA-4.0" in text


@pytest.mark.parametrize("value", ["0", "1", "1.5"])
def test_the_generator_refuses_a_similarity_floor_outside_zero_to_one(value: str) -> None:
    with pytest.raises(SystemExit) as raised:
        prepare_sound_alikes.main(["--min-similarity", value, "--output", "unused.txt"])
    assert raised.value.code == 2


class FakeService:
    """Phones for the fixture words only; every other word is unpronounceable."""

    def __init__(self, *_: object) -> None:
        self.provider = type("Provider", (), {"identity": "fake:1"})()

    def pronounce(self, words: Sequence[str]) -> tuple[Phones, ...]:
        return tuple(PHONES.get(word, ()) for word in words)


def test_the_tool_writes_an_lf_file_that_loads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prepare_sound_alikes, "PronunciationService", FakeService)
    extra = tmp_path / "extra.txt"
    extra.write_bytes(b"# schema_version: 1\n# locale: en-US\nisn't\n")
    excluded = tmp_path / "excluded.txt"
    excluded.write_bytes(b"# schema_version: 1\n# locale: en-US\nisn\n")
    output = tmp_path / "out.txt"
    assert prepare_sound_alikes.main([
        "--output", str(output), "--extra-words", str(extra), "--exclusions", str(excluded),
        "--target-min-count", "1",
    ]) == 0
    loaded = load_sound_alikes(output)
    assert loaded.header.provider == "fake:1"
    assert loaded.lookup("beach")[0] == SoundAlike("peach", 0.9)
    # The stem is excluded as a target, its contraction is not; the stem keeps its own list.
    assert "isn't" in {value.target for value in loaded.lookup("isn")}
    assert "isn" not in {value.target for value in loaded.lookup("isn't")}
    assert b"\r\n" not in output.read_bytes()


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def test_the_body_is_parsed_on_first_use_only(tmp_path: Path) -> None:
    loaded = load_sound_alikes(isolated_file(tmp_path))
    assert not loaded.loaded
    assert loaded.lookup("Beach") == (SoundAlike("peach", 0.9), SoundAlike("pitch", 0.77))
    assert loaded.loaded
    assert loaded.lookup("zebra") == ()


def test_an_edited_body_leaves_the_source_unavailable_with_the_reason(tmp_path: Path) -> None:
    path = isolated_file(tmp_path)
    loaded = load_sound_alikes(path)
    path.write_bytes(path.read_bytes().replace(b"peach:0.90", b"peach:0.95"))
    with pytest.raises(SoundAlikesLoadError, match="does not match its header digest"):
        loaded.load()
    assert loaded.error is not None and "header digest" in loaded.error
    # Unavailable from then on, without parsing again.
    with pytest.raises(SoundAlikesLoadError):
        loaded.lookup("beach")


def test_a_malformed_line_leaves_the_source_unavailable(tmp_path: Path) -> None:
    path = isolated_file(tmp_path)
    text = path.read_bytes().decode("utf-8").replace("pitch:0.77", "pitch=0.77")
    lines = text.split("\n")
    body = "\n".join(line for line in lines if not line.startswith("#"))
    header = [line if not line.startswith("# body:") else
              f"# body: {sha256(body.encode('utf-8')).hexdigest()}" for line in lines if line.startswith("#")]
    path.write_bytes(("\n".join(header) + "\n" + body).encode("utf-8"))
    loaded = load_sound_alikes(path)
    with pytest.raises(SoundAlikesLoadError, match="not a sound-alike entry"):
        loaded.load()


@pytest.mark.parametrize("value", ["0.00", "1.00"])
def test_a_header_similarity_floor_of_zero_or_one_is_refused(tmp_path: Path, value: str) -> None:
    path = isolated_file(tmp_path)
    path.write_bytes(path.read_bytes().replace(b"# min_similarity: 0.70", f"# min_similarity: {value}".encode()))
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        load_sound_alikes(path)


def test_an_unknown_or_missing_header_key_is_refused(tmp_path: Path) -> None:
    path = isolated_file(tmp_path)
    original = path.read_bytes()
    path.write_bytes(original.replace(b"# words:", b"# wordz:"))
    with pytest.raises(ValueError, match="unknown header key"):
        load_sound_alikes(path)
    path.write_bytes(original.replace(b"# entries: 2\n", b""))
    with pytest.raises(ValueError, match="missing header key"):
        load_sound_alikes(path)


def test_a_locale_without_a_list_has_none(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(relative: Path) -> Path:
        raise FileNotFoundError(str(relative))

    monkeypatch.setattr(sound_alikes_module, "locate_shipped_word_list", missing)
    assert sound_alikes_module.load_default_sound_alikes("en-US") is None


# ---------------------------------------------------------------------------
# The shipped file
# ---------------------------------------------------------------------------


def test_the_shipped_list_is_generated_from_the_shipped_inputs() -> None:
    """The staleness check: regenerate with prepare_sound_alikes when this fails."""

    config = load_config()
    shipped = config.sound_alikes
    assert shipped is not None and config.phone_distances is not None
    header = shipped.header
    assert header.locale == config.directives.locale
    assert header.frequencies == config.word_frequencies.semantic_digest
    assert header.phone_distances == config.phone_distances.semantic_digest
    extra = load_word_list(locate_shipped_word_list(homophone_extra_words_path(header.locale)))
    assert header.extra_words == extra.semantic_digest
    exclusions = load_word_list(locate_shipped_word_list(sound_alike_exclusions_path(header.locale)))
    assert header.exclusions == exclusions.semantic_digest
    # The targets are the words the common-word guard calls common.
    assert header.target_min_count == config.lexicon.scoring.common_word_min_count


def test_the_shipped_body_is_well_formed() -> None:
    path = locate_default_sound_alikes("en-US")
    loaded = load_sound_alikes(path)
    loaded.load()
    header = loaded.header
    contents = path.read_bytes()
    body = contents[contents.index(b"\n", contents.index(b"# body:")) + 1:]
    assert sha256(body).hexdigest() == header.body
    excluded = load_word_list(locate_shipped_word_list(sound_alike_exclusions_path(header.locale))).words
    floor = round(header.min_similarity * 100)
    for line in body.decode("utf-8").splitlines():
        heard, *items = line.split(" ")
        assert len(items) <= header.max_per_word
        values = [(item.rpartition(":")[0], round(float(item.rpartition(":")[2]) * 100)) for item in items]
        assert all(target != heard for target, _ in values)
        assert not excluded & {target for target, _ in values}
        assert all(similarity >= floor for _, similarity in values)
        assert [similarity for _, similarity in values] == sorted((s for _, s in values), reverse=True)


def test_configuration_load_reads_the_header_but_not_the_body(monkeypatch: pytest.MonkeyPatch) -> None:
    # A fresh cache, so no earlier test's parse is reused.
    monkeypatch.setattr(sound_alikes_module, "_DEFAULT_CACHE", {})
    config = load_config()
    assert config.sound_alikes is not None
    assert not config.sound_alikes.loaded


def test_the_list_header_is_part_of_the_configuration_identity(tmp_path: Path) -> None:
    config = load_config()
    other = load_sound_alikes(isolated_file(tmp_path))
    assert replace(config, sound_alikes=other).configuration_generation != config.configuration_generation
    assert replace(config, sound_alikes=None).configuration_generation != config.configuration_generation
