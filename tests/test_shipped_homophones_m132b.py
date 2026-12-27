# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M132B step 5: the reviewed shipped catalog, and authored capitals in the chooser."""

from __future__ import annotations

import pytest

from tests.test_correction_candidates_m129 import choices
from voice_muffin.lexicon.common_words import fold_word
from voice_muffin.lexicon.word_frequencies import load_default_word_frequencies
from voice_muffin.transcription.homophones import (
    HomophoneCatalog,
    load_default_homophone_catalog,
)

AISLE = HomophoneCatalog(sets=(("aisle", "isle", "I'll"), ("I", "eye", "aye")))
NAMES = HomophoneCatalog(sets=(("Mary", "merry", "marry"),))


def results(text: str, catalog: HomophoneCatalog) -> set[str]:
    return {value.resulting_text for value in choices(text, homophones=catalog).candidates}


# ---------------------------------------------------------------------------
# The shipped catalog (V4, V31)
# ---------------------------------------------------------------------------


def test_the_shipped_catalog_loads_and_every_member_is_counted() -> None:
    shipped = load_default_homophone_catalog("en-US")
    frequencies = load_default_word_frequencies("en-US")
    assert shipped.locale == frequencies.locale == "en-US"
    members = {word for group in (*shipped.sets, *shipped.variants) for word in group}
    # An uncounted member would take the floor and outrank real words (C5):
    # only an apostrophe member may be missing, because its pairs are neutral.
    uncounted = sorted(
        word for word in members if "'" not in word and fold_word(word) not in frequencies.counts
    )
    assert uncounted == []


def test_the_shipped_catalog_has_no_lowercase_first_person_contraction() -> None:
    # English spelling, not a preference: the chooser writes members as
    # authored (C68), so a lowercase `i'll` would be written mid-sentence.
    shipped = load_default_homophone_catalog("en-US")
    members = {word for group in (*shipped.sets, *shipped.variants) for word in group}
    assert not members & {"i", "i'd", "i'll", "i'm", "i've"}


# ---------------------------------------------------------------------------
# Authored capitals on the case-pattern path
# ---------------------------------------------------------------------------


def test_authored_returns_the_members_spelling_from_either_list() -> None:
    catalog = HomophoneCatalog(sets=(("aisle", "isle", "I'll"),), variants=(("gray", "grey"),))
    assert catalog.authored("i’ll") == "I'll"
    assert catalog.authored("GREY") == "grey"
    assert catalog.authored("ail") is None


def test_choosing_a_capitalised_target_mid_sentence_writes_it_as_authored() -> None:
    assert "then I'll go" in results("then aisle go", AISLE)
    assert "the I doctor" in results("the eye doctor", AISLE)


@pytest.mark.parametrize(
    ("text", "expected", "unexpected"),
    [
        # The capital belongs to the heard member, not to the position.
        ("then I'll go", {"then aisle go", "then isle go"}, {"then Aisle go"}),
        ("then I’ll go", {"then aisle go", "then isle go"}, {"then Aisle go"}),
        ("my I hurts", {"my eye hurts", "my aye hurts"}, {"my Eye hurts"}),
        ('he said "I\'ll go"', {'he said "aisle go"'}, {'he said "Aisle go"'}),
        # At a sentence start the capital is also positional, so it carries.
        ("I'll go", {"Aisle go", "Isle go"}, {"aisle go"}),
        ("Wait. I'll go", {"Wait. Aisle go"}, {"Wait. aisle go"}),
    ],
)
def test_an_authored_capital_is_not_carried_to_a_lowercase_target_mid_sentence(
    text: str, expected: set[str], unexpected: set[str]
) -> None:
    found = results(text, AISLE)
    assert expected <= found
    assert not unexpected & found


def test_names_keep_their_capitals_only_where_the_text_supplies_them() -> None:
    assert {"I love merry dearly", "I love marry dearly"} <= results("I love Mary dearly", NAMES)
    assert "Merry Christmas" in results("Mary Christmas", NAMES)
    assert "we will Mary soon" in results("we will marry soon", NAMES)
    # A capital the member is not authored with is the writer's: it carries.
    assert "a Marry man" in results("a Merry man", NAMES)
    assert "A MARRY MAN" in results("A MERRY MAN", NAMES)
