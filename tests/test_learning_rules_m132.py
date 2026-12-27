# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M132 pure learning rules: canonical keys, the persisted entry, the offer reducer, and bounds."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from voice_muffin.core.config import LexiconLearningConfig, LexiconScoringConfig
from voice_muffin.lexicon.common_words import WordList
from voice_muffin.lexicon.learning import (
    CorrectionCounts,
    CountingBasis,
    KeyUpdate,
    LearnedCorrection,
    LearningIdentity,
    OfferRow,
    ResolvedOffer,
    apply_updates,
    correction_key,
    corrections_semantic_digest,
    counting_basis_for,
    reduce_offer,
    trim_context,
    with_auto_applied,
    zeroed_for_basis,
)
from voice_muffin.lexicon.model import ABSENT_STORE_DIGEST
from voice_muffin.lexicon.scoring import ContextBuckets, context_word_llr
from voice_muffin.lexicon.storage import (
    corrections_from_data,
    corrections_to_data,
    read_json_document,
    write_json_document,
)

NOW = "2026-09-24T12:00:00Z"
LATER = "2026-09-25T12:00:00Z"
BASIS = CountingBasis(2, 3, 40, "sha256:" + "a" * 64)
SCORING = LexiconScoringConfig()


def learning(**overrides: object) -> LexiconLearningConfig:
    values: dict[str, object] = {
        "max_entries": 100,
        "max_context_words_per_bucket": 64,
        "context_words": True,
    }
    values.update(overrides)
    return LexiconLearningConfig(**values)  # type: ignore[arg-type]


def homophone(
    heard: str,
    written: str,
    span: tuple[int, int] = (0, 5),
    *,
    near: tuple[str, ...] = (),
    sentence: tuple[str, ...] = (),
    source: str = "recognition",
) -> LearningIdentity:
    return LearningIdentity(
        heard, (), "", "homophone", written.casefold(), written, span,
        ContextBuckets(near=near, sentence=sentence), 0,
        "recognition" if source == "recognition" else "observed",
    )


def vocabulary(heard: str, entry_id: str, written: str, span: tuple[int, int] = (0, 5)) -> LearningIdentity:
    return LearningIdentity(
        heard, (), "", "vocabulary", entry_id, written, span,
        ContextBuckets(near=("cluster",)), 0,
    )


def row(kind: str, span: tuple[int, int], *identities: LearningIdentity) -> OfferRow:
    return OfferRow(kind, span, identities)


def offer(
    *rows: OfferRow,
    chosen: int | None = None,
    success: bool = True,
    resolution: str = "chosen",
) -> ResolvedOffer:
    return ResolvedOffer(
        "run:1", "u1", rows, resolution if chosen is not None else "cancelled",
        chosen_indices=() if chosen is None else (chosen,), mutation_success=success and chosen is not None,
    )


def entry_for(identity: LearningIdentity, **changes: object) -> LearnedCorrection:
    base = LearnedCorrection(
        key=identity.key,
        heard=identity.heard,
        replacement=identity.replacement,
        kind=identity.target_kind,
        vocabulary_id=identity.target_id if identity.target_kind == "vocabulary" else None,
        first_seen=NOW,
    )
    return replace(base, **changes)  # type: ignore[arg-type]


def roles(updates: tuple[KeyUpdate, ...]) -> dict[str, str]:
    return {update.identity.heard + ">" + update.identity.replacement: update.role for update in updates}


# -- canonical identity ------------------------------------------------------


def test_keys_fold_case_space_and_apostrophes_but_keep_punctuation() -> None:
    assert correction_key("homophone", "Write", "right") == correction_key(
        "homophone", "write", "right"
    )
    assert correction_key("homophone", "cooper  netties", "k") == correction_key(
        "homophone", "Cooper netties", "k"
    )
    assert correction_key("homophone", "don\u2019t", "x") == correction_key(
        "homophone", "don't", "x"
    )
    # Punctuation is part of a spelling, so "C++" never collides with "C".
    assert correction_key("vocabulary", "C++", "v_cpp") != correction_key(
        "vocabulary", "C", "v_cpp"
    )
    # Kind and target are part of the identity.
    assert correction_key("homophone", "write", "right") != correction_key(
        "vocabulary", "write", "right"
    )


def test_sentence_initial_write_shares_the_key_of_lowercase_write() -> None:
    capital = homophone("Write", "right")
    lower = homophone("write", "right")
    assert capital.key == lower.key


def test_entry_rejects_a_key_that_does_not_match_its_contents() -> None:
    identity = homophone("write", "right")
    with pytest.raises(ValueError, match="does not match"):
        LearnedCorrection(
            key=homophone("write", "rite").key, heard="write", replacement="right",
            kind="homophone", first_seen=NOW,
        )
    assert entry_for(identity).key.startswith("lc_")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"counts": CorrectionCounts(selected=1), "near": {"a": (2, 0)}}, "exceeds its event totals"),
        ({"near": {"Cluster": (1, 0)}, "counts": CorrectionCounts(selected=1)}, "folded"),
        ({"near": {"a b": (1, 0)}, "counts": CorrectionCounts(selected=1)}, "inline token"),
        ({"near": {"a": (0, 0)}}, "no presence"),
        ({"heard_phones": ("r", "aI"), "phones_identity": None}, "provider identity"),
        ({"heard_phones": (), "phones_identity": "fake:1"}, "null identity"),
        ({"first_seen": "2026-09-24 12:00:00"}, "UTC timestamp"),
        ({"last_selected": "2026-13-40T00:00:00Z"}, "UTC timestamp"),
        ({"override_boost": math.inf}, "within"),
        ({"override_boost": 2.5}, "within"),
    ],
)
def test_entry_validation(changes: dict[str, object], message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        entry_for(homophone("write", "right"), **changes)


# -- reduction ---------------------------------------------------------------


def test_two_disjoint_spans_select_one_and_expose_the_other() -> None:
    # "write to the principle": right for write, principal for principle.
    write = homophone("write", "right", (0, 5))
    principle = homophone("principle", "principal", (13, 22))
    updates = reduce_offer(
        offer(row("homophone", (0, 5), write), row("homophone", (13, 22), principle), chosen=1)
    )
    assert roles(updates) == {"principle>principal": "selected", "write>right": "exposed"}
    exposure = next(update for update in updates if update.role == "exposed")
    assert not exposure.creates


def test_overlapping_alternatives_are_rejected_and_touching_spans_are_not() -> None:
    chosen = homophone("write", "right", (0, 5))
    rival = homophone("write", "rite", (0, 5))
    touching = homophone("to", "two", (5, 7))
    updates = reduce_offer(
        offer(
            row("homophone", (0, 5), chosen),
            row("homophone", (0, 5), rival),
            row("homophone", (5, 7), touching),
            chosen=0,
        )
    )
    assert roles(updates) == {
        "write>right": "selected",
        "write>rite": "rejected",
        "to>two": "exposed",
    }


def test_repeated_keys_are_counted_once_and_selection_beats_rejection() -> None:
    first = homophone("write", "right", (0, 5), near=("note",))
    second = homophone("write", "right", (20, 25), near=("letter", "note"))
    updates = reduce_offer(
        offer(row("homophone", (0, 5), first), row("homophone", (20, 25), second), chosen=0)
    )
    (update,) = updates
    assert update.role == "selected"
    # The unchosen occurrence was exposure only; context is the chosen one's.
    assert update.selected_context.near == ("note",)


def test_repeated_rejections_union_their_presence_within_each_bucket() -> None:
    chosen = homophone("write", "right", (0, 12))
    a = homophone("write", "rite", (0, 5), near=("note",))
    b = homophone("write", "rite", (6, 11), near=("note", "letter"))
    updates = reduce_offer(
        offer(
            row("homophone", (0, 12), chosen),
            row("homophone", (0, 5), a),
            row("homophone", (6, 11), b),
            chosen=0,
        )
    )
    rejected = next(update for update in updates if update.role == "rejected")
    assert rejected.rejected_context.near == ("note", "letter")


def test_chosen_undo_reverts_every_identity_and_rejects_overlapping_rows() -> None:
    kube = vocabulary("cooper netties", "v_kube", "Kubernetes", (0, 10))
    other = homophone("to", "two", (11, 13))
    rival = vocabulary("cooper netties", "v_cooper", "Cooper Netties", (0, 10))
    far_row = homophone("principle", "principal", (30, 39))
    updates = reduce_offer(
        offer(
            row("undo", (0, 13), kube, other),
            row("vocabulary", (0, 10), rival),
            row("homophone", (30, 39), far_row),
            chosen=0,
        )
    )
    assert roles(updates) == {
        "cooper netties>Kubernetes": "reverted",
        "to>two": "reverted",
        "cooper netties>Cooper Netties": "rejected",
        "principle>principal": "exposed",
    }


def test_hard_only_undo_and_unchosen_undo_rows_teach_no_preference() -> None:
    hard_only = reduce_offer(offer(row("undo", (0, 3)), chosen=0))
    assert hard_only == ()
    kube = vocabulary("cooper netties", "v_kube", "Kubernetes", (0, 10))
    pick = homophone("to", "two", (0, 10))
    updates = reduce_offer(
        offer(row("homophone", (0, 10), pick), row("undo", (0, 10), kube), chosen=0)
    )
    # An unchosen undo row is never an alternative: exposure only.
    assert roles(updates)["cooper netties>Kubernetes"] == "exposed"


def test_a_failed_chosen_mutation_is_a_dismissal_of_every_displayed_key() -> None:
    write = homophone("write", "right")
    rite = homophone("write", "rite")
    updates = reduce_offer(
        offer(row("homophone", (0, 5), write), row("homophone", (0, 5), rite), chosen=0, success=False)
    )
    assert set(roles(updates).values()) == {"dismissed"}
    assert not any(update.creates for update in updates)


# -- application -------------------------------------------------------------


def test_only_selection_rejection_and_reversion_create_entries() -> None:
    write = homophone("write", "right", near=("note",))
    rite = homophone("write", "rite")
    far_key = homophone("principle", "principal", (13, 22))
    updates = reduce_offer(
        offer(
            row("homophone", (0, 5), write),
            row("homophone", (0, 5), rite),
            row("homophone", (13, 22), far_key),
            chosen=0,
        )
    )
    result = apply_updates({}, updates, learning=learning(), scoring=SCORING, now=NOW)
    assert set(result.entries) == {write.key, rite.key}
    chosen = result.entries[write.key]
    assert (chosen.counts.offered, chosen.counts.selected, chosen.counts.rejected) == (1, 1, 0)
    assert chosen.last_selected == NOW and chosen.first_seen == NOW
    assert dict(chosen.near) == {"note": (1, 0)}
    refused = result.entries[rite.key]
    assert (refused.counts.rejected, refused.last_selected) == (1, None)
    outcomes = {delta.key: delta.outcome for delta in result.deltas}
    assert outcomes[far_key.key] == "not_stored"
    assert result.changed_matching and result.changed_persisted


def test_dismissal_updates_existing_keys_and_creates_nothing() -> None:
    write = homophone("write", "right")
    rite = homophone("write", "rite")
    existing = {write.key: entry_for(write, counts=CorrectionCounts(offered=1, selected=1), last_selected=NOW)}
    updates = reduce_offer(
        offer(row("homophone", (0, 5), write), row("homophone", (0, 5), rite))
    )
    result = apply_updates(existing, updates, learning=learning(), scoring=SCORING, now=LATER)
    assert set(result.entries) == {write.key}
    counts = result.entries[write.key].counts
    assert (counts.offered, counts.dismissed, counts.selected) == (2, 1, 1)
    # Offered and dismissed counts are not matching inputs.
    assert result.changed_persisted and not result.changed_matching


def test_reversion_records_rejection_and_rejected_context() -> None:
    kube = vocabulary("cooper netties", "v_kube", "Kubernetes")
    existing = {kube.key: entry_for(kube, counts=CorrectionCounts(offered=2, selected=2), last_selected=NOW)}
    updates = reduce_offer(offer(row("undo", (0, 10), kube), chosen=0))
    result = apply_updates(existing, updates, learning=learning(), scoring=SCORING, now=LATER)
    entry = result.entries[kube.key]
    counts = entry.counts
    assert (counts.offered, counts.reverted, counts.rejected, counts.selected) == (3, 1, 1, 2)
    assert dict(entry.near) == {"cluster": (0, 1)}
    # A reversion is not a selection and never creates a reverse replacement.
    assert entry.last_selected == NOW
    assert set(result.entries) == {kube.key}


def test_context_words_false_counts_without_touching_context() -> None:
    write = homophone("write", "right", near=("note",))
    existing = {
        write.key: entry_for(
            write, counts=CorrectionCounts(offered=1, selected=1), last_selected=NOW, near={"old": (1, 0)}
        )
    }
    updates = reduce_offer(offer(row("homophone", (0, 5), write), chosen=0))
    result = apply_updates(
        existing, updates, learning=learning(context_words=False), scoring=SCORING, now=LATER
    )
    entry = result.entries[write.key]
    assert entry.counts.selected == 2
    assert dict(entry.near) == {"old": (1, 0)}


def test_phone_fill_needs_every_heard_word_and_the_prepared_identity() -> None:
    both = homophone("cooper netties", "kubernetes")
    updates = reduce_offer(offer(row("homophone", (0, 14), both), chosen=0))
    full = apply_updates(
        {}, updates, learning=learning(), scoring=SCORING, now=NOW,
        prepared_phones={"cooper": ("k", "u"), "netties": ("n", "E")}, prepared_identity="fake:2",
    )
    entry = full.entries[both.key]
    assert (entry.heard_phones, entry.phones_identity) == (("k", "u", "n", "E"), "fake:2")
    partial = apply_updates(
        {}, updates, learning=learning(), scoring=SCORING, now=NOW,
        prepared_phones={"cooper": ("k", "u")}, prepared_identity="fake:2",
    )
    assert partial.entries[both.key].heard_phones == ()
    assert partial.entries[both.key].phones_identity is None
    failed = apply_updates(
        {}, updates, learning=learning(), scoring=SCORING, now=NOW,
        prepared_phones={}, prepared_identity="",
    )
    assert failed.entries[both.key].heard_phones == ()


def test_phone_fill_never_rewrites_phones_already_stamped_with_the_prepared_identity() -> None:
    write = homophone("write", "right")
    existing = {
        write.key: entry_for(
            write, heard_phones=("r", "aI", "t"), phones_identity="fake:2",
            counts=CorrectionCounts(offered=1, selected=1), last_selected=NOW,
        )
    }
    updates = reduce_offer(offer(row("homophone", (0, 5), write), chosen=0))
    result = apply_updates(
        existing, updates, learning=learning(), scoring=SCORING, now=LATER,
        prepared_phones={"write": ("x",)}, prepared_identity="fake:2",
    )
    assert result.entries[write.key].heard_phones == ("r", "aI", "t")


def test_trimming_keeps_the_words_with_most_evidence_and_breaks_ties_by_word() -> None:
    table = {"alpha": (1, 1), "beta": (3, 0), "delta": (1, 1), "gamma": (0, 3)}
    trimmed = trim_context(table, limit=2, selected_events=3, rejected_events=3, smoothing=0.5)
    assert set(trimmed) == {"beta", "gamma"}
    # Equal weight: the later word in sort order survives, deterministically.
    tie = trim_context(
        {"alpha": (1, 1), "delta": (1, 1)}, limit=1, selected_events=3, rejected_events=3, smoothing=0.5
    )
    assert set(tie) == {"delta"}
    weight = abs(context_word_llr(3, 0, selected_events=3, rejected_events=3, smoothing=0.5)) * 3
    assert weight > 0


def test_trimming_applies_to_pinned_entries_too() -> None:
    write = homophone("write", "right", near=("a", "b", "c"))
    existing = {
        write.key: entry_for(write, override_disabled=True),
    }
    updates = reduce_offer(offer(row("homophone", (0, 5), write), chosen=0))
    result = apply_updates(
        existing, updates, learning=learning(max_context_words_per_bucket=2), scoring=SCORING, now=NOW
    )
    assert len(result.entries[write.key].near) == 2


def _selected(identity: LearningIdentity, stamp: str, support: int = 1, **changes: object) -> LearnedCorrection:
    return entry_for(
        identity, counts=CorrectionCounts(offered=support, selected=support), last_selected=stamp, **changes
    )


def test_eviction_order_never_selected_then_oldest_then_support_then_key() -> None:
    old = homophone("aa", "x")
    new = homophone("bb", "x")
    never = homophone("cc", "x")
    existing = {
        old.key: _selected(old, "2026-01-01T00:00:00Z"),
        new.key: _selected(new, "2026-06-01T00:00:00Z"),
        never.key: entry_for(never, counts=CorrectionCounts(offered=5, rejected=5)),
    }
    fresh = homophone("dd", "x")
    updates = reduce_offer(offer(row("homophone", (0, 2), fresh), chosen=0))
    result = apply_updates(existing, updates, learning=learning(max_entries=2), scoring=SCORING, now=NOW)
    assert set(result.entries) == {new.key, fresh.key}
    assert set(result.evicted) == {never.key, old.key}


def test_a_new_rejected_only_key_cannot_displace_selected_history_at_capacity() -> None:
    kept = homophone("aa", "x")
    existing = {kept.key: _selected(kept, NOW)}
    chosen = homophone("aa", "x")
    rival = homophone("aa", "y")
    updates = reduce_offer(
        offer(row("homophone", (0, 2), chosen), row("homophone", (0, 2), rival), chosen=0)
    )
    result = apply_updates(existing, updates, learning=learning(max_entries=1), scoring=SCORING, now=LATER)
    assert set(result.entries) == {kept.key}
    assert result.not_retained == (rival.key,)
    assert {delta.key: delta.outcome for delta in result.deltas}[rival.key] == "not_retained"


def test_net_unchanged_application_neither_saves_nor_publishes() -> None:
    # A new rejected-only key created and evicted in the same update is the only change.
    keeper = homophone("aa", "x")
    existing = {keeper.key: _selected(keeper, NOW, override_disabled=True)}
    other = homophone("bb", "x")
    rival = homophone("bb", "y")
    existing[other.key] = _selected(other, NOW)
    updates = reduce_offer(
        offer(row("homophone", (0, 2), other), row("homophone", (0, 2), rival), chosen=1, success=False)
    )
    result = apply_updates(existing, updates, learning=learning(max_entries=2), scoring=SCORING, now=LATER)
    assert result.changed_persisted  # the dismissal counted on `other`
    unchanged = apply_updates(
        existing,
        (KeyUpdate(rival.key, rival, "rejected"),),
        learning=learning(max_entries=2),
        scoring=SCORING,
        now=LATER,
    )
    assert unchanged.not_retained == (rival.key,)
    assert not unchanged.changed_persisted and not unchanged.changed_matching


def test_pinned_entries_fill_the_store_and_new_keys_report_store_full() -> None:
    pins = [homophone(f"w{index}", "x") for index in range(2)]
    existing = {
        identity.key: entry_for(identity, override_boost=1.0) for identity in pins
    }
    newcomer = homophone("zz", "x")
    updates = reduce_offer(offer(row("homophone", (0, 2), newcomer), chosen=0))
    result = apply_updates(existing, updates, learning=learning(max_entries=2), scoring=SCORING, now=NOW)
    assert result.store_full and set(result.entries) == set(existing)
    # Existing pinned keys still learn.
    again = reduce_offer(offer(row("homophone", (0, 2), pins[0]), chosen=0))
    learned = apply_updates(existing, again, learning=learning(max_entries=2), scoring=SCORING, now=NOW)
    assert learned.entries[pins[0].key].counts.selected == 1 and not learned.store_full


def test_a_lowered_limit_below_the_pinned_count_keeps_every_control() -> None:
    pins = [homophone(f"w{index}", "x") for index in range(3)]
    loose = homophone("loose", "x")
    existing = {identity.key: entry_for(identity, override_disabled=True) for identity in pins}
    existing[loose.key] = _selected(loose, NOW)
    updates = reduce_offer(offer(row("homophone", (0, 5), loose), chosen=0))
    result = apply_updates(existing, updates, learning=learning(max_entries=2), scoring=SCORING, now=LATER)
    assert set(result.entries) == {identity.key for identity in pins}
    assert result.over_capacity


def test_zeroed_for_basis_keeps_identity_selection_and_overrides() -> None:
    write = homophone("write", "right")
    entry = entry_for(
        write, counts=CorrectionCounts(offered=4, selected=3, rejected=1, auto_applied=7),
        last_selected=NOW, near={"note": (3, 1)}, override_boost=0.5,
        heard_phones=("r",), phones_identity="fake:1",
    )
    zeroed = zeroed_for_basis(entry)
    assert zeroed.counts == CorrectionCounts()
    assert dict(zeroed.near) == {}
    assert (zeroed.last_selected, zeroed.override_boost, zeroed.heard_phones) == (NOW, 0.5, ("r",))
    assert zeroed.projection.was_selected and zeroed.projection.is_route


def test_projection_gates_routes_on_selection_or_disable() -> None:
    write = homophone("write", "right")
    assert not entry_for(write, counts=CorrectionCounts(rejected=1)).projection.is_route
    assert entry_for(write, override_disabled=True).projection.is_route
    assert entry_for(write, last_selected=NOW, counts=CorrectionCounts(selected=1)).projection.is_route


# -- digests -----------------------------------------------------------------


def test_store_digest_uses_matching_fields_only_and_equals_full_recomputation() -> None:
    write = homophone("write", "right")
    entry = _selected(write, NOW, near={"note": (1, 0)})
    digest = corrections_semantic_digest(schema_version=1, locale="en-US", basis=BASIS, entries=(entry,))
    rebuilt = LearnedCorrection(**{
        name: getattr(entry, name)
        for name in LearnedCorrection.__dataclass_fields__
    })
    assert "matching_digest" not in rebuilt.__dict__
    assert corrections_semantic_digest(
        schema_version=1, locale="en-US", basis=BASIS, entries=(rebuilt,)
    ) == digest
    # Usage counts and timestamps are not matching inputs.
    usage = with_auto_applied(replace(entry, last_selected=LATER, first_seen=LATER), 5)
    assert usage.matching_digest == entry.matching_digest
    counted = replace(entry, counts=replace(entry.counts, selected=2, offered=2))
    assert counted.matching_digest != entry.matching_digest
    assert corrections_semantic_digest(
        schema_version=1, locale="en-US", basis=BASIS, entries=()
    ) == ABSENT_STORE_DIGEST
    other_basis = replace(BASIS, far_window_tokens=41)
    assert corrections_semantic_digest(
        schema_version=1, locale="en-US", basis=other_basis, entries=(entry,)
    ) != digest


def test_counting_basis_names_every_differing_field() -> None:
    stop = WordList(locale="en-US", words=frozenset({"the"}))
    basis = counting_basis_for(SCORING, stop)
    assert basis.stopwords == "sha256:" + stop.semantic_digest
    for name, value in (
        ("rules", basis.rules + 1),
        ("near_window_tokens", basis.near_window_tokens + 1),
        ("far_window_tokens", basis.far_window_tokens + 1),
        ("stopwords", "sha256:" + "b" * 64),
    ):
        assert basis.differing_fields(replace(basis, **{name: value})) == (name,)


# -- codec -------------------------------------------------------------------


def _store_data(*entries: LearnedCorrection) -> dict[str, object]:
    return corrections_to_data(locale="en-US", basis=BASIS, entries=entries)


def test_codec_round_trips_through_the_atomic_writer(tmp_path: Path) -> None:
    write = homophone("write", "right")
    kube = vocabulary("cooper netties", "v_kube", "Kubernetes")
    entries = (
        _selected(write, NOW, near={"note": (1, 0)}, heard_phones=("r", "aI", "t"), phones_identity="fake:1"),
        entry_for(kube, counts=CorrectionCounts(offered=1, rejected=1), far={"deploy": (0, 1)}, override_boost=-1.0),
    )
    path = tmp_path / "corrections.json"
    write_json_document(path, _store_data(*entries))
    assert not path.read_bytes().startswith(b"\xef\xbb\xbf")
    locale, basis, loaded = corrections_from_data(read_json_document(path))
    assert (locale, basis) == ("en-US", BASIS)
    assert sorted(loaded, key=lambda value: value.key) == sorted(entries, key=lambda value: value.key)


def _mutated(mutate: object) -> dict[str, object]:
    data = json.loads(json.dumps(_store_data(_selected(homophone("write", "right"), NOW, near={"note": (1, 0)}))))
    assert callable(mutate)
    mutate(data)
    return data


def _first(data: dict[str, object]) -> dict[str, object]:
    entries = data["entries"]
    assert isinstance(entries, dict)
    return next(iter(entries.values()))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda data: data.update(schema_version=2),
        lambda data: data.update(extra=1),
        lambda data: data["counting_basis"].update(rules=True),
        lambda data: _first(data).update(extra=1),
        lambda data: _first(data)["counts"].update(selected=True),
        lambda data: _first(data)["counts"].update(offered=-1),
        lambda data: _first(data)["override"].update(boost=True),
        lambda data: _first(data)["override"].update(boost=3.0),
        lambda data: _first(data)["context"]["near"].update(note=[1]),
        lambda data: _first(data)["context"]["near"].update(note=[1, True]),
        lambda data: _first(data).update(kind="vocabulary"),
        lambda data: _first(data).update(heard="line\nbreak"),
        lambda data: _first(data).update(heard_phones=[1]),
        lambda data: _first(data).update(heard="rite"),
    ],
)
def test_codec_rejects_malformed_documents(mutate: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        corrections_from_data(_mutated(mutate))


def test_codec_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    path = tmp_path / "corrections.json"
    path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        read_json_document(path)


def test_codec_rejects_documents_past_the_reviewed_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    from voice_muffin.lexicon import storage

    monkeypatch.setattr(storage, "LEXICON_MAX_LEARNED_ENTRIES_LIMIT", 0)
    with pytest.raises(ValueError, match="ceiling"):
        corrections_from_data(_store_data(_selected(homophone("write", "right"), NOW)))
