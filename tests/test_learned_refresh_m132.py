# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M132 learned-phone refresh: a bounded third task kind on the proposal worker."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from tests.m18_helpers import render_case
from tests.test_lexicon_matcher_m127 import lexicon_config
from voice_muffin.lexicon.common_words import WordList
from voice_muffin.lexicon.learning import (
    LearningIdentity,
    OfferRow,
    ResolvedOffer,
)
from voice_muffin.lexicon.proposal import LexiconProposer
from voice_muffin.lexicon.proposal_worker import LEARNED_REFRESH_CHUNK, LexiconProposalWorker
from voice_muffin.lexicon.scoring import ContextBuckets, LexiconScoringContext
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.phonetics.config import PhoneticsConfig
from voice_muffin.phonetics.pronunciation import Phones, PronunciationService

PLACEHOLDER = "phonemizer:espeak:en-us"
REFINED = "phonemizer:9:espeak:9:en-us"
FIXED = datetime(2026, 9, 24, 12, 0, tzinfo=UTC)
STOP = WordList(locale="en-US", words=frozenset({"the"}))
CAPTURED = LexiconScoringContext.bounded("", "", "captured")


class RefiningProvider:
    """Reports a placeholder identity until its first call, like eSpeak; can block and go mute."""

    def __init__(self, *, mute: frozenset[str] = frozenset()) -> None:
        self._identity = PLACEHOLDER
        self.mute = mute
        self.batches: list[tuple[str, ...]] = []
        self.block_on: str | None = None
        self.entered = threading.Event()
        self.release = threading.Event()

    @property
    def identity(self) -> str:
        return self._identity

    def pronounce(self, words: Sequence[str]) -> tuple[Phones, ...]:
        self.batches.append(tuple(words))
        self._identity = REFINED
        if self.block_on is not None and self.block_on in words:
            self.entered.set()
            assert self.release.wait(5)
        return tuple(() if word in self.mute else tuple(word.replace(" ", "")) for word in words)


@dataclass
class Rig:
    store: LexiconStore
    worker: LexiconProposalWorker
    provider: RefiningProvider
    reasons: list[str] = field(default_factory=list)
    token: int = 0

    def bind(self) -> None:
        service = PronunciationService(PhoneticsConfig(), provider=self.provider)
        self.store.attach_pronunciation_service(service)

        def changed(_snapshot: object, reason: str) -> None:
            self.reasons.append(reason)
            self.worker.warm_start()

        self.store.set_change_callback(changed)  # type: ignore[arg-type]
        self.token = self.worker.bind()

    def idle(self) -> None:
        assert self.worker.wait_idle(5.0)


def open_store(directory: Path, **learning: object) -> LexiconStore:
    config = lexicon_config(
        proposal_deadline_ms=2_000, proposal_stall_ms=5_000,
    )
    if learning:
        from dataclasses import replace

        config = replace(config, learning=replace(config.learning, **learning))
    return LexiconStore(data_dir=directory, locale="en-US", config=config, stopwords=STOP, clock=lambda: FIXED)


def identity(heard: str, written: str) -> LearningIdentity:
    return LearningIdentity(heard, (), "", "homophone", written, written, (0, len(heard)), ContextBuckets(), 0)


def teach(store: LexiconStore, heard: str, written: str, *, rival: str | None = None,
          phones: dict[str, tuple[str, ...]] | None = None, prepared: str = "") -> None:
    rows = [OfferRow("homophone", (0, len(heard)), (identity(heard, written),))]
    if rival is not None:
        rows.append(OfferRow("homophone", (0, len(heard)), (identity(heard, rival),)))
    store.apply_correction(ResolvedOffer(
        "o", "u", tuple(rows), "chosen", chosen_indices=(0,), mutation_success=True,
        prepared_phones=phones or {}, prepared_identity=prepared,
    ))


def rig(directory: Path, provider: RefiningProvider, **learning: object) -> Rig:
    store = open_store(directory, **learning)
    worker = LexiconProposalWorker(
        LexiconProposer(store.config, stopwords=STOP.words),
        service_source=lambda: store.pronunciation_service,
        snapshot_source=store.snapshot,
        learned_refresh_sink=store.merge_learned_phones,
    )
    return Rig(store, worker, provider)


def seeded(directory: Path, pairs: Sequence[tuple[str, str]], *, stamp: str = "") -> None:
    """A saved store whose selected entries carry phones stamped `stamp`, or none."""

    store = open_store(directory)
    for heard, written in pairs:
        if stamp:
            teach(store, heard, written, phones={heard: tuple(heard)}, prepared=stamp)
        else:
            teach(store, heard, written)
    assert store.close(5)


def test_a_current_store_pronounces_only_hello_and_publishes_nothing(tmp_path: Path) -> None:
    seeded(tmp_path, [("write", "right"), ("principle", "principal")], stamp=REFINED)
    provider = RefiningProvider()
    run = rig(tmp_path, provider)
    run.bind()
    run.idle()
    assert provider.batches == [("hello",)]
    assert run.reasons == []
    assert {entry.phones_identity for entry in run.store.snapshot().learned} == {REFINED}
    # The warm start filled the shared correction index under the settled identity.
    assert run.worker.correction_index(run.store.snapshot(), REFINED) is not None
    run.worker.warm_start()
    run.idle()
    assert provider.batches == [("hello",)]


def test_out_of_date_routes_refresh_in_chunks_with_one_publication(tmp_path: Path) -> None:
    words = [f"word{index:02d}" for index in range(LEARNED_REFRESH_CHUNK * 2 + 3)]
    seeded(tmp_path, [(word, f"{word}x") for word in words], stamp="phonemizer:old")
    store = open_store(tmp_path)
    # Evidence-only and disabled entries are never pronounced: "evidence" was
    # only ever rejected, and word00's entry is disabled.
    store.apply_correction(ResolvedOffer(
        "o", "u",
        (
            OfferRow("homophone", (0, 6), (identity("chosen", "one"),)),
            OfferRow("homophone", (0, 6), (identity("evidence", "other"),)),
        ),
        "chosen", chosen_indices=(0,), mutation_success=True,
    ))
    evidence = next(entry for entry in store.corrections() if entry.heard == "evidence")
    disabled = next(entry for entry in store.corrections() if entry.heard == "word00")
    store.set_correction_disabled(disabled.key, True)
    assert store.close(5)
    provider = RefiningProvider()
    run = rig(tmp_path, provider)
    run.bind()
    run.idle()
    pronounced = sorted(word for batch in provider.batches[1:] for word in batch)
    expected = sorted([*words[1:], "chosen"])
    assert provider.batches[0] == ("hello",)
    assert len(provider.batches) == 1 + 3  # hello, then three chunks
    assert pronounced == expected
    assert "evidence" not in pronounced and "word00" not in pronounced
    assert run.reasons.count("refreshed") == 1
    for entry in run.store.snapshot().learned:
        if entry.id not in {disabled.key, evidence.key}:
            assert entry.phones_identity == REFINED, entry.heard
    report = run.worker.last_refresh
    assert report is not None and report.completed
    assert (report.visited, report.changed, report.provider_calls) == (len(expected), len(expected), 3)
    assert run.store.flush(5)


def test_an_unpronounceable_spelling_costs_one_call_per_session(tmp_path: Path) -> None:
    seeded(tmp_path, [("xyzzy", "magic")])
    provider = RefiningProvider(mute=frozenset({"xyzzy"}))
    run = rig(tmp_path, provider)
    run.bind()
    run.idle()
    assert provider.batches == [("hello",), ("xyzzy",)]
    assert run.reasons == []
    report = run.worker.last_refresh
    assert report is not None and report.without_phones == 1 and report.changed == 0
    run.worker.warm_start()
    run.idle()
    assert provider.batches == [("hello",), ("xyzzy",)]


def test_a_proposal_during_a_chunk_runs_right_after_it(tmp_path: Path) -> None:
    seeded(tmp_path, [("write", "right")])
    provider = RefiningProvider()
    provider.block_on = "write"
    run = rig(tmp_path, provider)
    run.bind()
    assert provider.entered.wait(5)
    assert run.worker.refreshing and not run.worker.busy
    result: list[str] = []
    submitter = threading.Thread(
        target=lambda: result.extend(
            proposal.status
            for proposal in run.worker.submit(
                render_case("please write").plan, run.store.snapshot(), (CAPTURED,)
            )
        )
    )
    submitter.start()
    provider.release.set()
    submitter.join(5)
    assert result == ["ok"]
    run.idle()


def test_a_merge_never_restores_a_deletion_made_during_the_pass(tmp_path: Path) -> None:
    seeded(tmp_path, [("write", "right")])
    provider = RefiningProvider()
    provider.block_on = "write"
    run = rig(tmp_path, provider)
    run.bind()
    assert provider.entered.wait(5)
    (entry,) = run.store.corrections()
    run.store.delete_correction(entry.key)
    provider.release.set()
    run.idle()
    assert run.store.corrections() == ()
    assert "refreshed" not in run.reasons


def test_learning_disabled_skips_the_refresh(tmp_path: Path) -> None:
    seeded(tmp_path, [("write", "right")])
    provider = RefiningProvider()
    run = rig(tmp_path, provider, enabled=False)
    run.bind()
    run.idle()
    assert provider.batches == [("hello",)]
    assert run.worker.last_refresh is None


def test_learned_entries_take_phones_from_the_offer_preparation(tmp_path: Path) -> None:
    store = open_store(tmp_path)
    teach(store, "cooper netties", "kubernetes",
          phones={"cooper": ("k", "u"), "netties": ("n", "E")}, prepared=REFINED)
    (entry,) = store.corrections()
    assert (entry.heard_phones, entry.phones_identity) == (("k", "u", "n", "E"), REFINED)
    partial = open_store(tmp_path / "partial")
    teach(partial, "cooper netties", "kubernetes", phones={"cooper": ("k", "u")}, prepared=REFINED)
    (unfilled,) = partial.corrections()
    assert unfilled.heard_phones == () and unfilled.phones_identity is None
