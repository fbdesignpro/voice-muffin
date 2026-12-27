# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M132 learned-correction store: persistence, reload, basis resets, links, controls, digests."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from tests.test_file_replace import held_open, windows_only
from voice_muffin.core.config import (
    LexiconConfig,
    LexiconLearningConfig,
    LexiconScoringConfig,
)
from voice_muffin.lexicon import corrections_store
from voice_muffin.lexicon.common_words import WordList
from voice_muffin.lexicon.corrections_store import (
    CorrectionsWriter,
    PersistenceFailure,
    _SaveRequest,
)
from voice_muffin.lexicon.learning import (
    CountingBasis,
    LearningIdentity,
    OfferRow,
    ResolvedOffer,
    corrections_semantic_digest,
)
from voice_muffin.lexicon.model import (
    ABSENT_STORE_DIGEST,
    LEXICON_SCHEMA_VERSION,
    VocabularyEntry,
)
from voice_muffin.lexicon.scoring import ContextBuckets
from voice_muffin.lexicon.storage import corrections_from_data, read_json_document
from voice_muffin.lexicon.store import LexiconStore

STOPWORDS = WordList(locale="en-US", words=frozenset({"the", "a"}))
FIXED = datetime(2026, 9, 24, 12, 0, tzinfo=UTC)


def config(**learning: object) -> LexiconConfig:
    values: dict[str, object] = {"max_entries": 50, "max_context_words_per_bucket": 16}
    values.update(learning)
    return LexiconConfig(learning=LexiconLearningConfig(**values))  # type: ignore[arg-type]


def store_at(directory: Path, lexicon: LexiconConfig | None = None, **kwargs: Any) -> LexiconStore:
    return LexiconStore(
        data_dir=directory,
        locale="en-US",
        config=lexicon or config(),
        stopwords=STOPWORDS,
        clock=lambda: FIXED,
        **kwargs,
    )


def homophone(heard: str, written: str, span: tuple[int, int] = (0, 5), near: tuple[str, ...] = ()) -> LearningIdentity:
    return LearningIdentity(
        heard, (), "", "homophone", written.casefold(), written, span,
        ContextBuckets(near=near), 0,
    )


def linked(heard: str, entry_id: str, written: str, span: tuple[int, int] = (0, 5)) -> LearningIdentity:
    return LearningIdentity(heard, (), "", "vocabulary", entry_id, written, span, ContextBuckets(), 0)


def chosen(*identities: LearningIdentity, index: int = 0, success: bool = True, basis: CountingBasis | None = None) -> ResolvedOffer:
    rows = tuple(OfferRow("homophone", identity.source_span, (identity,)) for identity in identities)
    return ResolvedOffer(
        "run:1", "utt", rows, "chosen" if success else "cancelled",
        chosen_indices=(index,) if success else (), mutation_success=success,
        counting_basis=basis,
    )


def select(store: LexiconStore, identity: LearningIdentity, *others: LearningIdentity) -> None:
    outcome = store.apply_correction(chosen(identity, *others))
    assert outcome.disposition in {"updated", "unchanged"}


def full_digest(path: Path, basis: CountingBasis, vocabulary_ids: set[str]) -> str:
    _, _, entries = corrections_from_data(read_json_document(path))
    visible = [
        entry for entry in entries
        if entry.kind != "vocabulary" or entry.vocabulary_id in vocabulary_ids
    ]
    return corrections_semantic_digest(
        schema_version=LEXICON_SCHEMA_VERSION, locale="en-US", basis=basis, entries=visible,
    )


def vocabulary_file(directory: Path, *entries: tuple[str, str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "vocabulary.json").write_text(
        json.dumps({
            "schema_version": 1,
            "locale": "en-US",
            "categories": {},
            "entries": {
                entry_id: {"written": written, "category": "general"}
                for entry_id, written in entries
            },
        }),
        encoding="utf-8",
    )


# -- loading and learning ------------------------------------------------------


def test_a_missing_store_loads_empty_and_creates_nothing_until_it_learns(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    snapshot = store.snapshot()
    assert snapshot.learned == ()
    assert snapshot.generation.corrections_digest == ABSENT_STORE_DIGEST
    assert store.corrections_status().status == "missing"
    assert store.flush(5)
    assert list(tmp_path.iterdir()) == []


def test_learning_publishes_at_once_and_persists_on_the_save_thread(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    seen: list[tuple[str, int]] = []
    store.set_change_callback(lambda snapshot, reason: seen.append((reason, snapshot.validity_revision)))
    revision = store.snapshot().validity_revision
    write = homophone("write", "right", near=("note",))

    outcome = store.apply_correction(chosen(write))

    assert outcome.disposition == "updated"
    assert [delta.outcome for delta in outcome.deltas] == ["created"]
    # Visible to the very next request, and an open chooser stays valid.
    assert seen == [("learned", revision)]
    (projection,) = store.snapshot().learned
    assert projection.id == write.key and projection.was_selected
    assert outcome.generation == store.snapshot().generation.value
    assert store.flush(5)
    # The first landed save creates the file, so the store no longer reports it missing.
    assert store.corrections_status().status == "ok"
    reloaded = store_at(tmp_path)
    assert reloaded.correction(write.key).counts.selected == 1
    assert reloaded.snapshot().generation == store.snapshot().generation


def test_offered_only_and_dismissed_outcomes_neither_create_nor_publish(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    seen: list[str] = []
    store.set_change_callback(lambda _snapshot, reason: seen.append(reason))
    outcome = store.apply_correction(chosen(homophone("write", "right"), success=False))
    assert outcome.disposition == "unchanged"
    assert [delta.outcome for delta in outcome.deltas] == ["not_stored"]
    assert seen == [] and store.corrections() == ()
    assert store.flush(5)
    assert not (tmp_path / "corrections.json").exists()


def test_learning_disabled_writes_nothing_but_existing_history_still_matches(tmp_path: Path) -> None:
    learner = store_at(tmp_path)
    select(learner, homophone("write", "right"))
    assert learner.close(5)
    before = (tmp_path / "corrections.json").read_bytes()
    frozen = store_at(tmp_path, config(enabled=False))
    outcome = frozen.apply_correction(chosen(homophone("write", "rite")))
    assert outcome.disposition == "disabled"
    assert frozen.record_auto_applied((homophone("write", "right").key,)) == 0
    assert len(frozen.snapshot().learned) == 1
    assert frozen.close(5)
    assert (tmp_path / "corrections.json").read_bytes() == before


def test_an_invalid_file_is_reported_and_never_written(tmp_path: Path) -> None:
    vocabulary_file(tmp_path, ("v_kube", "Kubernetes"))
    path = tmp_path / "corrections.json"
    path.write_text('{"schema_version": 1, "locale": "en-US"}', encoding="utf-8")
    original = path.read_bytes()
    store = store_at(tmp_path)
    error = store.snapshot().load_error("corrections")
    assert error is not None and error.failure == "invalid"
    # Vocabulary and replacements stay usable.
    assert store.snapshot().vocabulary_entry("v_kube") is not None
    assert store.apply_correction(chosen(homophone("write", "right"))).disposition == "store_invalid"
    with pytest.raises(RuntimeError, match="invalid"):
        store.set_correction_disabled(homophone("write", "right").key, True)
    assert store.close(5)
    assert path.read_bytes() == original
    assert store.load_findings().has_findings


def test_explicit_reset_backs_up_an_invalid_file_and_recovers(tmp_path: Path) -> None:
    path = tmp_path / "corrections.json"
    path.write_text("{broken", encoding="utf-8")
    store = store_at(tmp_path)
    seen: list[str] = []
    store.set_change_callback(lambda _snapshot, reason: seen.append(reason))
    before = store.snapshot().validity_revision
    store.reset_corrections()
    assert seen == ["reset"]
    assert store.snapshot().validity_revision > before
    assert store.snapshot().load_error("corrections") is None
    assert (tmp_path / "corrections.json.bak").read_text(encoding="utf-8") == "{broken"
    select(store, homophone("write", "right"))
    assert store.flush(5)
    assert corrections_from_data(read_json_document(path))[2]


def test_starting_over_is_only_for_learned_history_that_failed_to_load(tmp_path: Path) -> None:
    path = tmp_path / "corrections.json"
    path.write_text("{broken", encoding="utf-8")
    store = store_at(tmp_path)
    backup = store.start_over("corrections")
    assert backup is not None and backup.read_text(encoding="utf-8") == "{broken"
    select(store, homophone("write", "right"))
    assert store.flush(5)
    with pytest.raises(RuntimeError, match="nothing to start over"):
        store.start_over("corrections")
    assert store.corrections()


@pytest.mark.parametrize(
    "changed",
    [
        {"near_window_tokens": 4},
        {"far_window_tokens": 41},
        {"stopwords": WordList(locale="en-US", words=frozenset({"the"}))},
        {"rules": 99},
    ],
)
def test_each_basis_field_resets_counts_keeps_identity_and_backs_up(
    tmp_path: Path, changed: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    write = homophone("write", "right", near=("note",))
    original = store_at(tmp_path)
    select(original, write)
    original.set_correction_boost(write.key, 1.0)
    assert original.close(5)
    saved = (tmp_path / "corrections.json").read_bytes()

    kwargs: dict[str, Any] = {}
    lexicon = config()
    if "near_window_tokens" in changed or "far_window_tokens" in changed:
        lexicon = replace(
            lexicon,
            scoring=LexiconScoringConfig(
                near_window_tokens=int(changed.get("near_window_tokens", 3)),  # type: ignore[call-overload]
                far_window_tokens=int(changed.get("far_window_tokens", 40)),  # type: ignore[call-overload]
            ),
        )
    if "rules" in changed:
        import voice_muffin.lexicon.learning as learning_module

        monkeypatch.setattr(learning_module, "LEXICON_COUNTING_RULES", changed["rules"])
    stop = changed.get("stopwords", STOPWORDS)
    assert isinstance(stop, WordList)
    reset = LexiconStore(
        data_dir=tmp_path, locale="en-US", config=lexicon, stopwords=stop, clock=lambda: FIXED,
        **kwargs,
    )

    findings = reset.load_findings()
    field = next(iter(changed))
    # A reset that could not be written reads as `migration_blocked`; say why.
    assert reset.corrections_status().status == "ok", findings.detail
    assert findings.reset_fields == (field if field != "stopwords" else "stopwords",)
    entry = reset.correction(write.key)
    assert entry.counts.selected == 0 and dict(entry.near) == {}
    assert (entry.last_selected, entry.override_boost) == ("2026-09-24T12:00:00Z", 1.0)
    # The chosen entry stays a route after the reset.
    assert reset.snapshot().learned[0].is_route
    assert (tmp_path / "corrections.json.bak").read_bytes() == saved
    assert corrections_from_data(read_json_document(tmp_path / "corrections.json"))[1] == reset.counting_basis


@windows_only
def test_saves_and_a_basis_reset_land_while_another_process_holds_the_file_open(
    tmp_path: Path,
) -> None:
    # A scanner opens the store right after it is written. That used to deny
    # the next replace for a few milliseconds: a failed save, or a reset left
    # `migration_blocked` with the old basis still on disk.
    write = homophone("write", "right")
    original = store_at(tmp_path)
    select(original, write)
    assert original.flush(5)
    path = tmp_path / "corrections.json"
    with held_open(path):
        original.set_correction_boost(write.key, 1.0)
        assert original.close(5)
        lexicon = replace(config(), scoring=LexiconScoringConfig(far_window_tokens=41))
        reset = store_at(tmp_path, lexicon)
        assert reset.corrections_status().status == "ok", reset.load_findings().detail
    assert reset.load_findings().reset_fields == ("far_window_tokens",)
    _, basis, (entry,) = corrections_from_data(read_json_document(path))
    assert basis == reset.counting_basis
    assert entry.override_boost == 1.0


def test_a_scoring_only_change_resets_nothing(tmp_path: Path) -> None:
    write = homophone("write", "right")
    first = store_at(tmp_path)
    select(first, write)
    assert first.close(5)
    other = replace(config(), scoring=LexiconScoringConfig(context_clip=1.0, apply_threshold=0.9))
    second = store_at(tmp_path, other)
    assert second.load_findings().reset_fields == ()
    assert second.correction(write.key).counts.selected == 1
    assert not (tmp_path / "corrections.json.bak").exists()


def test_a_failed_backup_blocks_the_migration_and_keeps_the_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write = homophone("write", "right")
    first = store_at(tmp_path)
    select(first, write)
    assert first.close(5)
    saved = (tmp_path / "corrections.json").read_bytes()

    def refuse(path: Path) -> Path:
        raise OSError("read-only folder")

    monkeypatch.setattr(corrections_store, "write_backup", refuse)
    blocked = LexiconStore(
        data_dir=tmp_path, locale="en-US", config=config(),
        stopwords=WordList(locale="en-US", words=frozenset({"x"})), clock=lambda: FIXED,
    )
    assert blocked.corrections_status().status == "migration_blocked"
    assert "backup failed" in blocked.load_findings().detail
    # Zeroed statistics, never the incompatible ones.
    assert blocked.correction(write.key).counts.selected == 0
    assert blocked.apply_correction(chosen(write)).disposition == "migration_blocked"
    assert blocked.close(5)
    assert (tmp_path / "corrections.json").read_bytes() == saved


# -- persistence -------------------------------------------------------------


def test_a_failed_save_keeps_the_previous_file_and_the_revision_dirty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = store_at(tmp_path)
    select(store, homophone("write", "right"))
    assert store.flush(5)
    saved = (tmp_path / "corrections.json").read_bytes()
    failures: list[PersistenceFailure] = []
    store.set_persistence_callback(failures.append)
    real = corrections_store.write_json_document

    def full(path: Path, data: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(corrections_store, "write_json_document", full)
    select(store, homophone("principle", "principal"))
    assert not store.flush(5)
    status = store.corrections_status()
    assert status.dirty and status.last_error == "OSError: disk full"
    assert (tmp_path / "corrections.json").read_bytes() == saved
    assert [failure.store for failure in failures] == ["corrections"]
    # The next flush retries the newest snapshot once the disk recovers.
    monkeypatch.setattr(corrections_store, "write_json_document", real)
    assert store.flush(5)
    assert not store.corrections_status().dirty
    assert len(corrections_from_data(read_json_document(tmp_path / "corrections.json"))[2]) == 2


def test_an_older_completion_never_clears_a_newer_dirty_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = threading.Event()
    release = threading.Event()
    calls: list[int] = []

    def gated(path: Path, data: Any) -> None:
        calls.append(len(calls))
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)
            return
        raise OSError("second write failed")

    monkeypatch.setattr(corrections_store, "write_json_document", gated)
    writer = CorrectionsWriter(
        tmp_path / "corrections.json",
        debug_path=tmp_path / "d.jsonl",
        debug_rollover_path=tmp_path / "d.1.jsonl",
    )
    basis = CountingBasis(2, 3, 40, "sha256:" + "a" * 64)
    writer.submit(_SaveRequest(1, "en-US", basis, ()))
    assert entered.wait(5)
    writer.submit(_SaveRequest(2, "en-US", basis, ()))
    release.set()
    assert not writer.flush(5)
    assert writer.saved_revision == 1
    assert writer.failure() == (2, "OSError: second write failed")


def test_close_fences_the_writer(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    select(store, homophone("write", "right"))
    assert store.close(5)
    written = (tmp_path / "corrections.json").read_bytes()
    select(store, homophone("principle", "principal"))
    assert (tmp_path / "corrections.json").read_bytes() == written


def test_reload_flushes_pending_learning_before_rereading(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    write = homophone("write", "right")
    select(store, write)
    store.reload()
    assert store.correction(write.key).counts.selected == 1


def test_usage_counts_are_saved_later_and_never_publish(tmp_path: Path) -> None:
    write = homophone("write", "right")
    store = store_at(tmp_path)
    select(store, write)
    assert store.flush(5)
    seen: list[str] = []
    store.set_change_callback(lambda _snapshot, reason: seen.append(reason))
    generation = store.snapshot().generation
    assert store.record_auto_applied((write.key, write.key, "lc_" + "0" * 64)) == 2
    assert seen == [] and store.snapshot().generation == generation
    assert store.corrections_status().dirty
    store.request_save()
    assert store.flush(5)
    assert store_at(tmp_path).correction(write.key).counts.auto_applied == 2


# -- links, controls, and digests --------------------------------------------


def test_orphans_are_withheld_at_load_and_unrelated_entries_stay(tmp_path: Path) -> None:
    vocabulary_file(tmp_path, ("v_kube", "Kubernetes"), ("v_gone", "Gone"))
    first = store_at(tmp_path)
    kube = linked("cooper netties", "v_kube", "Kubernetes")
    gone = linked("gun", "v_gone", "Gone")
    write = homophone("write", "right")
    for identity in (kube, gone, write):
        select(first, identity)
    assert first.close(5)
    # A restart between the vocabulary deletion and the corrections cleanup.
    vocabulary_file(tmp_path, ("v_kube", "Kubernetes"))
    second = store_at(tmp_path)
    assert second.load_findings().withheld_orphans == (f"{gone.key}:v_gone",)
    assert second.load_findings().withheld_linked == 1
    # Kept, but never matched.
    assert {entry.key for entry in second.corrections()} == {kube.key, gone.key, write.key}
    assert {entry.id for entry in second.snapshot().learned} == {kube.key, write.key}
    assert second.apply_correction(chosen(homophone("to", "two"))).disposition == "updated"
    assert second.close(5)
    assert gone.key in json.loads((tmp_path / "corrections.json").read_text("utf-8"))["entries"]
    # The word came back, and its history with it.
    vocabulary_file(tmp_path, ("v_kube", "Kubernetes"), ("v_gone", "Gone"))
    third = store_at(tmp_path)
    assert third.load_findings().withheld_orphans == ()
    assert gone.key in {entry.id for entry in third.snapshot().learned}


def test_a_lost_vocabulary_file_never_costs_learned_history(tmp_path: Path) -> None:
    vocabulary_file(tmp_path, ("v_kube", "Kubernetes"))
    first = store_at(tmp_path)
    kube = linked("cooper netties", "v_kube", "Kubernetes")
    select(first, kube)
    assert first.close(5)
    (tmp_path / "vocabulary.json").unlink()
    for _ in range(2):
        store = store_at(tmp_path)
        # Learning writes the file; two starts later the history is still there.
        select(store, homophone("write", "right"))
        assert store.close(5)
    assert store_at(tmp_path).correction(kube.key).counts.selected == 1


def test_an_orphan_the_user_no_longer_wants_can_be_deleted(tmp_path: Path) -> None:
    vocabulary_file(tmp_path, ("v_kube", "Kubernetes"))
    first = store_at(tmp_path)
    kube = linked("cooper netties", "v_kube", "Kubernetes")
    select(first, kube)
    assert first.close(5)
    (tmp_path / "vocabulary.json").unlink()
    second = store_at(tmp_path)
    second.delete_correction(kube.key)
    assert second.close(5)
    assert store_at(tmp_path).corrections() == ()


def test_an_unusable_vocabulary_withholds_links_without_deleting_them(tmp_path: Path) -> None:
    vocabulary_file(tmp_path, ("v_kube", "Kubernetes"))
    first = store_at(tmp_path)
    kube = linked("cooper netties", "v_kube", "Kubernetes")
    select(first, kube)
    select(first, homophone("write", "right"))
    assert first.close(5)
    (tmp_path / "vocabulary.json").write_text("{broken", encoding="utf-8")
    second = store_at(tmp_path)
    assert {entry.id for entry in second.snapshot().learned} == {homophone("write", "right").key}
    assert second.load_findings().withheld_linked == 1
    assert kube.key in {entry.key for entry in second.corrections()}
    select(second, homophone("to", "two"))
    assert second.close(5)
    keys = {entry.key for entry in corrections_from_data(read_json_document(tmp_path / "corrections.json"))[2]}
    assert kube.key in keys


def test_rename_keeps_the_key_and_delete_cascades(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    store.save_vocabulary_entry(VocabularyEntry(id="v_kube", written="Kubernetes"))
    kube = linked("cooper netties", "v_kube", "Kubernetes")
    select(store, kube)
    store.save_vocabulary_entry(VocabularyEntry(id="v_kube", written="K8s"))
    renamed = store.correction(kube.key)
    assert (renamed.replacement, renamed.counts.selected) == ("K8s", 1)
    before = store.snapshot().validity_revision
    store.remove_vocabulary_entry("v_kube")
    assert store.last_change.cascaded == (kube.key,)
    assert store.corrections() == ()
    assert store.snapshot().validity_revision > before
    assert store.close(5)
    assert store_at(tmp_path).corrections() == ()


def test_controls_persist_and_invalidate_while_learning_does_not(tmp_path: Path) -> None:
    write = homophone("write", "right")
    store = store_at(tmp_path)
    select(store, write)
    revision = store.snapshot().validity_revision
    store.set_correction_boost(write.key, 1.5)
    assert store.snapshot().validity_revision == revision + 1
    store.set_correction_disabled(write.key, True)
    with pytest.raises(ValueError, match="within"):
        store.set_correction_boost(write.key, 3.0)
    with pytest.raises(KeyError):
        store.set_correction_disabled("lc_" + "1" * 64, True)
    assert store.close(5)
    reloaded = store_at(tmp_path)
    entry = reloaded.correction(write.key)
    assert (entry.override_boost, entry.override_disabled) == (1.5, True)
    reloaded.set_correction_disabled(write.key, False)
    reloaded.delete_correction(write.key)
    assert reloaded.close(5)
    fresh = store_at(tmp_path)
    assert fresh.corrections() == ()
    # Delete is a reset, not a ban: a later correction starts from zero.
    select(fresh, write)
    assert fresh.correction(write.key).counts.selected == 1


def test_cached_digests_equal_full_recomputation_through_every_mutation(tmp_path: Path) -> None:
    vocabulary_file(tmp_path, ("v_kube", "Kubernetes"))
    store = store_at(tmp_path, config(max_entries=3))
    ids = {"v_kube"}

    def check() -> None:
        assert store.flush(5)
        assert store.snapshot().generation.corrections_digest == full_digest(
            tmp_path / "corrections.json", store.counting_basis, ids
        )

    select(store, homophone("write", "right", near=("note",)))
    check()
    select(store, linked("cooper netties", "v_kube", "Kubernetes"))
    check()
    store.merge_learned_phones({homophone("write", "right").key: (("r", "aI", "t"), "fake:2")})
    check()
    store.set_correction_boost(homophone("write", "right").key, 0.5)
    check()
    for word in ("aa", "bb", "cc"):
        select(store, homophone(word, "x"))
    check()
    store.reload()
    check()


def test_merged_refresh_results_never_undo_newer_changes(tmp_path: Path) -> None:
    write = homophone("write", "right")
    store = store_at(tmp_path)
    select(store, write)
    seen: list[tuple[str, int]] = []
    store.set_change_callback(lambda snapshot, reason: seen.append((reason, snapshot.validity_revision)))
    revision = store.snapshot().validity_revision
    assert store.merge_learned_phones({
        write.key: (("r", "aI", "t"), "fake:2"),
        "lc_" + "2" * 64: (("x",), "fake:2"),
    }) == 1
    assert seen == [("refreshed", revision)]
    assert store.last_change.refreshed_entries == 1
    # Already current: nothing changes and nothing is published.
    assert store.merge_learned_phones({write.key: (("r", "aI", "t"), "fake:2")}) == 0
    assert len(seen) == 1


def test_the_debug_log_rolls_over_to_exactly_one_predecessor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(corrections_store, "CORRECTIONS_DEBUG_MAX_BYTES", 600)
    store = store_at(tmp_path)
    for word in ("aa", "bb", "cc", "dd", "ee"):
        select(store, homophone(word, "x"))
        assert store.flush(5)
    current = (tmp_path / "corrections-debug.jsonl").read_text(encoding="utf-8").splitlines()
    previous = (tmp_path / "corrections-debug.1.jsonl").read_text(encoding="utf-8").splitlines()
    assert current and previous
    assert max(json.loads(line)["deltas"][0]["heard"] for line in current + previous) == "ee"
    # iterdir() order is filesystem-defined (NTFS sorts, ext4 does not).
    assert sorted(path.name for path in tmp_path.iterdir() if "debug" in path.name) == [
        "corrections-debug.1.jsonl", "corrections-debug.jsonl"
    ]


def test_debug_log_off_or_unwritable_leaves_learning_working(tmp_path: Path) -> None:
    quiet = store_at(tmp_path / "quiet", config(debug_log=False))
    select(quiet, homophone("write", "right"))
    assert quiet.flush(5)
    assert not (tmp_path / "quiet" / "corrections-debug.jsonl").exists()

    loud = tmp_path / "loud"
    (loud / "corrections-debug.jsonl").mkdir(parents=True)
    store = store_at(loud)
    failures: list[PersistenceFailure] = []
    store.set_persistence_callback(failures.append)
    select(store, homophone("write", "right"))
    assert store.flush(5)
    select(store, homophone("principle", "principal"))
    assert store.flush(5)
    assert [failure.store for failure in failures] == ["corrections_debug"]
    assert len(store.corrections()) == 2


def test_refreshing_vocabulary_phones_is_not_a_user_edit(tmp_path: Path) -> None:
    from tests.test_lexicon_store_m125 import FakePronunciationProvider, service_with

    store = store_at(tmp_path)
    store.save_vocabulary_entry(VocabularyEntry(id="v_kube", written="Kubernetes"))
    seen: list[str] = []
    store.set_change_callback(lambda _snapshot, reason: seen.append(reason))
    revision = store.snapshot().validity_revision
    store.attach_pronunciation_service(service_with(FakePronunciationProvider()))
    store.refresh_pronunciations()
    assert seen == ["refreshed"]
    assert store.snapshot().validity_revision == revision
