# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M125: per-user data location, strict lexicon stores, identity, and wiring."""

from __future__ import annotations

import json
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from tests.model_fakes import assume_models_present
from voice_muffin.core.config import (
    LexiconChooserConfig,
    LexiconConfig,
    LexiconLearningConfig,
    LexiconScoringConfig,
    load_config,
    load_config_text,
)
from voice_muffin.core.json_store import StoreChangedOnDiskError, StoreUnusableError
from voice_muffin.core.user_data import user_data_dir
from voice_muffin.gui import error_reporting
from voice_muffin.gui.preferences import default_gui_preferences_path
from voice_muffin.gui.startup_timing import default_startup_timing_path
from voice_muffin.gui.usage_stats import default_usage_stats_path
from voice_muffin.lexicon import storage
from voice_muffin.lexicon.model import (
    LEXICON_SCHEMA_VERSION,
    VOCABULARY_BOOST_LIMIT,
    VOCABULARY_MAX_PHONES,
    VOCABULARY_MAX_PRONUNCIATIONS,
    LexiconGeneration,
    LexiconSnapshot,
    Pronunciation,
    VocabularyEntry,
    empty_lexicon_snapshot,
    lexicon_generation_for,
    vocabulary_semantic_digest,
)
from voice_muffin.lexicon.pronunciations import (
    ensure_automatic_pronunciation,
    refresh_vocabulary_pronunciations,
)
from voice_muffin.lexicon.storage import (
    user_replacements_from_data,
    vocabulary_from_data,
)
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.phonetics.config import PhoneticsConfig
from voice_muffin.phonetics.pronunciation import Phones, PronunciationService
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.runtime.bootstrap import EnvironmentOptions, compose_runtime_environment
from voice_muffin.runtime.events import LexiconChanged
from voice_muffin.runtime.session import CommandSession

# ---------------------------------------------------------------------------
# Fixtures and helpers


def valid_vocabulary() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "locale": "en-US",
        "categories": {"devops": "DevOps"},
        "entries": {
            "v_kubernetes": {
                "category": "devops",
                "written": "Kubernetes",
                "capitalization": "literal",
                "join_left": "policy",
                "join_right": "policy",
                "boost": 0.0,
                "auto_replace": True,
                "pronunciations": [
                    {
                        "source": "auto",
                        "spelling": "Kubernetes",
                        "phones": ["k", "uː", "b", "ɚ"],
                        "identity": "phonemizer:test",
                    },
                    {
                        "source": "sounds_like",
                        "spelling": "cooper netties",
                        "phones": ["k", "uː", "p", "ɚ"],
                        "identity": "phonemizer:test",
                    },
                ],
            }
        },
    }


def valid_replacements() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "locale": "en-US",
        "categories": {},
        "replacements": {
            "ur_voice_muffin": {
                "category": "general",
                "forms": ["voice muffin", "voicemuffin"],
                "written": "Voice Muffin",
                "capitalization": "literal",
            }
        },
        "overrides": {},
        "disabled": [],
        "builtin_categories": {},
    }


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def store_at(directory: Path) -> LexiconStore:
    return LexiconStore(data_dir=directory, locale="en-US")


class FakePronunciationProvider:
    """A deterministic provider that records every batch it is handed."""

    def __init__(
        self,
        *,
        identity: str = "fake:1",
        refined_identity: str | None = None,
        failure: Exception | None = None,
    ) -> None:
        self._identity = identity
        self._refined_identity = refined_identity
        self._failure = failure
        self.batches: list[tuple[str, ...]] = []

    @property
    def identity(self) -> str:
        return self._identity

    def pronounce(self, words: Sequence[str]) -> tuple[Phones, ...]:
        self.batches.append(tuple(words))
        if self._failure is not None:
            raise self._failure
        if self._refined_identity is not None:
            # Lazy backend initialization refines the identity during the first
            # real call, exactly as the eSpeak provider does.
            self._identity = self._refined_identity
            self._refined_identity = None
        return tuple(tuple(word.replace(" ", "")) for word in words)


def service_with(provider: FakePronunciationProvider) -> PronunciationService:
    return PronunciationService(PhoneticsConfig(), provider=provider)


def _drain(session: CommandSession) -> list[Any]:
    events: list[Any] = []
    while not session.events.empty():
        events.append(session.events.get_nowait())
    return events


# ---------------------------------------------------------------------------
# Per-user data location


def test_user_data_dir_uses_local_app_data_then_a_home_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert user_data_dir() == tmp_path / "Voice Muffin"
    monkeypatch.delenv("LOCALAPPDATA")
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: tmp_path))
    assert user_data_dir() == tmp_path / ".voice-muffin" / "Voice Muffin"


def test_migrated_gui_paths_are_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # These are installed-footprint paths: a change orphans existing user state.
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    root = tmp_path / "Voice Muffin"
    assert default_gui_preferences_path() == root / "gui-preferences.json"
    assert default_usage_stats_path() == root / "usage-stats.json"
    assert default_startup_timing_path() == root / "startup-timings.json"
    assert error_reporting.gui_log_folder() == root


def test_the_lexicon_lives_in_a_subfolder_of_the_user_data_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert storage.lexicon_data_dir() == tmp_path / "Voice Muffin" / "lexicon"
    assert storage.lexicon_data_dir(str(tmp_path / "elsewhere")) == (
        tmp_path / "elsewhere"
    )


# ---------------------------------------------------------------------------
# Strict parsing


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda raw: raw.update(schema_version=2), "unsupported version"),
        (lambda raw: raw.update(schema_version="1"), "version is not an integer"),
        (lambda raw: raw.update(locale="english"), "unsupported locale"),
        (lambda raw: raw.pop("locale"), "missing key"),
        (lambda raw: raw.update(extra=1), "unknown root key"),
        (lambda raw: raw.update(entries=[]), "entries is not an object"),
        (
            lambda raw: raw["entries"]["v_kubernetes"].update(unknown=1),
            "unknown entry key",
        ),
        (
            lambda raw: raw["entries"]["v_kubernetes"].pop("written"),
            "missing written target",
        ),
        (
            lambda raw: raw["entries"]["v_kubernetes"].update(written=""),
            "empty written target",
        ),
        (
            lambda raw: raw["entries"]["v_kubernetes"].update(written="line\nbreak"),
            "line break in written target",
        ),
        (
            lambda raw: raw["entries"]["v_kubernetes"].update(written=" padded "),
            "padded written target",
        ),
        (
            lambda raw: raw["entries"]["v_kubernetes"].update(capitalization="title"),
            "unsupported capitalization",
        ),
        (
            lambda raw: raw["entries"]["v_kubernetes"].update(join_left="preserve"),
            "unsupported join",
        ),
        (
            lambda raw: raw["entries"]["v_kubernetes"].update(boost=9.0),
            "boost out of bounds",
        ),
        (
            lambda raw: raw["entries"]["v_kubernetes"].update(boost=True),
            "boost is a boolean",
        ),
        (
            lambda raw: raw["entries"]["v_kubernetes"].update(auto_replace="yes"),
            "auto_replace is not a boolean",
        ),
        (
            lambda raw: raw["entries"]["v_kubernetes"]["pronunciations"][0].update(
                source="guessed"
            ),
            "unsupported pronunciation source",
        ),
        (
            lambda raw: raw["entries"]["v_kubernetes"]["pronunciations"][0].update(
                spelling=""
            ),
            "spelling-backed pronunciation without a spelling",
        ),
        (
            lambda raw: raw["entries"]["v_kubernetes"]["pronunciations"][0].update(
                phones=["k uː"]
            ),
            "a phone that is two tokens",
        ),
        (
            lambda raw: raw["entries"]["v_kubernetes"]["pronunciations"][0].update(
                phones=[], identity="phonemizer:test"
            ),
            "identity without phones",
        ),
        (
            lambda raw: raw["entries"]["v_kubernetes"]["pronunciations"].append(
                {"source": "auto", "spelling": "Kubernetes"}
            ),
            "two automatic pronunciations",
        ),
        (
            lambda raw: raw["entries"]["v_kubernetes"]["pronunciations"].append(
                {"source": "manual_phones", "spelling": "k"}
            ),
            "manual phones carrying a spelling",
        ),
        (
            lambda raw: raw["entries"].update(
                {"Bad-Id": {"written": "Other"}},
            ),
            "unstable id",
        ),
        (
            lambda raw: raw["entries"].update(
                {"v_other": {"written": "KUBERNETES"}},
            ),
            "case-fold equal written targets",
        ),
    ],
)
def test_the_vocabulary_store_rejects_every_specified_failure(
    mutate: Any,
    reason: str,
) -> None:
    raw = valid_vocabulary()
    mutate(raw)
    with pytest.raises((TypeError, ValueError)):
        vocabulary_from_data(raw)


def test_the_vocabulary_store_accepts_the_reference_document() -> None:
    locale, entries, layout = vocabulary_from_data(valid_vocabulary())

    assert locale == "en-US"
    assert len(entries) == 1
    assert entries[0].written == "Kubernetes"
    assert layout.category_of("v_kubernetes") == "devops"
    assert entries[0].spellings == ("Kubernetes", "cooper netties")


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda raw: raw.update(schema_version=2), "unsupported version"),
        (lambda raw: raw.update(unknown={}), "unknown root key"),
        (
            lambda raw: raw["replacements"]["ur_voice_muffin"].update(forms=[]),
            "empty forms",
        ),
        (
            lambda raw: raw["replacements"]["ur_voice_muffin"].update(forms="x"),
            "forms is not a list",
        ),
        (
            lambda raw: raw["replacements"].update(
                {"ur_other": {"forms": ["Voice Muffin"], "written": "VM"}}
            ),
            "case-fold ambiguous forms across entries",
        ),
        (
            lambda raw: raw["replacements"]["ur_voice_muffin"].update(
                forms=["voice muffin", "VOICE MUFFIN"]
            ),
            "duplicate form inside one entry",
        ),
    ],
)
def test_the_user_replacement_store_rejects_every_specified_failure(
    mutate: Any,
    reason: str,
) -> None:
    raw = valid_replacements()
    mutate(raw)
    with pytest.raises((TypeError, ValueError)):
        user_replacements_from_data(raw)


def test_duplicate_json_keys_are_rejected_rather_than_silently_overridden(
    tmp_path: Path,
) -> None:
    path = tmp_path / "vocabulary.json"
    path.write_text(
        '{"schema_version": 1, "schema_version": 1, "locale": "en-US", "entries": {}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        storage.read_json_document(path)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: Pronunciation("manual_phones", phones=()),
        lambda: Pronunciation("auto", "word", phones=("k",) * (VOCABULARY_MAX_PHONES + 1)),
        lambda: VocabularyEntry(
            id="v_over",
            written="Over",
            pronunciations=tuple(
                Pronunciation("sounds_like", f"spelling {index}")
                for index in range(VOCABULARY_MAX_PRONUNCIATIONS + 1)
            ),
        ),
        lambda: VocabularyEntry(id="v_boost", written="Boost", boost=VOCABULARY_BOOST_LIMIT + 0.1),
    ],
)
def test_the_reviewed_bounds_are_enforced(factory: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        factory()


# ---------------------------------------------------------------------------
# Identity


def test_the_vocabulary_digest_ignores_key_and_pronunciation_order() -> None:
    first = valid_vocabulary()
    second = deepcopy(first)
    second["entries"]["v_kubernetes"]["pronunciations"].reverse()
    second["entries"]["v_second"] = {"written": "Second", "category": "general"}
    first["entries"]["v_second"] = {"written": "Second", "category": "general"}

    _, left, _ = vocabulary_from_data(first)
    _, right, _ = vocabulary_from_data(
        {
            "schema_version": 1,
            "locale": "en-US",
            "categories": {"devops": "DevOps"},
            "entries": dict(reversed(list(second["entries"].items()))),
        }
    )

    assert vocabulary_semantic_digest(
        schema_version=LEXICON_SCHEMA_VERSION, locale="en-US", entries=left
    ) == vocabulary_semantic_digest(
        schema_version=LEXICON_SCHEMA_VERSION, locale="en-US", entries=right
    )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda raw: raw["entries"]["v_kubernetes"].update(written="kubernetes"),
        lambda raw: raw["entries"]["v_kubernetes"].update(boost=1.0),
        lambda raw: raw["entries"]["v_kubernetes"].update(auto_replace=False),
        lambda raw: raw["entries"]["v_kubernetes"].update(join_right="join"),
        lambda raw: raw["entries"]["v_kubernetes"]["pronunciations"][0].update(
            phones=["k", "uː"]
        ),
        lambda raw: raw["entries"]["v_kubernetes"]["pronunciations"][0].update(
            identity="phonemizer:other"
        ),
    ],
)
def test_any_semantic_edit_changes_the_vocabulary_digest(mutate: Any) -> None:
    baseline = valid_vocabulary()
    changed = deepcopy(baseline)
    mutate(changed)

    _, left, _ = vocabulary_from_data(baseline)
    _, right, _ = vocabulary_from_data(changed)

    assert vocabulary_semantic_digest(
        schema_version=LEXICON_SCHEMA_VERSION, locale="en-US", entries=left
    ) != vocabulary_semantic_digest(
        schema_version=LEXICON_SCHEMA_VERSION, locale="en-US", entries=right
    )


def test_an_integer_boost_and_a_float_boost_are_one_preference() -> None:
    integral = valid_vocabulary()
    integral["entries"]["v_kubernetes"]["boost"] = 1
    fractional = deepcopy(integral)
    fractional["entries"]["v_kubernetes"]["boost"] = 1.0

    _, left, _ = vocabulary_from_data(integral)
    _, right, _ = vocabulary_from_data(fractional)

    assert vocabulary_semantic_digest(
        schema_version=LEXICON_SCHEMA_VERSION, locale="en-US", entries=left
    ) == vocabulary_semantic_digest(
        schema_version=LEXICON_SCHEMA_VERSION, locale="en-US", entries=right
    )


def test_the_lexicon_generation_covers_all_three_stores() -> None:
    base = lexicon_generation_for(locale="en-US", vocabulary=(), replacements=())
    with_corrections = LexiconGeneration(
        vocabulary_digest=base.vocabulary_digest,
        replacements_digest=base.replacements_digest,
        corrections_digest="a" * 64,
    )

    assert base.value.startswith("lexicon-generation:")
    assert base.value != with_corrections.value


def test_an_empty_snapshot_is_valid_and_reports_no_errors() -> None:
    snapshot = empty_lexicon_snapshot("en-US")

    assert snapshot.is_empty
    assert not snapshot.has_errors
    assert snapshot.vocabulary_entry("v_missing") is None


def test_a_snapshot_rejects_duplicate_written_targets() -> None:
    entries = (
        VocabularyEntry(id="v_one", written="Wright"),
        VocabularyEntry(id="v_two", written="wright"),
    )
    with pytest.raises(ValueError, match="written targets must be unique"):
        LexiconSnapshot(
            locale="en-US",
            generation=lexicon_generation_for(
                locale="en-US", vocabulary=(), replacements=()
            ),
            vocabulary=entries,
        )


# ---------------------------------------------------------------------------
# Storage behavior


def test_the_store_round_trips_both_files_without_a_bom(tmp_path: Path) -> None:
    write_json(tmp_path / "vocabulary.json", valid_vocabulary())
    write_json(tmp_path / "replacements.json", valid_replacements())

    store = store_at(tmp_path)
    snapshot = store.snapshot()
    assert not snapshot.has_errors
    assert [entry.id for entry in snapshot.vocabulary] == ["v_kubernetes"]
    assert [entry.id for entry in snapshot.replacements] == ["ur_voice_muffin"]

    store.save_vocabulary_entry(VocabularyEntry(id="v_second", written="Second"))

    written = (tmp_path / "vocabulary.json").read_bytes()
    assert not written.startswith(b"\xef\xbb\xbf")
    assert store_at(tmp_path).snapshot().vocabulary_entry("v_second") is not None


def test_an_invalid_file_loads_empty_with_a_typed_error_and_is_left_untouched(
    tmp_path: Path,
) -> None:
    path = tmp_path / "vocabulary.json"
    path.write_text("{not json", encoding="utf-8")
    write_json(tmp_path / "replacements.json", valid_replacements())

    snapshot = store_at(tmp_path).snapshot()

    assert snapshot.vocabulary == ()
    # The other store still loads: one unusable file is not a broken lexicon.
    assert len(snapshot.replacements) == 1
    error = snapshot.load_error("vocabulary")
    assert error is not None
    assert error.failure == "invalid"
    assert error.path == str(path)
    assert path.read_text(encoding="utf-8") == "{not json"


def test_a_locale_mismatch_is_a_typed_error_rather_than_a_silent_load(
    tmp_path: Path,
) -> None:
    raw = valid_vocabulary()
    raw["locale"] = "fr-FR"
    write_json(tmp_path / "vocabulary.json", raw)

    error = store_at(tmp_path).snapshot().load_error("vocabulary")

    assert error is not None
    assert error.failure == "invalid"
    assert "fr-FR" in error.message


def test_nothing_is_written_over_an_unusable_file_until_the_user_starts_over(
    tmp_path: Path,
) -> None:
    path = tmp_path / "vocabulary.json"
    path.write_text("{not json", encoding="utf-8")
    store = store_at(tmp_path)
    first = VocabularyEntry(id="v_first", written="First")

    for write in (
        lambda: store.save_vocabulary_entry(first),
        lambda: store.create_category("vocabulary", "mine", "Mine"),
    ):
        with pytest.raises(StoreUnusableError, match="start over"):
            write()
    assert path.read_text(encoding="utf-8") == "{not json"
    # Only the file that failed is closed to edits.
    store.create_category("replacements", "mine", "Mine")

    backup = store.start_over("vocabulary")
    assert backup == tmp_path / "vocabulary.json.bak"
    assert backup.read_text(encoding="utf-8") == "{not json"
    assert store.snapshot().load_error("vocabulary") is None
    store.save_vocabulary_entry(first)
    assert store_at(tmp_path).snapshot().vocabulary == (first,)
    # It empties a file that failed, never one that works.
    with pytest.raises(RuntimeError, match="nothing to start over"):
        store.start_over("vocabulary")


def test_starting_over_twice_keeps_both_backups(tmp_path: Path) -> None:
    path = tmp_path / "vocabulary.json"
    for text in ("{first", "{second"):
        path.write_text(text, encoding="utf-8")
        store_at(tmp_path).start_over("vocabulary")
    kept = sorted(value.name for value in tmp_path.glob("vocabulary.json.bak*"))
    assert kept == ["vocabulary.json.bak", "vocabulary.json.bak2"]
    assert (tmp_path / kept[0]).read_text(encoding="utf-8") == "{first"
    assert (tmp_path / kept[1]).read_text(encoding="utf-8") == "{second"


def test_a_file_repaired_meanwhile_is_not_started_over(tmp_path: Path) -> None:
    path = tmp_path / "vocabulary.json"
    path.write_text("{not json", encoding="utf-8")
    store = store_at(tmp_path)
    write_json(path, valid_vocabulary())
    repaired = path.read_bytes()
    with pytest.raises(StoreChangedOnDiskError):
        store.start_over("vocabulary")
    assert path.read_bytes() == repaired
    # Refused before anything was touched: no backup of a file that is fine.
    assert list(tmp_path.glob("*.bak*")) == []
    assert store.reload().vocabulary_entry("v_kubernetes") is not None


def test_a_start_over_that_fails_leaves_the_file_and_the_refusal_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "vocabulary.json"
    path.write_text("{not json", encoding="utf-8")
    store = store_at(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(
            "voice_muffin.lexicon.store.write_json_document",
            lambda *_a: (_ for _ in ()).throw(OSError("disk full")),
        )
        with pytest.raises(OSError, match="disk full"):
            store.start_over("vocabulary")
    assert path.read_text(encoding="utf-8") == "{not json"
    with pytest.raises(StoreUnusableError):
        store.save_vocabulary_entry(VocabularyEntry(id="v_first", written="First"))


@pytest.mark.parametrize("name", ["vocabulary", "replacements", "corrections"])
@pytest.mark.parametrize(
    ("content", "cause"),
    [
        (b"", "damaged"),
        (b"{not json", "damaged"),
        (b"[]", "damaged"),
        (b"\xff\xfe\x00bad\x80", "damaged"),
        (b'{"schema_version": 1, "locale": "en-US"}', "format"),
    ],
)
def test_a_load_error_says_what_kind_of_failure_it_is(
    tmp_path: Path, name: Any, content: bytes, cause: str
) -> None:
    (tmp_path / f"{name}.json").write_bytes(content)
    error = store_at(tmp_path).snapshot().load_error(name)
    assert error is not None and (error.failure, error.cause) == ("invalid", cause)


def test_locale_content_and_unreadable_failures_are_told_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = valid_vocabulary()
    raw["locale"] = "fr-FR"
    write_json(tmp_path / "vocabulary.json", raw)
    error = store_at(tmp_path).snapshot().load_error("vocabulary")
    assert error is not None and error.cause == "locale"
    raw = valid_vocabulary()
    raw["entries"]["v_kubernetes"]["join_left"] = "preserve"
    write_json(tmp_path / "vocabulary.json", raw)
    error = store_at(tmp_path).snapshot().load_error("vocabulary")
    assert error is not None and error.cause == "content"

    def denied(*_args: object, **_kwargs: object) -> str:
        raise PermissionError("held by another program")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", denied)
        store = store_at(tmp_path)
    error = store.snapshot().load_error("vocabulary")
    assert error is not None and (error.failure, error.cause) == ("unreadable", "unreadable")
    # Nothing is wrong with the file, so nothing offers to empty it: once the
    # other program lets go, a reload is all it takes.
    with pytest.raises(StoreUnusableError):
        store.save_vocabulary_entry(VocabularyEntry(id="v_first", written="First"))


def test_a_write_that_fails_midway_leaves_the_previous_file_intact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_json(tmp_path / "vocabulary.json", valid_vocabulary())
    store = store_at(tmp_path)
    original = (tmp_path / "vocabulary.json").read_bytes()

    def explode(data: object, handle: Any, **kwargs: Any) -> None:
        handle.write('{"schema_version": 1, "loc')
        raise OSError("disk full")

    monkeypatch.setattr(json, "dump", explode)
    with pytest.raises(OSError, match="disk full"):
        store.save_vocabulary_entry(VocabularyEntry(id="v_second", written="Second"))

    assert (tmp_path / "vocabulary.json").read_bytes() == original
    assert [path.name for path in tmp_path.iterdir()] == ["vocabulary.json"]
    # The snapshot is only swapped after the write succeeds.
    assert store.snapshot().vocabulary_entry("v_second") is None


def test_reload_picks_up_an_external_edit_and_notifies_once(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    seen: list[tuple[int, str]] = []
    store.set_change_callback(
        lambda snapshot, reason: seen.append((len(snapshot.vocabulary), reason))
    )

    write_json(tmp_path / "vocabulary.json", valid_vocabulary())
    assert store.snapshot().is_empty

    store.reload()

    assert seen == [(1, "reloaded")]
    assert store.snapshot().vocabulary_entry("v_kubernetes") is not None


def test_removing_an_unknown_entry_is_refused_before_any_write(
    tmp_path: Path,
) -> None:
    store = store_at(tmp_path)
    with pytest.raises(KeyError):
        store.remove_vocabulary_entry("v_missing")
    assert not (tmp_path / "vocabulary.json").exists()


# ---------------------------------------------------------------------------
# Pronunciations


def test_one_refresh_makes_one_batched_provider_call(tmp_path: Path) -> None:
    provider = FakePronunciationProvider()
    entries = (
        VocabularyEntry(
            id="v_one",
            written="Alpha",
            pronunciations=(Pronunciation("sounds_like", "al fuh"),),
        ),
        VocabularyEntry(id="v_two", written="Beta"),
    )

    result = refresh_vocabulary_pronunciations(entries, service_with(provider))

    assert len(provider.batches) == 1
    assert set(provider.batches[0]) == {"alpha", "al fuh", "beta"}
    assert result.failure is None
    assert result.regenerated == 3
    assert result.provider_identity == "fake:1"


def test_a_stale_identity_regenerates_spelling_backed_phones_only(
    tmp_path: Path,
) -> None:
    provider = FakePronunciationProvider(identity="fake:2")
    entries = (
        VocabularyEntry(
            id="v_one",
            written="Alpha",
            pronunciations=(
                Pronunciation("auto", "Alpha", ("o", "l", "d"), "fake:1"),
                Pronunciation("manual_phones", phones=("m", "n"), identity="fake:1"),
            ),
        ),
    )

    result = refresh_vocabulary_pronunciations(entries, service_with(provider))

    refreshed = result.entries[0].pronunciations
    assert refreshed[0].phones == ("a", "l", "p", "h", "a")
    assert refreshed[0].identity == "fake:2"
    # Authored phones are the truth, so they are flagged and never rewritten.
    assert refreshed[1].phones == ("m", "n")
    assert refreshed[1].identity == "fake:1"
    assert result.stale_manual == ("v_one",)


def test_a_refined_identity_settles_every_cache_without_a_stale_entry() -> None:
    provider = FakePronunciationProvider(identity="fake:lazy", refined_identity="fake:1")
    entries = (
        VocabularyEntry(id="v_one", written="Alpha"),
        VocabularyEntry(id="v_two", written="Beta"),
    )

    result = refresh_vocabulary_pronunciations(entries, service_with(provider))

    assert result.provider_identity == "fake:1"
    assert all(
        value.identity == "fake:1"
        for entry in result.entries
        for value in entry.pronunciations
    )


def test_a_provider_failure_latches_and_leaves_the_entries_alone() -> None:
    provider = FakePronunciationProvider(failure=RuntimeError("espeak missing"))
    service = service_with(provider)
    entries = (VocabularyEntry(id="v_one", written="Alpha"),)

    result = refresh_vocabulary_pronunciations(entries, service)

    assert result.failure is not None
    assert "espeak missing" in result.failure
    assert result.regenerated == 0
    assert result.entries[0].pronunciations[0].phones == ()
    # The latch survives, so the next attempt does not reach the provider again.
    assert service.failure is not None
    again = refresh_vocabulary_pronunciations(entries, service)
    assert again.failure is not None
    assert len(provider.batches) == 1


def test_the_automatic_pronunciation_follows_the_written_target() -> None:
    entry = VocabularyEntry(
        id="v_one",
        written="Beta",
        pronunciations=(
            Pronunciation("auto", "Alpha", ("a",), "fake:1"),
            Pronunciation("sounds_like", "bay tuh"),
        ),
    )

    updated = ensure_automatic_pronunciation(entry)

    automatic = updated.pronunciations[0]
    assert automatic.source == "auto"
    assert automatic.spelling == "Beta"
    # The old phones described a word the user no longer has.
    assert automatic.phones == ()
    assert updated.pronunciations[1].spelling == "bay tuh"


def test_the_store_persists_regenerated_phones(tmp_path: Path) -> None:
    write_json(tmp_path / "vocabulary.json", valid_vocabulary())
    store = store_at(tmp_path)
    store.attach_pronunciation_service(service_with(FakePronunciationProvider()))

    result = store.refresh_pronunciations()

    assert result.failure is None
    reloaded = store_at(tmp_path).snapshot().vocabulary_entry("v_kubernetes")
    assert reloaded is not None
    assert all(value.identity == "fake:1" for value in reloaded.pronunciations)


def test_the_store_reports_a_missing_service_rather_than_creating_one(
    tmp_path: Path,
) -> None:
    result = store_at(tmp_path).refresh_pronunciations()

    assert result.failure == "no pronunciation service is attached"


# ---------------------------------------------------------------------------
# Configuration


def test_the_shipped_configuration_loads_the_lexicon_tables() -> None:
    config = load_config()

    assert isinstance(config.lexicon, LexiconConfig)
    assert isinstance(config.lexicon.scoring, LexiconScoringConfig)
    assert isinstance(config.lexicon.learning, LexiconLearningConfig)
    assert isinstance(config.lexicon.chooser, LexiconChooserConfig)
    # The offer band must exist for "correct that" to have anything to show.
    assert (
        config.lexicon.scoring.offer_threshold
        <= config.lexicon.scoring.apply_threshold
    )
    assert config.lexicon.proposal_stall_ms > config.lexicon.proposal_deadline_ms


def test_the_shipped_configuration_file_is_bom_free() -> None:
    # Python's TOML parser rejects a BOM, and Windows PowerShell writes one.
    from voice_muffin.core.config import locate_default_config

    assert not locate_default_config().read_bytes().startswith(b"\xef\xbb\xbf")


@pytest.mark.parametrize(
    "source",
    [
        "[lexicon]\nproposal_deadline_ms = 0\n",
        "[lexicon]\nproposal_deadline_ms = 2000\nproposal_stall_ms = 2000\n",
        "[lexicon]\nmax_span_tokens = 99\n",
        "[lexicon]\nenabled = 1\n",
        "[lexicon.scoring]\nminimum_similarity = 1.0\n",
        "[lexicon.scoring]\napply_threshold = 0.2\noffer_threshold = 0.5\n",
        "[lexicon.scoring]\ncontext_smoothing = 0.0\n",
        "[lexicon.scoring]\nnear_window_tokens = 50\nfar_window_tokens = 10\n",
        "[lexicon.scoring]\ncommon_word_penalty = -1.0\n",
        "[lexicon.learning]\nmax_entries = 0\n",
        "[lexicon.chooser]\ntimeout_s = 0\n",
        "[lexicon.chooser]\nmax_choices = 1000\n",
        "[lexicon.chooser]\nmin_match_score = 1.5\n",
        "[lexicon.chooser]\nmin_match_score = -0.1\n",
        "[lexicon.chooser]\nmin_match_score = true\n",
        "[lexicon.scoring]\ncontext_top_words = 0\n",
        "[lexicon.scoring]\ncontext_top_words = 2.5\n",
        "[lexicon.scoring]\nprior_smoothing = 0.0\n",
        "[lexicon.learning]\nhomophone_min_context_events = 0\n",
        "[lexicon.chooser]\ncatalog_last = 1\n",
        "[lexicon.chooser]\nmin_catalog_score = 1.5\n",
        "[lexicon.chooser]\nmin_catalog_score = true\n",
        "[lexicon.scoring]\ncatalog_frequency_weight = -1.0\n",
        "[lexicon]\nscoring = 1\n",
    ],
)
def test_invalid_lexicon_settings_fail_configuration_load(source: str) -> None:
    with pytest.raises((TypeError, ValueError)):
        load_config_text(source)


def test_store_contents_do_not_change_the_configuration_generation(
    tmp_path: Path,
) -> None:
    source = f'[lexicon]\ndata_dir = "{tmp_path.as_posix()}"\n'
    before = load_config_text(source).configuration_generation

    store_at(tmp_path).save_vocabulary_entry(
        VocabularyEntry(id="v_one", written="Alpha")
    )

    # configuration_generation is a basis check over authored configuration; a
    # store that changes after every correction must never invalidate it.
    assert load_config_text(source).configuration_generation == before


def test_a_lexicon_setting_changes_the_configuration_generation() -> None:
    baseline = load_config_text("").configuration_generation
    changed = load_config_text(
        "[lexicon.scoring]\napply_threshold = 0.9\n"
    ).configuration_generation

    assert changed != baseline


# ---------------------------------------------------------------------------
# Runtime wiring


def test_the_environment_owns_one_store_built_from_the_configured_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_json(tmp_path / "vocabulary.json", valid_vocabulary())
    config = load_config_text(f'[lexicon]\ndata_dir = "{tmp_path.as_posix()}"\n')
    # The lexicon store is composed independently of recognition, and the Vosk
    # model is a large optional download that CI does not carry.
    assume_models_present(monkeypatch)

    environment = compose_runtime_environment(
        config,
        EnvironmentOptions(),
    )

    store = environment.lexicon_store
    assert store is not None
    assert store.data_dir == tmp_path
    assert store.snapshot().vocabulary_entry("v_kubernetes") is not None


def test_a_session_publishes_lexicon_changes_and_shares_its_service(
    tmp_path: Path,
) -> None:
    store = store_at(tmp_path)
    session = CommandSession(load_config(), (), DryRunBackend(), lexicon_store=store)

    # One service per session, borrowed rather than rebuilt, so the lexicon
    # shares its cache and its failure latch.
    assert store.pronunciation_service is session.pronunciation_service

    store.save_vocabulary_entry(VocabularyEntry(id="v_one", written="Alpha"))
    events = [
        event
        for event in _drain(session)
        if isinstance(event, LexiconChanged)
    ]

    assert len(events) == 1
    assert events[0].reason == "edited"
    assert events[0].vocabulary_entries == 1
    assert events[0].generation == store.snapshot().generation.value
    assert events[0].data_dir == str(tmp_path)


def test_a_stopped_session_stops_claiming_the_store(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    session = CommandSession(load_config(), (), DryRunBackend(), lexicon_store=store)

    session._detach_lexicon_store()
    store.save_vocabulary_entry(VocabularyEntry(id="v_one", written="Alpha"))

    assert _drain(session) == []
    assert store.pronunciation_service is None
