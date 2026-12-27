# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The session-shared owner of the per-user lexicon files and its snapshot."""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from voice_muffin.core.categories import (
    EMPTY_LAYOUT,
    Category,
    CategoryLayout,
    with_moved_entry,
    with_new_category,
    with_renamed_category,
    without_category,
)
from voice_muffin.core.json_store import (
    StoreChangedOnDiskError,
    StoreConflictError,
    StoreLocaleError,
    StoreUnusableError,
    disk_revision,
    failure_cause,
)
from voice_muffin.lexicon.common_words import WordList, load_default_stopwords
from voice_muffin.lexicon.corrections_store import (
    CORRECTIONS_FLUSH_TIMEOUT_S,
    CorrectionsLoadReport,
    CorrectionsStore,
    PersistenceCallback,
    PersistenceStatus,
)
from voice_muffin.lexicon.learning import (
    CountingBasis,
    KeyDelta,
    LearnedCorrection,
    LearningDisposition,
    ResolvedOffer,
    apply_updates,
    corrections_semantic_digest,
    counting_basis_for,
    debug_record,
    reduce_offer,
    utc_timestamp,
    with_auto_applied,
)
from voice_muffin.lexicon.model import (
    INVALIDATING_CHANGE_REASONS,
    LEXICON_SCHEMA_VERSION,
    AuthoredStoreName,
    LexiconAuthoring,
    LexiconChangeReason,
    LexiconGeneration,
    LexiconLoadError,
    LexiconSnapshot,
    LexiconStoreName,
    UserReplacementEntry,
    VocabularyEntry,
    builtin_member,
    is_supported_lexicon_locale,
    user_replacement_semantic_digest,
    validate_user_replacement_entries,
    validate_vocabulary_entries,
    vocabulary_semantic_digest,
)
from voice_muffin.lexicon.pronunciations import (
    PronunciationRefresh,
    refresh_vocabulary_pronunciations,
)
from voice_muffin.lexicon.storage import (
    CORRECTIONS_DEBUG_FILE_NAME,
    CORRECTIONS_DEBUG_ROLLOVER_FILE_NAME,
    USER_REPLACEMENTS_FILE_NAME,
    VOCABULARY_FILE_NAME,
    UserReplacementDocument,
    lexicon_data_dir,
    read_json_document,
    user_replacements_from_data,
    user_replacements_to_data,
    vocabulary_from_data,
    vocabulary_to_data,
    write_backup,
    write_json_document,
)
from voice_muffin.phonetics.pronunciation import PronunciationService
from voice_muffin.transcription.replacements import (
    NO_BUILTIN_CHANGES,
    BuiltinReplacementChanges,
    ReplacementCatalog,
    ReplacementEntry,
    effective_replacement_catalog,
)

if TYPE_CHECKING:
    from voice_muffin.core.config import AppConfig, LexiconConfig

LexiconChangeCallback = Callable[[LexiconSnapshot, LexiconChangeReason], None]
# Runs under the store lock before anything is written; raising refuses the edit.
AuthoringCheck = Callable[[LexiconAuthoring], None]
PublicationListener = Callable[[int], None]
_Contents = TypeVar("_Contents")


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class LexiconChangeDetails:
    """What one publication changed beyond the snapshot, for `LexiconChanged`.

    Read through `LexiconStore.last_change` from inside the change callback,
    which runs under the store lock, so it always describes that publication.
    """

    corrections_status: str = "missing"
    corrections_entries: int = 0
    # Counting-basis fields that differed at load; statistics were reset.
    reset_fields: tuple[str, ...] = ()
    # "<key>:<vocabulary id>" for linked entries whose vocabulary entry is gone.
    # They are kept, and count below too.
    withheld_orphans: tuple[str, ...] = ()
    # Linked entries left out of matching because their link does not resolve.
    withheld_linked: int = 0
    # Linked entries removed with their vocabulary entry.
    cascaded: tuple[str, ...] = ()
    refreshed_entries: int = 0
    over_capacity: bool = False
    detail: str = ""
    # Changed built-in literals this version does not have: skipped, kept on file.
    stale_builtins: tuple[str, ...] = ()

    @property
    def has_findings(self) -> bool:
        return bool(
            self.reset_fields
            or self.withheld_orphans
            or self.withheld_linked
            or self.over_capacity
            or self.detail
            or self.stale_builtins
            or self.corrections_status in {"invalid", "migration_blocked"}
        )


@dataclass(frozen=True)
class LearningOutcome:
    """What one resolved offer did to the learned store."""

    disposition: LearningDisposition
    deltas: tuple[KeyDelta, ...] = ()
    evicted: tuple[str, ...] = ()
    not_retained: tuple[str, ...] = ()
    over_capacity: bool = False
    # The in-memory revision the writer will persist, and the generation
    # matching reads after this update.
    revision: int = 0
    generation: str = ""


class LexiconStore:
    """One immutable snapshot at a time, swapped only after a successful change.

    The authored files are the source of truth, so every authored mutation
    validates, writes, and only then publishes. Learned corrections (M132) are
    updated in memory and published at once; their file is written by a
    dedicated save thread so the command path never waits on disk. A render or
    a chooser offer holds one snapshot for its whole life; a change reaches the
    next utterance, never the current one.
    """

    def __init__(
        self,
        *,
        data_dir: Path | str = "",
        locale: str = "en-US",
        config: LexiconConfig | None = None,
        stopwords: WordList | None = None,
        shipped_replacements: ReplacementCatalog | None = None,
        clock: Callable[[], datetime] = _utc_now,
        thread_factory: Callable[..., threading.Thread] = threading.Thread,
    ) -> None:
        if not is_supported_lexicon_locale(locale):
            raise ValueError("lexicon locale is invalid")
        if config is None:
            from voice_muffin.core.config import LexiconConfig

            config = LexiconConfig()
        self._locale = locale
        self._data_dir = lexicon_data_dir(data_dir)
        self._config = config
        # Every opener must bucket words the same way the runtime does, or a
        # tool that forgot the stop list would reset real statistics.
        self._basis = counting_basis_for(
            config.scoring,
            stopwords if stopwords is not None else load_default_stopwords(),
        )
        self._clock = clock
        self._lock = threading.RLock()
        self._callback: LexiconChangeCallback | None = None
        self._listeners: list[PublicationListener] = []
        # Authoring metadata. It is persisted with the entries but kept outside
        # the snapshot, so it can never reach a digest or the matcher, and a
        # phone-cache write always carries the current membership.
        self._shipped_replacements = shipped_replacements
        self._shipped_layout = (
            EMPTY_LAYOUT if shipped_replacements is None else shipped_replacements.layout
        )
        self._layouts: dict[AuthoredStoreName, CategoryLayout] = {
            "vocabulary": EMPTY_LAYOUT,
            "replacements": EMPTY_LAYOUT,
        }
        # The exact file bytes each authored store was last read from or written as.
        self._disk: dict[AuthoredStoreName, str | None] = {
            "vocabulary": None,
            "replacements": None,
        }
        self._publication_revision = 0
        self._closed = False
        # Stores whose file exists but could not be used. Nothing is written over
        # one: what it holds was never in memory, so a save would replace all of
        # it with the one edit. Repair and reload, or `start_over`.
        self._unusable: set[AuthoredStoreName] = set()
        self._stale_builtins = NO_BUILTIN_CHANGES
        self._pronunciation_service: PronunciationService | None = None
        self._validity_revision = 0
        self._corrections = CorrectionsStore(
            self._data_dir,
            locale=locale,
            basis=self._basis,
            learning=config.learning,
            thread_factory=thread_factory,
        )
        self._last_change = LexiconChangeDetails()
        self._snapshot, self._load_findings = self._read_snapshot()
        self._last_change = self._load_findings

    @classmethod
    def from_app_config(
        cls,
        config: AppConfig,
        *,
        data_dir: Path | str | None = None,
    ) -> LexiconStore:
        """The one way runtime and tools open the store with the live counting basis."""

        return cls(
            data_dir=config.lexicon.data_dir if data_dir is None else data_dir,
            locale=config.directives.locale,
            config=config.lexicon,
            stopwords=config.stopwords,
            shipped_replacements=config.replacement_catalog,
        )

    # -- identity ----------------------------------------------------------

    @property
    def locale(self) -> str:
        return self._locale

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    @property
    def vocabulary_path(self) -> Path:
        return self._data_dir / VOCABULARY_FILE_NAME

    @property
    def replacements_path(self) -> Path:
        return self._data_dir / USER_REPLACEMENTS_FILE_NAME

    @property
    def corrections_path(self) -> Path:
        return self._corrections.path

    @property
    def debug_log_path(self) -> Path:
        return self._data_dir / CORRECTIONS_DEBUG_FILE_NAME

    @property
    def debug_log_rollover_path(self) -> Path:
        return self._data_dir / CORRECTIONS_DEBUG_ROLLOVER_FILE_NAME

    @property
    def counting_basis(self) -> CountingBasis:
        return self._basis

    @property
    def config(self) -> LexiconConfig:
        return self._config

    # -- reading -----------------------------------------------------------

    def snapshot(self) -> LexiconSnapshot:
        with self._lock:
            return self._snapshot

    def authoring(self) -> LexiconAuthoring:
        """The snapshot and its categories, read together so they always agree."""

        with self._lock:
            return LexiconAuthoring(
                snapshot=self._snapshot,
                vocabulary_layout=self._layouts["vocabulary"],
                replacement_layout=self._layouts["replacements"],
                shipped_replacement_layout=self._shipped_layout,
                publication_revision=self._publication_revision,
                stale_builtins=self._stale_builtins,
            )

    def authoring_view(
        self,
    ) -> tuple[LexiconAuthoring, tuple[LearnedCorrection, ...], PersistenceStatus]:
        """Everything the manager shows, from one moment."""

        with self._lock:
            return self.authoring(), self.corrections(), self.corrections_status()

    def add_publication_listener(self, listener: PublicationListener) -> Callable[[], None]:
        """Report every publication's revision; returns the unsubscribe call.

        Separate from the change callback, whose one slot belongs to the
        running session. Like it, this runs under the store lock, so a listener
        may only post.
        """

        with self._lock:
            self._listeners.append(listener)

        def remove() -> None:
            with self._lock:
                if listener in self._listeners:
                    self._listeners.remove(listener)

        return remove

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    @property
    def last_change(self) -> LexiconChangeDetails:
        """Details of the most recent publication; read it inside the callback."""

        with self._lock:
            return self._last_change

    def load_findings(self) -> LexiconChangeDetails:
        """What the initial load found, for one `LexiconChanged(loaded)` per session."""

        with self._lock:
            return self._load_findings

    def set_change_callback(self, callback: LexiconChangeCallback | None) -> None:
        """Route change notifications to the current session, or to nothing.

        One slot, because one session owns the runtime event stream at a time.
        The callback runs on the thread that made the change while the store
        lock is held, so it must publish and return rather than call back in.
        """

        if callback is not None and not callable(callback):
            raise TypeError("lexicon change callback must be callable")
        with self._lock:
            self._callback = callback

    def set_persistence_callback(self, callback: PersistenceCallback | None) -> None:
        """Route asynchronous save failures; runs on the save thread."""

        if callback is not None and not callable(callback):
            raise TypeError("lexicon persistence callback must be callable")
        with self._lock:
            self._corrections.set_persistence_callback(callback)

    def reload(self) -> LexiconSnapshot:
        """Re-read every file; the GUI and the developer tools call this.

        Pending learned changes are flushed first, so a reload never silently
        discards them.
        """

        with self._lock:
            snapshot, details = self._read_snapshot()
            return self._publish(snapshot, "reloaded", details)

    # -- pronunciations ----------------------------------------------------

    def attach_pronunciation_service(
        self,
        service: PronunciationService | None,
    ) -> None:
        """Borrow the session's service so one cache and one failure latch serve all."""

        if service is not None and not isinstance(service, PronunciationService):
            raise TypeError("a PronunciationService is required")
        with self._lock:
            self._pronunciation_service = service

    @property
    def pronunciation_service(self) -> PronunciationService | None:
        with self._lock:
            return self._pronunciation_service

    def refresh_pronunciations(
        self, service: PronunciationService | None = None
    ) -> PronunciationRefresh:
        """Regenerate stale spelling-backed phones and persist what changed.

        `service` stands in for the attached one, which stays failed once it fails.
        """

        with self._lock:
            service = service or self._pronunciation_service
            entries = self._snapshot.vocabulary
            generation = self._snapshot.generation
        if service is None:
            return PronunciationRefresh(
                entries=entries,
                failure="no pronunciation service is attached",
            )
        # The provider call may initialize a native backend, so it runs without
        # the store lock; the result is discarded if the vocabulary moved.
        result = refresh_vocabulary_pronunciations(entries, service)
        with self._lock:
            if self._snapshot.generation.vocabulary_digest != generation.vocabulary_digest:
                return result
            if result.entries != entries:
                # A cache refresh is not a user edit: an open chooser stays valid.
                try:
                    self._write_vocabulary(result.entries, reason="refreshed")
                except StoreChangedOnDiskError as exc:
                    # Another program's edit must not be undone by a cache write.
                    return replace(result, failure=str(exc))
        return result

    # -- mutation ----------------------------------------------------------

    def save_vocabulary_entry(
        self,
        entry: VocabularyEntry,
        *,
        category: str | None = None,
        check: AuthoringCheck | None = None,
    ) -> LexiconSnapshot:
        """Insert or replace one entry by id, keeping the rest untouched.

        Without `category` an existing entry keeps its place and a new one
        starts in General.
        """

        if not isinstance(entry, VocabularyEntry):
            raise TypeError("a vocabulary entry is required")
        with self._lock:
            kept = [
                value
                for value in self._snapshot.vocabulary
                if value.id != entry.id
            ]
            return self._write_vocabulary(
                (*kept, entry),
                layout=self._placed("vocabulary", entry.id, category),
                check=check,
            )

    def remove_vocabulary_entry(
        self, entry_id: str, *, check: AuthoringCheck | None = None
    ) -> LexiconSnapshot:
        """Delete one entry; its linked learned corrections go in the same operation.

        The vocabulary file is written first. If the corrections save then
        fails, the next load withholds and reports the orphans.
        """

        with self._lock:
            if self._snapshot.vocabulary_entry(entry_id) is None:
                raise KeyError(f"unknown vocabulary entry: {entry_id!r}")
            return self._write_vocabulary(
                tuple(
                    value
                    for value in self._snapshot.vocabulary
                    if value.id != entry_id
                ),
                removed_ids=frozenset({entry_id}),
                layout=self._layouts["vocabulary"].without(entry_id),
                check=check,
            )

    def save_user_replacement(
        self,
        entry: UserReplacementEntry,
        *,
        category: str | None = None,
        check: AuthoringCheck | None = None,
    ) -> LexiconSnapshot:
        if not isinstance(entry, UserReplacementEntry):
            raise TypeError("a user replacement entry is required")
        with self._lock:
            kept = [
                value
                for value in self._snapshot.replacements
                if value.id != entry.id
            ]
            return self._write_replacements(
                (*kept, entry),
                layout=self._placed("replacements", entry.id, category),
                check=check,
            )

    def remove_user_replacement(
        self, entry_id: str, *, check: AuthoringCheck | None = None
    ) -> LexiconSnapshot:
        with self._lock:
            if all(value.id != entry_id for value in self._snapshot.replacements):
                raise KeyError(f"unknown user replacement: {entry_id!r}")
            return self._write_replacements(
                tuple(
                    value
                    for value in self._snapshot.replacements
                    if value.id != entry_id
                ),
                layout=self._layouts["replacements"].without(entry_id),
                check=check,
            )

    # -- built-in literals -----------------------------------------------------

    def save_builtin_replacement(
        self,
        entry: ReplacementEntry,
        *,
        category: str | None = None,
        check: AuthoringCheck | None = None,
    ) -> LexiconSnapshot:
        """Override one built-in entry whole; saving its default back drops the override."""

        if not isinstance(entry, ReplacementEntry):
            raise TypeError("a replacement entry is required")
        with self._lock:
            default = self._builtin(entry.id)
            changes = self._snapshot.builtin_changes
            return self._write_replacements(
                self._snapshot.replacements,
                changes=(
                    changes.without_override(entry.id)
                    if entry == default
                    else changes.with_override(entry)
                ),
                layout=self._placed_builtin(entry.id, category),
                check=check,
            )

    def set_builtin_replacement_disabled(
        self, entry_id: str, disabled: bool, *, check: AuthoringCheck | None = None
    ) -> LexiconSnapshot:
        """Stop or resume matching one built-in entry; its override is kept either way."""

        with self._lock:
            self._builtin(entry_id)
            return self._write_replacements(
                self._snapshot.replacements,
                changes=self._snapshot.builtin_changes.with_disabled(entry_id, disabled),
                check=check,
            )

    def restore_builtin_replacement(
        self, entry_id: str, *, check: AuthoringCheck | None = None
    ) -> LexiconSnapshot:
        """Return one built-in entry to its default: not changed, moved, or disabled."""

        with self._lock:
            self._builtin(entry_id)
            changes = self._snapshot.builtin_changes
            return self._write_replacements(
                self._snapshot.replacements,
                changes=changes.without_override(entry_id).with_disabled(entry_id, False),
                layout=self._layouts["replacements"].without(builtin_member(entry_id)),
                check=check,
            )

    def remove_stale_builtin(self, entry_id: str) -> LexiconSnapshot:
        """Forget a change to a built-in entry this version does not have."""

        with self._lock:
            stale = self._stale_builtins
            if entry_id not in stale.ids:
                raise KeyError(f"unknown unused change: {entry_id!r}")
            return self._write_replacements(
                self._snapshot.replacements, stale=stale.without(entry_id)
            )

    def move_builtin_replacement(self, entry_id: str, category_id: str) -> LexiconSnapshot:
        """List one built-in entry elsewhere; what it matches stays as it was."""

        with self._lock:
            self._builtin(entry_id)
            return self._write_replacements(
                self._snapshot.replacements, layout=self._placed_builtin(entry_id, category_id)
            )

    def _builtin(self, entry_id: str) -> ReplacementEntry:
        shipped = self._shipped_replacements
        for value in () if shipped is None else shipped.entries:
            if value.id == entry_id:
                return value
        raise KeyError(f"unknown built-in replacement: {entry_id!r}")

    def _placed_builtin(self, entry_id: str, category: str | None) -> CategoryLayout:
        layout = self._layouts["replacements"]
        if category is None:
            return layout
        if category == self._shipped_layout.category_of(entry_id):
            return layout.without(builtin_member(entry_id))
        return with_moved_entry(
            layout, builtin_member(entry_id), category, self._shipped_categories("replacements")
        )

    # -- categories ----------------------------------------------------------

    def create_category(
        self, store: AuthoredStoreName, category_id: str, label: str
    ) -> LexiconSnapshot:
        return self._edit_layout(
            store,
            lambda layout: with_new_category(
                layout, category_id, label, self._shipped_categories(store)
            ),
        )

    def rename_category(
        self, store: AuthoredStoreName, category_id: str, label: str
    ) -> LexiconSnapshot:
        return self._edit_layout(
            store,
            lambda layout: with_renamed_category(
                layout, category_id, label, self._shipped_categories(store)
            ),
        )

    def delete_category(
        self, store: AuthoredStoreName, category_id: str, *, move_to: str | None = None
    ) -> LexiconSnapshot:
        return self._edit_layout(
            store,
            lambda layout: without_category(
                layout, category_id, move_to, self._shipped_categories(store)
            ),
        )

    def move_entry(
        self, store: AuthoredStoreName, entry_id: str, category_id: str
    ) -> LexiconSnapshot:
        """Move one entry by id; every semantic field, and its id, stays as it was."""

        with self._lock:
            entries: Sequence[VocabularyEntry | UserReplacementEntry] = (
                self._snapshot.vocabulary
                if store == "vocabulary"
                else self._snapshot.replacements
            )
            if all(value.id != entry_id for value in entries):
                raise KeyError(f"unknown {store} entry: {entry_id!r}")
            return self._edit_layout(
                store,
                lambda layout: with_moved_entry(
                    layout, entry_id, category_id, self._shipped_categories(store)
                ),
            )

    # -- files that did not load -----------------------------------------------

    def start_over(self, store: LexiconStoreName) -> Path | None:
        """Set a file that failed to load aside and begin empty; returns its backup.

        Only for such a file: one that loaded is emptied entry by entry, where
        each deletion is the user's own.
        """

        with self._lock:
            if store == "corrections":
                if self._corrections.status != "invalid":
                    raise RuntimeError(f"{self.corrections_path} loaded; nothing to start over")
                return self._reset_corrections()
            path = self.vocabulary_path if store == "vocabulary" else self.replacements_path
            if store not in self._unusable:
                raise RuntimeError(f"{path} loaded; nothing to start over")
            if disk_revision(path) != self._disk[store]:
                # Repaired or released meanwhile: what is there now was never read.
                raise StoreChangedOnDiskError(path)
            backup = write_backup(path)
            self._unusable.discard(store)
            try:
                if store == "vocabulary":
                    self._write_vocabulary((), layout=EMPTY_LAYOUT)
                else:
                    self._write_replacements(
                        (), changes=NO_BUILTIN_CHANGES, layout=EMPTY_LAYOUT
                    )
            except Exception:
                self._unusable.add(store)
                raise
            return backup

    # -- learned corrections -------------------------------------------------

    def corrections_report(self) -> CorrectionsLoadReport:
        """What the last load of `corrections.json` found, for the manager to explain."""

        with self._lock:
            return self._corrections.report

    def corrections(self) -> tuple[LearnedCorrection, ...]:
        """Every learned entry, key-ordered, including linked ones withheld from matching."""

        with self._lock:
            return tuple(
                sorted(self._corrections.entries.values(), key=lambda value: value.key)
            )

    def correction(self, key: str) -> LearnedCorrection:
        with self._lock:
            entry = self._corrections.entries.get(key)
            if entry is None:
                raise KeyError(f"unknown learned correction: {key!r}")
            return entry

    def corrections_status(self) -> PersistenceStatus:
        with self._lock:
            return self._corrections.persistence_status()

    def apply_correction(
        self,
        offer: ResolvedOffer,
        *,
        debug_candidates: Sequence[Mapping[str, object]] = (),
    ) -> LearningOutcome:
        """Apply one resolved offer in memory; publish at once, persist asynchronously."""

        if not isinstance(offer, ResolvedOffer):
            raise TypeError("a ResolvedOffer is required")
        with self._lock:
            learning = self._config.learning
            now = utc_timestamp(self._clock())
            refused: LearningDisposition | None = None
            if not learning.enabled:
                refused = "disabled"
            elif self._corrections.status == "invalid":
                refused = "store_invalid"
            elif self._corrections.status == "migration_blocked":
                refused = "migration_blocked"
            elif offer.counting_basis is not None and offer.counting_basis != self._basis:
                # Buckets collected under another definition are never relabelled.
                refused = "counting_basis_changed"
            if refused is not None:
                return self._learning_outcome(refused)
            updates = reduce_offer(offer)
            if not updates:
                self._corrections.append_debug(
                    debug_record(
                        offer, at=now, disposition="no_learnable_identity",
                        deltas=(), candidates=debug_candidates,
                    )
                )
                return self._learning_outcome("no_learnable_identity")
            application = apply_updates(
                self._corrections.entries,
                updates,
                learning=learning,
                scoring=self._config.scoring,
                now=now,
                prepared_phones=offer.prepared_phones,
                prepared_identity=offer.prepared_identity,
            )
            if application.changed_persisted:
                self._corrections.replace_entries(application.entries)
            if application.changed_matching:
                self._publish(self._rebuild(invalidating=False), "learned", self._details())
            disposition: LearningDisposition = (
                "store_full"
                if application.store_full
                else "updated"
                if application.changed_persisted
                else "unchanged"
            )
            # Written after the in-memory decision, on the save thread.
            self._corrections.append_debug(
                debug_record(
                    offer, at=now, disposition=disposition,
                    deltas=application.deltas, candidates=debug_candidates,
                )
            )
            return self._learning_outcome(
                disposition,
                deltas=application.deltas,
                evicted=application.evicted,
                not_retained=application.not_retained,
                over_capacity=application.over_capacity,
            )

    def record_auto_applied(self, keys: Iterable[str]) -> int:
        """Count committed automatic replacements; usage only, never a publication."""

        with self._lock:
            if not self._config.learning.enabled or not self._corrections.writable:
                return 0
            entries = dict(self._corrections.entries)
            counted = 0
            for key, count in Counter(keys).items():
                entry = entries.get(key)
                if entry is None:
                    continue
                entries[key] = with_auto_applied(entry, count)
                counted += count
            if counted:
                self._corrections.adopt_usage(entries)
            return counted

    def merge_learned_phones(
        self,
        results: Mapping[str, tuple[tuple[str, ...], str]],
    ) -> int:
        """Merge one refresh pass's phones by key, publishing once if anything changed.

        A result applies only while its key exists and its phones are not
        already current, so a counter update, override edit, deletion, or
        learning-time fill made during the pass is never undone.
        """

        with self._lock:
            if not self._config.learning.enabled or not self._corrections.writable:
                return 0
            entries = dict(self._corrections.entries)
            changed = 0
            for key, (phones, identity) in results.items():
                entry = entries.get(key)
                if entry is None or not phones or not identity:
                    continue
                if entry.heard_phones and entry.phones_identity == identity:
                    continue
                entries[key] = replace(entry, heard_phones=phones, phones_identity=identity)
                changed += 1
            if changed:
                self._corrections.replace_entries(entries)
                self._publish(
                    self._rebuild(invalidating=False),
                    "refreshed",
                    self._details(refreshed_entries=changed),
                )
            return changed

    def set_correction_boost(self, key: str, value: float) -> LexiconSnapshot:
        """Pin a learned entry with a boost; zero clears the pin."""

        return self._edit_correction(key, lambda entry: replace(entry, override_boost=value))

    def set_correction_disabled(self, key: str, disabled: bool) -> LexiconSnapshot:
        """Disable means "stop suggesting this"; the entry and its history stay."""

        if type(disabled) is not bool:
            raise TypeError("disabled must be a boolean")
        return self._edit_correction(
            key, lambda entry: replace(entry, override_disabled=disabled)
        )

    def delete_correction(self, key: str) -> LexiconSnapshot:
        """Delete is a history reset, not a ban: a later correction starts fresh."""

        with self._lock:
            self._require_writable_corrections()
            if key not in self._corrections.entries:
                raise KeyError(f"unknown learned correction: {key!r}")
            self._corrections.drop((key,), persist=True)
            return self._publish(self._rebuild(invalidating=True), "edited", self._details())

    def reset_corrections(self) -> LexiconSnapshot:
        """Erase all learned history after keeping one `.bak` of the file."""

        with self._lock:
            self._reset_corrections()
            return self._snapshot

    def _reset_corrections(self) -> Path | None:
        with self._lock:
            backup, _status = self._corrections.reset()
            load_errors = tuple(
                value for value in self._snapshot.load_errors if value.store != "corrections"
            )
            self._publish(
                self._rebuild(invalidating=True, load_errors=load_errors),
                "reset",
                self._details(),
            )
            return Path(backup) if backup else None

    # -- lifecycle ---------------------------------------------------------

    def request_save(self) -> None:
        """Hand in-memory changes (usage counts included) to the writer; never waits."""

        with self._lock:
            self._corrections.request_save()

    def flush(self, timeout: float = CORRECTIONS_FLUSH_TIMEOUT_S) -> bool:
        """Wait, bounded, for learned changes to reach disk; True when nothing is dirty."""

        with self._lock:
            self._corrections.request_save()
            corrections = self._corrections
        # Waited without the store lock, so learning is never held up by disk.
        return corrections.flush(timeout)

    def close(self, timeout: float = CORRECTIONS_FLUSH_TIMEOUT_S) -> bool:
        """Flush with a bounded wait and fence the writer; True when everything was saved."""

        with self._lock:
            self._corrections.request_save()
            corrections = self._corrections
            self._closed = True
        return corrections.close(timeout)

    # -- internals ---------------------------------------------------------

    def _shipped_categories(self, store: AuthoredStoreName) -> tuple[Category, ...]:
        return () if store == "vocabulary" else self._shipped_layout.categories

    def _placed(
        self, store: AuthoredStoreName, entry_id: str, category: str | None
    ) -> CategoryLayout:
        layout = self._layouts[store]
        return with_moved_entry(
            layout,
            entry_id,
            layout.category_of(entry_id) if category is None else category,
            self._shipped_categories(store),
        )

    def _edit_layout(
        self,
        store: AuthoredStoreName,
        change: Callable[[CategoryLayout], CategoryLayout],
    ) -> LexiconSnapshot:
        """Persist a category-only edit through the store's ordinary write path."""

        with self._lock:
            layout = change(self._layouts[store])
            if store == "vocabulary":
                return self._write_vocabulary(self._snapshot.vocabulary, layout=layout)
            return self._write_replacements(self._snapshot.replacements, layout=layout)

    def _learning_outcome(
        self,
        disposition: LearningDisposition,
        **fields: object,
    ) -> LearningOutcome:
        return LearningOutcome(
            disposition,
            revision=self._corrections.revision,
            generation=self._snapshot.generation.value,
            **fields,  # type: ignore[arg-type]
        )

    def _require_writable_corrections(self) -> None:
        if not self._corrections.writable:
            raise RuntimeError(
                f"learned corrections are {self._corrections.status}; "
                "repair the file and reload, or reset it"
            )

    def _edit_correction(
        self,
        key: str,
        change: Callable[[LearnedCorrection], LearnedCorrection],
    ) -> LexiconSnapshot:
        with self._lock:
            self._require_writable_corrections()
            entry = self._corrections.entries.get(key)
            if entry is None:
                raise KeyError(f"unknown learned correction: {key!r}")
            # Validation (boost bounds, types) happens in the entry itself.
            updated = change(entry)
            entries = dict(self._corrections.entries)
            entries[key] = updated
            self._corrections.replace_entries(entries)
            return self._publish(self._rebuild(invalidating=True), "edited", self._details())

    def _write_vocabulary(
        self,
        entries: Sequence[VocabularyEntry],
        *,
        reason: LexiconChangeReason = "edited",
        removed_ids: frozenset[str] = frozenset(),
        layout: CategoryLayout | None = None,
        check: AuthoringCheck | None = None,
    ) -> LexiconSnapshot:
        if check is not None:
            check(self.authoring())
        # An unchanged tuple is kept, so a category-only edit reuses its digest.
        ordered = (
            self._snapshot.vocabulary
            if entries is self._snapshot.vocabulary
            else tuple(sorted(entries, key=lambda value: value.id))
        )
        validate_vocabulary_entries(ordered)
        placed = self._layouts["vocabulary"] if layout is None else layout
        load_errors = tuple(
            value
            for value in self._snapshot.load_errors
            if value.store != "vocabulary"
        )
        self._commit(
            "vocabulary",
            self.vocabulary_path,
            vocabulary_to_data(locale=self._locale, entries=ordered, layout=placed),
        )
        self._layouts["vocabulary"] = placed
        cascaded = self._sync_linked(ordered, removed_ids)
        return self._publish(
            self._rebuild(
                invalidating=reason in INVALIDATING_CHANGE_REASONS,
                vocabulary=ordered,
                load_errors=load_errors,
            ),
            reason,
            self._details(cascaded=cascaded),
        )

    def _sync_linked(
        self,
        vocabulary: tuple[VocabularyEntry, ...],
        removed_ids: frozenset[str],
    ) -> tuple[str, ...]:
        """Cascade explicit deletions and refresh display caches after a vocabulary write.

        Only an explicit deletion removes linked history: a vocabulary file
        rewritten after failing to load is never proof that an id is gone.
        """

        if not self._corrections.writable:
            return ()
        written = {entry.id: entry.written for entry in vocabulary}
        entries = dict(self._corrections.entries)
        cascaded: list[str] = []
        renamed = False
        for key, entry in self._corrections.entries.items():
            if entry.kind != "vocabulary" or entry.vocabulary_id is None:
                continue
            if entry.vocabulary_id in removed_ids:
                del entries[key]
                cascaded.append(key)
                continue
            current = written.get(entry.vocabulary_id)
            if current is not None and current != entry.replacement:
                # A rename keeps the key and history; only the display cache moves.
                entries[key] = replace(entry, replacement=current)
                renamed = True
        if cascaded or renamed:
            self._corrections.replace_entries(entries)
        return tuple(sorted(cascaded))

    def _write_replacements(
        self,
        entries: Sequence[UserReplacementEntry],
        *,
        changes: BuiltinReplacementChanges | None = None,
        stale: BuiltinReplacementChanges | None = None,
        layout: CategoryLayout | None = None,
        check: AuthoringCheck | None = None,
    ) -> LexiconSnapshot:
        if check is not None:
            check(self.authoring())
        ordered = (
            self._snapshot.replacements
            if entries is self._snapshot.replacements
            else tuple(sorted(entries, key=lambda value: value.id))
        )
        validate_user_replacement_entries(ordered)
        selected = self._snapshot.builtin_changes if changes is None else changes
        self._require_usable_builtins(ordered, selected)
        kept = self._stale_builtins if stale is None else stale
        placed = self._layouts["replacements"] if layout is None else layout
        load_errors = tuple(
            value
            for value in self._snapshot.load_errors
            if value.store != "replacements"
        )
        self._commit(
            "replacements",
            self.replacements_path,
            user_replacements_to_data(
                locale=self._locale, entries=ordered, layout=placed,
                builtin_changes=selected, stale_changes=kept,
            ),
        )
        self._layouts["replacements"] = placed
        self._stale_builtins = kept
        return self._publish(
            self._rebuild(
                invalidating=True,
                replacements=ordered,
                builtin_changes=selected,
                load_errors=load_errors,
            ),
            "edited",
            self._details(),
        )

    def _require_usable_builtins(
        self,
        entries: tuple[UserReplacementEntry, ...],
        changes: BuiltinReplacementChanges,
    ) -> None:
        """Refuse changes whose combined catalog could not be matched against.

        An override may claim a form another built-in entry owns, which only the
        whole catalog can show.
        """

        if changes.is_empty:
            return
        shipped = self._shipped_replacements
        if shipped is None:
            raise ValueError("this store has no built-in replacements to change")
        effective_replacement_catalog(shipped, entries, changes)

    def _commit(
        self,
        store: AuthoredStoreName,
        path: Path,
        data: dict[str, object],
    ) -> None:
        if store in self._unusable:
            raise StoreUnusableError(path)
        if disk_revision(path) != self._disk[store]:
            # The other authoring surface (the CLI, a hand edit) wrote this file
            # after it was read; writing now would undo that edit silently.
            raise StoreChangedOnDiskError(path)
        write_json_document(path, data)
        self._disk[store] = disk_revision(path)

    def _rebuild(
        self,
        *,
        invalidating: bool,
        vocabulary: tuple[VocabularyEntry, ...] | None = None,
        replacements: tuple[UserReplacementEntry, ...] | None = None,
        builtin_changes: BuiltinReplacementChanges | None = None,
        load_errors: tuple[LexiconLoadError, ...] | None = None,
    ) -> LexiconSnapshot:
        current = self._snapshot
        return self._snapshot_for(
            vocabulary=current.vocabulary if vocabulary is None else vocabulary,
            replacements=current.replacements if replacements is None else replacements,
            builtin_changes=(
                current.builtin_changes if builtin_changes is None else builtin_changes
            ),
            load_errors=current.load_errors if load_errors is None else load_errors,
            invalidating=invalidating,
            previous=current,
        )

    def _snapshot_for(
        self,
        *,
        vocabulary: tuple[VocabularyEntry, ...],
        replacements: tuple[UserReplacementEntry, ...],
        builtin_changes: BuiltinReplacementChanges,
        load_errors: tuple[LexiconLoadError, ...],
        invalidating: bool,
        previous: LexiconSnapshot | None = None,
    ) -> LexiconSnapshot:
        if invalidating:
            self._validity_revision += 1
        # Unchanged authored stores reuse their digests; learned entries reuse
        # their cached per-entry digests and projections.
        vocabulary_digest = (
            previous.generation.vocabulary_digest
            if previous is not None and previous.vocabulary is vocabulary
            else vocabulary_semantic_digest(
                schema_version=LEXICON_SCHEMA_VERSION,
                locale=self._locale,
                entries=vocabulary,
            )
        )
        replacements_digest = (
            previous.generation.replacements_digest
            if previous is not None
            and previous.replacements is replacements
            and previous.builtin_changes is builtin_changes
            else user_replacement_semantic_digest(
                schema_version=LEXICON_SCHEMA_VERSION,
                locale=self._locale,
                entries=replacements,
                builtin_changes=builtin_changes,
            )
        )
        visible = self._visible_corrections(vocabulary, load_errors)
        return LexiconSnapshot(
            locale=self._locale,
            generation=LexiconGeneration(
                vocabulary_digest=vocabulary_digest,
                replacements_digest=replacements_digest,
                corrections_digest=corrections_semantic_digest(
                    schema_version=LEXICON_SCHEMA_VERSION,
                    locale=self._locale,
                    basis=self._basis,
                    entries=visible,
                ),
            ),
            vocabulary=vocabulary,
            replacements=replacements,
            load_errors=load_errors,
            learned=tuple(entry.projection for entry in visible),
            validity_revision=self._validity_revision,
            builtin_changes=builtin_changes,
        )

    def _visible_corrections(
        self,
        vocabulary: tuple[VocabularyEntry, ...],
        load_errors: tuple[LexiconLoadError, ...],
    ) -> tuple[LearnedCorrection, ...]:
        """The learned entries matching may read: linked ones only while their link resolves."""

        # An unusable vocabulary file withholds every linked entry rather than
        # treating its empty fallback as proof of deletion.
        vocabulary_usable = not any(value.store == "vocabulary" for value in load_errors)
        known = {entry.id for entry in vocabulary} if vocabulary_usable else set()
        return tuple(
            entry
            for entry in sorted(self._corrections.entries.values(), key=lambda value: value.key)
            if entry.kind != "vocabulary" or entry.vocabulary_id in known
        )

    def _details(
        self,
        *,
        reset_fields: tuple[str, ...] = (),
        withheld_orphans: tuple[str, ...] = (),
        cascaded: tuple[str, ...] = (),
        refreshed_entries: int = 0,
        detail: str = "",
    ) -> LexiconChangeDetails:
        status = self._corrections.persistence_status()
        return LexiconChangeDetails(
            corrections_status=status.status,
            corrections_entries=status.entries,
            reset_fields=reset_fields,
            withheld_orphans=withheld_orphans,
            cascaded=cascaded,
            refreshed_entries=refreshed_entries,
            over_capacity=status.over_capacity,
            detail=detail,
            stale_builtins=self._stale_builtins.ids,
        )

    def _withheld(self, snapshot: LexiconSnapshot) -> int:
        linked = sum(
            1 for entry in self._corrections.entries.values() if entry.kind == "vocabulary"
        )
        return linked - sum(1 for entry in snapshot.learned if entry.kind == "vocabulary")

    def _publish(
        self,
        snapshot: LexiconSnapshot,
        reason: LexiconChangeReason,
        details: LexiconChangeDetails,
    ) -> LexiconSnapshot:
        self._snapshot = snapshot
        self._publication_revision += 1
        self._last_change = replace(details, withheld_linked=self._withheld(snapshot))
        callback = self._callback
        if callback is not None:
            callback(snapshot, reason)
        for listener in tuple(self._listeners):
            listener(self._publication_revision)
        return snapshot

    def _read_snapshot(self) -> tuple[LexiconSnapshot, LexiconChangeDetails]:
        self._unusable.clear()
        no_vocabulary: tuple[VocabularyEntry, ...] = ()
        vocabulary, vocabulary_error = self._read_store(
            "vocabulary",
            self.vocabulary_path,
            vocabulary_from_data,
            no_vocabulary,
        )
        document, replacements_error = self._read_store(
            "replacements",
            self.replacements_path,
            self._parse_replacements,
            UserReplacementDocument(self._locale),
        )
        self._stale_builtins = document.stale_changes
        report = self._corrections.load()
        orphans: tuple[str, ...] = ()
        if vocabulary_error is None:
            # Withheld from matching, never deleted: a missing word is not proof
            # that the user deleted it. The file may have been lost, replaced, or
            # started over, and the history cannot be rebuilt once it is gone.
            known = {entry.id for entry in vocabulary}
            orphans = tuple(
                f"{entry.key}:{entry.vocabulary_id}"
                for entry in self.corrections()
                if entry.kind == "vocabulary" and entry.vocabulary_id not in known
            )
        load_errors = tuple(
            value
            for value in (vocabulary_error, replacements_error, report.error)
            if value is not None
        )
        snapshot = self._snapshot_for(
            vocabulary=vocabulary,
            replacements=document.entries,
            builtin_changes=document.builtin_changes,
            load_errors=load_errors,
            invalidating=True,
        )
        details = replace(
            self._details(
                reset_fields=report.reset_fields,
                withheld_orphans=orphans,
                detail=report.detail,
            ),
            withheld_linked=self._withheld(snapshot),
        )
        return snapshot, details

    def _parse_replacements(
        self, raw: object
    ) -> tuple[str, UserReplacementDocument, CategoryLayout]:
        document = user_replacements_from_data(raw, self._shipped_layout)
        try:
            self._require_usable_builtins(document.entries, document.builtin_changes)
        except ValueError as exc:
            raise StoreConflictError(str(exc)) from exc
        return document.locale, document, document.layout

    def _read_store(
        self,
        store: AuthoredStoreName,
        path: Path,
        parse: Callable[[object], tuple[str, _Contents, CategoryLayout]],
        empty: _Contents,
    ) -> tuple[_Contents, LexiconLoadError | None]:
        """Load one file; an unusable one yields an empty store and an error."""

        self._layouts[store] = EMPTY_LAYOUT
        self._disk[store] = None
        if not path.is_file():
            return empty, None
        try:
            self._disk[store] = disk_revision(path)
        except OSError:
            # Reported by the read below, which fails for the same reason.
            pass
        try:
            locale, contents, layout = parse(read_json_document(path))
            if locale.casefold() != self._locale.casefold():
                raise StoreLocaleError(
                    f"store locale {locale!r} differs from the session locale "
                    f"{self._locale!r}"
                )
        except (OSError, TypeError, ValueError) as exc:
            self._unusable.add(store)
            cause = failure_cause(exc)
            return empty, LexiconLoadError(
                store,
                str(path),
                "unreadable" if cause == "unreadable" else "invalid",
                f"{type(exc).__name__}: {exc}",
                cause,
            )
        self._layouts[store] = layout
        return contents, None


__all__ = [
    "AuthoringCheck",
    "LearningOutcome",
    "LexiconChangeCallback",
    "LexiconChangeDetails",
    "LexiconStore",
    "PublicationListener",
]
