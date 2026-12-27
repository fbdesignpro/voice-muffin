# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Validated authoring operations over the stores that own the user's files.

Both the Vocabulary Manager and the developer tools go through this service, so
an edit made in either place meets the same validation, merge, and conflict
rules. Every method may block on disk or on the pronunciation provider: GUI
callers run it on a worker thread. The stores stay the only writers.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, TypeVar

from voice_muffin.authoring.applications import ApplicationAuthoringService
from voice_muffin.authoring.commands import CommandAuthoringService
from voice_muffin.authoring.preview import (
    MatchPreview,
    RenderPreview,
    preview_match,
    preview_render,
    snapshot_with_builtin,
    snapshot_with_replacement,
)
from voice_muffin.authoring.records import (
    PunctuationDeclaration,
    ReplacementRecord,
    VocabularyRecord,
    builtin_replacement_record,
    merge_punctuation,
    merge_replacement,
    merge_vocabulary,
    replacement_record,
    vocabulary_record,
)
from voice_muffin.core.categories import GENERAL_CATEGORY_ID, generate_stable_id
from voice_muffin.core.config import AppConfig
from voice_muffin.core.json_store import AuthoringConflictError
from voice_muffin.lexicon.corrections_store import PersistenceStatus
from voice_muffin.lexicon.learning import LearnedCorrection
from voice_muffin.lexicon.model import (
    AuthoredStoreName,
    LexiconAuthoring,
    LexiconStoreName,
    Pronunciation,
    UserReplacementEntry,
    VocabularyEntry,
)
from voice_muffin.lexicon.pronunciations import (
    ensure_automatic_pronunciation,
    refresh_vocabulary_pronunciations,
)
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.phonetics.pronunciation import PronunciationService
from voice_muffin.transcription.punctuation import SpokenPunctuationCatalog
from voice_muffin.transcription.punctuation_store import (
    PunctuationAuthoring,
    PunctuationRecord,
    PunctuationStore,
)

# A learned edit is saved asynchronously; a user-initiated one waits this long
# to report the real outcome instead of announcing success early.
LEARNED_FLUSH_SECONDS = 5.0
# Learning may publish between reading and writing; each retry merges again.
_MAX_ATTEMPTS = 5

_T = TypeVar("_T")


class _Superseded(Exception):
    """The store published between the merge and the write; merge again."""


@dataclass(frozen=True)
class SavedVocabulary:
    record: VocabularyRecord
    # Why phones could not be generated; the spelling itself is saved.
    pronunciation_failure: str = ""


@dataclass(frozen=True)
class PromotionResult:
    """The two persistence operations of one promotion, reported separately."""

    record: ReplacementRecord
    key: str
    disabled: bool
    error: str = ""


@dataclass(frozen=True)
class LearnedSaveResult:
    persisted: bool
    status: PersistenceStatus


class AuthoringService:
    """Authoring operations for one configuration and the stores it selects."""

    def __init__(
        self,
        config: AppConfig,
        store: LexiconStore,
        punctuation: PunctuationStore,
        *,
        service_factory: Callable[[AppConfig], PronunciationService] | None = None,
        applications: ApplicationAuthoringService | None = None,
        commands: CommandAuthoringService | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.punctuation = punctuation
        # Sibling services: one host, worker and handoff serve every manager.
        self.applications = applications
        self.commands = commands
        self._service_factory = service_factory or (
            lambda selected: PronunciationService(selected.phonetics)
        )
        self._own_service: PronunciationService | None = None

    def applications_service(self) -> ApplicationAuthoringService:
        if self.applications is None:
            raise RuntimeError("application settings are not available here")
        return self.applications

    def commands_service(self) -> CommandAuthoringService:
        if self.commands is None:
            raise RuntimeError("commands are not available here")
        return self.commands

    def pronunciation_service(self) -> PronunciationService:
        """The running session's service and cache, or this one's own while stopped."""

        attached = self.store.pronunciation_service
        if attached is not None:
            return attached
        if self._own_service is None:
            self._own_service = self._service_factory(self.config)
        return self._own_service

    # -- custom vocabulary ---------------------------------------------------

    def new_vocabulary_id(self, written: str) -> str:
        taken = {value.id for value in self.store.snapshot().vocabulary}
        # History withheld for a missing word returns to that word when it is
        # added again, and must never attach to a different one.
        taken.update(
            value.vocabulary_id
            for value in self.store.corrections()
            if value.vocabulary_id is not None and value.replacement != written
        )
        return generate_stable_id(written, taken, prefix="v_")

    def save_vocabulary(
        self, draft: VocabularyRecord, base: VocabularyRecord | None
    ) -> SavedVocabulary:
        """Merge, pronounce, and save one entry; `base` is what the draft started from."""

        service = self.pronunciation_service()

        def attempt(authoring: LexiconAuthoring) -> SavedVocabulary:
            merged = merge_vocabulary(
                base,
                draft,
                vocabulary_record(authoring, draft.id),
                provider_identity=service.provider.identity,
            )
            # Outside the store lock: the first provider call loads a native
            # backend. A failure leaves the spelling saved without phones.
            refreshed = refresh_vocabulary_pronunciations(
                (ensure_automatic_pronunciation(merged.entry),), service
            )
            entry = refreshed.entries[0]
            self.store.save_vocabulary_entry(
                entry, category=merged.category, check=_unchanged(authoring)
            )
            return SavedVocabulary(
                VocabularyRecord(entry, merged.category), refreshed.failure or ""
            )

        return self._optimistic(attempt)

    def delete_vocabulary(self, base: VocabularyRecord) -> tuple[str, ...]:
        """Delete one entry; returns the learned corrections deleted with it."""

        def attempt(authoring: LexiconAuthoring) -> tuple[str, ...]:
            current = vocabulary_record(authoring, base.id)
            if current is None:
                raise KeyError(f"unknown vocabulary entry: {base.id!r}")
            if current.fields() != base.fields():
                raise AuthoringConflictError(
                    f"vocabulary entry {base.id!r} changed elsewhere; review it before deleting"
                )
            self.store.remove_vocabulary_entry(base.id, check=_unchanged(authoring))
            cascaded = self.store.last_change.cascaded
            self.store.flush(LEARNED_FLUSH_SECONDS)
            return cascaded

        return self._optimistic(attempt)

    def linked_corrections(self, vocabulary_id: str) -> tuple[LearnedCorrection, ...]:
        """The learned history that deleting this entry would also delete."""

        return tuple(
            value for value in self.store.corrections() if value.vocabulary_id == vocabulary_id
        )

    def pronounce_row(self, row: Pronunciation) -> tuple[Pronunciation, str]:
        """Preview one spelling's phones, even in a still-incomplete entry draft."""

        if not row.is_spelling_backed:
            raise ValueError("Manual phones are authored; they are never regenerated.")
        service = self.pronunciation_service()
        try:
            (phones,) = service.pronounce((row.spelling,))
        except RuntimeError as exc:
            return row, str(exc)
        if not phones:
            return row, f"No phones were generated for {row.spelling!r}."
        # The provider can refine its identity on its first call, as on save.
        return replace(row, phones=phones, identity=service.provider.identity), ""

    # -- hard replacements -----------------------------------------------------

    def new_replacement_id(self, written: str) -> str:
        taken = {value.id for value in self.store.snapshot().replacements}
        return generate_stable_id(written, taken, prefix="ur_")

    def save_replacement(
        self, draft: ReplacementRecord, base: ReplacementRecord | None
    ) -> ReplacementRecord:
        def attempt(authoring: LexiconAuthoring) -> ReplacementRecord:
            merged = merge_replacement(base, draft, replacement_record(authoring, draft.id))
            # The total form bound spans both layers, so the combined catalog
            # is built before anything is written.
            preview = snapshot_with_replacement(authoring.snapshot, merged.entry)
            preview.effective_replacements(self.config.replacement_catalog)
            self.store.save_user_replacement(
                merged.entry, category=merged.category, check=_unchanged(authoring)
            )
            return merged

        return self._optimistic(attempt)

    def delete_replacement(self, base: ReplacementRecord) -> None:
        def attempt(authoring: LexiconAuthoring) -> None:
            current = replacement_record(authoring, base.id)
            if current is None:
                raise KeyError(f"unknown user replacement: {base.id!r}")
            if current.fields() != base.fields():
                raise AuthoringConflictError(
                    f"literal replacement {base.id!r} changed elsewhere; "
                    "review it before deleting"
                )
            self.store.remove_user_replacement(base.id, check=_unchanged(authoring))

        self._optimistic(attempt)

    def save_builtin_replacement(
        self, draft: ReplacementRecord, base: ReplacementRecord
    ) -> ReplacementRecord:
        """Save a built-in literal's edit as the user's override of it."""

        def attempt(authoring: LexiconAuthoring) -> ReplacementRecord:
            current = builtin_replacement_record(
                authoring, self.config.replacement_catalog, draft.id
            )
            merged = merge_replacement(base, draft, None if current is None else current.current)
            self.store.save_builtin_replacement(
                merged.entry, category=merged.category, check=_unchanged(authoring)
            )
            return merged

        return self._optimistic(attempt)

    # -- punctuation ------------------------------------------------------------

    def save_punctuation(
        self, draft: PunctuationDeclaration, base: PunctuationDeclaration | None
    ) -> PunctuationAuthoring:
        """Save a user entry, or an override when the id names a base entry.

        `base` is the declaration the editor opened, or None for a new entry.
        For a base entry without an override that is the base entry itself.
        """

        authoring = self.punctuation.authoring()
        current = authoring.record(draft.id)
        merged = merge_punctuation(
            base,
            draft,
            None if current is None else _declaration(current),
        )
        return self.punctuation.save(
            merged.entry,
            category=merged.category,
            check=_punctuation_unchanged(authoring),
        )

    def delete_punctuation(self, base: PunctuationDeclaration) -> PunctuationAuthoring:
        return self.punctuation.remove(base.id)

    def move_punctuation(self, entry_id: str, category: str) -> PunctuationAuthoring:
        """Move any entry; a built-in one is customized by being moved."""

        authoring = self.punctuation.authoring()
        record = authoring.record(entry_id)
        if record is None:
            raise KeyError(f"unknown punctuation entry: {entry_id!r}")
        return self.punctuation.save(
            record.entry, category=category, check=_punctuation_unchanged(authoring)
        )

    def new_punctuation_id(self, spoken: str) -> str:
        authoring = self.punctuation.authoring()
        taken = {value.id for value in authoring.records}
        return generate_stable_id(spoken, taken | set(authoring.user.stale_ids))

    # -- learned corrections -----------------------------------------------------

    def set_correction_controls(
        self,
        key: str,
        *,
        boost: float | None = None,
        disabled: bool | None = None,
    ) -> LearnedSaveResult:
        """Change only the controls the user edited; counts stay whatever they are now."""

        if boost is not None:
            self.store.set_correction_boost(key, boost)
        if disabled is not None:
            self.store.set_correction_disabled(key, disabled)
        return self._flush_learned()

    def delete_correction(self, key: str) -> LearnedSaveResult:
        """Reset one correction's history; it can be learned again."""

        self.store.delete_correction(key)
        return self._flush_learned()

    def _flush_learned(self) -> LearnedSaveResult:
        persisted = self.store.flush(LEARNED_FLUSH_SECONDS)
        return LearnedSaveResult(persisted, self.store.corrections_status())

    def promotion_draft(self, key: str) -> ReplacementRecord:
        """Prefill a user replacement from a correction, for the user to review."""

        entry = self.store.correction(key)
        authoring = self.store.authoring()
        linked = (
            None
            if entry.vocabulary_id is None
            else authoring.snapshot.vocabulary_entry(entry.vocabulary_id)
        )
        category = GENERAL_CATEGORY_ID
        if linked is not None:
            derived = authoring.vocabulary_layout.category_of(linked.id)
            # The two catalogs have separate category namespaces; only an id
            # that exists in both carries over.
            if any(value.id == derived for value in authoring.categories("replacements")):
                category = derived
        written = entry.replacement if linked is None else linked.written
        return ReplacementRecord(
            UserReplacementEntry(
                id=self.new_replacement_id(written),
                forms=(entry.heard,),
                written=written,
                capitalization="normal" if linked is None else linked.capitalization,
                join_left="policy" if linked is None else linked.join_left,
                join_right="policy" if linked is None else linked.join_right,
            ),
            category,
        )

    def promote_correction(self, key: str, draft: ReplacementRecord) -> PromotionResult:
        """Save the authored replacement, then disable the learned source.

        In that order: if the save fails the correction is untouched. The two
        files cannot be written as one, so a failed disable is reported as the
        partial success it is, and `disable_promoted` retries only that half.
        """

        self.store.correction(key)
        saved = self.save_replacement(draft, None)
        return self.disable_promoted(key, saved)

    def disable_promoted(self, key: str, record: ReplacementRecord) -> PromotionResult:
        try:
            result = self.set_correction_controls(key, disabled=True)
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            return PromotionResult(record, key, False, f"{type(exc).__name__}: {exc}")
        if not result.persisted:
            return PromotionResult(
                record, key, False, result.status.last_error or "the save did not finish in time"
            )
        return PromotionResult(record, key, True)

    def sounds_like_draft(
        self, key: str, vocabulary_id: str | None = None
    ) -> tuple[VocabularyRecord, VocabularyRecord]:
        """The entry as it is, and a draft of it with the heard spelling added."""

        entry = self.store.correction(key)
        target = entry.vocabulary_id if vocabulary_id is None else vocabulary_id
        if target is None:
            raise ValueError(f"learned correction {key!r} has no linked entry; choose one")
        base = vocabulary_record(self.store.authoring(), target)
        if base is None:
            raise KeyError(f"unknown vocabulary entry: {target!r}")
        return base, VocabularyRecord(
            replace(
                base.entry,
                pronunciations=(
                    *base.entry.pronunciations,
                    Pronunciation("sounds_like", entry.heard),
                ),
            ),
            base.category,
        )

    def add_sounds_like(self, key: str, vocabulary_id: str | None = None) -> SavedVocabulary:
        """Add the heard spelling to an entry; the correction itself is left alone."""

        base, draft = self.sounds_like_draft(key, vocabulary_id)
        return self.save_vocabulary(draft, base)

    # -- files that did not load, and changes nothing uses --------------------------

    def start_over(self, store: LexiconStoreName | Literal["punctuation"]) -> Path | None:
        """Set a file that failed to load aside and begin empty; returns its backup."""

        if store == "punctuation":
            return self.punctuation.start_over()
        backup = self.store.start_over(store)
        if store == "corrections" and not self.store.flush(LEARNED_FLUSH_SECONDS):
            status = self.store.corrections_status()
            raise OSError(status.last_error or f"{status.path} is not saved yet")
        return backup

    def save_learned(self) -> None:
        """Try again to write learned corrections whose save failed."""

        result = self._flush_learned()
        if not result.persisted:
            raise OSError(result.status.last_error or f"{result.status.path} is not saved yet")

    def refresh_phones(self) -> str:
        """Generate the vocabulary's missing phones; returns why it could not, if it could not."""

        service = self.pronunciation_service()
        if service.failure is not None:
            # A service never recovers from a failure, so a retry needs another.
            service = self._own_service = self._service_factory(self.config)
        return self.store.refresh_pronunciations(service).failure or ""

    def remove_stale(
        self, store: Literal["replacements", "punctuation"], entry_id: str
    ) -> None:
        if store == "punctuation":
            self.punctuation.remove_stale(entry_id)
        else:
            self.store.remove_stale_builtin(entry_id)

    # -- previews -----------------------------------------------------------------

    def preview_match(self, text: str, draft: VocabularyEntry | None = None) -> MatchPreview:
        return preview_match(
            text, self.store.snapshot(), self.config, self.pronunciation_service(), draft=draft
        )

    def preview_replacement(
        self, text: str, draft: UserReplacementEntry | None = None, *, builtin: bool = False
    ) -> RenderPreview:
        snapshot = self.store.snapshot()
        if draft is not None:
            place = snapshot_with_builtin if builtin else snapshot_with_replacement
            snapshot = place(snapshot, draft)
        # Hard replacements only: the phonetic pass has its own test.
        return preview_render(
            text, self.config, snapshot=snapshot, punctuation=self._saved_punctuation()
        )

    def preview_punctuation(
        self, text: str, draft: PunctuationDeclaration | None = None
    ) -> RenderPreview:
        """Render with the saved punctuation, or with one validated draft in place."""

        authoring = self.punctuation.authoring()
        catalog = self._saved_punctuation()
        if draft is not None:
            user = authoring.user
            is_override = any(value.id == draft.id for value in authoring.base.entries)
            current = user.overrides if is_override else user.entries
            updated = (*(value for value in current if value.id != draft.id), draft.entry)
            catalog = self.punctuation.preview(
                replace(user, overrides=updated)
                if is_override
                else replace(user, entries=updated)
            )
        return preview_render(
            text, self.config, snapshot=self.store.snapshot(), punctuation=catalog
        )

    def _saved_punctuation(self) -> SpokenPunctuationCatalog:
        # What the user has saved, whether or not the runtime has applied it.
        return (
            self.punctuation.authoring().effective or self.config.spoken_punctuation_catalog
        )

    # -- categories -----------------------------------------------------------------

    def new_category_id(self, store: AuthoredStoreName, label: str) -> str:
        taken = {value.id for value in self.store.authoring().categories(store)}
        return generate_stable_id(label, taken)

    def new_punctuation_category_id(self, label: str) -> str:
        taken = {value.id for value in self.punctuation.authoring().categories}
        return generate_stable_id(label, taken)

    # -- internals ------------------------------------------------------------------

    def _optimistic(self, attempt: Callable[[LexiconAuthoring], _T]) -> _T:
        """Retry the merge while automatic publications keep superseding it."""

        for _ in range(_MAX_ATTEMPTS):
            try:
                return attempt(self.store.authoring())
            except _Superseded:
                continue
        raise AuthoringConflictError("the lexicon kept changing while saving; try again")


def _unchanged(authoring: LexiconAuthoring) -> Callable[[LexiconAuthoring], None]:
    """Refuse a write unless the store is still the one the merge was made from.

    The publication revision is compared, not the matching digest: a category
    move by another surface leaves every digest as it was.
    """

    def check(current: LexiconAuthoring) -> None:
        if current.publication_revision != authoring.publication_revision:
            raise _Superseded

    return check


def _punctuation_unchanged(
    authoring: PunctuationAuthoring,
) -> Callable[[PunctuationAuthoring], None]:
    def check(current: PunctuationAuthoring) -> None:
        if current.revision != authoring.revision:
            raise AuthoringConflictError("the punctuation store changed; try again")

    return check


def _declaration(record: PunctuationRecord) -> PunctuationDeclaration:
    return PunctuationDeclaration(record.entry, record.category)


def punctuation_declaration(record: PunctuationRecord) -> PunctuationDeclaration:
    """The editable declaration behind one listed record."""

    return _declaration(record)


__all__ = [
    "LEARNED_FLUSH_SECONDS",
    "AuthoringService",
    "LearnedSaveResult",
    "PromotionResult",
    "SavedVocabulary",
    "punctuation_declaration",
]
