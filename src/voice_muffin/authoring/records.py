# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Authored records with their category, and the merge that saves them safely.

A draft is edited while the store it came from keeps changing: learning counts
events, a provider refresh rewrites phone caches, and another surface may edit
the same record. Saving therefore merges field by field. A field the user left
alone takes the current value, a field only the user changed takes the draft's,
and a field both changed is a conflict shown to the user, never a silent
overwrite.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, cast

from voice_muffin.core.categories import GENERAL_CATEGORY_ID, CategoryLayout
from voice_muffin.core.json_store import AuthoringConflictError
from voice_muffin.lexicon.learning import LearnedCorrection
from voice_muffin.lexicon.model import (
    LexiconAuthoring,
    Pronunciation,
    UserReplacementEntry,
    VocabularyEntry,
)
from voice_muffin.transcription.punctuation import SpokenPunctuationEntry
from voice_muffin.transcription.replacements import ReplacementCatalog


class FieldConflictError(AuthoringConflictError):
    """The same authored fields changed here and elsewhere since the draft was opened."""

    def __init__(self, what: str, fields: tuple[str, ...]) -> None:
        self.fields = fields
        super().__init__(
            f"{what} changed elsewhere since you opened it: {', '.join(fields)}. "
            "Reload it, or save again after reviewing the current values"
        )


class RecordRemovedError(AuthoringConflictError):
    """The record a draft was based on no longer exists."""

    def __init__(self, what: str) -> None:
        super().__init__(f"{what} was removed elsewhere since you opened it")


class RecordExistsError(AuthoringConflictError):
    """A new record's id is already taken."""

    def __init__(self, what: str) -> None:
        super().__init__(f"{what} already exists")


@dataclass(frozen=True)
class VocabularyRecord:
    entry: VocabularyEntry
    category: str = GENERAL_CATEGORY_ID

    @property
    def id(self) -> str:
        return self.entry.id

    def fields(self) -> dict[str, object]:
        entry = self.entry
        return {
            "category": self.category,
            "written": entry.written,
            "capitalization": entry.capitalization,
            "join_left": entry.join_left,
            "join_right": entry.join_right,
            "boost": entry.boost,
            "auto_replace": entry.auto_replace,
            # Cached phones are evidence a refresh rewrites, not an authored
            # field; only manual phones are authored.
            "pronunciations": tuple(
                pronunciation_key(value)
                for value in entry.pronunciations
                # `auto` is derived from `written`, so it can never conflict.
                if value.source != "auto"
            ),
        }


@dataclass(frozen=True)
class ReplacementRecord:
    entry: UserReplacementEntry
    category: str = GENERAL_CATEGORY_ID

    @property
    def id(self) -> str:
        return self.entry.id

    def fields(self) -> dict[str, object]:
        entry = self.entry
        return {
            "category": self.category,
            "forms": entry.forms,
            "written": entry.written,
            "capitalization": entry.capitalization,
            "join_left": entry.join_left,
            "join_right": entry.join_right,
        }


@dataclass(frozen=True)
class PunctuationDeclaration:
    entry: SpokenPunctuationEntry
    category: str = GENERAL_CATEGORY_ID

    @property
    def id(self) -> str:
        return self.entry.id

    def fields(self) -> dict[str, object]:
        entry = self.entry
        return {
            "category": self.category,
            "spoken": entry.spoken_patterns,
            "output": entry.output,
            "join_left": entry.join_left,
            "join_right": entry.join_right,
        }


def pronunciation_key(value: Pronunciation) -> tuple[str, str, tuple[str, ...]]:
    """What the user authored about one pronunciation, without its phone cache."""

    return (
        value.source,
        value.spelling,
        value.phones if value.source == "manual_phones" else (),
    )


def vocabulary_record(authoring: LexiconAuthoring, entry_id: str) -> VocabularyRecord | None:
    entry = authoring.snapshot.vocabulary_entry(entry_id)
    if entry is None:
        return None
    return VocabularyRecord(entry, authoring.vocabulary_layout.category_of(entry_id))


def replacement_record(authoring: LexiconAuthoring, entry_id: str) -> ReplacementRecord | None:
    entry = authoring.replacement(entry_id)
    if entry is None:
        return None
    return ReplacementRecord(entry, authoring.replacement_layout.category_of(entry_id))


@dataclass(frozen=True)
class BuiltinReplacementRecord:
    """One built-in literal as it is now, and what the user changed about it."""

    # The default it ships with, and what it matches with now (or once enabled).
    default: ReplacementRecord
    current: ReplacementRecord
    disabled: bool = False

    @property
    def id(self) -> str:
        return self.default.id

    @property
    def customized(self) -> bool:
        return self.current != self.default


def builtin_replacement_records(
    authoring: LexiconAuthoring, catalog: ReplacementCatalog
) -> tuple[BuiltinReplacementRecord, ...]:
    changes = authoring.snapshot.builtin_changes
    return tuple(
        BuiltinReplacementRecord(
            ReplacementRecord(entry, catalog.layout.category_of(entry.id)),
            ReplacementRecord(
                changes.override(entry.id) or entry, authoring.builtin_category(entry.id)
            ),
            entry.id in changes.disabled,
        )
        for entry in catalog.entries
    )


def builtin_replacement_record(
    authoring: LexiconAuthoring, catalog: ReplacementCatalog, entry_id: str
) -> BuiltinReplacementRecord | None:
    records = builtin_replacement_records(authoring, catalog)
    return next((value for value in records if value.id == entry_id), None)


def merge_fields(
    what: str,
    base: Mapping[str, object] | None,
    draft: Mapping[str, object],
    current: Mapping[str, object] | None,
) -> dict[str, Any]:
    """Three-way merge of authored fields; see the module docstring."""

    if base is None:
        if current is not None:
            raise RecordExistsError(what)
        return dict(draft)
    if current is None:
        raise RecordRemovedError(what)
    merged: dict[str, object] = {}
    conflicts: list[str] = []
    for name, value in draft.items():
        before, now = base[name], current[name]
        if value == before:
            merged[name] = now
        elif now == before or now == value:
            merged[name] = value
        else:
            conflicts.append(name)
    if conflicts:
        raise FieldConflictError(what, tuple(conflicts))
    return merged


def merge_vocabulary(
    base: VocabularyRecord | None,
    draft: VocabularyRecord,
    current: VocabularyRecord | None,
    *,
    provider_identity: str = "",
) -> VocabularyRecord:
    """Merge one vocabulary draft, carrying forward the freshest phone caches."""

    merged = merge_fields(
        f"vocabulary entry {draft.id!r}",
        None if base is None else base.fields(),
        draft.fields(),
        None if current is None else current.fields(),
    )
    keys = cast(
        tuple[tuple[str, str, tuple[str, ...]], ...], merged.pop("pronunciations")
    )
    category = cast(str, merged.pop("category"))
    caches: dict[tuple[str, str, tuple[str, ...]], Pronunciation] = {}
    for record in (draft, current):
        for value in () if record is None else record.entry.pronunciations:
            key = pronunciation_key(value)
            known = caches.get(key)
            # A refresh that landed while the draft was open has newer phones.
            if known is None or (
                value.phones
                and (not known.phones or known.identity != provider_identity)
                and (value.identity == provider_identity or not known.phones)
            ):
                caches[key] = value
    auto = caches.get(("auto", merged["written"], ())) or Pronunciation("auto", merged["written"])
    entry = replace(
        draft.entry,
        **merged,
        pronunciations=(auto, *(caches[key] for key in keys)),
    )
    return VocabularyRecord(entry, category)


def merge_replacement(
    base: ReplacementRecord | None,
    draft: ReplacementRecord,
    current: ReplacementRecord | None,
) -> ReplacementRecord:
    merged = merge_fields(
        f"literal replacement {draft.id!r}",
        None if base is None else base.fields(),
        draft.fields(),
        None if current is None else current.fields(),
    )
    category = cast(str, merged.pop("category"))
    return ReplacementRecord(replace(draft.entry, **merged), category)


def merge_punctuation(
    base: PunctuationDeclaration | None,
    draft: PunctuationDeclaration,
    current: PunctuationDeclaration | None,
) -> PunctuationDeclaration:
    merged = merge_fields(
        f"punctuation entry {draft.id!r}",
        None if base is None else base.fields(),
        draft.fields(),
        None if current is None else current.fields(),
    )
    category = cast(str, merged.pop("category"))
    merged["spoken_patterns"] = merged.pop("spoken")
    return PunctuationDeclaration(replace(draft.entry, **merged), category)


# ---------------------------------------------------------------------------
# Learned corrections: derived categories


@dataclass(frozen=True)
class LearnedCategory:
    """Where a learned correction is listed; derived every time, never stored."""

    id: str
    label: str
    # The linked vocabulary category, when there is one.
    vocabulary_category: str | None = None


LEARNED_HOMOPHONES = LearnedCategory("homophones", "Homophones")
LEARNED_VARIANTS = LearnedCategory("spelling_variants", "Spelling variants")
LEARNED_SOUND_ALIKES = LearnedCategory("sound_alikes", "Sound-alikes")
LEARNED_UNAVAILABLE = LearnedCategory(
    "vocabulary:unavailable", "Vocabulary: link unavailable (withheld)"
)


def learned_category(entry: LearnedCorrection, authoring: LexiconAuthoring) -> LearnedCategory:
    """Group a correction by kind, or under its linked vocabulary entry's category.

    Vocabulary groups carry a distinct id and label prefix, so a vocabulary
    category named "Homophones" never merges with the standalone group.
    """

    if entry.kind == "homophone":
        return LEARNED_HOMOPHONES
    if entry.kind == "variant":
        return LEARNED_VARIANTS
    if entry.kind == "sound_alike":
        return LEARNED_SOUND_ALIKES
    linked = entry.vocabulary_id
    if linked is None or authoring.snapshot.vocabulary_entry(linked) is None:
        return LEARNED_UNAVAILABLE
    return vocabulary_learned_category(
        authoring.vocabulary_layout, authoring.vocabulary_layout.category_of(linked)
    )


def vocabulary_learned_category(layout: CategoryLayout, category_id: str) -> LearnedCategory:
    category = layout.category(category_id)
    label = "General" if category is None else category.label
    return LearnedCategory(f"vocabulary:{category_id}", f"Vocabulary: {label}", category_id)


__all__ = [
    "LEARNED_HOMOPHONES",
    "LEARNED_SOUND_ALIKES",
    "LEARNED_UNAVAILABLE",
    "LEARNED_VARIANTS",
    "BuiltinReplacementRecord",
    "FieldConflictError",
    "LearnedCategory",
    "PunctuationDeclaration",
    "RecordExistsError",
    "RecordRemovedError",
    "ReplacementRecord",
    "VocabularyRecord",
    "builtin_replacement_record",
    "builtin_replacement_records",
    "learned_category",
    "merge_fields",
    "merge_punctuation",
    "merge_replacement",
    "merge_vocabulary",
    "pronunciation_key",
    "replacement_record",
    "vocabulary_learned_category",
    "vocabulary_record",
]
