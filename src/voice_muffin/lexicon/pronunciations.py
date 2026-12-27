# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Fill and refresh the phone caches the phonetic matcher reads.

Spelling-backed pronunciations (`auto`, `sounds_like`, `recorded`) keep the
spelling as the truth and the phones as a cache that is regenerated whenever the
provider identity moves. `manual_phones` inverts that: its phones are the truth,
so a changed identity is reported for review and nothing is rewritten.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from voice_muffin.lexicon.model import (
    Pronunciation,
    VocabularyEntry,
)
from voice_muffin.phonetics.pronunciation import PronunciationService

# The provider refines its identity lazily, during the first real call. One
# extra round therefore settles every cache under the final identity; a second
# round costs no provider call because the service caches what it just fetched.
_MAX_ROUNDS = 2


@dataclass(frozen=True)
class PronunciationRefresh:
    """What one refresh changed, and why it could not change more."""

    entries: tuple[VocabularyEntry, ...]
    provider_identity: str = ""
    regenerated: int = 0
    stale_manual: tuple[str, ...] = ()
    service_calls: int = 0
    failure: str | None = None

    @property
    def changed(self) -> bool:
        return self.regenerated > 0


def ensure_automatic_pronunciation(entry: VocabularyEntry) -> VocabularyEntry:
    """Keep exactly one `auto` pronunciation, spelled like the written target.

    The automatic pronunciation is derived from `written`, so a renamed entry
    must drop the phones it cached under the old spelling rather than keep
    matching a word the user no longer has.
    """

    existing = next(
        (value for value in entry.pronunciations if value.source == "auto"),
        None,
    )
    if existing is not None and existing.spelling == entry.written:
        return entry
    others = tuple(
        value for value in entry.pronunciations if value.source != "auto"
    )
    return replace(
        entry,
        pronunciations=(Pronunciation("auto", entry.written), *others),
    )


def refresh_vocabulary_pronunciations(
    entries: tuple[VocabularyEntry, ...],
    service: PronunciationService,
) -> PronunciationRefresh:
    """Bring every spelling-backed phone cache up to the live provider identity."""

    current = tuple(ensure_automatic_pronunciation(entry) for entry in entries)
    identity = service.provider.identity
    regenerated = 0
    calls = 0
    for _round in range(_MAX_ROUNDS):
        pending = _stale_spellings(current, identity)
        if not pending:
            break
        try:
            phones = service.pronounce(pending)
        except RuntimeError as exc:
            # The service translates every provider failure into a RuntimeError
            # and latches it. A failure disables the phonetic pass; it never
            # blocks dictation.
            return PronunciationRefresh(
                entries=current,
                provider_identity=identity,
                regenerated=regenerated,
                stale_manual=_stale_manual(current, identity),
                service_calls=calls,
                failure=f"{type(exc).__name__}: {exc}",
            )
        calls += 1
        resolved = dict(zip(pending, phones, strict=True))
        identity = service.provider.identity
        current, applied = _apply(current, resolved, identity)
        regenerated += applied
    return PronunciationRefresh(
        entries=current,
        provider_identity=identity,
        regenerated=regenerated,
        stale_manual=_stale_manual(current, identity),
        service_calls=calls,
    )


def _stale_spellings(
    entries: tuple[VocabularyEntry, ...],
    identity: str,
) -> tuple[str, ...]:
    """One batch of distinct spellings, so the provider is called once."""

    pending: dict[str, None] = {}
    for entry in entries:
        for pronunciation in entry.pronunciations:
            if not pronunciation.is_spelling_backed:
                continue
            if pronunciation.is_stale(identity):
                pending[pronunciation.spelling] = None
    return tuple(pending)


def _apply(
    entries: tuple[VocabularyEntry, ...],
    resolved: dict[str, tuple[str, ...]],
    identity: str,
) -> tuple[tuple[VocabularyEntry, ...], int]:
    applied = 0
    updated: list[VocabularyEntry] = []
    for entry in entries:
        pronunciations: list[Pronunciation] = []
        for pronunciation in entry.pronunciations:
            phones = (
                resolved.get(pronunciation.spelling)
                if pronunciation.is_spelling_backed
                else None
            )
            # A spelling the provider cannot pronounce stays uncached rather
            # than claiming a provider identity for an empty result.
            if not phones or (
                pronunciation.phones == phones
                and pronunciation.identity == identity
            ):
                pronunciations.append(pronunciation)
                continue
            pronunciations.append(
                replace(pronunciation, phones=phones, identity=identity)
            )
            applied += 1
        updated.append(replace(entry, pronunciations=tuple(pronunciations)))
    return tuple(updated), applied


def _stale_manual(
    entries: tuple[VocabularyEntry, ...],
    identity: str,
) -> tuple[str, ...]:
    """Entry ids whose authored phones predate the live provider."""

    # Only a *changed* identity is a review signal. Authored phones that were
    # never bound to a provider were entered deliberately, not cached.
    return tuple(
        entry.id
        for entry in entries
        if any(
            value.source == "manual_phones"
            and identity
            and value.identity
            and value.identity != identity
            for value in entry.pronunciations
        )
    )


__all__ = [
    "PronunciationRefresh",
    "ensure_automatic_pronunciation",
    "refresh_vocabulary_pronunciations",
]
