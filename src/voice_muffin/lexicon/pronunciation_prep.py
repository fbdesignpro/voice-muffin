# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Pronunciation preparation outside the pure correction engine."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

from voice_muffin.phonetics.matching import lexical_words
from voice_muffin.phonetics.pronunciation import Phones, PronunciationService

PronunciationStatus = Literal[
    "ok", "provider_unavailable", "deadline_exceeded", "worker_busy", "worker_stalled"
]


@dataclass(frozen=True)
class PreparedPronunciations:
    phones: Mapping[str, Phones] = field(default_factory=dict)
    identity: str = ""
    status: PronunciationStatus = "ok"
    detail: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.identity, str) or not isinstance(self.detail, str):
            raise TypeError("pronunciation identity and detail must be strings")
        if self.status not in {"ok", "provider_unavailable", "deadline_exceeded", "worker_busy", "worker_stalled"}:
            raise ValueError("invalid pronunciation status")
        if self.status != "ok" and self.phones:
            raise ValueError("failed pronunciation preparation must carry no phones")
        frozen: dict[str, Phones] = {}
        for word, phones in self.phones.items():
            if not isinstance(word, str) or not word:
                raise ValueError("pronunciation word must be nonempty")
            if not all(isinstance(phone, str) and phone and not any(c.isspace() for c in phone) for phone in phones):
                raise ValueError("invalid prepared phone")
            key = word.casefold()
            if key in frozen and frozen[key] != tuple(phones):
                raise ValueError("conflicting case-folded pronunciations")
            frozen[key] = tuple(phones)
        if any(frozen.values()) and not self.identity:
            raise ValueError("prepared phones need provider identity")
        object.__setattr__(self, "phones", MappingProxyType(frozen))


def prepare_pronunciations(text: str, service: PronunciationService) -> PreparedPronunciations:
    """Make one cache-backed batch, retaining the provider's post-initialization identity."""
    words = tuple(dict.fromkeys(word.text.casefold() for word in lexical_words(text)))
    try:
        phones = service.pronounce(words)
        if len(phones) != len(words):
            raise ValueError("pronunciation provider changed the input batch length")
        return PreparedPronunciations(dict(zip(words, phones, strict=True)), service.provider.identity)
    except Exception as exc:  # noqa: BLE001 - Foreign provider failures all degrade to text-only sources.
        # Worker deadline/stall states belong to M131; this synchronous call cannot interrupt native code.
        return PreparedPronunciations(status="provider_unavailable", detail=f"{type(exc).__name__}: {exc}")
