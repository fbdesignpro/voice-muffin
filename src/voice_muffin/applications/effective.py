# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The application entries in force: built-in ones as changed by the user, plus the user's.

One immutable snapshot answers, for a window, which entries are about it and in
what order. Order: the most specific match first (program and title, then
title only, then program only), the user's own entries before built-in ones,
then id. Typing comes from the first matching entry that has a preference; an
on/off behavior is on when any matching entry turns it on.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from hashlib import sha256
from typing import TYPE_CHECKING

from voice_muffin.context.model import WindowInfo

from .model import ApplicationDefinition, TypingMode

if TYPE_CHECKING:
    from voice_muffin.context.app_rules import AppContextRule

    from .catalog import BuiltinApplicationCatalog


@dataclass(frozen=True)
class EffectiveApplication:
    """One entry in force; `builtin` tells a built-in (perhaps customized) from the user's."""

    definition: ApplicationDefinition
    builtin: bool

    @property
    def id(self) -> str:
        return self.definition.id


@dataclass(frozen=True)
class ApplicationTyping:
    """The typing preference one entry gives a window."""

    application_id: str
    label: str
    typing: TypingMode


@dataclass(frozen=True)
class ApplicationCatalog:
    """The enabled entries; compile once, then match per capture without allocation churn."""

    entries: tuple[EffectiveApplication, ...] = ()
    rules: tuple[AppContextRule, ...] = field(default=(), compare=False)
    typing_digest: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        ids = [entry.id for entry in self.entries]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate application id in the effective catalog")
        if not self.rules:
            from .rules import compile_application_rules

            object.__setattr__(self, "rules", compile_application_rules(self))
        object.__setattr__(self, "typing_digest", _typing_digest(self.entries))

    @classmethod
    def from_builtin(cls, catalog: BuiltinApplicationCatalog) -> ApplicationCatalog:
        """The built-in entries as shipped, before any change of the user's."""

        return cls(tuple(EffectiveApplication(entry, True) for entry in catalog.entries))

    def entry(self, application_id: str) -> EffectiveApplication | None:
        return next((value for value in self.entries if value.id == application_id), None)

    def matching(self, window: WindowInfo) -> tuple[EffectiveApplication, ...]:
        """The entries about this window, most specific first."""

        return tuple(
            sorted(
                (entry for entry in self.entries if entry.definition.match.matches(window)),
                key=lambda entry: (
                    entry.definition.match.rank, entry.builtin, entry.id
                ),
            )
        )

    def typing_for(self, window: WindowInfo) -> ApplicationTyping | None:
        for entry in self.matching(window):
            typing = entry.definition.behaviors.typing
            if typing != "default":
                return ApplicationTyping(entry.id, entry.definition.label, typing)
        return None


def _typing_digest(entries: tuple[EffectiveApplication, ...]) -> str:
    """What typing depends on; a changed note or name never changes a typing decision."""

    canonical = sorted(
        (
            entry.id,
            entry.builtin,
            list(entry.definition.match.programs),
            list(entry.definition.match.title_contains),
            entry.definition.behaviors.typing,
        )
        for entry in entries
        if entry.definition.behaviors.typing != "default"
    )
    encoded = json.dumps(canonical, ensure_ascii=False, separators=(",", ":")).encode()
    return sha256(b"voice-muffin.application-typing.v1\0" + encoded).hexdigest()


__all__ = ["ApplicationCatalog", "ApplicationTyping", "EffectiveApplication"]
