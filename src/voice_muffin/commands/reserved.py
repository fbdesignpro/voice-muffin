# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The spelling commands whose leading words the resolver reserves.

An utterance that starts like a spelling command but does not spell is refused
rather than typed as dictation, so these words belong to those commands alone:
no other command may start with them while they are enabled.
"""

from __future__ import annotations

from collections.abc import Iterable

RESERVED_SPELL_COMMAND_IDS = frozenset({"text.spell", "text.acronym"})
# Match the longer aliases before bare "spell" so refusals parse only characters.
RESERVED_SPELL_PREFIXES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("spell", "all", "caps"), "text.acronym"),
    (("all", "caps", "spell"), "text.acronym"),
    (("acronym",), "text.acronym"),
    (("spell",), "text.spell"),
)


def enabled_reserved_spell_ids(spec_ids: Iterable[str]) -> frozenset[str]:
    """The reserved spelling commands present in an effective catalog."""

    return RESERVED_SPELL_COMMAND_IDS & frozenset(spec_ids)


def reserved_spell_prefix(
    tokens: tuple[str, ...], enabled: frozenset[str] = RESERVED_SPELL_COMMAND_IDS
) -> tuple[str, int] | None:
    """The spelling command an utterance's leading words reserve, and how many words."""

    for prefix, command_id in RESERVED_SPELL_PREFIXES:
        if command_id in enabled and tokens[: len(prefix)] == prefix:
            return command_id, len(prefix)
    return None


__all__ = [
    "RESERVED_SPELL_COMMAND_IDS",
    "RESERVED_SPELL_PREFIXES",
    "enabled_reserved_spell_ids",
    "reserved_spell_prefix",
]
