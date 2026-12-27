# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Structured startup records for the settings overlay and model lookup (M138).

One record renders identically on the console and in the GUI's Startup
details view, and as structured fields in the GUI activity log.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import TYPE_CHECKING, Literal

from voice_muffin.core.model_paths import ModelResolution
from voice_muffin.core.settings_overlay import UNSET

if TYPE_CHECKING:
    from voice_muffin.core.config import SettingsLoad

ModelRole = Literal["immediate", "quality"]
# Identifier-like values print bare; everything else prints as a JSON literal.
_BARE_FIELDS = frozenset({"state", "write", "key", "role", "origin", "result", "error_type"})


@dataclass(frozen=True, slots=True)
class EvidenceRecord:
    event: str
    fields: tuple[tuple[str, object], ...]

    def line(self) -> str:
        """`event name=value ...`, with embedded newlines escaped by JSON."""

        parts = [self.event]
        for name, value in self.fields:
            if value is UNSET:
                rendered = "<unset>"
            elif name in _BARE_FIELDS and isinstance(value, str):
                rendered = value
            else:
                rendered = json.dumps(value, ensure_ascii=False, default=_json_default)
            parts.append(f"{name}={rendered}")
        return " ".join(parts)

    def structured(self) -> dict[str, object]:
        """Fields for a JSONL record; an unset base value is null (TOML has none)."""

        return {
            name: None if value is UNSET else json.loads(
                json.dumps(value, ensure_ascii=False, default=_json_default)
            )
            for name, value in self.fields
        }


def settings_records(load: SettingsLoad) -> tuple[EvidenceRecord, ...]:
    """`settings_load`, then one `settings_override` per applied leaf."""

    fields: list[tuple[str, object]] = [
        ("state", load.state),
        ("write", "allowed" if load.write_allowed else "blocked"),
        ("base", str(load.base_path)),
    ]
    if load.overlay_path is not None:
        fields.append(("overlay", str(load.overlay_path)))
    if load.error is not None:
        fields.append(("error_type", type(load.error).__name__))
        fields.append(("error", str(load.error)))
    records = [EvidenceRecord("settings_load", tuple(fields))]
    if load.state == "applied":
        records.extend(
            EvidenceRecord(
                "settings_override",
                (("key", override.key), ("base", override.base), ("override", override.value)),
            )
            for override in load.overrides
        )
    return tuple(records)


def model_lookup_records(role: ModelRole, resolution: ModelResolution) -> tuple[EvidenceRecord, ...]:
    """One `model_lookup` row per attempted candidate, in lookup order."""

    records = []
    for attempt in resolution.attempts:
        fields: list[tuple[str, object]] = [
            ("role", role),
            ("origin", attempt.origin),
            ("result", attempt.result),
            ("path", str(attempt.path)),
        ]
        if attempt.missing:
            fields.append(("missing", list(attempt.missing)))
        if attempt.error is not None:
            fields.append(("error", attempt.error))
        records.append(EvidenceRecord("model_lookup", tuple(fields)))
    return tuple(records)


def render_lines(records: Iterable[EvidenceRecord]) -> tuple[str, ...]:
    return tuple(record.line() for record in records)


def _json_default(value: object) -> object:
    # TOML dates and times have no JSON form; their ISO text is exact.
    if isinstance(value, datetime | date | time):
        return value.isoformat()
    return str(value)


__all__ = [
    "EvidenceRecord",
    "ModelRole",
    "model_lookup_records",
    "render_lines",
    "settings_records",
]
