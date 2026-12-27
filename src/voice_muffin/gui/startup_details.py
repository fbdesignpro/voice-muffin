# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""What DEBUG → Startup details shows: the active settings and model lookup (M138).

The active section changes only when a load becomes the running runtime. A
model switch or an Apply collects its records separately; if it does not
take effect they are kept as the attempted change, labelled apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from voice_muffin.core.startup_evidence import EvidenceRecord

_SECTIONS = {"settings_load": "settings", "settings_override": "settings", "model_lookup": "models"}


@dataclass
class StartupDetails:
    settings: tuple[EvidenceRecord, ...] = ()
    models: tuple[EvidenceRecord, ...] = ()
    attempted: tuple[EvidenceRecord, ...] = ()
    # Bumped on every visible change, so the view repaints only then.
    revision: int = 0
    _candidate: dict[str, tuple[EvidenceRecord, ...]] | None = field(default=None, repr=False)

    @property
    def collecting(self) -> bool:
        return self._candidate is not None

    def begin_attempt(self) -> None:
        """A switch or Apply starts; its records stay apart until it takes effect."""

        self._candidate = {}

    def record(self, records: tuple[EvidenceRecord, ...]) -> None:
        sections: dict[str, tuple[EvidenceRecord, ...]] = {}
        for record in records:
            section = _SECTIONS.get(record.event)
            if section is not None:
                sections[section] = (*sections.get(section, ()), record)
        if not sections:
            return
        if self._candidate is not None:
            self._candidate.update(sections)
            return
        self.settings = sections.get("settings", self.settings)
        self.models = sections.get("models", self.models)
        self.revision += 1

    def commit_attempt(self) -> None:
        candidate, self._candidate = self._candidate, None
        # An earlier failed attempt is stale once a change takes effect.
        changed = bool(candidate or self.attempted)
        if candidate:
            self.settings = candidate.get("settings", self.settings)
            self.models = candidate.get("models", self.models)
        self.attempted = ()
        if changed:
            self.revision += 1

    def fail_attempt(self) -> None:
        candidate, self._candidate = self._candidate, None
        if candidate:
            self.attempted = (*candidate.get("settings", ()), *candidate.get("models", ()))
            self.revision += 1

    def text(self) -> str:
        """The copyable view text; one logical line per record."""

        parts = [
            "Configuration",
            *(record.line() for record in self.settings),
            "",
            "Model lookup",
            *(record.line() for record in self.models),
        ]
        if not self.settings and not self.models:
            parts = ["No startup details yet: the configuration has not been loaded."]
        if self.attempted:
            parts += ["", "Attempted change (not applied)",
                      *(record.line() for record in self.attempted)]
        return "\n".join(parts)

    def settings_warning(self) -> str | None:
        """A visible warning when the active load ignored the personal settings file."""

        for record in self.settings:
            if record.event != "settings_load":
                continue
            fields = dict(record.fields)
            if fields.get("state") != "rejected":
                return None
            return (
                f"Your personal settings file was ignored: {fields.get('overlay')}\n"
                f"{fields.get('error_type')}: {fields.get('error')}\n"
                "Voice Muffin is using its shipped settings. Fix or remove that file, "
                "then restart Voice Muffin. DEBUG → Startup details has the full record."
            )
        return None


__all__ = ["StartupDetails"]
