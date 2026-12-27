# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The two Applications manager tabs: how each one lists, edits, and saves.

A tab turns immutable store data into rows and drafts, and drafts into worker
actions on the applications authoring service. It never touches a widget or
a file.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal, TypeAlias, cast

from voice_muffin.applications.model import (
    ApplicationBehaviors,
    ApplicationDefinition,
    ApplicationMatch,
    TypingMode,
)
from voice_muffin.applications.store import ApplicationsSnapshot
from voice_muffin.authoring.applications import WordCheck
from voice_muffin.authoring.service import AuthoringService
from voice_muffin.commands.application_preferences import (
    ApplicationPreference,
    application_phrase,
)
from voice_muffin.core.categories import Category
from voice_muffin.platform.open_windows import OpenWindow

from ..manager.core import EditorTab, WorkerAction
from ..manager.model import (
    ALL_FILTER,
    BuiltinState,
    Draft,
    ListRow,
    RecordAction,
    RecordRef,
    SaveOutcome,
    builtin_actions,
    derived_category,
    user_actions,
)

TabName: TypeAlias = Literal["settings", "switch_names"]
TAB_NAMES: tuple[TabName, ...] = ("settings", "switch_names")
TAB_LABELS: Mapping[str, str] = {
    "settings": "Application settings",
    "switch_names": "“Switch to” overrides",
}
TAB_DESCRIPTIONS: Mapping[str, str] = {
    "settings": "some applications, like Google Sheets, need special cases.",
    # Not a list of what "switch to" can reach: it reaches every window without one.
    "switch_names": (
        "“switch to” reaches any open window by its title or program; an override sends a"
        " name you choose to one window."
    ),
}
TYPING_OPTIONS: tuple[tuple[str, str], ...] = (
    ("default", "Use the default"),
    ("smart", "Smart"),
    ("exact", "Exact"),
)
_TYPING_NAMES = {"smart": "Smart", "exact": "Exact"}
_MINE = derived_category("mine", "My applications")
_BUILTIN = derived_category("builtin", "Built-in applications")
_NAMES = derived_category("names", "“Switch to” overrides")
_ACTION_MESSAGES = {"disable": "Disabled.", "enable": "Enabled.", "restore": "Default restored."}


@dataclass(frozen=True)
class ApplicationsData:
    """One consistent read of everything the Applications manager shows."""

    snapshot: ApplicationsSnapshot
    # The setting typing falls back to, named in "Use the default (Smart)".
    default_typing: str = "smart"
    max_switch_words: int = 512
    can_check_words: bool = False
    # Per saved switch name: whether each word can be heard.
    word_checks: Mapping[str, WordCheck] = MappingProxyType({})

    def builtin_state(self, entry_id: str) -> BuiltinState:
        settings = self.snapshot.settings
        return BuiltinState(entry_id in settings.overrides, entry_id in settings.disabled)

    def current_builtin(self, entry_id: str) -> ApplicationDefinition | None:
        builtin = self.snapshot.builtin.entry(entry_id)
        override = self.snapshot.settings.overrides.get(entry_id)
        if builtin is None or override is None:
            return builtin
        return replace(
            override,
            behaviors=replace(
                override.behaviors, docs_accessibility=builtin.behaviors.docs_accessibility
            ),
        )


def read_applications_data(service: AuthoringService) -> ApplicationsData:
    applications = service.applications_service()
    snapshot = applications.snapshot()
    return ApplicationsData(
        snapshot=snapshot,
        default_typing=service.config.insertion_policy.default,
        max_switch_words=applications.max_switch_words,
        can_check_words=applications.can_check_words,
        word_checks=MappingProxyType({
            entry.phrase: applications.check_words(entry.phrase)
            for entry in snapshot.switch_names.entries
        }),
    )


# -- application settings ---------------------------------------------------------


def _application_fields(entry: ApplicationDefinition) -> dict[str, object]:
    return {
        "label": entry.label,
        "programs": entry.match.programs,
        "title_contains": entry.match.title_contains,
        "typing": entry.behaviors.typing,
        "cell_entry": entry.behaviors.cell_entry,
        "note": entry.note,
    }


def _definition(entry_id: str, fields: Mapping[str, object]) -> ApplicationDefinition:
    return ApplicationDefinition(
        entry_id,
        cast(str, fields["label"]),
        ApplicationMatch(
            tuple(cast(tuple[str, ...], fields["programs"])),
            tuple(cast(tuple[str, ...], fields["title_contains"])),
        ),
        ApplicationBehaviors(
            cast(TypingMode, fields["typing"]), bool(fields["cell_entry"])
        ),
        cast(str, fields["note"]),
    )


def typing_label(value: str, default: str) -> str:
    if value == "default":
        return f"Use the default ({_TYPING_NAMES.get(default, default)})"
    return _TYPING_NAMES.get(value, value)


class SettingsTab(EditorTab[ApplicationsData]):
    name = "settings"
    has_categories = False
    can_test = False
    add_label = "Add application"
    save_noun = "application"
    filters = (
        (ALL_FILTER, "All applications"),
        ("mine", "My applications"),
        ("builtin", "Built-in"),
        ("customized", "Customized"),
        ("disabled", "Disabled"),
        ("note", "With a note"),
    )
    field_words = MappingProxyType({
        "label": ("name",),
        "programs": ("program",),
        "title_contains": ("title",),
        "note": ("note",),
    })

    def categories(self, data: ApplicationsData) -> tuple[Category, ...]:
        return (_MINE, _BUILTIN)

    def rows(self, data: ApplicationsData) -> tuple[ListRow, ...]:
        rows: list[ListRow] = []
        for builtin in data.snapshot.builtin.entries:
            entry = data.current_builtin(builtin.id) or builtin
            state = data.builtin_state(builtin.id)
            rows.append(ListRow(
                self.ref("builtin", builtin.id), entry.label, _BUILTIN.id,
                state.label("Built-in"), _search(entry),
                state.tags | ({"note"} if entry.note else set()),
            ))
        for entry in data.snapshot.settings.entries:
            rows.append(ListRow(
                self.ref("user", entry.id), entry.label, _MINE.id, "Custom", _search(entry),
                frozenset({"mine", *(["note"] if entry.note else [])}),
            ))
        return tuple(rows)

    def open(self, data: ApplicationsData, ref: RecordRef, serial: int) -> Draft | None:
        entry = (
            data.current_builtin(ref.id)
            if ref.layer == "builtin"
            else data.snapshot.settings.entry(ref.id)
        )
        if entry is None:
            return None
        fields = _application_fields(entry)
        return Draft(serial, ref, fields, fields, entry)

    def new(self, category: str, serial: int) -> Draft:
        fields: dict[str, object] = {
            "label": "",
            "programs": (),
            "title_contains": (),
            "typing": "default",
            "cell_entry": False,
            "note": "",
        }
        return Draft(serial, None, fields, fields)

    def save(self, draft: Draft) -> WorkerAction:
        base = cast(ApplicationDefinition | None, draft.base)
        fields, ref = dict(draft.fields), draft.ref

        def run(service: AuthoringService) -> object:
            applications = service.applications_service()
            if base is None:
                entry_id = applications.new_application_id(cast(str, fields["label"]))
            else:
                entry_id = base.id
            applications.save_application(_definition(entry_id, fields), base=base)
            layer = "user" if ref is None else ref.layer
            return SaveOutcome(self.ref(layer, entry_id))

        return run

    def actions(self, data: ApplicationsData, draft: Draft) -> tuple[RecordAction, ...]:
        if draft.ref is not None and draft.ref.layer == "builtin":
            return builtin_actions(
                cast(str, draft.initial["label"]), data.builtin_state(draft.ref.id)
            )
        return user_actions(draft, f"Delete {draft.initial['label']!r}?")

    def run(self, action: str, data: ApplicationsData, draft: Draft) -> WorkerAction:
        ref = draft.ref
        base = cast(ApplicationDefinition, draft.base)
        if ref is not None and ref.layer == "builtin" and action in _ACTION_MESSAGES:

            def change(service: AuthoringService) -> object:
                applications = service.applications_service()
                if action == "restore":
                    applications.restore_builtin(ref.id)
                else:
                    applications.set_builtin_disabled(ref.id, action == "disable")
                return SaveOutcome(ref, _ACTION_MESSAGES[action])

            return change
        if action != "delete":
            return super().run(action, data, draft)

        def delete(service: AuthoringService) -> object:
            service.applications_service().delete_application(base.id, base=base)
            return SaveOutcome(None, f"Deleted {base.label!r}.")

        return delete

    def title(self, draft: Draft) -> str:
        return cast(str, draft.fields["label"]).strip() or "New application"

    def notes(self, data: ApplicationsData, draft: Draft) -> tuple[str, ...]:
        notes: list[str] = []
        ref = draft.ref
        builtin = None if ref is None or ref.layer != "builtin" else (
            data.snapshot.builtin.entry(ref.id)
        )
        state = None if builtin is None else data.builtin_state(builtin.id)
        if builtin is not None and builtin.behaviors.docs_accessibility:
            notes.append(
                "Also checks that Google Docs exposes its document text (built in)."
            )
        if state is not None and state.disabled:
            notes.append("Disabled: Voice Muffin ignores this application until it is enabled.")
        if draft.fields["cell_entry"] and not draft.fields["title_contains"]:
            notes.append(
                "Grid-cell entry applies to every window of these programs: a selected "
                "cell that reads as read-only takes dictation as a new entry."
            )
        if builtin is not None and state is not None and state.customized:
            notes.append(
                f"Built-in default: {builtin.label}, typing "
                f"{typing_label(builtin.behaviors.typing, data.default_typing)}."
            )
        return tuple(notes)


def _search(entry: ApplicationDefinition) -> tuple[str, ...]:
    return (entry.id, *entry.match.programs, *entry.match.title_contains, entry.note)


# -- switch names ------------------------------------------------------------------------


def _name_fields(entry: ApplicationPreference) -> dict[str, object]:
    return {
        "phrase": entry.phrase,
        "executable": entry.executable,
        "title": entry.title,
        "app_name": entry.app_name,
    }


class SwitchNamesTab(EditorTab[ApplicationsData]):
    name = "switch_names"
    has_categories = False
    group_headings = False
    can_test = False
    add_label = "Add from open window"
    save_noun = "override"
    filters = ((ALL_FILTER, "All overrides"), ("unknown_words", "With unknown words"))
    field_words = MappingProxyType({"phrase": ("name", "word", "switch to")})
    # Overrides are taught by voice, which nothing on this tab would show.
    help_title = "Teach an override by voice"
    help_text = (
        "1.  Click into the window you want to reach later.\n"
        "2.  Say “remember application name”.\n"
        "3.  Say “switch to” and any name for it, for example “switch to browser”.\n"
        "4.  Say “confirm”.\n"
        "\n"
        "From then on, “switch to browser” brings up that application. When several of its"
        " windows are open, it brings up that exact window.\n"
        "\n"
        "Without an override, “switch to” still finds any open window by words from its"
        " title or its program's name.\n"
        "\n"
        "The overrides you teach appear in this list: select one to rename or delete it. To"
        " make one without speaking, use Add from open window."
    )

    def categories(self, data: ApplicationsData) -> tuple[Category, ...]:
        return (_NAMES,)

    def rows(self, data: ApplicationsData) -> tuple[ListRow, ...]:
        rows: list[ListRow] = []
        for entry in data.snapshot.switch_names.entries:
            check = data.word_checks.get(entry.phrase)
            unknown = check is not None and bool(check.unknown)
            rows.append(ListRow(
                self.ref("user", entry.phrase), f"switch to {entry.phrase}", _NAMES.id,
                "Unknown words" if unknown else entry.app_name,
                (entry.phrase, entry.title, entry.executable, entry.app_name),
                frozenset({"unknown_words"} if unknown else ()),
            ))
        return tuple(rows)

    def open(self, data: ApplicationsData, ref: RecordRef, serial: int) -> Draft | None:
        entry = data.snapshot.switch_names.find(ref.id)
        if entry is None:
            return None
        fields = _name_fields(entry)
        return Draft(serial, ref, fields, fields, entry)

    def new(self, category: str, serial: int) -> Draft:
        raise KeyError("a switch name starts from an open window")

    def from_window(self, window: OpenWindow, serial: int) -> Draft:
        """A new name for a picked window, unsaved until the user names it."""

        fields: dict[str, object] = {
            "phrase": "",
            "executable": window.executable,
            "title": window.title,
            "app_name": window.app_name,
        }
        return Draft(serial, None, fields, fields, prefilled=True)

    def save(self, draft: Draft) -> WorkerAction:
        base = cast(ApplicationPreference | None, draft.base)
        fields = dict(draft.fields)

        def run(service: AuthoringService) -> object:
            phrase = application_phrase(cast(str, fields["phrase"]))
            if not phrase:
                raise ValueError("Type the name you will say after “switch to”.")
            entry = ApplicationPreference(
                phrase,
                cast(str, fields["executable"]),
                cast(str, fields["title"]),
                cast(str, fields["app_name"]),
            )
            check = service.applications_service().save_switch_name(entry, base=base)
            return SaveOutcome(
                self.ref("user", phrase), f"Saved: switch to {phrase}.",
                warning="" if check.checked else check.message,
            )

        return run

    def actions(self, data: ApplicationsData, draft: Draft) -> tuple[RecordAction, ...]:
        if draft.ref is None:
            return ()  # Nothing saved yet: Discard changes already drops it.
        return (
            RecordAction(
                "delete", "Delete", confirm=f"Forget “switch to {draft.initial['phrase']}”?",
            ),
        )

    def run(self, action: str, data: ApplicationsData, draft: Draft) -> WorkerAction:
        if action != "delete":
            return super().run(action, data, draft)
        base = cast(ApplicationPreference, draft.base)

        def delete(service: AuthoringService) -> object:
            service.applications_service().delete_switch_name(base.phrase, base=base)
            return SaveOutcome(None, f"Forgot: switch to {base.phrase}.")

        return delete

    def title(self, draft: Draft) -> str:
        phrase = application_phrase(cast(str, draft.fields["phrase"]))
        # Quoted, as the command is spoken.
        return f"“switch to {phrase}”" if phrase else "New override"

    def notes(self, data: ApplicationsData, draft: Draft) -> tuple[str, ...]:
        notes: list[str] = []
        phrase = application_phrase(cast(str, draft.fields["phrase"]))
        saved = data.word_checks.get(phrase)
        if saved is not None and saved.message:
            notes.append(saved.message)
        elif not data.can_check_words:
            notes.append(WordCheck(False).message)
        return tuple(notes)


def build_tabs() -> dict[str, EditorTab[ApplicationsData]]:
    return {"settings": SettingsTab(), "switch_names": SwitchNamesTab()}


__all__ = [
    "TAB_DESCRIPTIONS",
    "TAB_LABELS",
    "TAB_NAMES",
    "TYPING_OPTIONS",
    "ApplicationsData",
    "SettingsTab",
    "SwitchNamesTab",
    "TabName",
    "build_tabs",
    "read_applications_data",
    "typing_label",
]
