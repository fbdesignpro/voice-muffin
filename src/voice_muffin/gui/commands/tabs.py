# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The Commands manager's tabs: macros, built-in actions, and formatters.

Each tab lists one kind of entry (`commands.forms.entry_kind`) and adds only
that kind. A tab turns the authoring snapshot into rows and drafts, and drafts
into worker actions on the commands authoring service. Drafts are the editor
fields of `commands.forms`; it never touches a widget or a file.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, TypeAlias, cast

from voice_muffin.authoring.commands import CommandRecord, CommandsSnapshot
from voice_muffin.authoring.service import AuthoringService
from voice_muffin.commands.forms import (
    EntryKind,
    declaration_definition,
    definition_to_draft,
    draft_field_of,
    draft_to_definition,
    entry_kind,
    new_entry_draft,
    summarize_actions,
)
from voice_muffin.core.categories import Category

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
    user_actions,
)

TabName: TypeAlias = Literal["macros", "builtin_actions", "formatters"]
TAB_NAMES: tuple[TabName, ...] = ("macros", "builtin_actions", "formatters")
TAB_LABELS: Mapping[str, str] = {
    "macros": "Macros",
    "builtin_actions": "Built-in actions",
    "formatters": "Formatters",
}
TAB_DESCRIPTIONS: Mapping[str, str] = {
    "macros": "you say the words, and Voice Muffin presses keys, types text and clicks for you, "
    "step by step.",
    "builtin_actions": (
        "you say the words, and Voice Muffin puts the microphone to sleep, opens Show or "
        "Grid, switches windows, or changes what you just dictated."
    ),
    "formatters": (
        "you say the words, then what to write, and Voice Muffin types it as one name, "
        "like snake_case or camelCase."
    ),
}
# Which tab lists each kind of entry.
TAB_OF: Mapping[EntryKind, TabName] = {
    "macro": "macros",
    "builtin_action": "builtin_actions",
    "formatter": "formatters",
}
_ACTION_MESSAGES = {
    "disable": "Disabled.",
    "enable": "Enabled.",
    "restore": "Default restored.",
}
_FIXED = (
    "Its words are built into spelling, so only Disable, Enable and Move to… are available."
)


@dataclass(frozen=True)
class CommandsData:
    """One consistent read of everything the Commands manager shows."""

    snapshot: CommandsSnapshot
    # Program names a condition may use, offered by Pick….
    known_programs: tuple[str, ...] = ()

    def record(self, entry_id: str) -> CommandRecord | None:
        return self.snapshot.record(entry_id)


def read_commands_data(service: AuthoringService) -> CommandsData:
    commands = service.commands_service()
    return CommandsData(commands.snapshot(), commands.known_programs())


def record_fields(record: CommandRecord) -> dict[str, object]:
    """The editor fields of a stored record."""

    return {**definition_to_draft(record.kind, record.definition), "category": record.category}


def record_entry_kind(record: CommandRecord) -> EntryKind:
    return entry_kind(record.kind, record.definition)


class CommandsTab(EditorTab[CommandsData]):
    """One kind of entry; the subclasses say which, and how it is added."""

    name: TabName = "macros"
    entry: EntryKind = "macro"
    has_categories = True
    can_test = False
    add_label = "Add macro"
    save_noun = "macro"
    filters: tuple[tuple[str, str], ...] = (
        (ALL_FILTER, "All macros"),
        ("mine", "My macros"),
        ("builtin", "Built-in"),
        ("customized", "Customized"),
        ("disabled", "Disabled"),
        ("conditional", "Per-application"),
        ("problem", "With a problem"),
    )
    field_words = MappingProxyType({
        "spoken": ("spoken", "pattern", "phrase"),
        "slots": ("slot", "parameter"),
        "actions": ("action", "step"),
        "app": ("condition",),
        "category": ("category",),
    })

    def __init__(self) -> None:
        # Notes the presenter fetched on the worker, by entry id; empty until then.
        self.notes_for: Callable[[str], tuple[str, ...]] = lambda _entry_id: ()

    def records(self, data: CommandsData) -> tuple[CommandRecord, ...]:
        return tuple(
            record for record in data.snapshot.records
            if record_entry_kind(record) == self.entry
        )

    def categories(self, data: CommandsData) -> tuple[Category, ...]:
        # A built-in category with nothing of this kind would only add an empty
        # group; General and the user's own categories always stay available.
        used = {record.category for record in self.records(data)}
        return tuple(
            value for value in data.snapshot.categories
            if value.layer != "shipped" or value.id in used
        )

    def rows(self, data: CommandsData) -> tuple[ListRow, ...]:
        return tuple(_row(self, record) for record in self.records(data))

    def open(self, data: CommandsData, ref: RecordRef, serial: int) -> Draft | None:
        record = data.record(ref.id)
        if record is None:
            return None
        fields = record_fields(record)
        return Draft(serial, ref, fields, fields, record, read_only=_FIXED if record.fixed else "")

    def new(self, category: str, serial: int) -> Draft:
        fields = {**new_entry_draft(self.entry), "category": category}
        return Draft(serial, None, fields, fields)

    def save(self, draft: Draft) -> WorkerAction:
        record = cast(CommandRecord | None, draft.base)
        fields = dict(draft.fields)

        def run(service: AuthoringService) -> object:
            kind, definition = draft_to_definition(fields)
            commands = service.commands_service()
            entry_id = commands.save_command(
                kind, definition, cast(str, fields["category"]), base=record
            )
            layer = "user" if record is None else record.layer
            return SaveOutcome(self.ref(layer, entry_id), saved_digest=commands.saved_digest())

        return run

    def save_label(self, draft: Draft) -> str:
        return f"Save new {self.save_noun}" if draft.ref is None else "Save changes"

    def actions(self, data: CommandsData, draft: Draft) -> tuple[RecordAction, ...]:
        record = cast(CommandRecord | None, draft.base)
        if record is not None and record.layer == "builtin":
            return builtin_actions(record.label, BuiltinState(record.customized, record.disabled))
        label = "" if record is None else record.label
        return user_actions(draft, f"Delete {label!r}?")

    def run(self, action: str, data: CommandsData, draft: Draft) -> WorkerAction:
        record = cast(CommandRecord, draft.base)
        if record.layer == "builtin" and action in _ACTION_MESSAGES:

            def change(service: AuthoringService) -> object:
                commands = service.commands_service()
                if action == "restore":
                    commands.restore_builtin(record.id)
                else:
                    commands.set_builtin_disabled(record.id, action == "disable")
                return SaveOutcome(
                    self.ref("builtin", record.id),
                    _ACTION_MESSAGES[action],
                    saved_digest=commands.saved_digest(),
                )

            return change
        if action != "delete":
            return super().run(action, data, draft)

        def delete(service: AuthoringService) -> object:
            commands = service.commands_service()
            commands.delete_command(record.id, base=record)
            return SaveOutcome(
                None, f"Deleted {record.label!r}.", saved_digest=commands.saved_digest()
            )

        return delete

    def title(self, draft: Draft) -> str:
        spoken = cast(tuple[str, ...], draft.fields.get("spoken") or ())
        first = next((value for value in spoken if value.strip()), "")
        if first:
            return first
        return f"New {self.save_noun}"

    def notes(self, data: CommandsData, draft: Draft) -> tuple[str, ...]:
        record = cast(CommandRecord | None, draft.base)
        if record is None:
            return ()
        notes = [
            f"Problem: {value.message}"
            for value in record.problems
            if value.severity == "error"
        ]
        # The read-only line already says why a spelling command is fixed.
        notes.extend(
            value for value in self.notes_for(record.id)
            if not (record.fixed and value.startswith("Its words are built into spelling"))
        )
        default = data.snapshot.builtin_default(record.id)
        if record.customized and default is not None:
            fields = definition_to_draft(default.kind, declaration_definition(default))
            spoken = ", ".join(cast(tuple[str, ...], fields["spoken"]))
            notes.append(f"Built-in default: {spoken} → {summarize_actions(fields) or 'formatter'}")
        return tuple(notes)

    def error_fields_of(self, error: Exception, message: str) -> tuple[str, ...]:
        # Errors name definition paths (`do[1].key`); the editor knows fields.
        named = super().error_fields_of(error, message)
        return tuple(dict.fromkeys(draft_field_of(value) or value for value in named))

    def category_action(
        self, kind: str, category_id: str, label: str, move_to: str | None
    ) -> WorkerAction:
        def run(service: AuthoringService) -> object:
            commands = service.commands_service()
            if kind == "create":
                created = category_id or commands.new_category_id(label)
                commands.create_category(created, label)
                return created
            if kind == "rename":
                commands.rename_category(category_id, label)
                return category_id
            commands.delete_category(category_id, move_to=move_to)
            return None

        return run


class BuiltinActionsTab(CommandsTab):
    name: TabName = "builtin_actions"
    entry: EntryKind = "builtin_action"
    add_label = "Add built-in action"
    save_noun = "built-in action"
    filters = (
        (ALL_FILTER, "All built-in actions"),
        ("mine", "My phrases"),
        ("builtin", "Built-in"),
        ("customized", "Customized"),
        ("disabled", "Disabled"),
        ("conditional", "Per-application"),
        ("problem", "With a problem"),
    )


class FormattersTab(CommandsTab):
    name: TabName = "formatters"
    entry: EntryKind = "formatter"
    add_label = "Add formatter"
    save_noun = "formatter"
    filters = (
        (ALL_FILTER, "All formatters"),
        ("mine", "My formatters"),
        ("builtin", "Built-in"),
        ("customized", "Customized"),
        ("disabled", "Disabled"),
        ("problem", "With a problem"),
    )


def _row(tab: CommandsTab, record: CommandRecord) -> ListRow:
    definition = record.definition
    spoken = cast(list[str], definition.get("spoken") or [])
    fields = definition_to_draft(record.kind, definition)
    tags: set[str] = set()
    if record.layer == "builtin":
        state = BuiltinState(record.customized, record.disabled)
        status = state.label("Built-in")
        tags |= state.tags
    else:
        status = "Custom"
        tags.add("mine")
    if definition.get("when") or definition.get("variants"):
        tags.add("conditional")
    if any(value.severity == "error" for value in record.problems):
        tags.add("problem")
    return ListRow(
        tab.ref(record.layer, record.id),
        record.label,
        record.category,
        status,
        (record.id, *spoken, summarize_actions(fields)),
        frozenset(tags),
    )


def build_tabs() -> dict[str, CommandsTab]:
    return {tab.name: tab for tab in (CommandsTab(), BuiltinActionsTab(), FormattersTab())}


__all__ = [
    "TAB_DESCRIPTIONS",
    "TAB_LABELS",
    "TAB_NAMES",
    "TAB_OF",
    "BuiltinActionsTab",
    "CommandsData",
    "CommandsTab",
    "FormattersTab",
    "TabName",
    "build_tabs",
    "read_commands_data",
    "record_entry_kind",
    "record_fields",
]
