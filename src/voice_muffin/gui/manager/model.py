# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The catalog-independent half of a management window: category list and draft.

Nothing here knows what an entry means. Domain rules stay in the tab
controllers and the authoring service, so another manager can reuse the list
and the draft without gaining a way around a store's invariants.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from voice_muffin.core.categories import Category

ALL_FILTER = "all"


@dataclass(frozen=True)
class RecordRef:
    """A selection that survives relabeling, re-sorting, and refreshing."""

    catalog: str
    layer: str
    id: str


@dataclass(frozen=True)
class ListRow:
    ref: RecordRef
    label: str
    category: str
    # The source and any notable status, such as "Built-in (customized)".
    status: str = ""
    # Everything search looks through: labels, exact text, aliases, and ids.
    search: tuple[str, ...] = ()
    tags: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CategoryGroup:
    category: Category
    rows: tuple[ListRow, ...]
    expanded: bool
    # Entries in the category before search and filter hid some of them.
    total: int


class CategoryListModel:
    """Search, filter, collapse, and selection over categorized rows.

    Display only: none of it changes what recognition does.
    """

    def __init__(self) -> None:
        self.search = ""
        self.filter = ALL_FILTER
        self.selection: RecordRef | None = None
        # A selected category is where a new entry starts.
        self.selected_category: str | None = None
        self._collapsed: set[str] = set()
        self._categories: tuple[Category, ...] = ()
        self._rows: tuple[ListRow, ...] = ()

    def set_contents(self, categories: Iterable[Category], rows: Iterable[ListRow]) -> None:
        self._categories = tuple(categories)
        self._rows = tuple(sorted(rows, key=lambda value: (value.label.casefold(), value.ref.id)))
        known = {value.id for value in self._categories}
        if self.selected_category not in known:
            self.selected_category = None
        if self.row(self.selection) is None:
            self.selection = None

    @property
    def categories(self) -> tuple[Category, ...]:
        return self._categories

    @property
    def count(self) -> int:
        return len(self._rows)

    def row(self, ref: RecordRef | None) -> ListRow | None:
        return next((value for value in self._rows if value.ref == ref), None)

    def toggle(self, category_id: str, expanded: bool) -> None:
        (self._collapsed.discard if expanded else self._collapsed.add)(category_id)

    def reveal(self, ref: RecordRef) -> None:
        """Make a just-saved record visible, whatever was typed into search."""

        row = self.row(ref)
        if row is None:
            return
        if not self._visible(row):
            self.search, self.filter = "", ALL_FILTER
        self._collapsed.discard(row.category)

    def groups(self) -> tuple[CategoryGroup, ...]:
        narrowed = bool(self.search.strip()) or self.filter != ALL_FILTER
        result: list[CategoryGroup] = []
        for category in self._categories:
            members = [value for value in self._rows if value.category == category.id]
            shown = tuple(value for value in members if self._visible(value))
            if narrowed and not shown:
                continue
            result.append(
                CategoryGroup(
                    category,
                    shown,
                    # A match is never hidden inside a collapsed category.
                    narrowed or category.id not in self._collapsed,
                    len(members),
                )
            )
        return tuple(result)

    def _visible(self, row: ListRow) -> bool:
        if self.filter != ALL_FILTER and self.filter not in row.tags:
            return False
        needle = " ".join(self.search.casefold().split())
        return not needle or any(
            needle in " ".join(value.casefold().split()) for value in (row.label, *row.search)
        )


@dataclass(frozen=True)
class Draft:
    """One record being edited: what it started from and what it would become."""

    serial: int
    # None while the record is new and has no id yet.
    ref: RecordRef | None
    fields: Mapping[str, Any]
    initial: Mapping[str, Any]
    # The stored record the draft started from; None for a new one.
    base: object | None = None
    # A prefilled draft (promotion, duplicate) is unsaved work before any edit.
    prefilled: bool = False
    read_only: str = ""
    error: str = ""
    error_fields: tuple[str, ...] = ()

    @property
    def dirty(self) -> bool:
        return not self.read_only and (self.prefilled or dict(self.fields) != dict(self.initial))

    def with_field(self, name: str, value: object) -> Draft:
        if name not in self.fields:
            raise KeyError(f"unknown draft field: {name!r}")
        return replace(
            self,
            fields={**self.fields, name: value},
            error="",
            error_fields=tuple(value for value in self.error_fields if value != name),
        )

    def failed(self, message: str, fields: tuple[str, ...] = ()) -> Draft:
        return replace(self, error=message, error_fields=fields)


@dataclass(frozen=True)
class RecordAction:
    """One thing the user can do to the selected record."""

    id: str
    label: str
    enabled: bool = True
    # Shown for confirmation before the action runs; empty runs at once.
    confirm: str = ""


@dataclass(frozen=True)
class CorrectionHistory:
    """Read-only dialog outcomes, automatic applications and context evidence."""

    dialog_counts: tuple[tuple[str, int], ...]
    applied_automatically: int
    context: tuple[tuple[str, ...], ...]
    context_help: str


@dataclass(frozen=True)
class EditorView:
    """What the editor pane shows for one tab."""

    title: str = ""
    subtitle: str = ""
    draft: Draft | None = None
    categories: tuple[Category, ...] = ()
    actions: tuple[RecordAction, ...] = ()
    # Read-only explanation lines under the fields.
    notes: tuple[str, ...] = ()
    history: CorrectionHistory | None = None
    # While nothing is selected: how this tab's entries come about.
    help: str = ""


@dataclass(frozen=True)
class DerivedCategory(Category):
    """A group a tab computes; it has no stored id to validate and cannot be edited."""

    def __post_init__(self) -> None:
        return None

    @property
    def editable(self) -> bool:
        return False


def derived_category(category_id: str, label: str) -> Category:
    return DerivedCategory(f"derived:{category_id}", label, "shipped")


@dataclass(frozen=True)
class SaveOutcome:
    """What a worker save returns: the record to select and what to tell the user."""

    ref: RecordRef | None
    message: str = "Saved."
    warning: str = ""
    # A correction whose promotion saved but whose disable must be retried.
    retry_disable: str = ""
    # For edits that wait for Apply: what is saved now, known before the
    # asynchronous refresh, so closing right after a save still applies it.
    saved_digest: str | None = None


@dataclass(frozen=True)
class BuiltinState:
    """What the user did to a built-in entry; it may be both at once."""

    customized: bool
    disabled: bool

    def label(self, noun: str, detail: str = "") -> str:
        """Name the entry by its state; disabled says the most."""

        state = "disabled" if self.disabled else "customized" if self.customized else detail
        return f"{noun} ({state})" if state else noun

    @property
    def tags(self) -> frozenset[str]:
        return frozenset({
            "builtin",
            *(["customized"] if self.customized else []),
            *(["disabled"] if self.disabled else []),
        })


def builtin_actions(name: str, state: BuiltinState) -> tuple[RecordAction, ...]:
    """A built-in entry is never deleted: it is disabled, and edits can be undone."""

    toggle = (
        RecordAction("enable", "Enable")
        if state.disabled
        else RecordAction("disable", "Disable")
    )
    if not state.customized:
        return (toggle,)
    return (
        toggle,
        RecordAction(
            "restore",
            "Restore default",
            confirm=f"Restore the built-in {name!r} to its default and discard my changes to it?",
        ),
    )


def user_actions(draft: Draft, confirm: str) -> tuple[RecordAction, ...]:
    saved = draft.ref is not None
    return (
        RecordAction("duplicate", "Duplicate", enabled=saved),
        RecordAction("delete", "Delete", enabled=saved, confirm=confirm),
    )


__all__ = [
    "ALL_FILTER",
    "BuiltinState",
    "CategoryGroup",
    "CategoryListModel",
    "CorrectionHistory",
    "DerivedCategory",
    "Draft",
    "EditorView",
    "ListRow",
    "RecordAction",
    "RecordRef",
    "SaveOutcome",
    "builtin_actions",
    "derived_category",
    "user_actions",
]
