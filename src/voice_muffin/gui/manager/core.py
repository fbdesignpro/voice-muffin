# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The catalog-independent half of a manager presenter: tabs, drafts, guards, operations.

Every store call goes out as a worker action and comes back tagged with its
operation id. A completion that no longer belongs to the draft that asked for
it is dropped, and an automatic publication refreshes lists without touching a
draft the user has changed. A concrete manager supplies its tabs, how to read
its data, and its problems; everything it adds beyond that stays in its own
presenter.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Generic, Literal, TypeAlias, TypeVar, cast

from voice_muffin.authoring.records import FieldConflictError
from voice_muffin.authoring.service import AuthoringService
from voice_muffin.core.categories import GENERAL_CATEGORY_ID, Category
from voice_muffin.core.json_store import StoreChangedOnDiskError

from ..authoring_host import AuthoringResult, AuthoringUnavailableError
from .model import (
    ALL_FILTER,
    CategoryListModel,
    CorrectionHistory,
    Draft,
    EditorView,
    ListRow,
    RecordAction,
    RecordRef,
    SaveOutcome,
)
from .problem_model import (
    ApplySubject,
    LoadFailure,
    Problem,
    ProblemAction,
    describe_load_failure,
)

GuardChoice: TypeAlias = Literal["save", "discard", "stay"]
WorkerAction: TypeAlias = Callable[[AuthoringService], object]
Submit: TypeAlias = Callable[[WorkerAction], int | None]
DataT = TypeVar("DataT")

LOCKED = "Nothing can be saved on this tab until its problem is solved."


class EditorTab(Generic[DataT]):
    """How one catalog lists, edits, and saves; the subclasses own what it allows."""

    name: str
    can_add = True
    # The catalog whose categories this tab edits; None derives them.
    has_categories = True
    # False lists the entries without a heading: a tab with one fixed group has nothing to fold.
    group_headings = True
    can_test = True
    add_label = "Add entry"
    # What the editor's own save button calls a new entry; empty shows no button.
    save_noun = ""
    filters: tuple[tuple[str, str], ...] = ((ALL_FILTER, "All entries"),)
    # Field name to the words a validation message uses for it.
    field_words: Mapping[str, tuple[str, ...]] = MappingProxyType({})
    # The editor pane while nothing is selected; a tab whose entries are made
    # somewhere else, as by voice, says how there.
    help_title = "Select an entry"
    help_text = ""

    def ref(self, layer: str, entry_id: str) -> RecordRef:
        return RecordRef(self.name, layer, entry_id)

    def categories(self, data: DataT) -> tuple[Category, ...]:
        raise NotImplementedError

    def rows(self, data: DataT) -> tuple[ListRow, ...]:
        raise NotImplementedError

    def open(self, data: DataT, ref: RecordRef, serial: int) -> Draft | None:
        """A fresh draft of a stored record, or None when it no longer exists."""

        raise NotImplementedError

    def new(self, category: str, serial: int) -> Draft:
        raise NotImplementedError

    def save(self, draft: Draft) -> WorkerAction:
        raise NotImplementedError

    def save_label(self, draft: Draft) -> str:
        return f"Save new {self.save_noun}" if draft.ref is None else "Save changes"

    def actions(self, data: DataT, draft: Draft) -> tuple[RecordAction, ...]:
        raise NotImplementedError

    def run(self, action: str, data: DataT, draft: Draft) -> WorkerAction:
        raise KeyError(action)

    def title(self, draft: Draft) -> str:
        raise NotImplementedError

    def subtitle(self, data: DataT, draft: Draft) -> str:
        return ""

    def notes(self, data: DataT, draft: Draft) -> tuple[str, ...]:
        return ()

    def history(self, data: DataT, draft: Draft) -> CorrectionHistory | None:
        return None

    def test(self, draft: Draft | None, text: str) -> WorkerAction:
        raise KeyError("this tab has no test")

    def error_fields_of(self, error: Exception, message: str) -> tuple[str, ...]:
        """The draft fields a failed save is about: named by the error, else guessed."""

        fields = getattr(error, "fields", None)
        if isinstance(fields, tuple) and all(isinstance(value, str) for value in fields):
            return fields
        return self.error_fields(message)

    def error_fields(self, message: str) -> tuple[str, ...]:
        """Which fields a validation message is about, as far as it says."""

        lowered = message.casefold()
        return tuple(
            name
            for name, words in self.field_words.items()
            if any(word in lowered for word in words)
        )

    def category_action(
        self, kind: str, category_id: str, label: str, move_to: str | None
    ) -> WorkerAction:
        raise KeyError("this tab's categories are derived")


@dataclass
class DraftTabState:
    """One tab's list and draft."""

    items: CategoryListModel = field(default_factory=CategoryListModel)
    draft: Draft | None = None
    saving: bool = False
    # The draft is stale because its record is gone; saving will say so.
    removed: bool = False


ApplyState: TypeAlias = Literal["none", "unapplied", "applying", "error"]


@dataclass
class ManagerStateBase:
    active: str = ""
    # Saved configuration-scoped edits that recognition does not use yet.
    apply: ApplyState = "none"
    apply_error: str = ""
    status: str = ""
    warning: str = ""
    loading: bool = False
    # The last operation failed and Retry would run it again.
    can_retry: bool = False
    # A store file changed on disk and must be re-read before it can be saved.
    needs_reload: bool = False
    # Set while the user must choose what happens to an unsaved draft.
    guard: str = ""
    closed: bool = False
    # Set while there is nothing at all to show, because a source did not load.
    load_failure: LoadFailure | None = None


@dataclass
class _Operation:
    tab: str
    draft_serial: int | None
    succeeded: Callable[[object], None]
    kind: str
    valid: Callable[[], bool] | None = None


class DraftManagerPresenter(Generic[DataT]):
    """State machine behind a manager window; `changed` asks the view to render."""

    tab_names: tuple[str, ...]
    state: ManagerStateBase
    tab_states: Mapping[str, DraftTabState]
    tabs: Mapping[str, EditorTab[DataT]]
    # Operation kinds that mark the tab as saving until they end.
    _saving_kinds: frozenset[str] = frozenset(
        {"save", "delete", "disable", "enable", "restore"}
    )
    # Operation kinds whose failure is shown on the draft's fields.
    _draft_failure_kinds: frozenset[str] = frozenset({"save"})
    # Operation kinds whose answer means nothing once their draft is gone.
    _stale_kinds: frozenset[str] = frozenset()
    _failure_verbs: Mapping[str, str] = MappingProxyType(
        {"save": "Not saved", "refresh": "Could not load"}
    )
    # Set by a manager whose edits are configuration-scoped and wait for Apply.
    apply_subject: ApplySubject | None = None

    def __init__(
        self,
        submit: Submit,
        *,
        changed: Callable[[], None] = lambda: None,
        dismissed: set[str] | None = None,
        active_digest: Callable[[], str | None] = lambda: None,
        request_apply: Callable[[], bool] = lambda: False,
    ) -> None:
        self._submit = submit
        self._changed = changed
        # The identity recognition uses now; None while no runtime is loaded.
        self._active_digest = active_digest
        self._request_apply = request_apply
        # What a save just wrote, until the refresh after it brings fresh data.
        self._pending_digest: str | None = None
        # Set by Disable or Enable: apply as soon as the change is reread.
        self._apply_after_action = False
        # Owned by whoever outlives this window, so reopening it repeats nothing.
        self._dismissed: set[str] = set() if dismissed is None else dismissed
        self.data: DataT | None = None
        self._operations: dict[int, _Operation] = {}
        self._serial = 0
        self._guarded: Callable[[], None] | None = None
        self._retry: Callable[[], None] | None = None
        self._refreshing = False
        self._refresh_again = False

    # -- what a concrete manager supplies ---------------------------------------

    def _reader(self, reload_files: bool) -> WorkerAction:
        """The worker action that reads everything this manager shows."""

        raise NotImplementedError

    def _locked_tabs(self, data: DataT) -> frozenset[str]:
        """Tabs whose file did not load, so nothing may be written to them."""

        return frozenset()

    def _find_problems(self, data: DataT, dismissed: frozenset[str]) -> tuple[Problem, ...]:
        return ()

    def _problem_action(self, problem: Problem, action: ProblemAction) -> None:
        """Run a way out of a problem that only this manager knows."""

    def _after_loaded(self) -> None:
        """Called after every successful read, before a queued one starts."""

    def _saved_digest(self) -> str | None:
        """The identity of the saved configuration-scoped edits; None: nothing to apply."""

        return None

    def _special_action(self, action: str, draft: Draft) -> bool:
        """Start a record action this manager handles itself; False leaves it to the tab."""

        return False

    def _save_action(self, state: DraftTabState, draft: Draft) -> WorkerAction:
        return self.tab.save(draft)

    def _saved(self, state: DraftTabState) -> None:
        """A save of this tab's draft succeeded."""

    def _waits_for_apply(self, name: str) -> bool:
        """Whether the entries of tab `name` reach recognition only through Apply."""

        subject = self.apply_subject
        return subject is not None and name == subject.tab

    def _finished(self, name: str) -> None:
        """A save or action of `name` was reread and its record reopened."""

        apply_now, self._apply_after_action = self._apply_after_action, False
        if self.state.apply != "unapplied" or not self._waits_for_apply(name):
            return
        if apply_now:
            # Disable and Enable are finished choices, not drafts to review:
            # they take effect at once, as any other entry's do.
            self.apply()
            return
        self.state.status = "Saved — apply changes"

    def _actions_hidden(self, state: DraftTabState) -> bool:
        return False

    def _edited(self, name: str) -> None:
        """A draft field changed."""

    def _reset_draft_state(self, state: DraftTabState) -> None:
        state.removed = False

    # -- shorthands ----------------------------------------------------------

    @property
    def tab(self) -> EditorTab[DataT]:
        return self.tabs[self.state.active]

    @property
    def current(self) -> DraftTabState:
        return self.tab_states[self.state.active]

    @property
    def dirty(self) -> bool:
        draft = self.current.draft
        return draft is not None and draft.dirty

    @property
    def busy(self) -> bool:
        return any(value.saving for value in self.tab_states.values())

    @property
    def can_save(self) -> bool:
        draft = self.current.draft
        return (
            draft is not None
            and not self.current.saving
            and not self.locked
            and (draft.dirty or draft.ref is None)
        )

    def _is_locked(self, name: str) -> bool:
        return self.data is not None and name in self._locked_tabs(self.data)

    @property
    def locked(self) -> bool:
        """The active tab's file did not load, so nothing may be written to it."""

        return self._is_locked(self.state.active)

    def _refused(self, name: str | None = None) -> bool:
        if not self._is_locked(self.state.active if name is None else name):
            return False
        self.state.status = LOCKED
        self._changed()
        return True

    def entry_count(self) -> str:
        items = self.current.items
        shown = sum(len(group.rows) for group in items.groups())
        noun = "entry" if items.count == 1 else "entries"
        return (
            f"{items.count} {noun}"
            if shown == items.count or not (items.search.strip() or items.filter != ALL_FILTER)
            else f"{shown} of {items.count} {noun}"
        )

    def editor(self) -> EditorView:
        data, draft = self.data, self.current.draft
        if data is None:
            return EditorView(title="Loading…")
        if draft is None:
            return EditorView(
                title=self.tab.help_title, categories=self.tab.categories(data),
                help=self.tab.help_text,
            )
        tab = self.tab
        notes = tab.notes(data, draft)
        if self.current.removed:
            notes = ("This entry was removed elsewhere. Saving it will fail.", *notes)
        return EditorView(
            title=tab.title(draft),
            subtitle=tab.subtitle(data, draft),
            draft=draft,
            categories=tab.categories(data),
            actions=() if self._actions_hidden(self.current) else tab.actions(data, draft),
            notes=notes,
            history=tab.history(data, draft),
        )

    def problem(self) -> str:
        """What closes the active tab, in one line above its editor."""

        if not self.locked:
            return ""
        own = next((value for value in self.problems() if value.tab == self.state.active), None)
        return LOCKED if own is None else f"{own.title}. {LOCKED}"

    def problems(self) -> tuple[Problem, ...]:
        if self.data is None:
            return ()
        return self._find_problems(self.data, frozenset(self._dismissed))

    def run_problem_action(self, problem: Problem, action: ProblemAction) -> None:
        """Run one way out the view has already had confirmed.

        The list may have changed since it was painted, so only what is still
        offered runs. Opening a file or a folder is the view's own doing.
        """

        if not any(value.id == problem.id and action in value.actions for value in self.problems()):
            return
        if action.id == "reload":
            self.reload_files()
        elif action.id == "dismiss":
            self._dismissed.add(problem.id)
            self._changed()
        else:
            self._problem_action(problem, action)

    def _fix(
        self,
        tab: str,
        action: WorkerAction,
        report: Callable[[object], str],
    ) -> None:
        def done(value: object) -> None:
            self.state.status = report(value)
            self.refresh()

        self.state.status = "Working…"
        self._run(tab, action, "fix", done, None, None)

    @staticmethod
    def _started_over(backup: object) -> str:
        name = getattr(backup, "name", "")
        return f"Started over. The old file is kept as {name}." if name else "Started over."

    # -- loading ---------------------------------------------------------------

    def open(self) -> None:
        """Show the manager; the data arrives through the worker."""

        self.state.closed = False
        self.refresh()

    def refresh(self, *, reload_files: bool = False) -> None:
        """Re-read the stores; overlapping requests collapse into one more read."""

        if self.state.closed:
            return
        if self._refreshing and not reload_files:
            self._refresh_again = True
            return
        self._refreshing = True
        self.state.loading = self.data is None
        if not self._start(self._reader(reload_files), "refresh", self._loaded, serial=None):
            self._refreshing = False

    def reload_files(self) -> None:
        """Re-read every file from disk, keeping the draft for a later save."""

        self.state.needs_reload = False
        self.refresh(reload_files=True)
        self.state.status = "Reloading the files…"
        self._changed()

    def published(self) -> None:
        """A store published: an edit made here, elsewhere, or learned."""

        self.refresh()

    def _loaded(self, value: object) -> None:
        self._refreshing = False
        self.data = cast(DataT, value)
        self.state.loading = False
        self.state.load_failure = None
        if self.state.status in {"Reloading the files…", "Loading…"}:
            self.state.status = ""
        for name in self.tab_names:
            self._sync_tab(name)
        # The data now includes every save, so it says what is saved.
        self._pending_digest = None
        self._update_apply()
        self._after_loaded()
        if self._refresh_again:
            self._refresh_again = False
            self.refresh()

    def _sync_tab(self, name: str) -> None:
        assert self.data is not None
        tab, state = self.tabs[name], self.tab_states[name]
        state.items.set_contents(tab.categories(self.data), tab.rows(self.data))
        draft = state.draft
        if draft is None or draft.ref is None:
            return
        current = tab.open(self.data, draft.ref, draft.serial)
        state.removed = current is None
        if draft.dirty or state.saving:
            # The user's draft is never overwritten; Save merges field by field.
            return
        if current is None:
            state.draft = None
            return
        state.draft = replace(current, error=draft.error, error_fields=draft.error_fields)

    # -- navigation --------------------------------------------------------------

    def select_tab(self, name: str) -> None:
        if name == self.state.active:
            return

        def go() -> None:
            self.state.active = name
            self._clear_messages()

        self._leave_draft("switching tabs", go)

    def select(self, ref: RecordRef) -> None:
        draft = self.current.draft
        if draft is not None and draft.ref == ref:
            return
        self._leave_draft("selecting another entry", lambda: self._open(ref))

    def select_category(self, category_id: str) -> None:
        def choose() -> None:
            state = self.current
            state.items.selected_category = category_id
            state.items.selection = None
            state.draft = None
            self._reset_draft_state(state)
            self._clear_messages()

        # A category is a real selection, so the previous entry must not stay
        # highlighted or lose an unsaved edit without the usual question.
        self._leave_draft("selecting a category", choose)

    def toggle_category(self, category_id: str, expanded: bool) -> None:
        self.current.items.toggle(category_id, expanded)

    def set_search(self, text: str) -> None:
        self.current.items.search = text
        self._changed()

    def set_filter(self, tag: str) -> None:
        self.current.items.filter = tag
        self._changed()

    def request_close(self) -> None:
        def close() -> None:
            self.state.closed = True
            self.current.draft = None

        unsaved = next(
            (
                name
                for name in self.tab_names
                if (draft := self.tab_states[name].draft) is not None and draft.dirty
            ),
            None,
        )
        if unsaved is not None:
            # Show the draft the question is about.
            self.state.active = unsaved
        self._leave_draft("closing", close)

    def resolve_guard(self, choice: GuardChoice) -> None:
        """Answer Save, Discard, or Stay for the draft that blocked navigation."""

        proceed, self._guarded = self._guarded, None
        self.state.guard = ""
        if proceed is None or choice == "stay":
            self._changed()
            return
        if choice == "discard":
            self._discard()
            proceed()
            self._changed()
            return
        # Navigation continues only after the save is known to have succeeded.
        self.save(then=proceed)

    def _leave_draft(self, why: str, proceed: Callable[[], None]) -> None:
        if self.current.saving:
            self.state.status = "Wait for the save to finish."
            self._changed()
            return
        if self.dirty:
            self._guarded = proceed
            self.state.guard = why
            self._changed()
            return
        proceed()
        self._changed()

    def _open(self, ref: RecordRef) -> None:
        if self.data is None:
            return
        state = self.current
        state.draft = self.tab.open(self.data, ref, self._next_serial())
        state.items.selection = ref if state.draft is not None else None
        row = state.items.row(ref)
        state.items.selected_category = None if row is None else row.category
        self._reset_draft_state(state)
        self._clear_messages()

    def _discard(self) -> None:
        state = self.current
        draft = state.draft
        if draft is None:
            return
        if draft.ref is None:
            state.draft = None
        elif self.data is not None:
            state.draft = self.tab.open(self.data, draft.ref, self._next_serial())
        self._reset_draft_state(state)
        self._clear_messages()

    # -- drafts --------------------------------------------------------------------

    def edit(self, name: str, value: object) -> None:
        draft = self.current.draft
        if draft is None or draft.read_only or self.current.saving or self.locked:
            return
        if draft.fields.get(name) == value:
            return
        self.current.draft = draft.with_field(name, value)
        self._edited(name)
        self._changed()

    def add(self) -> None:
        if not self.tab.can_add or self.data is None or self._refused():
            return
        category = self._new_entry_category()

        def start() -> None:
            self.current.draft = self.tab.new(category, self._next_serial())
            self.current.items.selection = None
            self._reset_draft_state(self.current)
            self._clear_messages()

        self._leave_draft("adding an entry", start)

    def _new_entry_category(self) -> str:
        selected = self.current.items.selected_category
        known = {value.id for value in self.current.items.categories}
        return selected if selected in known and selected is not None else GENERAL_CATEGORY_ID

    def cancel(self) -> None:
        self._discard()
        self._changed()

    def save(self, *, then: Callable[[], None] | None = None) -> None:
        state = self.current
        draft = state.draft
        if draft is None or draft.read_only or state.saving or self._refused():
            return
        if draft.ref is not None and not draft.dirty:
            # An unchanged save would still publish an edit and close an open offer.
            self.state.status = "No changes to save."
            self._changed()
            return
        action = self._save_action(state, draft)
        name = self.state.active

        def saved(value: object) -> None:
            outcome = cast(SaveOutcome, value)
            state.saving = False
            self._note_saved(outcome)
            self._saved(state)
            # A partial success stays on screen instead of being navigated away.
            leaving = then is not None and not outcome.warning
            # The next refresh opens the stored record in place of the draft.
            state.draft = None if leaving else replace(
                draft, ref=outcome.ref, initial=draft.fields, prefilled=False,
                error="", error_fields=(),
            )
            self._finish(name, outcome, reopen=not leaving)
            if leaving and then is not None:
                then()

        state.saving = True
        self.state.status = "Saving…"
        self.state.warning = ""
        self._run(name, action, "save", saved, draft.serial, lambda: self.save(then=then))

    def run_action(self, action: str) -> None:
        """Run one record action the view has already had confirmed."""

        state, draft = self.current, self.current.draft
        if self.data is None or draft is None or state.saving:
            return
        offered = next((v for v in self.tab.actions(self.data, draft) if v.id == action), None)
        if offered is None or not offered.enabled or self._refused():
            return
        if action == "duplicate":
            self._leave_draft("duplicating", lambda: self._duplicate(draft))
            return
        if action in {"disable", "enable"}:
            # It reloads the record, so unsaved edits are asked about first.
            why = "disabling this entry" if action == "disable" else "enabling this entry"
            self._leave_draft(why, lambda: self._perform(action, draft))
            return
        if self._special_action(action, draft):
            return
        self._perform(action, draft)

    def _perform(self, action: str, draft: Draft) -> None:
        name, state = self.state.active, self.current

        def done(value: object) -> None:
            outcome = cast(SaveOutcome, value)
            state.saving = False
            state.draft = None
            self._apply_after_action = action in {"disable", "enable"}
            self._note_saved(outcome)
            self._finish(name, outcome, reopen=outcome.ref is not None)

        assert self.data is not None
        state.saving = True
        self.state.status = "Saving…"
        self._run(
            name, self.tab.run(action, self.data, draft), action, done, draft.serial,
            lambda: self._perform(action, draft),
        )

    def _duplicate(self, draft: Draft) -> None:
        self.current.draft = replace(
            draft, serial=self._next_serial(), ref=None, base=None, prefilled=True,
            read_only="", error="", error_fields=(),
        )
        self.current.items.selection = None
        self._reset_draft_state(self.current)
        self.state.status = "A copy, not saved yet. Change what must differ, then Save."

    # -- categories ----------------------------------------------------------------------

    def create_category(self, label: str) -> None:
        def done(value: object) -> None:
            self.current.items.selected_category = cast(str, value)

        self._category_operation("create", "", label.strip(), None, done)

    def rename_category(self, category_id: str, label: str) -> None:
        self._category_operation("rename", category_id, label.strip(), None)

    def delete_category(self, category_id: str, move_to: str | None = None) -> None:
        self._category_operation("delete", category_id, "", move_to)

    def category_size(self, category_id: str) -> int:
        groups = self.current.items.groups()
        return next((value.total for value in groups if value.category.id == category_id), 0)

    def move_entry(self, ref: RecordRef, category_id: str) -> None:
        """Move one stored entry without opening it or changing anything else about it."""

        self.state.status = "This entry's category cannot be changed here."
        self._changed()

    def _category_operation(
        self,
        kind: str,
        category_id: str,
        label: str,
        move_to: str | None,
        extra: Callable[[object], None] = lambda _value: None,
    ) -> None:
        name = self.state.active
        if not self.tab.has_categories or self._refused():
            return
        action = self.tab.category_action(kind, category_id, label, move_to)

        def done(value: object) -> None:
            extra(value)
            self.state.status = {
                "create": f"Category {label!r} created.",
                "rename": f"Category renamed to {label!r}.",
                "delete": "Category deleted.",
            }[kind]
            self.refresh()

        self._run(
            name, action, f"category_{kind}", done, None,
            lambda: self._category_operation(kind, category_id, label, move_to, extra),
        )

    # -- operations ----------------------------------------------------------------------------

    def retry(self) -> None:
        retry, self._retry = self._retry, None
        self.state.can_retry = False
        if retry is not None:
            retry()

    def on_result(self, result: AuthoringResult) -> None:
        """Route one finished operation, dropping any the draft has moved past."""

        operation = self._operations.pop(result.operation_id, None)
        if operation is None:
            return
        state = self.tab_states[operation.tab]
        stale = operation.draft_serial is not None and (
            state.draft is None or state.draft.serial != operation.draft_serial
        )
        if operation.kind == "refresh" and result.error is not None:
            self._refreshing = False
            self.state.loading = False
        if stale and operation.kind in self._stale_kinds:
            # An answer about a draft that is no longer open says nothing useful.
            return
        if operation.valid is not None and not operation.valid():
            return
        if result.error is not None:
            self._failed(operation, result.error)
        else:
            self._retry = None
            self.state.can_retry = False
            operation.succeeded(result.value)
        self._changed()

    def _failed(self, operation: _Operation, error: Exception) -> None:
        state = self.tab_states[operation.tab]
        message = error_text(error)
        if operation.kind in self._saving_kinds:
            state.saving = False
        draft = state.draft
        if draft is not None and operation.kind in self._draft_failure_kinds:
            fields = (
                error.fields
                if isinstance(error, FieldConflictError)
                else self.tabs[operation.tab].error_fields_of(error, message)
            )
            # The draft stays exactly as the user left it.
            state.draft = draft.failed(message, fields)
        self.state.needs_reload = isinstance(error, StoreChangedOnDiskError)
        self.state.can_retry = self._retry is not None and not self.state.needs_reload
        verb = self._failure_verbs.get(operation.kind, "Not changed")
        self.state.status = f"{verb}: {message}"
        if operation.kind == "refresh":
            self._retry = self.refresh
            self.state.can_retry = True
            if self.data is None:
                self.state.load_failure = describe_load_failure(error)
        if isinstance(error, AuthoringUnavailableError) and self._retry is not None:
            self.state.can_retry = True

    # -- apply -------------------------------------------------------------------------------

    @property
    def pending_apply(self) -> bool:
        """Saved edits wait for Apply (or the last apply of them failed)."""

        return self.state.apply in {"unapplied", "error"}

    def apply(self) -> None:
        """Ask for the environment reload that makes saved edits active."""

        if self.state.apply == "applying":
            return
        self.state.apply_error = ""
        if self._request_apply():
            self.state.apply = "applying"
        else:
            self.state.apply = "error"
            self.state.apply_error = (
                "Changes cannot be applied now. Load the runtime, or wait for it to be ready."
            )
        self._changed()

    def applied(self, error: str = "") -> None:
        """The reload ended; a failed one leaves the saved edits unapplied."""

        self.state.apply = "none"
        self.state.apply_error = error
        self._update_apply()
        if error:
            self.state.apply = "error"
        # The manager now borrows another service: reread through it.
        self.refresh()
        self._changed()

    def _note_saved(self, outcome: SaveOutcome) -> None:
        if outcome.saved_digest is not None:
            self._pending_digest = outcome.saved_digest
            self._update_apply()

    def _update_apply(self) -> None:
        if self.state.apply == "applying":
            return
        saved = self._pending_digest
        if saved is None:
            if self.data is None:
                return
            saved = self._saved_digest()
        active = self._active_digest()
        if saved is not None and active is not None and saved != active:
            # Digests are semantic, so an organizing edit never asks for a reload.
            self.state.apply = "error" if self.state.apply_error else "unapplied"
        else:
            self.state.apply = "none"
            self.state.apply_error = ""

    def _finish(self, name: str, outcome: SaveOutcome, *, reopen: bool) -> None:
        state = self.tab_states[name]
        self.state.status = outcome.message
        self.state.warning = outcome.warning
        self.state.needs_reload = False
        ref = outcome.ref if reopen else None

        def loaded(value: object) -> None:
            self._refreshing = False
            self._loaded(value)
            if ref is not None and (state.draft is None or not state.draft.dirty):
                assert self.data is not None
                state.draft = self.tabs[name].open(self.data, ref, self._next_serial())
                state.items.selection = ref if state.draft is not None else None
                state.items.reveal(ref)
            self._finished(name)

        if ref is None and reopen is False:
            state.items.selection = None
        self._refreshing = True
        if not self._start(self._reader(False), "refresh", loaded, serial=None):
            self._refreshing = False

    def _run(
        self,
        tab: str,
        action: WorkerAction,
        kind: str,
        succeeded: Callable[[object], None],
        serial: int | None,
        retry: Callable[[], None] | None,
        *,
        valid: Callable[[], bool] | None = None,
    ) -> None:
        self._retry = retry
        if not self._start(action, kind, succeeded, serial=serial, tab=tab, valid=valid):
            self.tab_states[tab].saving = False
            self.state.status = "Voice Muffin is closing."
        self._changed()

    def _start(
        self,
        action: WorkerAction,
        kind: str,
        succeeded: Callable[[object], None],
        *,
        serial: int | None,
        tab: str | None = None,
        valid: Callable[[], bool] | None = None,
    ) -> bool:
        operation_id = self._submit(action)
        if operation_id is None:
            return False
        self._operations[operation_id] = _Operation(
            self.state.active if tab is None else tab, serial, succeeded, kind, valid
        )
        return True

    def _next_serial(self) -> int:
        self._serial += 1
        return self._serial

    def _clear_messages(self) -> None:
        self.state.status = ""
        self.state.warning = ""
        self.state.can_retry = False
        self._retry = None


def error_text(error: Exception) -> str:
    if isinstance(error, KeyError):
        return str(error.args[0]) if error.args else "unknown entry"
    return str(error) or type(error).__name__


__all__ = [
    "LOCKED",
    "DraftManagerPresenter",
    "DraftTabState",
    "EditorTab",
    "GuardChoice",
    "ManagerStateBase",
    "Submit",
    "WorkerAction",
    "error_text",
]
