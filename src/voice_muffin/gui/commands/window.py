# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The Commands window: macros, built-in actions and formatters over the shared chrome.

It renders presenter state and turns widget events into intents. It validates
nothing, reads no file, and calls no store: parts of a command are edited in
dialogs that return values, and the whole command is checked when it is saved.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

import customtkinter as ctk

from voice_muffin.commands.forms import (
    ACTION_FORMS,
    BUILTIN_ACTION_VERBS,
    MACRO_VERBS,
    SLOT_FORMS,
    STYLE_FIELDS,
    ActionDraft,
    EntryKind,
    SlotDraft,
    VariantDraft,
    builtin_action_hint,
    new_action,
    new_slot,
)

from ..buttons import PillButton
from ..dialogs import QuestionDialog
from ..fonts import heading_font
from ..layout import LayoutOptionMenu
from ..manager.base_window import MUTED_COLOR, ManagerWindowBase, draft_button_options
from ..manager.fields import FieldForm, set_menu
from ..manager.model import EditorView
from ..manager.widgets import ChoiceDialog, Table, TextDialog, apply_options
from ..text_fields import TextEntry
from ..theme import checkbox_options
from .dialogs import FormDialog, VariantDialog, pick_program
from .presenter import CommandsPresenter
from .tabs import TAB_DESCRIPTIONS, TAB_LABELS

_SYNTAX = "Parameter syntax   [optional]   (this | that)   <parameter>"
_RISKS = (("low", "Low"), ("medium", "Medium"), ("high", "High"))
_LISTENS = (("awake", "While listening"), ("asleep", "While asleep"), ("always", "Always"))
_SEQUENCES = (
    ("single_only", "Alone or first"),
    ("sequence_safe", "Anywhere in a sequence"),
    ("alone_only", "Only on its own"),
)


def _regrab(widget: Any) -> None:
    """A dialog opened from another dialog takes its grab; give it back afterwards."""

    top = widget.winfo_toplevel()
    if isinstance(top, QuestionDialog) and top.winfo_exists():
        top.grab_set()


def _parameters(slots: tuple[SlotDraft, ...]) -> dict[str, str]:
    return {slot.name: slot.type for slot in slots}


def _side_button(bar: Any, text: str, command: Callable[[], object]) -> PillButton:
    """One of the buttons stacked beside a table."""

    return PillButton(bar, text=text, width=84, height=26, command=command, outlined=True,
                      takefocus=False)


class ActionList(ctk.CTkFrame):
    """An ordered list of actions with buttons to add, edit, copy, remove and reorder."""

    def __init__(
        self,
        master: Any,
        on_change: Callable[[tuple[ActionDraft, ...]], None],
        verbs: frozenset[str] = frozenset(ACTION_FORMS),
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self._on_change = on_change
        # The kinds of step Add offers: a macro's own, never a built-in action.
        self._verbs = verbs
        self._actions: tuple[ActionDraft, ...] = ()
        self._parameters: Mapping[str, str] = {}
        self._enabled = False
        self.grid_columnconfigure(0, weight=1)
        self._table = Table(
            self, (("#", 30), ("Action", 190), ("Details", 260)), height=5,
            on_edit=self._edit,
        )
        self._table.grid(row=0, column=0, sticky="ew")
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=0, column=1, padx=(6, 0), sticky="n")
        self._buttons: list[PillButton] = []
        for row, (text, command) in enumerate(
            (
                ("Add", self._add),
                ("Edit", lambda: self._edit_selected()),
                ("Duplicate", self._duplicate),
                ("Remove", self._remove),
                ("Up", lambda: self._move(-1)),
                ("Down", lambda: self._move(1)),
            )
        ):
            button = _side_button(bar, text, command)
            button.grid(row=row, column=0)
            self._buttons.append(button)

    def render(
        self,
        actions: tuple[ActionDraft, ...],
        parameters: Mapping[str, str],
        enabled: bool,
    ) -> None:
        self._actions, self._parameters, self._enabled = actions, parameters, enabled
        self._table.render(
            tuple(
                (str(index + 1), action.form.label, action.summary())
                for index, action in enumerate(actions)
            )
        )
        for button in self._buttons:
            apply_options(button, state="normal" if enabled else "disabled")

    def _changed(self, actions: tuple[ActionDraft, ...], select: int | None = None) -> None:
        self._on_change(actions)
        if select is not None:
            self.after_idle(lambda: self._table.select(select))

    def _add(self) -> None:
        if not self._enabled:
            return

        def options(search: str) -> tuple[tuple[str, str], ...]:
            needle = search.casefold().strip()
            return tuple(
                (verb, f"{form.group}: {form.label}")
                for verb, form in sorted(
                    ACTION_FORMS.items(), key=lambda item: (item[1].group, item[1].label)
                )
                if verb in self._verbs and needle in f"{form.group} {form.label}".casefold()
            )

        verb = ChoiceDialog(
            self.winfo_toplevel(), title="Add an action", prompt="Which kind of action?",
            options=options,
        ).ask()
        _regrab(self)
        if verb is None:
            return
        action = new_action(verb)
        if action.form.fields:
            edited = self._dialog(action)
            if edited is None:
                return
            action = edited
        index = self._table.selected()
        at = len(self._actions) if index is None else index + 1
        self._changed((*self._actions[:at], action, *self._actions[at:]), at)

    def _dialog(self, action: ActionDraft) -> ActionDraft | None:
        values = FormDialog(
            self.winfo_toplevel(),
            title=action.form.label,
            fields=action.form.fields,
            values=action.values,
            parameters=self._parameters,
        ).ask_values()
        _regrab(self)
        return None if values is None else ActionDraft(action.verb, values)

    def _edit(self, index: int) -> None:
        if not self._enabled or not 0 <= index < len(self._actions):
            return
        action = self._actions[index]
        if not action.form.fields:
            return
        actions = self._actions
        edited = self._dialog(action)
        if edited is not None and self._actions == actions:
            self._changed((*actions[:index], edited, *actions[index + 1:]), index)

    def _edit_selected(self) -> None:
        index = self._table.selected()
        if index is not None:
            self._edit(index)

    def _duplicate(self) -> None:
        index = self._table.selected()
        if self._enabled and index is not None:
            actions = self._actions
            self._changed((*actions[: index + 1], actions[index], *actions[index + 1:]), index + 1)

    def _remove(self) -> None:
        index = self._table.selected()
        if self._enabled and index is not None:
            self._changed((*self._actions[:index], *self._actions[index + 1:]))

    def _move(self, step: int) -> None:
        index = self._table.selected()
        if not self._enabled or index is None or not 0 <= index + step < len(self._actions):
            return
        actions = list(self._actions)
        actions[index], actions[index + step] = actions[index + step], actions[index]
        self._changed(tuple(actions), index + step)


class SlotList(ctk.CTkFrame):
    """The command's parameters, each edited in its type's own dialog."""

    def __init__(
        self,
        master: Any,
        on_change: Callable[[tuple[SlotDraft, ...]], None],
        types: frozenset[str] = frozenset(SLOT_FORMS),
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self._on_change = on_change
        # The parameter types Add offers.
        self._types = types
        self._slots: tuple[SlotDraft, ...] = ()
        self._enabled = False
        self.grid_columnconfigure(0, weight=1)
        self._table = Table(
            self, (("Name", 110), ("Type", 170), ("Details", 200)), height=2,
            on_edit=self._edit,
        )
        self._table.grid(row=0, column=0, sticky="ew")
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=0, column=1, padx=(6, 0), sticky="n")
        self._buttons = [
            _side_button(bar, text, command)
            for text, command in (
                ("Add", self._add), ("Edit", self._edit_selected), ("Remove", self._remove)
            )
        ]
        for row, button in enumerate(self._buttons):
            button.grid(row=row, column=0)

    def render(self, slots: tuple[SlotDraft, ...], enabled: bool) -> None:
        self._slots, self._enabled = slots, enabled
        self._table.render(
            tuple((slot.name, SLOT_FORMS[slot.type].label, slot.summary()) for slot in slots)
        )
        for button in self._buttons:
            apply_options(button, state="normal" if enabled else "disabled")

    def _add(self) -> None:
        if not self._enabled:
            return
        name = TextDialog(
            self.winfo_toplevel(), title="Add a parameter",
            prompt="Parameter name, used as <name> in phrases and {name} in actions:",
        ).ask()
        if name is None or not (name := name.strip()):
            return
        kind = ChoiceDialog(
            self.winfo_toplevel(), title="Parameter type", prompt=f"What is <{name}>?",
            options=lambda search: tuple(
                (key, form.label) for key, form in SLOT_FORMS.items()
                if key in self._types and search.casefold().strip() in form.label.casefold()
            ),
        ).ask()
        if kind is None:
            return
        slot = new_slot(name, kind)
        if SLOT_FORMS[kind].fields:
            edited = self._dialog(slot)
            if edited is None:
                return
            slot = edited
        self._on_change((*self._slots, slot))

    def _dialog(self, slot: SlotDraft) -> SlotDraft | None:
        form = SLOT_FORMS[slot.type]
        values = FormDialog(
            self.winfo_toplevel(), title=f"<{slot.name}>: {form.label}",
            fields=form.fields, values=slot.values,
            note="For a choice, write one choice per line: spoken words = value.",
        ).ask_values()
        return None if values is None else SlotDraft(slot.name, slot.type, values)

    def _edit(self, index: int) -> None:
        if not self._enabled or not 0 <= index < len(self._slots):
            return
        slots = self._slots
        if not SLOT_FORMS[slots[index].type].fields:
            return
        edited = self._dialog(slots[index])
        if edited is not None and self._slots == slots:
            self._on_change((*slots[:index], edited, *slots[index + 1:]))

    def _edit_selected(self) -> None:
        index = self._table.selected()
        if index is not None:
            self._edit(index)

    def _remove(self) -> None:
        index = self._table.selected()
        if self._enabled and index is not None:
            self._on_change((*self._slots[:index], *self._slots[index + 1:]))


class VariantList(ctk.CTkFrame):
    """Per-application versions in order; the first whose conditions hold runs."""

    def __init__(
        self,
        master: Any,
        on_change: Callable[[tuple[VariantDraft, ...]], None],
        programs: Callable[[], tuple[str, ...]],
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self._on_change = on_change
        self._programs = programs
        self._variants: tuple[VariantDraft, ...] = ()
        self._parameters: Mapping[str, str] = {}
        self._enabled = False
        self.grid_columnconfigure(0, weight=1)
        self._table = Table(
            self, (("#", 30), ("When", 170), ("Actions", 280)), height=4, on_edit=self._edit
        )
        self._table.grid(row=0, column=0, sticky="ew")
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=0, column=1, padx=(6, 0), sticky="n")
        self._buttons = [
            _side_button(bar, text, command)
            for text, command in (
                ("Add", self._add), ("Edit", self._edit_selected), ("Remove", self._remove),
                ("Up", lambda: self._move(-1)), ("Down", lambda: self._move(1)),
            )
        ]
        for row, button in enumerate(self._buttons):
            button.grid(row=row, column=0)

    def render(
        self, variants: tuple[VariantDraft, ...], parameters: Mapping[str, str], enabled: bool
    ) -> None:
        self._variants, self._parameters, self._enabled = variants, parameters, enabled
        self._table.render(
            tuple(
                (str(index + 1), _when(variant), "; ".join(
                    f"{action.form.label}: {action.summary()}" if action.summary()
                    else action.form.label
                    for action in variant.actions
                ))
                for index, variant in enumerate(variants)
            )
        )
        for button in self._buttons:
            apply_options(button, state="normal" if enabled else "disabled")

    def _dialog(self, variant: VariantDraft) -> VariantDraft | None:
        return VariantDialog(
            self.winfo_toplevel(),
            variant=variant,
            parameters=self._parameters,
            programs=self._programs,
            action_list=lambda master, changed: ActionList(master, changed, MACRO_VERBS),
        ).ask_variant()

    def _add(self) -> None:
        if not self._enabled:
            return
        variant = self._dialog(VariantDraft("", "", (new_action("text"),)))
        if variant is not None:
            # A conditional version goes before Otherwise, which must stay last.
            variants = self._variants
            last = len(variants) - 1
            if variants and variants[last].unconditional and not variant.unconditional:
                self._on_change((*variants[:last], variant, variants[last]))
            else:
                self._on_change((*variants, variant))

    def _edit(self, index: int) -> None:
        if not self._enabled or not 0 <= index < len(self._variants):
            return
        variants = self._variants
        edited = self._dialog(variants[index])
        if edited is not None and self._variants == variants:
            self._on_change((*variants[:index], edited, *variants[index + 1:]))

    def _edit_selected(self) -> None:
        index = self._table.selected()
        if index is not None:
            self._edit(index)

    def _remove(self) -> None:
        index = self._table.selected()
        if self._enabled and index is not None:
            self._on_change((*self._variants[:index], *self._variants[index + 1:]))

    def _move(self, step: int) -> None:
        index = self._table.selected()
        if not self._enabled or index is None or not 0 <= index + step < len(self._variants):
            return
        variants = list(self._variants)
        variants[index], variants[index + step] = variants[index + step], variants[index]
        self._on_change(tuple(variants))
        self.after_idle(lambda: self._table.select(index + step))


def _when(variant: VariantDraft) -> str:
    if variant.unconditional:
        return "Otherwise"
    parts = []
    if variant.app:
        parts.append(f"program {variant.app}")
    if variant.window_title:
        parts.append(f"title has {variant.window_title.strip()!r}")
    return " and ".join(parts)


class _ProgramForm(FieldForm):
    """The shared fields plus a program name with a Pick… list."""

    def add_program(
        self, name: str, text: str, programs: Callable[[], tuple[str, ...]]
    ) -> None:
        self._label(name, text)
        holder = ctk.CTkFrame(self, fg_color="transparent")
        holder.grid_columnconfigure(0, weight=1)
        variable = ctk.StringVar(self)
        entry = TextEntry(holder, textvariable=variable)
        entry.grid(row=0, column=0, sticky="ew")
        variable.trace_add("write", lambda *_args: self._edit(name, variable.get()))
        button = PillButton(
            holder, text="Pick…", width=70, height=28, outlined=True, takefocus=False,
            command=lambda: self._pick(variable, programs),
        )
        button.grid(row=0, column=1, padx=(6, 0))

        def render(value: Any, enabled: bool) -> None:
            if variable.get() != value:
                variable.set(value)
            state = "normal" if enabled else "disabled"
            apply_options(entry, state=state)
            apply_options(button, state=state)

        self._place(holder)
        self._renderers[name] = render

    def _pick(self, variable: Any, programs: Callable[[], tuple[str, ...]]) -> None:
        chosen = pick_program(self.winfo_toplevel(), programs)
        if chosen is not None:
            variable.set(chosen)


class BuiltinActionPicker(ctk.CTkFrame):
    """Choose one of Voice Muffin's own actions and set its few options.

    Parameters and the settings an action requires follow from the choice
    (`commands.forms.builtin_action_fields`); nothing here is free-form.
    """

    def __init__(
        self, master: Any, choose: Callable[[str, Mapping[str, object] | None], None]
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self._choose = choose
        self._action: ActionDraft | None = None
        self._rendering = False
        self.grid_columnconfigure(1, weight=1)
        labels = {ACTION_FORMS[verb].label: verb for verb in BUILTIN_ACTION_VERBS}
        ctk.CTkLabel(self, text="Action", anchor="w").grid(
            row=0, column=0, padx=(0, 10), pady=4, sticky="w"
        )
        self._menu = LayoutOptionMenu(
            self, values=list(labels), command=lambda label: self._chosen(labels[label])
        )
        self._menu.grid(row=0, column=1, pady=4, sticky="w")
        # One small frame of options per action, built once and shown by turn.
        self._frames: dict[str, tuple[ctk.CTkFrame, dict[str, Callable[[object], None]]]] = {}
        for verb in BUILTIN_ACTION_VERBS:
            self._frames[verb] = self._build_options(verb)
        self._hint = ctk.CTkLabel(
            self, text="", anchor="w", justify="left", wraplength=520, text_color=MUTED_COLOR
        )

    def _build_options(
        self, verb: str
    ) -> tuple[ctk.CTkFrame, dict[str, Callable[[object], None]]]:
        frame = ctk.CTkFrame(self, fg_color="transparent")
        frame.grid_columnconfigure(1, weight=1)
        setters: dict[str, Callable[[object], None]] = {}
        row = 0
        for spec in ACTION_FORMS[verb].fields:
            if spec.kind == "parameter":
                continue  # always the action's own parameter
            ctk.CTkLabel(frame, text=spec.label, anchor="w").grid(
                row=row, column=0, padx=(0, 10), pady=4, sticky="w"
            )
            if spec.kind == "check":
                box = ctk.CTkCheckBox(frame, text="", **checkbox_options())
                box.configure(
                    command=lambda name=spec.name, box=box: self._option(name, bool(box.get()))
                )
                box.grid(row=row, column=1, pady=4, sticky="w")

                def set_check(value: object, box: ctk.CTkCheckBox = box) -> None:
                    if bool(box.get()) != bool(value):
                        (box.select if value else box.deselect)()

                setters[spec.name] = set_check
            else:
                values = {label: key for key, label in spec.choices}
                names = dict(spec.choices)
                menu = LayoutOptionMenu(
                    frame, values=list(values),
                    command=lambda label, name=spec.name, values=values: self._option(
                        name, values[label]
                    ),
                )
                menu.grid(row=row, column=1, pady=4, sticky="w")

                def set_choice(
                    value: object, menu: ctk.CTkOptionMenu = menu, names: dict[str, str] = names
                ) -> None:
                    set_menu(menu, names.get(str(value), str(value)))

                setters[spec.name] = set_choice
            row += 1
        return frame, setters

    def _chosen(self, verb: str) -> None:
        if not self._rendering and (self._action is None or verb != self._action.verb):
            self._choose(verb, None)

    def _option(self, name: str, value: object) -> None:
        if self._rendering or self._action is None:
            return
        self._choose(self._action.verb, {**self._action.values, name: value})

    def render(
        self, action: ActionDraft | None, slots: tuple[SlotDraft, ...], enabled: bool
    ) -> None:
        self._action = action
        self._rendering = True
        try:
            state = "normal" if enabled else "disabled"
            apply_options(self._menu, state=state)
            for verb, (frame, _setters) in self._frames.items():
                if action is None or verb != action.verb:
                    frame.grid_remove()
            if action is None or action.verb not in self._frames:
                return
            set_menu(self._menu, action.form.label)
            frame, setters = self._frames[action.verb]
            frame.grid(row=1, column=0, columnspan=2, sticky="ew")
            for name, set_value in setters.items():
                set_value(action.values.get(name))
            for child in frame.winfo_children():
                if isinstance(child, ctk.CTkOptionMenu | ctk.CTkCheckBox):
                    apply_options(child, state=state)
            hint = builtin_action_hint(action.verb, slots)
            apply_options(self._hint, text=hint)
            self._show_hint(bool(hint))
        finally:
            self._rendering = False

    def _show_hint(self, visible: bool) -> None:
        if visible:
            self._hint.grid(row=2, column=0, columnspan=2, pady=(2, 0), sticky="w")
        else:
            self._hint.grid_remove()


# Small enough that a macro and its Save row fit the standard window unscrolled.
_SECTION_GAP = 5


class _Editor(ctk.CTkFrame):
    """One tab's fields (macro, built-in action or formatter), with Save and Discard."""

    def __init__(self, master: Any, presenter: CommandsPresenter, layout: EntryKind) -> None:
        super().__init__(master, fg_color="transparent")
        self._presenter = presenter
        self._layout = layout
        self._advanced_open = False
        self.grid_columnconfigure(0, weight=1)
        build = {
            "macro": self._build_macro,
            "builtin_action": self._build_builtin_action,
            "formatter": self._build_formatter,
        }[layout]
        self._part = build(presenter)
        self._part["frame"].grid(row=0, column=0, sticky="ew")
        buttons = ctk.CTkFrame(self, fg_color="transparent")
        buttons.grid(row=1, column=0, pady=(_SECTION_GAP, 0), sticky="e")
        self._save = PillButton(buttons, text="", width=190, command=presenter.save,
                                outlined=True, takefocus=False)
        self._save.grid(row=0, column=0, padx=(0, 6))
        self._discard = PillButton(
            buttons, text="Discard changes", width=128, command=presenter.cancel,
            outlined=True, takefocus=False,
        )
        self._discard.grid(row=0, column=1)

    # -- building -------------------------------------------------------------------

    def _phrases(
        self, part: ctk.CTkFrame, presenter: CommandsPresenter, phrase_hint: str
    ) -> FieldForm:
        form = FieldForm(part, presenter.edit)
        form.grid(row=0, column=0, sticky="ew")
        form.add_category()
        form.add_list(
            "spoken", "Spoken phrases", phrase_hint,
            height=3, edit_button=True, reorder=True,
            edit_title="Edit spoken phrase", edit_prompt="Spoken phrase:", hint=_SYNTAX,
        )
        return form

    def _section_heading(self, parent: ctk.CTkFrame, text: str) -> ctk.CTkLabel:
        return ctk.CTkLabel(parent, text=text, anchor="w", height=22, font=heading_font(15))

    def _conditions(
        self, part: ctk.CTkFrame, presenter: CommandsPresenter, *, row: int, title: str
    ) -> FieldForm:
        section = ctk.CTkFrame(part, fg_color="transparent")
        section.grid(row=row, column=0, pady=(_SECTION_GAP, 0), sticky="ew")
        section.grid_columnconfigure(0, weight=1)
        self._section_heading(section, title).grid(row=0, column=0, sticky="w")
        form = _ProgramForm(section, presenter.edit)
        form.grid(row=1, column=0, sticky="ew")
        form.add_program("app", "Program (optional)", presenter.known_programs)
        form.add_text("window_title", "Window title contains (optional)")
        return form

    def _advanced(
        self, part: ctk.CTkFrame, presenter: CommandsPresenter, *, row: int, full: bool
    ) -> tuple[PillButton, FieldForm]:
        button = PillButton(
            part, text="Advanced ▸", width=110, height=26, command=self._toggle_advanced,
            outlined=True, takefocus=False,
        )
        button.grid(row=row, column=0, pady=(_SECTION_GAP, 0), sticky="w")
        advanced = FieldForm(part, presenter.edit)
        advanced.add_text("priority", "Priority")
        advanced.add_choice("risk", "Risk", _RISKS)
        advanced.add_choice("listens_when", "Works", _LISTENS)
        if full:
            advanced.add_check("window_precondition", "Needs a target window")
            advanced.add_check("auto_release", "Release held keys after")
        if self._layout == "macro":
            advanced.add_choice("sequence_policy", "In a sequence of commands", _SEQUENCES)
            advanced.add_check("requires_followup_observation", "Wait to observe its effect")
        advanced.grid(row=row + 1, column=0, pady=(4, 0), sticky="ew")
        advanced.grid_remove()
        return button, advanced

    def _build_macro(self, presenter: CommandsPresenter) -> dict[str, Any]:
        part = ctk.CTkFrame(self, fg_color="transparent")
        part.grid_columnconfigure(0, weight=1)
        form = self._phrases(
            part, presenter, 'Spoken form with parameters, e.g. "undo [<n>]"'
        )
        self._section_heading(part, "Parameters").grid(
            row=1, column=0, pady=(_SECTION_GAP, 0), sticky="w"
        )
        # Window names, document text and spelled letters only feed built-in actions.
        slots = SlotList(
            part, lambda value: presenter.edit("slots", value),
            frozenset({"integer", "choice", "dictation", "key_chord"}),
        )
        slots.grid(row=2, column=0, sticky="ew")
        variants_check = ctk.CTkCheckBox(
            part, text="Different actions per application", command=self._toggle_variants,
            **checkbox_options(),
        )
        variants_check.grid(row=4, column=0, pady=(0, 4), sticky="w")
        actions_label = self._section_heading(part, "Steps, in order")
        actions = ActionList(part, lambda value: presenter.edit("actions", value), MACRO_VERBS)
        variants_label = self._section_heading(
            part, "Versions, first match wins (Otherwise last)"
        )
        variants = VariantList(
            part, lambda value: presenter.edit("variants", value), presenter.known_programs
        )
        conditions = self._conditions(
            part, presenter, row=6, title="Restrict where this macro works (optional)"
        )
        advanced = self._advanced(part, presenter, row=7, full=True)
        return {
            "frame": part, "forms": (form, conditions, advanced[1]), "slots": slots,
            "variants_check": variants_check, "actions": (actions_label, actions),
            "variants": (variants_label, variants), "advanced": advanced,
        }

    def _build_builtin_action(self, presenter: CommandsPresenter) -> dict[str, Any]:
        part = ctk.CTkFrame(self, fg_color="transparent")
        part.grid_columnconfigure(0, weight=1)
        form = self._phrases(part, presenter, "What you say, as in go to sleep")
        picker = BuiltinActionPicker(part, presenter.set_builtin_action)
        picker.grid(row=1, column=0, pady=(10, 0), sticky="ew")
        conditions = self._conditions(
            part, presenter, row=2, title="Restrict where this action works (optional)"
        )
        # The settings an action needs follow from it, so only these stay open.
        advanced = self._advanced(part, presenter, row=3, full=False)
        return {
            "frame": part, "forms": (form, conditions, advanced[1]), "picker": picker,
            "advanced": advanced,
        }

    def _build_formatter(self, presenter: CommandsPresenter) -> dict[str, Any]:
        part = ctk.CTkFrame(self, fg_color="transparent")
        part.grid_columnconfigure(0, weight=1)
        form = FieldForm(part, presenter.edit)
        form.grid(row=0, column=0, sticky="ew")
        form.add_category()
        form.add_list(
            "spoken", "Spoken phrases", "What you say, ending in <dictation>: snake <dictation>",
            height=3, edit_button=True, reorder=True,
            edit_title="Edit spoken phrase", edit_prompt="Spoken phrase:",
        )
        for spec in STYLE_FIELDS:
            if spec.kind == "choice" and len(spec.choices) <= 3:
                form.add_radio(spec.name, spec.label, spec.choices)
            elif spec.kind == "choice":
                # Too many to fit side by side in the editor's width.
                form.add_choice(spec.name, spec.label, spec.choices)
            else:
                form.add_text(spec.name, spec.label)
        advanced = self._advanced(part, presenter, row=1, full=True)
        return {"frame": part, "forms": (form, advanced[1]), "advanced": advanced}

    # -- events ---------------------------------------------------------------------

    def _toggle_advanced(self) -> None:
        self._advanced_open = not self._advanced_open
        self._presenter._changed()

    def _toggle_variants(self) -> None:
        presenter = self._presenter
        draft = presenter.current.draft
        if draft is None:
            return
        fields = draft.fields
        if not fields["uses_variants"]:
            # The current steps become the version used everywhere else.
            presenter.edit("variants", (VariantDraft("", "", fields["actions"]),))
            presenter.edit("uses_variants", True)
            return
        variants = cast(tuple[VariantDraft, ...], fields["variants"])
        if len(variants) > 1:
            chosen = ChoiceDialog(
                self.winfo_toplevel(), title="One set of steps",
                prompt="Keep the steps of which version?",
                options=lambda _search: tuple(
                    (str(index), f"{index + 1}. {_when(value)}")
                    for index, value in enumerate(variants)
                ),
            ).ask()
            if chosen is None:
                presenter._changed()  # the check box goes back to on
                return
            keep = variants[int(chosen)]
        else:
            keep = variants[0] if variants else VariantDraft()
        presenter.edit("actions", keep.actions or (new_action("text"),))
        presenter.edit("uses_variants", False)

    # -- rendering ------------------------------------------------------------------

    def show(self, view: EditorView, enabled: bool) -> None:
        draft = view.draft
        assert draft is not None
        fields = draft.fields
        part = self._part
        for form in part["forms"]:
            form.show(view, enabled)
        button, advanced = part["advanced"]
        apply_options(button, text="Advanced ▾" if self._advanced_open else "Advanced ▸")
        if self._advanced_open:
            advanced.grid()
        else:
            advanced.grid_remove()
        if self._layout == "macro":
            self._show_macro(fields, enabled)
        elif self._layout == "builtin_action":
            actions = cast(tuple[ActionDraft, ...], fields.get("actions") or ())
            part["picker"].render(
                actions[0] if actions else None,
                cast(tuple[SlotDraft, ...], fields.get("slots") or ()),
                enabled,
            )
        apply_options(
            self._save,
            text=self._presenter.tab.save_label(draft),
            **draft_button_options("save", self._presenter.can_save),
        )
        editing = (draft.dirty or draft.ref is None) and not self._presenter.current.saving
        apply_options(self._discard, **draft_button_options("discard", editing))

    def _show_macro(self, fields: Mapping[str, Any], enabled: bool) -> None:
        part = self._part
        slots = cast(tuple[SlotDraft, ...], fields["slots"])
        parameters = _parameters(slots)
        part["slots"].render(slots, enabled)
        check = part["variants_check"]
        uses = bool(fields["uses_variants"])
        if bool(check.get()) != uses:
            (check.select if uses else check.deselect)()
        apply_options(check, state="normal" if enabled else "disabled")
        shown, hidden = (part["variants"], part["actions"]) if uses else (
            part["actions"], part["variants"]
        )
        for widget in hidden:
            widget.grid_remove()
        shown[0].grid(row=3, column=0, pady=(_SECTION_GAP, 0), sticky="w")
        shown[1].grid(row=5, column=0, sticky="ew")
        if uses:
            part["variants"][1].render(
                cast(tuple[VariantDraft, ...], fields["variants"]), parameters, enabled
            )
        else:
            part["actions"][1].render(
                cast(tuple[ActionDraft, ...], fields["actions"]), parameters, enabled
            )


class CommandsWindow(ManagerWindowBase):
    """The Commands manager: one resizable, modal window owned by the main window."""

    window_title = "Commands"
    search_placeholder = "Search phrases, ids, categories and actions"
    tab_labels = TAB_LABELS
    tab_descriptions = TAB_DESCRIPTIONS
    # A quarter wider than the other managers, and tall enough that a macro's
    # whole editor shows without scrolling (a smaller monitor still limits it).
    standard_size = (1350, 960)
    presenter: CommandsPresenter

    def __init__(self, master: Any, presenter: CommandsPresenter, **options: Any) -> None:
        super().__init__(master, presenter, **options)

    def _make_editor(self, name: str) -> _Editor:
        return _Editor(self._editor_host, self.presenter, self.presenter.tabs[name].entry)

    def _build_footer_buttons(self, bar: ctk.CTkFrame) -> None:
        self._apply = self._build_apply_button(bar, 3)

    def _footer_buttons(self) -> tuple[tuple[PillButton, bool], ...]:
        return (*super()._footer_buttons(), (self._apply, True))

    def _footer_warnings(self) -> list[str]:
        return [self.presenter.state.warning, *self._apply_warnings()]

    def _after_footer(self) -> None:
        self._enable(self._apply, self._apply_enabled())

    def _folder_path(self) -> Path | None:
        data = self.presenter.data
        return None if data is None else data.snapshot.path.parent


__all__ = ["ActionList", "CommandsWindow", "SlotList", "VariantList"]
