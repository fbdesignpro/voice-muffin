# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The themed dialogs and message boxes, and the framed fields inside them."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from tkinter import ttk
from typing import Any

import pytest

from tests.test_manager_presenter_m133 import hidden_root, shown_root
from voice_muffin.gui import messagebox


@pytest.fixture
def root() -> Iterator[Any]:
    window = shown_root()
    try:
        yield window
    finally:
        window.destroy()


def _dialog(root: Any) -> Any:
    return next(child for child in root.winfo_children() if isinstance(child, messagebox.MessageDialog))


def test_welcome_keeps_home_available_and_routes_each_shortcut(
    root: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import customtkinter as ctk

    from voice_muffin.gui.buttons import PillButton
    from voice_muffin.gui.fonts import initialize_gui_fonts
    from voice_muffin.gui.welcome import WelcomeDialog

    # The fallback font is narrower: only the shipped one shows whether the buttons fit.
    theme = ctk.ThemeManager.theme["CTkFont"]
    monkeypatch.setitem(theme, "family", theme["family"])
    initialize_gui_fonts(root)
    opened: list[str] = []
    dialog = WelcomeDialog(
        root, reference_sheet=lambda: opened.append("sheet"), manual=lambda: opened.append("manual"),
        discord=lambda: opened.append("discord"),
    )
    dialog.update()
    assert dialog.winfo_viewable() and root.grab_current() is None
    buttons = [
        widget for row in dialog.card.winfo_children()
        for widget in row.winfo_children() if isinstance(widget, PillButton)
    ]
    assert len(buttons) == 4
    card_right = dialog.card.winfo_rootx() + dialog.card.winfo_width()
    for button in buttons:
        assert button.winfo_ismapped() and button.winfo_width() >= button.winfo_reqwidth()
        # A row wider than the card keeps its full width and is cut off at the edge.
        assert button.winfo_rootx() + button.winfo_width() <= card_right
        button.invoke()
    assert opened == ["sheet", "manual", "discord"]
    assert not dialog.winfo_viewable()
    # Restoring the owner from the tray must not reopen a dismissed introduction.
    root.withdraw()
    root.update()
    root.deiconify()
    root.update()
    assert not dialog.winfo_viewable()


def _answer(root: Any, ask: Callable[[], object], act: Callable[[Any], None]) -> object:
    """Ask, and once the dialog is up act on it like the user."""

    seen: list[Any] = []
    failures: list[BaseException] = []

    def respond() -> None:
        dialog = _dialog(root)
        if not dialog.winfo_viewable() or dialog.grab_current() is None:
            root.after(10, respond)
            return
        seen.append(dialog)
        try:
            # A key generated before the focus change arrived would go nowhere.
            dialog.update()
            act(dialog)
        except BaseException as exc:  # noqa: BLE001
            # Tk only prints it, and the dialog would wait for an answer for ever.
            failures.append(exc)
            dialog.destroy()

    root.after(10, respond)
    answer = ask()
    if failures:
        raise failures[0]
    assert seen and not seen[0].winfo_exists()
    return answer


@pytest.mark.parametrize("key,expected", [
    ("<Return>", True), ("<Escape>", None), ("y", True), ("n", False), ("c", None),
])
def test_a_message_box_answers_to_the_keyboard(root: Any, key: str, expected: bool | None) -> None:
    def press(dialog: Any) -> None:
        dialog.event_generate(key)

    assert _answer(
        root, lambda: messagebox.askyesnocancel("Unsaved changes", "Save?", parent=root), press,
    ) is expected


def test_arrows_move_between_the_buttons_and_space_presses_one(root: Any) -> None:
    def press(dialog: Any) -> None:
        first, second = dialog._buttons
        assert dialog.focus_get() is first
        dialog._step(1)
        dialog.update()
        assert dialog.focus_get() is second
        dialog._step(1)
        dialog.update()
        assert dialog.focus_get() is first  # round again
        second.focus_force()
        dialog.update()
        second.event_generate("<space>")

    assert _answer(
        root, lambda: messagebox.askokcancel("Voice Muffin", "Restart?", parent=root), press,
    ) is False


def test_the_captions_x_cancels_and_an_earlier_grab_returns(root: Any) -> None:
    import customtkinter as ctk

    owner = ctk.CTkToplevel(root)
    owner.wait_visibility()
    owner.grab_set()

    def close(dialog: Any) -> None:
        dialog.tk.call(dialog.protocol("WM_DELETE_WINDOW"))

    def respond() -> None:
        dialog = next((child for child in owner.winfo_children()
                       if isinstance(child, messagebox.MessageDialog)), None)
        if dialog is None or not dialog.winfo_viewable():
            root.after(10, respond)
        else:
            close(dialog)

    root.after(10, respond)
    assert messagebox.askokcancel("Voice Muffin", "Restart?", parent=owner) is False
    assert owner.grab_current() is owner


def test_a_message_is_shown_whole_or_scrolls(root: Any) -> None:
    from voice_muffin.gui.plain_widgets import PlainLabel
    from voice_muffin.gui.text_fields import TextBox

    def check(dialog: Any) -> None:
        text = next(child for child in dialog.card.winfo_children() if type(child) is PlainLabel
                    and "settings" in child.cget("text"))
        assert text.winfo_width() >= text.winfo_reqwidth()
        assert text.winfo_height() >= text.winfo_reqheight()
        dialog.event_generate("<Return>")

    _answer(
        root, lambda: messagebox.showerror("Save", "settings.toml is in use.", parent=root), check,
    )

    def check_long(dialog: Any) -> None:
        box = next(child for child in dialog.card.winfo_children() if isinstance(child, TextBox))
        assert box.get("1.0", "end").strip() == ("word " * 900).strip()
        assert dialog.winfo_height() < dialog.winfo_screenheight()
        dialog.event_generate("<Return>")

    _answer(root, lambda: messagebox.showinfo("Long", ("word " * 900).strip(), parent=root), check_long)


def test_a_dialog_keeps_its_cards_size_whatever_surrounds_it() -> None:
    from voice_muffin.gui.dialogs import CardDialog

    root = shown_root()
    try:
        dialog = CardDialog(root, title="Size")
        dialog.open_over(root, 400, 200)
        dialog.wait_visibility()
        dialog.update()
        scale = dialog._get_window_scaling()
        for width, height in ((400, 200), (450, 260)):
            dialog.resize_card(width, height)
            dialog.update()
            assert abs(dialog.card.winfo_width() - width * scale) <= 2
            assert abs(dialog.card.winfo_height() - height * scale) <= 2
        dialog.destroy()
    finally:
        root.destroy()


@pytest.mark.parametrize("shown", ["later", "raised", "waited for"])
def test_a_dialog_opens_over_its_owner_however_it_is_shown(shown: str) -> None:
    from voice_muffin.gui.dialogs import CardDialog

    root = shown_root()
    try:
        root.geometry("420x260+260+200")
        root.update()
        dialog = CardDialog(root, title="Place")
        dialog.transient(root)
        dialog.open_over(root, 300, 160)
        # Waiting shows the window before its geometry is applied; its caption then kept
        # Windows' default corner position.
        if shown == "raised":
            dialog.lift()
        elif shown == "waited for":
            dialog.wait_visibility()
        dialog.update()
        for start, size in (("rootx", "width"), ("rooty", "height")):
            middles = [getattr(w, f"winfo_{start}")() + getattr(w, f"winfo_{size}")() / 2
                       for w in (root, dialog)]
            assert abs(middles[0] - middles[1]) <= 40 * dialog._get_window_scaling()
        dialog.destroy()
    finally:
        root.destroy()


def test_a_dialog_closed_before_it_appears_leaves_nothing_behind() -> None:
    from voice_muffin.gui.dialogs import CardDialog

    root = shown_root()
    try:
        errors: list[Any] = []
        root.tk.createcommand("bgerror", lambda *args: errors.append(args))
        dialog = CardDialog(root, title="Gone")
        dialog.open_over(root, 300, 160)
        dialog.destroy()
        root.update()
        assert errors == []
    finally:
        root.destroy()


def test_a_tables_headings_fill_the_top_of_its_rounded_frame() -> None:
    from voice_muffin.gui.cards import ListFrame
    from voice_muffin.gui.manager.widgets import Table

    root = shown_root()
    try:
        table = Table(root, (("Name", 100), ("Type", 100)), height=4)
        table.pack()
        root.update()
        frame = next(child for child in table.winfo_children() if isinstance(child, ListFrame))
        tree = table._tree
        _color, band = frame._band()
        inside = band - tree.winfo_y()
        # The band ends exactly where the first row begins.
        assert tree.identify_region(10, inside - 1) == "heading"
        assert tree.identify_region(10, inside) != "heading"
    finally:
        root.destroy()


def test_a_text_field_is_one_smooth_outline_with_ctks_own_behaviour() -> None:
    from voice_muffin.gui.text_fields import TextBox, TextEntry

    root = hidden_root()
    try:
        entry = TextEntry(root, placeholder_text="Search…")
        box = TextBox(root, height=60)
        for field in (entry, box):
            field.pack()
        root.update()
        for field in (entry, box):
            canvas = field._canvas
            assert canvas.find_withtag("face")
            assert all(canvas.itemcget(item, "state") == "hidden"
                       for part in ("inner_parts", "border_parts") for item in canvas.find_withtag(part))
        entry.insert(0, "words")
        box.insert("1.0", "lines")
        assert entry.get() == "words" and box.get("1.0", "end").strip() == "lines"
        before = entry._face
        entry._draw()
        assert entry._face is before  # an unchanged face is not painted again
    finally:
        root.destroy()


def test_native_lists_and_tables_follow_windows_into_dark_mode() -> None:
    import customtkinter as ctk

    from voice_muffin.gui.manager.widgets import CategoryTree, Table, TextListEditor, themed
    from voice_muffin.gui.theme import INK, SURFACE

    root = hidden_root()
    before = ctk.get_appearance_mode()
    try:
        ctk.set_appearance_mode("light")
        editor = TextListEditor(root, noun="word", on_change=lambda _values: None)
        table = Table(root, (("Name", 100),), height=3)
        tree = CategoryTree(
            root, on_record=lambda _ref: None, on_category=lambda _name: None,
            on_toggle=lambda _name, _open: None,
        )
        for mode in ("dark", "light"):
            ctk.set_appearance_mode(mode)
            root.update_idletasks()
            assert str(editor._list.cget("background")) == themed(SURFACE)
            assert str(editor._list.cget("foreground")) == themed(INK)
            for native in (table._tree, tree._tree):
                style = ttk.Style(root)
                assert style.lookup(native.cget("style"), "background") == themed(SURFACE)
                assert style.lookup(native.cget("style"), "foreground") == themed(INK)
    finally:
        ctk.set_appearance_mode(before)
        root.destroy()
