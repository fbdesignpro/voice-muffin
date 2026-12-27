# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Two harmless, independently renameable windows for application-switch smoke tests."""

import tkinter as tk
from tkinter import ttk


def populate(window: tk.Tk | tk.Toplevel, title: str) -> None:
    window.title(title)
    window.geometry("540x220")
    frame = ttk.Frame(window, padding=20)
    frame.pack(fill="both", expand=True)
    ttk.Label(frame, text="Window title (edit, then click Rename):").pack(anchor="w")
    name = tk.StringVar(window, value=title)
    ttk.Entry(frame, textvariable=name, width=60).pack(fill="x", pady=8)
    ttk.Button(frame, text="Rename", command=lambda: window.title(name.get())).pack(anchor="w")
    ttk.Label(frame, text="Focus this text box before remembering:").pack(anchor="w", pady=(12, 0))
    ttk.Entry(frame, width=60).pack(fill="x")


if __name__ == "__main__":
    root = tk.Tk()
    populate(root, "Fat G Main")
    other = tk.Toplevel(root)
    populate(other, "Fat G Other")
    other.geometry("540x220+700+200")
    root.mainloop()
