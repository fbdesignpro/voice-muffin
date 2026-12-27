# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Measure the real Tk event loop without starting recognition or audio workers."""

from __future__ import annotations

import argparse
import json
import threading
import time
from dataclasses import replace
from typing import Any

import customtkinter as ctk

from voice_muffin.gui.logs import GuiLogRecord
from voice_muffin.gui.preferences import GuiPreferences
from voice_muffin.gui.presenter import Presenter
from voice_muffin.gui.shell import VoiceMuffinShell
from voice_muffin.runtime.explanation_gui import GuiExplanation, GuiLine, GuiSection


def sample_record(index: int) -> GuiLogRecord:
    """Exercise long, wrapped diagnostic rows without model-dependent fixtures."""
    sections = tuple(
        GuiSection(name, name.title(), "ok", "success", tuple(
            GuiLine(f"{name}.sample{row}", "detail", "ok", "info", f"Line {row}",
                    f"Exact diagnostic text for record {index}: "
                    + "recognized words and context " * 4, (), ())
            for row in range(5)
        )) for name in ("recognition", "context", "execution")
    )
    return GuiLogRecord(
        1, str(index), index, 1, f"Utterance {index}", len(f"Utterance {index}"),
        GuiExplanation(str(index), 1, True, "success", "success", False, (), sections),
        f"Exact copy evidence for {index}",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page", choices=("home", "debug"), default="debug")
    parser.add_argument("--cards", type=int, choices=range(11), default=10)
    args = parser.parse_args()
    # Construct only the view: a normal opaque window with no startup or workers.
    shell: Any = object.__new__(VoiceMuffinShell)
    ctk.CTk.__init__(shell)
    shell.withdraw()
    shell.title("Voice Muffin — layout measurement (closes automatically)")
    shell.protocol("WM_DELETE_WINDOW", shell.quit)
    shell._tk_thread_id = threading.get_ident()
    shell._preferences = GuiPreferences()
    shell._show_home_diagnostics = False
    shell._presenter = Presenter()
    shell._applied_options = {}
    shell._rendered_page = None
    shell._rendered_log_revisions = {}
    shell._rendered_log_rows = {}
    shell._log_cards = {}
    shell._log_feedback = {}
    shell.grid_columnconfigure(0, weight=1)
    shell.grid_rowconfigure(1, weight=1)
    shell._build_controls()
    shell._presenter.navigate_intent(args.page)
    shell._render_navigation(args.page)
    if args.page == "debug":
        shell._render_context_status()
    shell.geometry("1280x800")
    shell.deiconify()
    # Complete CTk's first-window handoff before mainloop; otherwise its
    # titlebar setup can restore the initially withdrawn state in this harness.
    shell.update()
    records = tuple(sample_record(i) for i in range(args.cards, 0, -1))
    metrics: dict[str, Any] = {"page": args.page, "cards": args.cards}
    gaps: list[float] = []
    width_changes: list[int] = []
    scroll = shell._home_page if args.page == "home" else shell._logs_scroll
    last_beat = time.perf_counter()
    measuring = False
    released = 0.0
    drag_started = 0.0
    target_window_width = 0
    target_viewport_width = 0
    last_geometry = time.perf_counter()
    layout = shell.__dict__.get("_layout")

    def heartbeat() -> None:
        nonlocal last_beat
        now = time.perf_counter()
        if measuring:
            gaps.append((now - last_beat) * 1000)
        last_beat = now
        if layout is not None:
            layout.pump()
        shell.after(20, heartbeat)

    def content_changed(event: Any) -> None:
        if measuring and (not width_changes or width_changes[-1] != event.width):
            width_changes.append(event.width)

    scroll.bind("<Configure>", content_changed, add="+")

    def geometry_changed(event: Any) -> None:
        nonlocal last_geometry
        last_geometry = time.perf_counter()

    shell.bind("<Configure>", geometry_changed, add="+")

    def after_settled(callback: Any) -> None:
        # Wait for native Configure events too, not just Python's idle queue.
        if (time.perf_counter() - last_geometry < 0.08
                or (layout is not None and layout._jobs)
                or scroll.winfo_width() != scroll._parent_canvas.winfo_width()):
            shell.after(20, lambda: after_settled(callback))
        else:
            shell.after_idle(callback)

    def finish() -> None:
        metrics["end_window_width"] = shell.winfo_width()
        metrics["end_content_width"] = scroll.winfo_width()
        metrics["width_commits"] = getattr(scroll, "width_commits", None)
        metrics["settle_quiet_ms"] = 80
        metrics["heartbeat_max_ms"] = round(max(gaps, default=0), 1)
        metrics["content_width_changes"] = max(0, len(width_changes) - 1)
        print(json.dumps(metrics, indent=2), flush=True)
        shell.quit()

    def timed_out() -> None:
        metrics["error"] = "Window geometry or layout did not settle within 30 seconds."
        finish()

    def measure_revision() -> None:
        record = records[0]
        changed = replace(record, revision=2, terminal_transcript="Changed title",
                          explanation=replace(record.explanation, revision=2))
        started = time.perf_counter()
        shell._render_log_records((changed, *records[1:]), ())
        shell.after(20, lambda: after_settled(lambda: revision_done(started)))

    def revision_done(started: float) -> None:
        metrics["revision_ms"] = round((time.perf_counter() - started) * 1000, 1)
        started = time.perf_counter()
        shell._render_log_records((sample_record(11), *records[:9]), ())
        shell.after(20, lambda: after_settled(lambda: insertion_done(started)))

    def insertion_done(started: float) -> None:
        metrics["new_card_ms"] = round((time.perf_counter() - started) * 1000, 1)
        shell.after(100, finish)

    def settled() -> None:
        nonlocal measuring
        metrics["release_to_idle_ms"] = round((time.perf_counter() - released) * 1000, 1)
        measuring = False
        if args.page == "debug" and records:
            shell.after(100, measure_revision)
        else:
            finish()

    def release() -> None:
        nonlocal released, last_geometry
        released = time.perf_counter()
        metrics["drag_to_release_ms"] = round((released - drag_started) * 1000, 1)
        metrics["heartbeat_while_held_max_ms"] = round(max(gaps, default=0), 1)
        last_geometry = released
        metrics["width_changes_while_held"] = max(0, len(width_changes) - 1)
        if layout is not None:
            layout.end_resize()
            layout.pump()
        shell.after(20, lambda: after_settled(settled))

    def release_when_resized() -> None:
        # geometry() requests are asynchronous. A real WM_EXITSIZEMOVE follows
        # the native window reaching its final size, not merely the last request.
        if (shell.winfo_width() != target_window_width
                or scroll._parent_canvas.winfo_width() != target_viewport_width):
            shell.after(20, release_when_resized)
        else:
            release()

    def drag() -> None:
        nonlocal measuring, last_beat, drag_started, target_window_width, target_viewport_width
        measuring = True
        last_beat = time.perf_counter()
        drag_started = last_beat
        width_changes.append(scroll.winfo_width())
        metrics["start_window_width"] = shell.winfo_width()
        metrics["start_content_width"] = scroll.winfo_width()
        metrics["start_width_commits"] = getattr(scroll, "width_commits", None)
        target_window_width = round(shell._apply_window_scaling(990))
        target_viewport_width = (
            scroll._parent_canvas.winfo_width() + target_window_width - shell.winfo_width()
        )
        if layout is not None:
            # Exercise the same pure-state gate as the native observer without
            # injecting user input. Native message delivery has a separate test.
            layout.native_available = True
            layout.begin_resize()
        for index in range(30):
            shell.after(index * 16, lambda w=1280 - index * 10: shell.geometry(f"{w}x800"))
        shell.after(600, release_when_resized)

    def populate() -> None:
        if args.page == "debug":
            shell._render_log_records(records, ())
        # CTk temporarily locks min/max sizes during its initial DPI handoff.
        # Start after that lock expires so every requested resize can take effect.
        shell.after(2500, drag)

    heartbeat()
    shell.after(30_000, timed_out)
    shell.after(500, populate)
    try:
        shell.mainloop()
    finally:
        shell.destroy()


if __name__ == "__main__":
    main()
