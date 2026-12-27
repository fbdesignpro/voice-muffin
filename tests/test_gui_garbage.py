# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Collection must never start inside a window procedure, where dropping a Tk image is fatal."""

from __future__ import annotations

import gc
from collections.abc import Iterator
from typing import Any

import pytest

from tests.test_manager_presenter_m133 import hidden_root
from voice_muffin.gui import garbage


@pytest.fixture(autouse=True)
def restored() -> Iterator[None]:
    enabled, thresholds = gc.isenabled(), gc.get_threshold()
    yield
    gc.set_threshold(*thresholds)
    (gc.enable if enabled else gc.disable)()


class _Timer:
    def __init__(self) -> None:
        self.scheduled: list[Any] = []

    def after(self, _delay: int, callback: Any) -> None:
        self.scheduled.append(callback)


def test_automatic_collection_is_off_only_while_the_gui_runs() -> None:
    gc.enable()
    with pytest.raises(RuntimeError), garbage.manual_collection():
        assert not gc.isenabled()
        raise RuntimeError("the window failed")
    assert gc.isenabled()

    gc.disable()
    with garbage.manual_collection():
        pass
    assert not gc.isenabled()


def test_the_oldest_due_generation_is_collected_but_a_full_one_only_now_and_then(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [1000.0]
    counts = [(0, 0, 0)]
    collected: list[int] = []
    monkeypatch.setattr(garbage.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(garbage.gc, "get_count", lambda: counts[0])
    monkeypatch.setattr(garbage.gc, "get_threshold", lambda: (700, 10, 10))
    monkeypatch.setattr(garbage.gc, "collect", collected.append)
    timer = _Timer()
    collector = garbage.TkGarbageCollector(timer)

    assert collector.collect_due() is None and collected == []
    counts[0] = (701, 0, 0)
    assert collector.collect_due() == 0
    counts[0] = (701, 11, 11)
    # Too soon after the start for a full one, so the next younger one runs.
    assert collector.collect_due() == 1
    clock[0] += garbage._FULL_INTERVAL_S
    assert collector.collect_due() == 2
    assert collector.collect_due() == 1
    assert collected == [0, 1, 2, 1]


def test_the_timer_keeps_running_and_frees_images_on_the_tk_thread() -> None:
    from PIL import Image, ImageTk

    root = hidden_root()
    try:
        with garbage.manual_collection():
            gc.collect()
            gc.set_threshold(50, 10, 10)
            names = set(root.tk.splitlist(root.tk.call("image", "names")))
            for _ in range(100):
                cycle: dict[str, Any] = {
                    "image": ImageTk.PhotoImage(Image.new("RGBA", (2, 2)), master=root)
                }
                cycle["self"] = cycle
            del cycle

            def leaked() -> set[str]:
                return set(root.tk.splitlist(root.tk.call("image", "names"))) - names

            assert len(leaked()) == 100
            timer = _Timer()
            garbage.TkGarbageCollector(timer)
            timer.scheduled.pop()()
            assert not leaked()
            assert len(timer.scheduled) == 1
    finally:
        root.destroy()
