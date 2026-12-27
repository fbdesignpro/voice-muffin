# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Native pointer evidence needed to bind chooser clicks to global input."""

from __future__ import annotations

import importlib
import importlib.util
import threading

import pytest

_NATIVE_NAME = "voice_muffin.platform.windows._hooks_native"
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec(_NATIVE_NAME) is None,
    reason="Windows native hook module absent",
)


def test_pointer_snapshot_captures_down_up_wheel_and_overflow() -> None:
    native = importlib.import_module(_NATIVE_NAME)
    if not hasattr(native, "pointer_snapshot"):
        pytest.skip("in-place native hook module is older than M131")
    marker = 0xA131
    handle = native._test_create_pump(marker)
    runner = threading.Thread(target=native.run_pump, args=(handle,), daemon=True)
    runner.start()
    try:
        assert native.wait_ready(handle, 1000) == native.READY_OK
        before = native.pointer_snapshot(handle)
        native._test_emit_pointer(handle, 1, 1, 101, 120, 140, 0)
        native._test_emit_pointer(handle, 2, 1, 102, 121, 141, 0)
        native._test_emit_pointer(handle, 3, 0, 103, 122, 142, 0)
        native._test_emit_pointer(handle, 1, 1, 104, 123, 143, marker)
        observed = native.pointer_snapshot(handle)
        assert observed["source_id"] == before["source_id"]
        assert observed["sequence"] == before["sequence"] + 3
        assert observed["counts"]["mouse_button"] == before["counts"]["mouse_button"] + 1
        assert observed["counts"]["mouse_wheel"] == before["counts"]["mouse_wheel"] + 1
        assert observed["events"][-3:] == (
            (observed["sequence"] - 2, 1, 1, 101, 120, 140),
            (observed["sequence"] - 1, 2, 1, 102, 121, 141),
            (observed["sequence"], 3, 0, 103, 122, 142),
        )
        for offset in range(130):
            native._test_emit_pointer(handle, 2, 1, 200 + offset, 0, 0, 0)
        bounded = native.pointer_snapshot(handle)
        assert len(bounded["events"]) == 128
        assert bounded["overflow"] == bounded["sequence"] - 128
        assert bounded["events"][0][0] == bounded["overflow"] + 1
    finally:
        native.stop(handle)
        runner.join(1)
        assert not runner.is_alive()
