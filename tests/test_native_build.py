# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import importlib
import importlib.util
import sys

from voice_muffin.core.config import ContextConfig
from voice_muffin.platform.windows.executor import WindowsBackend

_NATIVE_MODULE = "voice_muffin.platform.windows._hooks_native"


def test_optional_native_hook_module_matches_the_host_platform() -> None:
    native_spec = importlib.util.find_spec(_NATIVE_MODULE)

    if native_spec is None:
        # A compiler-less Windows checkout is a supported local state. CI has a
        # separate native-required probe so an optional-build failure cannot hide.
        return

    assert sys.platform == "win32"
    native = importlib.import_module(_NATIVE_MODULE)
    assert native.READY_OK != native.READY_TIMEOUT
    assert issubclass(native.PumpBusyError, RuntimeError)
    handle = native.create_pump(1)
    native.stop(handle)
    assert native.wait_ready(handle, 0) == native.READY_STOPPED


def test_context_stack_construction_does_not_depend_on_native_module() -> None:
    backend = WindowsBackend(context_config=ContextConfig())

    assert backend.info().can_validate_active_window
    assert backend.info().supports_invalidation_hooks
