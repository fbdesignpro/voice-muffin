# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import ctypes
import secrets

_POINTER_BITS = ctypes.sizeof(ctypes.c_void_p) * 8


def generate_input_marker() -> int:
    """Return one nonzero random value that fits Windows ``ULONG_PTR``."""

    marker = 0
    while marker == 0:
        marker = secrets.randbits(_POINTER_BITS)
    return marker


__all__ = ["generate_input_marker"]
