# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Turn one Tk key press into the chord syntax command packs use (`cs-tab`).

The Record button of a chord field listens to key presses inside its own
dialog only: no global hook, and the recorded combination is never sent.
"""

from __future__ import annotations

from voice_muffin.commands.chords import canonical_key_name

# Tk event.state bits on Windows; Alt is reported as 0x20000 there.
_SHIFT = 0x0001
_CONTROL = 0x0004
_ALT_BITS = (0x0008, 0x20000)

_MODIFIER_KEYSYMS = frozenset({
    "shift_l", "shift_r", "control_l", "control_r", "alt_l", "alt_r",
    "win_l", "win_r", "super_l", "super_r", "meta_l", "meta_r", "caps_lock",
})
_KEYSYMS = {
    "return": "enter",
    "kp_enter": "enter",
    "iso_left_tab": "tab",
    "prior": "pgup",
    "next": "pgdown",
    "delete": "del",
    "apostrophe": "quote",
    "bracketleft": "lbracket",
    "bracketright": "rbracket",
    "kp_add": "npadd",
    "kp_subtract": "npsub",
    **{f"kp_{value}": f"np{value}" for value in range(10)},
}


def chord_from_key(keysym: str, state: int) -> str | None:
    """The chord for a key press, or None for a bare modifier or an unknown key."""

    name = keysym.casefold()
    if name in _MODIFIER_KEYSYMS:
        return None
    try:
        key = canonical_key_name(_KEYSYMS.get(name, name))
    except ValueError:
        return None
    prefix = "".join(
        letter
        for letter, held in (
            ("c", bool(state & _CONTROL)),
            ("s", bool(state & _SHIFT)),
            ("a", any(state & bit for bit in _ALT_BITS)),
        )
        if held
    )
    return f"{prefix}-{key}" if prefix else key


__all__ = ["chord_from_key"]
