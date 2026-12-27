# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

def pre_find_module_path(_hook_api):
    # A sandboxed Tcl probe can fail even when CPython's complete Windows Tcl/Tk
    # tree exists; the spec validates and collects that known layout directly.
    return None
