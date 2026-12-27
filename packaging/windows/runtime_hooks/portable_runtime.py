# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

import os
import sys

# UI Automation workers require MTA, and comtypes reads this before its first
# automatic CoInitializeEx call. This hook runs before application imports.
sys.coinit_flags = 0

# The public Windows payload ships only the ordinary WASAPI-capable DLL.
# An inherited sounddevice preference must not select the excluded ASIO DLL.
os.environ.pop("SD_ENABLE_ASIO", None)

bundle_dir = getattr(sys, "_MEIPASS", None)
if bundle_dir is not None:
    os.environ["TCL_LIBRARY"] = os.path.join(bundle_dir, "_tcl_data")
    os.environ["TK_LIBRARY"] = os.path.join(bundle_dir, "_tk_data")
