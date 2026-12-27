# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared Windows release identity, without importing the optional SDK."""

import re

AUTHOR = "Francois Bertrand"
COPYRIGHT = f"Copyright © 2026 {AUTHOR} (fbdesignpro)"
PACK_ID = "fbdesignpro.VoiceMuffin"
UPDATE_URL = "https://github.com/fbdesignpro/voice-muffin"
CHANNEL = "win"
VELOPACK_VERSION = "1.2.161"
BUILD_SCHEMA = "voice-muffin.release-build.v1"


def is_pack_version(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(
        r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-dev\.\d{8}T\d{6}Z)?",
        value,
    ) is not None
