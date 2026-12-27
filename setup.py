# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import sys
from pathlib import Path

from setuptools import Extension, setup

ext_modules: list[Extension] = []

if sys.platform == "win32":
    ext_modules.append(
        Extension(
            "voice_muffin.platform.windows._hooks_native",
            sources=[
                "src/voice_muffin/platform/windows/_hooks_native.c",
                "src/voice_muffin/platform/windows/_hooks_callbacks.c",
            ],
            libraries=["user32"],
            optional=True,
        )
    )


def _data_file_groups(
    directory: str, *patterns: str
) -> list[tuple[str, list[str]]]:
    root = Path(directory)
    grouped: dict[str, list[str]] = {}
    for pattern in patterns or ("*.yaml",):
        for path in sorted(root.rglob(pattern)):
            destination = (root / path.relative_to(root).parent).as_posix()
            grouped.setdefault(destination, []).append(path.as_posix())
    return [(destination, sorted(paths)) for destination, paths in grouped.items()]


setup(
    ext_modules=ext_modules,
    data_files=[
        ("config", ["config/default.toml", "config/show-badge.png"]),
        ("packaging/windows", ["packaging/windows/VoiceMuffin.ico"]),
        ("manual", ["manual/reference-sheet.html"]),
        ("manual/assets", ["manual/assets/muffin.png"]),
        (
            "fonts",
            [
                "fonts/ProggyTiny.ttf",
                "fonts/ProggyTiny-LICENSE.txt",
                "fonts/NotoSansVM-Regular.ttf",
                "fonts/NotoSans-LICENSE.txt",
                "fonts/NotoSans-SOURCE.txt",
                "fonts/InterVM-Regular.ttf",
                "fonts/InterVM-Medium.ttf",
                "fonts/InterVM-SemiBold.ttf",
                "fonts/InterVM-Bold.ttf",
                "fonts/InterVM-Italic.ttf",
                "fonts/InterVM-BoldItalic.ttf",
                "fonts/Inter-LICENSE.txt",
                "fonts/Inter-SOURCE.txt",
            ],
        ),
        *_data_file_groups("config/applications"),
        *_data_file_groups("config/commands"),
        *_data_file_groups("config/directives"),
        *_data_file_groups("config/insertion"),
        *_data_file_groups("config/recognition"),
        # The common-word list ships beside the YAML catalogs as plain text.
        *_data_file_groups("config/transcription", "*.yaml", "*.txt"),
    ],
)
