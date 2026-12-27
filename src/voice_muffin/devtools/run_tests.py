# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from voice_muffin.devtools.private_desktop import PrivateDesktopError, run_on_private_desktop

# The wrapper's own option; everything else belongs to pytest.
_SHOW_WINDOWS = "--show-windows"
_HIDES_WINDOWS: bool = sys.platform == "win32"
_INI_OVERRIDE_OPTIONS = frozenset({"-o", "--override-ini"})


def _has_basetemp_override(arguments: Sequence[str]) -> bool:
    for argument in arguments:
        if argument == "--":
            break
        if argument == "--basetemp" or argument.startswith("--basetemp="):
            return True
    return False


def _has_cache_dir_override(arguments: Sequence[str]) -> bool:
    for index, argument in enumerate(arguments):
        if argument == "--":
            break
        if argument in _INI_OVERRIDE_OPTIONS:
            if index + 1 < len(arguments) and _is_cache_dir_override(arguments[index + 1]):
                return True
            continue
        if argument.startswith("--override-ini="):
            if _is_cache_dir_override(argument.removeprefix("--override-ini=")):
                return True
            continue
        if argument.startswith("-o") and argument != "-o":
            value = argument.removeprefix("-o").removeprefix("=")
            if _is_cache_dir_override(value):
                return True
    return False


def _is_cache_dir_override(value: str) -> bool:
    name, separator, _ = value.partition("=")
    return bool(separator) and name.strip() == "cache_dir"


def _pytest_command(arguments: Sequence[str], run_root: Path) -> tuple[str, ...]:
    isolation_arguments: list[str] = []
    if not _has_basetemp_override(arguments):
        isolation_arguments.extend(("--basetemp", str(run_root / "tmp")))
    if not _has_cache_dir_override(arguments):
        isolation_arguments.extend(("-o", f"cache_dir={run_root / 'cache'}"))
    return (
        sys.executable,
        "-m",
        "pytest",
        *isolation_arguments,
        *arguments,
    )


def _split_show_windows(arguments: Sequence[str]) -> tuple[bool, tuple[str, ...]]:
    """Take the wrapper's option out; after `--` everything is pytest's."""

    end = arguments.index("--") if "--" in arguments else len(arguments)
    own = tuple(value for value in arguments[:end] if value != _SHOW_WINDOWS)
    return len(own) != end, (*own, *arguments[end:])


def _run(command: Sequence[str], *, show_windows: bool) -> int:
    if _HIDES_WINDOWS and not show_windows:
        try:
            return run_on_private_desktop(command)
        except PrivateDesktopError as exc:
            # Some security identities may not create a desktop. Nothing has run yet.
            print(
                f"run_tests: {exc}; the tests' windows will appear on the screen",
                file=sys.stderr,
                flush=True,
            )
    return subprocess.run(command, check=False).returncode


def main(arguments: Sequence[str] | None = None) -> int:
    show_windows, pytest_arguments = _split_show_windows(
        tuple(sys.argv[1:] if arguments is None else arguments)
    )
    with tempfile.TemporaryDirectory(
        prefix="voice-muffin-pytest-",
        ignore_cleanup_errors=True,
    ) as temporary_root:
        command = _pytest_command(pytest_arguments, Path(temporary_root))
        try:
            return _run(command, show_windows=show_windows)
        except KeyboardInterrupt:
            return 130


if __name__ == "__main__":
    raise SystemExit(main())
