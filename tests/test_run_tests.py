# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import pytest

from voice_muffin.devtools import run_tests
from voice_muffin.devtools.private_desktop import PrivateDesktopError, run_on_private_desktop


def test_pytest_command_adds_isolated_paths_and_preserves_arguments(tmp_path: Path) -> None:
    command = run_tests._pytest_command(
        ("-m", "model", "tests/test_recognition_vosk.py"),
        tmp_path,
    )

    assert command[:3] == (sys.executable, "-m", "pytest")
    assert command[3:7] == (
        "--basetemp",
        str(tmp_path / "tmp"),
        "-o",
        f"cache_dir={tmp_path / 'cache'}",
    )
    assert command[7:] == ("-m", "model", "tests/test_recognition_vosk.py")


@pytest.mark.parametrize(
    "override",
    [
        ("--basetemp", "custom-temp"),
        ("--basetemp=custom-temp",),
    ],
)
def test_pytest_command_respects_explicit_basetemp(
    tmp_path: Path,
    override: tuple[str, ...],
) -> None:
    command = run_tests._pytest_command(override, tmp_path)

    assert str(tmp_path / "tmp") not in command
    assert command[-len(override) :] == override


@pytest.mark.parametrize(
    "override",
    [
        ("-o", "cache_dir=custom-cache"),
        ("-ocache_dir=custom-cache",),
        ("--override-ini=cache_dir=custom-cache",),
    ],
)
def test_pytest_command_respects_explicit_cache_dir(
    tmp_path: Path,
    override: tuple[str, ...],
) -> None:
    command = run_tests._pytest_command(override, tmp_path)

    assert f"cache_dir={tmp_path / 'cache'}" not in command
    assert command[-len(override) :] == override


def test_main_preserves_exit_code_and_cleans_temporary_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, Path] = {}

    def fake_run(
        command: Sequence[str],
        *,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        assert not check
        basetemp = Path(command[command.index("--basetemp") + 1])
        cache = Path(command[command.index("-o") + 1].removeprefix("cache_dir="))
        assert basetemp.parent == cache.parent
        assert basetemp.parent.is_dir()
        observed["root"] = basetemp.parent
        return subprocess.CompletedProcess(command, 7)

    monkeypatch.setattr(run_tests.subprocess, "run", fake_run)

    assert run_tests.main(("--show-windows", "tests/test_numbers.py")) == 7
    assert not observed["root"].exists()


def test_main_maps_keyboard_interrupt_to_conventional_exit_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def interrupt(
        command: Sequence[str],
        *,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        del command, check
        raise KeyboardInterrupt

    monkeypatch.setattr(run_tests.subprocess, "run", interrupt)

    assert run_tests.main(("--show-windows",)) == 130


# -- where the tests' windows go --------------------------------------------------------


class Launches:
    """Both ways of running a command, recorded; neither starts anything."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.hidden: list[tuple[str, ...]] = []
        self.shown: list[tuple[str, ...]] = []
        self.refusal: BaseException | None = None
        monkeypatch.setattr(run_tests, "_HIDES_WINDOWS", True)
        monkeypatch.setattr(run_tests, "run_on_private_desktop", self._hidden)
        monkeypatch.setattr(run_tests.subprocess, "run", self._shown)

    def _hidden(self, command: Sequence[str]) -> int:
        if self.refusal is not None:
            raise self.refusal
        self.hidden.append(tuple(command))
        return 3

    def _shown(
        self, command: Sequence[str], *, check: bool
    ) -> subprocess.CompletedProcess[str]:
        assert not check
        self.shown.append(tuple(command))
        return subprocess.CompletedProcess(command, 5)


@pytest.fixture
def launches(monkeypatch: pytest.MonkeyPatch) -> Launches:
    return Launches(monkeypatch)


def test_windows_stay_off_the_users_screen_by_default(launches: Launches) -> None:
    assert run_tests.main(("tests/test_numbers.py", "-q")) == 3
    (command,) = launches.hidden
    assert command[-2:] == ("tests/test_numbers.py", "-q")
    assert launches.shown == []


def test_windows_can_be_shown_and_pytest_never_sees_the_option(launches: Launches) -> None:
    assert run_tests.main(("-q", "--show-windows", "tests/test_numbers.py")) == 5
    (command,) = launches.shown
    assert command[-2:] == ("-q", "tests/test_numbers.py")
    assert launches.hidden == []


def test_after_the_separator_everything_is_pytests(launches: Launches) -> None:
    assert run_tests.main(("-q", "--", "--show-windows")) == 3
    assert launches.hidden[0][-3:] == ("-q", "--", "--show-windows")


def test_a_refused_desktop_runs_the_tests_once_and_says_so(
    launches: Launches, capsys: pytest.CaptureFixture[str]
) -> None:
    launches.refusal = PrivateDesktopError("creating a private desktop failed: denied")
    assert run_tests.main(("-q",)) == 5
    assert len(launches.shown) == 1 and launches.hidden == []
    assert "denied; the tests' windows will appear" in capsys.readouterr().err


def test_a_failure_after_the_start_never_runs_the_tests_again(launches: Launches) -> None:
    launches.refusal = OSError("lost after it started")
    with pytest.raises(OSError, match="lost after it started"):
        run_tests.main(("-q",))
    assert launches.shown == []


def test_an_interrupted_hidden_run_reports_the_conventional_code(launches: Launches) -> None:
    launches.refusal = KeyboardInterrupt()
    assert run_tests.main(("-q",)) == 130
    assert launches.shown == []


def test_other_systems_run_the_tests_in_the_ordinary_way(
    launches: Launches, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_tests, "_HIDES_WINDOWS", False)
    assert run_tests.main(("-q",)) == 5
    assert launches.hidden == []


# -- the desktop itself ---------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has them")
def test_a_private_desktop_is_refused_where_there_is_none() -> None:
    with pytest.raises(PrivateDesktopError):
        run_on_private_desktop((sys.executable, "-c", "pass"))


WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="private desktops are Windows only")
DESKTOP_NAME = """
import ctypes, sys
from ctypes import wintypes
user32, kernel32 = ctypes.WinDLL("user32"), ctypes.WinDLL("kernel32")
user32.GetThreadDesktop.restype = wintypes.HANDLE
user32.GetUserObjectInformationW.argtypes = (
    wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p)
name = ctypes.create_unicode_buffer(256)
needed = wintypes.DWORD()
user32.GetUserObjectInformationW(
    user32.GetThreadDesktop(kernel32.GetCurrentThreadId()), 2, name, 512, ctypes.byref(needed))
print(name.value, flush=True)
"""


def wrapped(*command: str) -> list[str]:
    """A process that runs `command` through the private desktop, as the wrapper does."""

    script = (
        "import sys\n"
        "from voice_muffin.devtools.private_desktop import run_on_private_desktop\n"
        "sys.exit(run_on_private_desktop(sys.argv[1:]))"
    )
    return [sys.executable, "-c", script, *command]


def completed(*command: str, stdin: str = "") -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        wrapped(*command), capture_output=True, text=True, input=stdin, timeout=60, check=False
    )
    if "PrivateDesktopError" in result.stderr:
        pytest.skip(f"no private desktop here: {result.stderr.strip().splitlines()[-1]}")
    return result


@WINDOWS
def test_each_run_gets_a_desktop_of_its_own() -> None:
    own = subprocess.run(
        [sys.executable, "-c", DESKTOP_NAME], capture_output=True, text=True, check=True
    ).stdout.strip()
    first = completed(sys.executable, "-c", DESKTOP_NAME).stdout.strip()
    second = completed(sys.executable, "-c", DESKTOP_NAME).stdout.strip()
    assert first.startswith("voice-muffin-tests-")
    assert len({own, first, second}) == 3


@WINDOWS
def test_processes_the_tests_start_are_hidden_with_them() -> None:
    nested = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {DESKTOP_NAME!r}])"
    assert completed(sys.executable, "-c", nested).stdout.startswith("voice-muffin-tests-")


@WINDOWS
def test_streams_arguments_and_the_exit_code_pass_through() -> None:
    script = (
        "import sys; print(sys.argv[1:]); print(input()); "
        "print('problem', file=sys.stderr); sys.exit(7)"
    )
    arguments = ["two words", 'a "quote"', "back\\slash\\", ""]
    result = completed(sys.executable, "-c", script, *arguments, stdin="typed\n")
    assert result.stdout.splitlines() == [repr(arguments), "typed"]
    assert "problem" in result.stderr
    assert result.returncode == 7


@WINDOWS
def test_streams_that_are_not_inheritable_pass_through_too() -> None:
    # A tool that starts the wrapper decides that, and its output must not be lost.
    script = (
        "import msvcrt, os, sys\n"
        "from voice_muffin.devtools.private_desktop import run_on_private_desktop\n"
        "for stream in (0, 1, 2):\n"
        "    os.set_handle_inheritable(msvcrt.get_osfhandle(stream), False)\n"
        "sys.exit(run_on_private_desktop(sys.argv[1:]))"
    )
    echo = "import sys; print(input()); print('problem', file=sys.stderr)"
    result = subprocess.run(
        [sys.executable, "-c", script, sys.executable, "-c", echo],
        capture_output=True, text=True, input="typed\n", timeout=60, check=False,
    )
    if "PrivateDesktopError" in result.stderr:
        pytest.skip("no private desktop here")
    assert result.stdout == "typed\n"
    assert result.stderr == "problem\n"


@WINDOWS
def test_a_command_that_cannot_start_has_not_run() -> None:
    with pytest.raises(PrivateDesktopError, match="starting the command failed"):
        run_on_private_desktop(("no-such-program-anywhere.exe",))


@WINDOWS
def test_ending_the_wrapper_ends_the_tests_with_it(tmp_path: Path) -> None:
    ready, alive = tmp_path / "ready", tmp_path / "alive"
    script = (
        "import pathlib, sys, time\n"
        "pathlib.Path(sys.argv[1]).write_text('x')\n"
        "time.sleep(4)\n"
        "pathlib.Path(sys.argv[2]).write_text('x')"
    )
    wrapper = subprocess.Popen(
        wrapped(sys.executable, "-c", script, str(ready), str(alive)),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    deadline = time.monotonic() + 30
    while not ready.exists() and wrapper.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    if not ready.exists():
        _out, error = wrapper.communicate(timeout=30)
        pytest.skip(f"no private desktop here: {error.decode(errors='replace')[-200:]}")
    # Ended as a task manager or an agent's timeout ends it: it cannot clean up.
    wrapper.kill()
    wrapper.communicate(timeout=30)
    time.sleep(5.5)
    # Invisible tests that outlived their wrapper could never be found or closed.
    assert not alive.exists()
