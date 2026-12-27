# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Suite-wide pytest hooks."""

from __future__ import annotations

import itertools
import os
import sys
import threading
import time
import traceback
from pathlib import Path

import pytest

# Short join so a worker that is already winding down does not count as leaked.
_LEAK_GRACE_SECONDS = 2.0
_USER_DATA_SEQUENCE = itertools.count()


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("voice-muffin")
    group.addoption(
        "--repeat-concurrency",
        action="store",
        default=1,
        type=int,
        help="Repeat only tests marked concurrency this many times.",
    )


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption("repeat_concurrency") < 1:
        raise pytest.UsageError("--repeat-concurrency must be at least 1")


@pytest.hookimpl(tryfirst=True)
def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Attach repetition only to concurrency tests before pytest-repeat expands cases."""
    count = metafunc.config.getoption("repeat_concurrency")
    if count == 1 or metafunc.definition.get_closest_marker("concurrency") is None:
        return
    if metafunc.definition.get_closest_marker("repeat") is not None:
        return
    # Global --count expands every test before -m can deselect it, consuming gigabytes in CI.
    metafunc.definition.add_marker(pytest.mark.repeat(count))


@pytest.fixture(scope="session")
def _user_data_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("user-data", numbered=False)


@pytest.fixture(autouse=True)
def _isolated_user_data(monkeypatch: pytest.MonkeyPatch, _user_data_root: Path):
    """Give each test its own empty user-data folder, never the developer's real one."""
    # Stores default to user_data_dir() (LOCALAPPDATA first): a remembered
    # application or lexicon entry there leaked into session tests. The folder
    # is not created here; every store creates its parents when it writes.
    folder = _user_data_root / str(next(_USER_DATA_SEQUENCE))
    monkeypatch.setenv("LOCALAPPDATA", str(folder))
    yield
    from voice_muffin.core.user_data import release_data_lock

    release_data_lock()


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    session.config._voice_muffin_exitstatus = int(exitstatus)  # type: ignore[attr-defined]


def pytest_unconfigure(config: pytest.Config) -> None:
    """Fail fast on leaked non-daemon threads instead of hanging interpreter exit.

    A leaked non-daemon thread blocks Python shutdown indefinitely, which in CI
    bills the full job timeout while looking like a passed run. Detect it after
    the terminal summary has printed, report every leaked thread's stack, and
    hard-exit: os._exit is required because a normal exit would block on the
    very threads being reported.
    """
    deadline = time.monotonic() + _LEAK_GRACE_SECONDS
    main_thread = threading.main_thread()
    leaked: list[threading.Thread] = []
    for thread in threading.enumerate():
        if thread is main_thread or thread.daemon:
            continue
        thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if thread.is_alive():
            leaked.append(thread)
    if not leaked:
        return
    frames = sys._current_frames()
    print(
        f"\nERROR: {len(leaked)} non-daemon thread(s) survived the test session "
        "and would hang interpreter exit:",
        file=sys.stderr,
        flush=True,
    )
    for thread in leaked:
        print(f"  leaked thread {thread.name!r} ident={thread.ident}", file=sys.stderr)
        frame = frames.get(thread.ident or -1)
        if frame is not None:
            traceback.print_stack(frame, file=sys.stderr)
    sys.stderr.flush()
    exitstatus = getattr(config, "_voice_muffin_exitstatus", 0)
    os._exit(exitstatus or 3)
