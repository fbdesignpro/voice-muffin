# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The per-profile lock that orders cooperating settings saves (M138)."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from voice_muffin.core.settings_lock import settings_lock_path, settings_writer_lock

_HOLDER = """
import sys
from pathlib import Path
from voice_muffin.core.settings_lock import settings_writer_lock

with settings_writer_lock(Path(sys.argv[1])):
    print("held", flush=True)
    sys.stdin.readline()
"""


def test_lock_lives_beside_the_data_folder_not_inside(tmp_path: Path) -> None:
    data_root = tmp_path / "Voice Muffin"

    location = settings_lock_path(data_root)

    assert location.parent == tmp_path
    assert location == settings_lock_path(tmp_path / "Voice Muffin")
    assert location != settings_lock_path(tmp_path / "Other")
    with settings_writer_lock(data_root):
        assert location.exists()
    # Taking the lock never creates the data folder itself.
    assert not data_root.exists()


def test_a_second_thread_waits_then_times_out(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    entered = threading.Event()
    release = threading.Event()

    def hold() -> None:
        with settings_writer_lock(data_root):
            entered.set()
            release.wait(timeout=5)

    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert entered.wait(timeout=5)
        with (
            pytest.raises(TimeoutError, match="in progress"),
            settings_writer_lock(data_root, timeout=0.1),
        ):
            pass
    finally:
        release.set()
        holder.join(timeout=5)

    with settings_writer_lock(data_root, timeout=1):
        pass


def test_another_process_holding_the_lock_blocks_a_save(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    environment = dict(os.environ)
    source = str(Path(__file__).resolve().parents[1] / "src")
    environment["PYTHONPATH"] = os.pathsep.join(
        part for part in (source, environment.get("PYTHONPATH", "")) if part
    )
    child = subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(data_root)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=environment,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "held"
        with (
            pytest.raises(TimeoutError, match="another Voice Muffin copy"),
            settings_writer_lock(data_root, timeout=0.2),
        ):
            pass
    finally:
        assert child.stdin is not None
        child.stdin.write("\n")
        child.stdin.flush()
        child.wait(timeout=10)

    with settings_writer_lock(data_root, timeout=2):
        pass
