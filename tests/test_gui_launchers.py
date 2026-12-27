# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows source launchers")

_PROBE = """\
import ctypes
import json
import os
import sys
import time
from pathlib import Path

report = Path(os.environ["VOICE_MUFFIN_LAUNCH_REPORT"])
release = report.with_suffix(".release")
payload = {
    "argv": sys.argv[1:],
    "cwd": os.getcwd(),
    "executable": sys.executable,
    "console_window": ctypes.windll.kernel32.GetConsoleWindow(),
}
temporary = report.with_suffix(".tmp")
temporary.write_text(json.dumps(payload), encoding="utf-8")
temporary.replace(report)
deadline = time.monotonic() + 10
while not release.exists() and time.monotonic() < deadline:
    time.sleep(0.02)
report.with_suffix(".finished").touch()
"""


def _wait_for_file(path: Path) -> None:
    # The launcher is asynchronous; wait for evidence without starting the real GUI or models.
    deadline = time.monotonic() + 5
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert path.is_file(), f"launcher did not produce {path}"


def test_start_launchers_use_windowed_python_and_return_without_waiting(
    tmp_path: Path,
) -> None:
    # Exercise the real scripts with the repository's windowed interpreter and a harmless probe.
    repo_root = Path(__file__).resolve().parents[1]
    checkout = tmp_path / "checkout with spaces & punctuation"
    pythonw = checkout / ".venv/Scripts/pythonw.exe"
    pythonw.parent.mkdir(parents=True)
    shutil.copy2(Path(sys.executable).with_name("pythonw.exe"), pythonw)
    # setup-python runs pytest from a base install, where sys.prefix has no pyvenv.cfg.
    (checkout / ".venv/pyvenv.cfg").write_text(
        f"home = {sys.base_prefix}\n"
        "include-system-site-packages = false\n"
        f"version = {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}\n",
        encoding="utf-8",
    )
    config = checkout / "config" / "default.toml"
    config.parent.mkdir()
    config.write_text("# Launcher probe; no recognition is started.\n", encoding="utf-8")
    script = checkout / "start-gui.bat"
    shutil.copy2(repo_root / "start-gui.bat", script)

    source_root = checkout / "probe"
    for name in ("voice_muffin", "voice_muffin/platform", "voice_muffin/platform/windows"):
        package = source_root / name
        package.mkdir(parents=True, exist_ok=True)
        (package / "__init__.py").touch()
    (source_root / "voice_muffin/platform/windows/portable_entry.py").write_text(
        _PROBE, encoding="utf-8",
    )
    report = checkout / "launch-report.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(source_root)
    environment["VOICE_MUFFIN_LAUNCH_REPORT"] = str(report)
    extra_arguments = ["--dry-run", "--config", "override with spaces.toml"]
    command = [os.environ["COMSPEC"], "/d", "/c", "call", str(script), *extra_arguments]

    log = checkout / "launcher.log"
    try:
        # File-backed output cannot make a detached child keep communicate() waiting on a pipe.
        with log.open("w", encoding="utf-8") as output:
            completed = subprocess.run(
                command, cwd=tmp_path, env=environment, stdin=subprocess.DEVNULL,
                stdout=output, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW, timeout=5, check=False,
            )
        assert completed.returncode == 0, log.read_text(encoding="utf-8", errors="replace")
        _wait_for_file(report)
        payload = json.loads(report.read_text(encoding="utf-8"))
        assert payload["argv"] == ["--config", str(config), *extra_arguments]
        assert Path(payload["cwd"]) == checkout
        assert Path(payload["executable"]) == pythonw
        assert payload["console_window"] == 0
        assert not report.with_suffix(".finished").exists()
    finally:
        report.with_suffix(".release").touch()
        if report.exists():
            _wait_for_file(report.with_suffix(".finished"))
