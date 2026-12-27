# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from voice_muffin.devtools import prepare_phonetics


def test_manifest_rejects_missing_altered_and_extra_files(tmp_path: Path, monkeypatch) -> None:
    files = {"libespeak-ng.dll": b"dll", "espeak-ng-data/phontab": b"phones",
             "espeak-ng-data/en_dict": b"words",
             "sources/espeak-ng-1.52.0.tar.gz": b"espeak-source",
             "sources/phonemizer-3.3.0.tar.gz": b"phonemizer-source"}
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    monkeypatch.setattr(prepare_phonetics, "DOWNLOADS", {
        Path(name).name: ("https://example.invalid/source", hashlib.sha256(content).hexdigest())
        for name, content in files.items() if name.startswith("sources/")
    })
    manifest = {"files": {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}}
    (tmp_path / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert prepare_phonetics.verify_stage(tmp_path) == manifest
    native = tmp_path / "libespeak-ng.dll"
    native.write_bytes(b"different")
    with pytest.raises(RuntimeError, match="differs"):
        prepare_phonetics.verify_stage(tmp_path)
    native.unlink()
    with pytest.raises(RuntimeError, match="differs"):
        prepare_phonetics.verify_stage(tmp_path)
    native.write_bytes(b"dll")
    (tmp_path / "unexpected.dll").write_bytes(b"extra")
    with pytest.raises(RuntimeError, match="differs"):
        prepare_phonetics.verify_stage(tmp_path)


def test_native_command_repl_fixture_survives_legacy_redirected_console() -> None:
    root = Path(__file__).resolve().parents[1]
    if not (root / "build/phonetics/espeak-ng/libespeak-ng.dll").is_file():
        pytest.skip("run prepare_phonetics for native CLI integration")
    environment = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    completed = subprocess.run(
        [sys.executable, "-m", "voice_muffin.devtools.command_repl", "--context-json",
         "tests/fixtures/phonetic-selection-context.json", "--utterance", "select right"],
        cwd=root, env=environment, capture_output=True, timeout=30, check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode("utf-8", errors="replace")
    text = completed.stdout.decode("utf-8")
    assert "strategy=phonetic" in text
    assert "phonetic_text='write'" in text
    assert "phonetic_similarity=1.0" in text
    assert "Execution: success" in text
