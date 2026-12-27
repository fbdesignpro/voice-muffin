# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from voice_muffin.devtools import fetch_whisper_model


@pytest.fixture(autouse=True)
def tiny_pins(monkeypatch):
    base = fetch_whisper_model.BASE
    files = tuple(replace(f, size=len(f.name), sha256=sha256(f.name.encode()).hexdigest())
                  for f in base.files)
    monkeypatch.setattr(fetch_whisper_model, "BASE", replace(base, files=files))


def test_unknown_model_is_rejected_before_optional_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        fetch_whisper_model,
        "load_faster_whisper",
        lambda: pytest.fail("unknown model attempted an import or download"),
    )

    with pytest.raises(ValueError, match="Unknown Whisper model.*base.en"):
        fetch_whisper_model.fetch_model(
            "../../remote-model",
            models_root=tmp_path / "models" / "whisper",
        )


def test_fetch_writes_complete_model_only_under_whisper_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "models" / "whisper"
    calls: list[tuple[str, Path]] = []

    def download_model(model_name: str, *, revision: str, output_dir: str) -> None:
        assert revision == fetch_whisper_model.BASE.revision
        destination = Path(output_dir).resolve()
        calls.append((model_name, destination))
        destination.mkdir(parents=True)
        for name in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt"):
            (destination / name).write_text(name, encoding="utf-8")

    monkeypatch.setattr(
        fetch_whisper_model,
        "load_faster_whisper",
        lambda: SimpleNamespace(download_model=download_model),
    )

    destination = fetch_whisper_model.fetch_model("base.en", models_root=root)

    assert destination == (root / "base.en").resolve()
    assert calls == [("Systran/faster-whisper-base.en", destination)]
    assert destination.parent == root.resolve()
    assert not any(path.is_file() for path in tmp_path.iterdir())


def test_fetch_reports_incomplete_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def incomplete_download(_model_name: str, *, revision: str, output_dir: str) -> None:
        assert revision == fetch_whisper_model.SMALL.revision
        destination = Path(output_dir)
        destination.mkdir(parents=True)
        (destination / "model.bin").write_bytes(b"model")

    monkeypatch.setattr(
        fetch_whisper_model,
        "load_faster_whisper",
        lambda: SimpleNamespace(download_model=incomplete_download),
    )

    with pytest.raises(FileNotFoundError, match="tokenizer.json.*fetch_whisper_model"):
        fetch_whisper_model.fetch_model(
            "small.en",
            models_root=tmp_path / "models" / "whisper",
        )


def test_complete_existing_model_never_contacts_downloader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "models" / "whisper"
    destination = root / "base.en"
    destination.mkdir(parents=True)
    for name in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt"):
        (destination / name).write_text(name, encoding="utf-8")
    monkeypatch.setattr(
        fetch_whisper_model,
        "load_faster_whisper",
        lambda: pytest.fail("complete model attempted a provider or network load"),
    )

    assert fetch_whisper_model.fetch_model("base.en", models_root=root) == (
        destination.resolve()
    )
    (destination / "model.bin").write_bytes(b"wrong.bin")
    with pytest.raises(ValueError, match="move it aside.*hash_mismatch"):
        fetch_whisper_model.fetch_model("base.en", models_root=root)
