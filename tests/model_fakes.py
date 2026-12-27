# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stand-ins for local model trees in composition tests (CI carries no models)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from voice_muffin.core.config import AppConfig, SettingsLoad
from voice_muffin.core.model_paths import ModelLookupAttempt, ModelResolution
from voice_muffin.runtime import bootstrap

VOSK_TREE_FILES = (
    "am/final.mdl",
    "conf/mfcc.conf",
    "conf/model.conf",
    "graph/HCLG.fst",
    "graph/phones/word_boundary.int",
    "ivector/final.dubm",
    "ivector/final.ie",
    "ivector/final.mat",
    "ivector/global_cmvn.stats",
    "ivector/online_cmvn.conf",
    "ivector/splice.conf",
)
WHISPER_TREE_FILES = ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")


def complete_model_tree(path: Path, provider: str) -> Path:
    """Write a stand-in tree that passes the completeness check for `provider`."""

    names = VOSK_TREE_FILES if provider == "vosk" else WHISPER_TREE_FILES
    for name in names:
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"test")
    return path


def _present(configured: str, provider: Any) -> ModelResolution:
    path = Path(configured).expanduser()
    origin = "absolute" if path.is_absolute() else "working_directory"
    return ModelResolution(
        configured,
        provider,
        (ModelLookupAttempt(origin, path.absolute(), "selected"),),
    )


def assume_models_present(
    monkeypatch: pytest.MonkeyPatch,
    loader: Callable[..., object] | None = None,
) -> None:
    """Treat each configured model path as a complete tree and load it with `loader`.

    `loader` receives the configuration only, as the old one-argument fakes did.
    """

    def select(config: Any, options: Any) -> bootstrap.ModelSelection:
        quality = None
        if config.recognition.quality.enabled:
            definition = config.models.selected_definition
            quality = _present(config.models.selected_path, definition.provider_id)
        return bootstrap.ModelSelection(_present(config.models.vosk_small_path, "vosk"), quality)

    def load(config: Any, **_options: Any) -> object:
        return object() if loader is None else loader(config)

    monkeypatch.setattr(bootstrap, "_select_models", select)
    monkeypatch.setattr(bootstrap, "load_vosk_model", load)


def settings_for(config: AppConfig) -> SettingsLoad:
    """Wrap a prepared configuration as a load with no personal overlay."""

    return SettingsLoad(config, Path("config/default.toml"), b"", {}, None, "disabled")


def serve_config(
    monkeypatch: pytest.MonkeyPatch,
    config: AppConfig | Exception,
) -> None:
    """Make environment loads return `config`, or raise it when it is an exception."""

    def load(options: Any) -> SettingsLoad:
        del options
        if isinstance(config, Exception):
            raise config
        return settings_for(config)

    monkeypatch.setattr(bootstrap, "load_environment_settings", load)
