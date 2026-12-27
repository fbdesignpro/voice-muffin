# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Closed catalog and lightweight installation checks for quality models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias, cast

from voice_muffin.core.model_paths import (
    ModelLookupAttempt,
    ModelSearchRoots,
    model_missing_components,
    resolve_model,
)

QualityModelId: TypeAlias = Literal[
    "vosk-big",
    "whisper-base",
    "whisper-small",
]
QualityProviderId: TypeAlias = Literal["vosk", "whisper"]
QualityModelPathField: TypeAlias = Literal[
    "vosk_big_path",
    "whisper_base_path",
    "whisper_small_path",
]

QUALITY_MODEL_IDS: tuple[QualityModelId, ...] = (
    "vosk-big",
    "whisper-base",
    "whisper-small",
)


@dataclass(frozen=True, slots=True)
class QualityModelDefinition:
    model_id: QualityModelId
    display_name: str
    provider_id: QualityProviderId
    path_field: QualityModelPathField
    fast_finalize_timeout_ms: int
    payload_finalize_timeout_ms: int
    # The language the model recognizes, as shown beside its name.
    language: str

    @property
    def menu_label(self) -> str:
        return f"{self.display_name} — {self.language}"


@dataclass(frozen=True, slots=True)
class QualityModelAvailability:
    model_id: QualityModelId
    display_name: str
    language: str
    configured_path: str
    available: bool
    missing_components: tuple[str, ...] = ()
    # The complete tree lookup chose, and every place it looked (M138 L4).
    selected_path: str | None = None
    attempts: tuple[ModelLookupAttempt, ...] = ()

    @property
    def menu_label(self) -> str:
        label = f"{self.display_name} — {self.language}"
        return label if self.available else f"{label} (not installed)"

    @property
    def detail(self) -> str:
        if self.available:
            return f"{self.display_name} is installed at {self.selected_path or self.configured_path}"
        if self.attempts:
            looked = "; ".join(f"{attempt.path}: {attempt.reason}" for attempt in self.attempts)
            return f"{self.display_name} is not installed ({self.configured_path}); looked in {looked}"
        missing = ", ".join(self.missing_components) or "required model files"
        return (
            f"{self.display_name} is not installed at {self.configured_path}; "
            f"missing: {missing}"
        )


# Every shipped model is English-only (Whisper ".en" and Vosk "en-us" builds).
QUALITY_MODELS: tuple[QualityModelDefinition, ...] = (
    QualityModelDefinition(
        "vosk-big",
        "Vosk Big",
        "vosk",
        "vosk_big_path",
        1_000,
        1_000,
        "English",
    ),
    QualityModelDefinition(
        "whisper-base",
        "Whisper Base",
        "whisper",
        "whisper_base_path",
        1_000,
        1_000,
        "English",
    ),
    QualityModelDefinition(
        "whisper-small",
        "Whisper Small",
        "whisper",
        "whisper_small_path",
        3_000,
        3_000,
        "English",
    ),
)
_QUALITY_MODELS_BY_ID = {
    definition.model_id: definition for definition in QUALITY_MODELS
}


def normalize_quality_model_id(value: object) -> QualityModelId:
    if not isinstance(value, str):
        raise TypeError("models.quality_model must be a string")
    if value not in _QUALITY_MODELS_BY_ID:
        expected = ", ".join(QUALITY_MODEL_IDS)
        raise ValueError(f"models.quality_model must be one of: {expected}")
    return cast(QualityModelId, value)


def quality_model_definition(model_id: QualityModelId) -> QualityModelDefinition:
    return _QUALITY_MODELS_BY_ID[model_id]


def inspect_quality_model(
    definition: QualityModelDefinition,
    configured_path: str,
    roots: ModelSearchRoots | None = None,
) -> QualityModelAvailability:
    """Availability from the same ordered lookup the loaders use."""

    resolution = resolve_model(configured_path, definition.provider_id, roots,
                               managed=definition.model_id == "whisper-small")
    return QualityModelAvailability(
        model_id=definition.model_id,
        display_name=definition.display_name,
        language=definition.language,
        configured_path=configured_path,
        available=resolution.available,
        missing_components=resolution.missing_components,
        selected_path=None if resolution.path is None else str(resolution.path),
        attempts=resolution.attempts,
    )


def whisper_model_missing_components(model_dir: str | Path) -> tuple[str, ...]:
    """Return the local files missing from one faster-whisper model tree."""

    try:
        return model_missing_components("whisper", Path(model_dir).expanduser())
    except OSError as exc:
        return (f"access ({type(exc).__name__}: {exc})",)


__all__ = [
    "QUALITY_MODELS",
    "QUALITY_MODEL_IDS",
    "QualityModelAvailability",
    "QualityModelDefinition",
    "QualityModelId",
    "QualityProviderId",
    "inspect_quality_model",
    "normalize_quality_model_id",
    "quality_model_definition",
    "whisper_model_missing_components",
]
