# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class PhoneticsConfig:
    enabled: bool = True
    language: str = "en-us"
    library_path: str = ""
    data_path: str = ""
    minimum_similarity: float = 0.80
    proximity_band: float = 0.05
    max_tokens: int = 16
    cache_size: int = 8192
    jobs: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("phonetics.enabled must be a boolean")
        for name in ("language", "library_path", "data_path"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"phonetics.{name} must be a string")
        if not self.language.strip():
            raise ValueError("phonetics.language must not be empty")
        for name in ("minimum_similarity", "proximity_band"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"phonetics.{name} must be a number")
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"phonetics.{name} must be between zero and one")
        if self.minimum_similarity == 0:
            raise ValueError("phonetics.minimum_similarity must be positive")
        for name in ("max_tokens", "cache_size", "jobs"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"phonetics.{name} must be an integer")
            if value <= 0:
                raise ValueError(f"phonetics.{name} must be positive")
