# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import os
import sys
import threading
from collections import OrderedDict
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any, Protocol

from voice_muffin.phonetics.config import PhoneticsConfig

Phones = tuple[str, ...]
# eSpeak configuration and its C API have process-global state. Individual
# sessions may have different settings, so initialization is serialized too.
_NATIVE_LOCK = threading.RLock()


def _configure_worker(library: str, data: str) -> None:
    """Configure each child before Phonemizer unpickles its native wrapper."""
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    EspeakWrapper.set_library(library)
    if data:
        os.environ["ESPEAK_DATA_PATH"] = data


class PronunciationProvider(Protocol):
    @property
    def identity(self) -> str: ...

    def pronounce(self, words: Sequence[str]) -> tuple[Phones, ...]: ...


def native_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "phonetics" / "espeak-ng"
    return Path(__file__).resolve().parents[3] / "build" / "phonetics" / "espeak-ng"


class EspeakPronunciationProvider:
    """One lazy backend, with raw text offsets owned by the caller."""

    def __init__(self, config: PhoneticsConfig) -> None:
        self.config = config
        self._backend: Any = None
        self._identity = f"phonemizer:espeak:{config.language}"
        self._library = ""
        self._data = ""

    @property
    def identity(self) -> str:
        return self._identity

    def _initialize(self) -> None:
        from phonemizer.backend import EspeakBackend
        from phonemizer.backend.espeak.wrapper import EspeakWrapper

        root = native_root()
        library = self.config.library_path or os.environ.get("PHONEMIZER_ESPEAK_LIBRARY", "")
        data = self.config.data_path or os.environ.get("ESPEAK_DATA_PATH", "")
        if not library and (root / "libespeak-ng.dll").is_file():
            library = str(root / "libespeak-ng.dll")
        if not data and (root / "espeak-ng-data").is_dir():
            data = str(root / "espeak-ng-data")
        if library and not Path(library).is_file():
            raise RuntimeError(f"eSpeak library does not exist: {library}")
        if data:
            data_root = Path(data)
            if not (data_root / "phontab").is_file():
                data_root /= "espeak-ng-data"
            if not (data_root / "phontab").is_file():
                raise RuntimeError(f"eSpeak pronunciation data is missing: {data}")
            data = str(data_root.resolve())
        # Reset previous wrapper configuration and restore the environment after
        # initialization so one session's overrides cannot leak into the next.
        previous_data = os.environ.get("ESPEAK_DATA_PATH")
        EspeakWrapper.set_library(library or None)
        try:
            if data:
                # Phonemizer 3.3 has no data-path setter; eSpeak reads this at init.
                os.environ["ESPEAK_DATA_PATH"] = data
            self._backend = EspeakBackend(
                self.config.language, preserve_punctuation=False, with_stress=False,
                tie=False, language_switch="remove-flags", words_mismatch="ignore",
            )
            self._library = str(EspeakWrapper.library())
            self._data = str(self._backend._espeak.data_path)
            native_version = ".".join(map(str, self._backend._espeak.version))
            self._identity = f"phonemizer:{version('phonemizer')}:espeak:{native_version}:{self.config.language}"
        finally:
            if previous_data is None:
                os.environ.pop("ESPEAK_DATA_PATH", None)
            else:
                os.environ["ESPEAK_DATA_PATH"] = previous_data

    def pronounce(self, words: Sequence[str]) -> tuple[Phones, ...]:
        from joblib import parallel_config
        from phonemizer.separator import Separator

        if not words:
            return ()
        with _NATIVE_LOCK:
            if self._backend is None:
                self._initialize()
            # set_library is a class setting, absent in spawned children. The
            # initializer runs before unpickling; its arguments also identify pools.
            # Frozen executables use stdlib spawn, supported by freeze_support().
            backend = "multiprocessing" if getattr(sys, "frozen", False) else "loky"
            with parallel_config(backend=backend, initializer=_configure_worker,
                                 initargs=(self._library, self._data)):
                output = self._backend.phonemize(
                    list(words), separator=Separator(phone="|", word=" ", syllable=""),
                    strip=True, njobs=self.config.jobs,
                )
        # A phone may contain several Unicode code points (e.g. an affricate).
        # Discard only word separators, never split IPA into characters.
        return tuple(tuple(part for part in value.replace(" ", "|").split("|") if part)
                     for value in output)


class PronunciationService:
    """Session-owned cache and failure latch, shared across resolver clones."""

    def __init__(
        self, config: PhoneticsConfig | None = None,
        provider: PronunciationProvider | None = None,
    ) -> None:
        self.config = config or PhoneticsConfig()
        self.provider = provider or EspeakPronunciationProvider(self.config)
        self._cache: OrderedDict[tuple[str, str, str], Phones] = OrderedDict()
        # `_lock` guards only the cache and the failure latch, so a cached
        # lookup never waits on a running provider call (a lexicon proposal can
        # hold one for a cold native initialization). `_provider_lock`
        # serializes the provider itself, as the single lock used to.
        self._lock = threading.RLock()
        self._provider_lock = threading.Lock()
        self.failure: str | None = None

    def pronounce(self, words: Sequence[str]) -> tuple[Phones, ...]:
        spellings = tuple(word.casefold() for word in words)
        with self._lock:
            if self.failure is not None:
                raise RuntimeError(self.failure)
            identity = self.provider.identity
            if not self._missing(spellings, identity):
                return self._from_cache(spellings, {}, identity)
        with self._provider_lock:
            with self._lock:
                # Both checks repeat now that this caller owns the provider. The
                # call ahead of it may have failed, and the contract is one
                # provider attempt after a failure; or it may have filled these
                # words already.
                if self.failure is not None:
                    raise RuntimeError(self.failure)
                identity = self.provider.identity
                missing = self._missing(spellings, identity)
                if not missing:
                    return self._from_cache(spellings, {}, identity)
            try:
                fresh = self.provider.pronounce(missing)
                if len(fresh) != len(missing):
                    raise RuntimeError("pronunciation provider changed the input batch length")
            except Exception as exc:  # Provider failures disable this fallback, not exact commands.
                with self._lock:
                    self.failure = f"{type(exc).__name__}: {exc}"
                    raise RuntimeError(self.failure) from exc
            with self._lock:
                # Lazy initialization can refine the backend identity. Only this
                # path grows the cache, and it holds the provider lock, so no
                # cached word was evicted between the check and here.
                return self._from_cache(
                    spellings,
                    dict(zip(missing, fresh, strict=True)),
                    self.provider.identity,
                )

    def _missing(self, spellings: tuple[str, ...], identity: str) -> list[str]:
        return list(dict.fromkeys(
            word for word in spellings
            if (word, self.config.language, identity) not in self._cache
        ))

    def _from_cache(
        self, spellings: tuple[str, ...], values: dict[str, Phones], identity: str,
    ) -> tuple[Phones, ...]:
        result: list[Phones] = []
        for word in spellings:
            key = (word, self.config.language, identity)
            phones = values[word] if word in values else self._cache[key]
            self._cache[key] = phones
            self._cache.move_to_end(key)
            result.append(phones)
        while len(self._cache) > self.config.cache_size:
            self._cache.popitem(last=False)
        return tuple(result)
