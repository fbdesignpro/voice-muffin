# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Ordered, whole-tree lookup of local model folders (M138 layout contract L4).

A relative configured path is tried under each supplied root in order (the
personal data folder before the application folder); the first complete tree
wins. Default Small also considers a verified managed generation. Ordinary
flat trees stay structural. Lookup never downloads or merges trees.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypeAlias

from .model_catalog import SMALL, SMALL_DEFAULT
from .model_store import Lease, Store

ModelProvider: TypeAlias = Literal["vosk", "whisper"]
# `working_directory` is the existing rule for direct callers without roots.
ModelOrigin: TypeAlias = Literal["user", "application", "working_directory", "absolute"]
LookupResult: TypeAlias = Literal["missing", "incomplete", "inaccessible", "selected", "verification_pending"]

MODEL_DIRECTORY = "model directory"
_WHISPER_FILES = ("model.bin", "config.json", "tokenizer.json")
_WHISPER_VOCABULARY = "vocabulary.*"
# Core payloads of the two supported English Vosk layouts (small and big).
_VOSK_FILES = (
    "am/final.mdl",
    "conf/mfcc.conf",
    "conf/model.conf",
    "graph/phones/word_boundary.int",
    "ivector/final.dubm",
    "ivector/final.ie",
    "ivector/final.mat",
    "ivector/global_cmvn.stats",
    "ivector/online_cmvn.conf",
    "ivector/splice.conf",
)
_VOSK_COMBINED_GRAPH = "graph/HCLG.fst"
_VOSK_SPLIT_GRAPH = ("graph/HCLr.fst", "graph/Gr.fst", "graph/disambig_tid.int")


@dataclass(frozen=True, slots=True)
class ModelSearchRoots:
    """Where relative model paths are looked up, in order: personal, then application."""

    application: Path
    user: Path | None = None

    def __post_init__(self) -> None:
        for name in ("application", "user"):
            value = getattr(self, name)
            if value is not None and not Path(value).is_absolute():
                raise ValueError(f"model search root {name} must be absolute: {value}")

    def ordered(self) -> tuple[tuple[ModelOrigin, Path], ...]:
        user: tuple[tuple[ModelOrigin, Path], ...] = (
            () if self.user is None else (("user", self.user),)
        )
        return (*user, ("application", self.application))


@dataclass(frozen=True, slots=True)
class ModelLookupAttempt:
    origin: ModelOrigin
    path: Path
    result: LookupResult
    missing: tuple[str, ...] = ()
    error: str | None = None

    @property
    def reason(self) -> str:
        if self.result == "selected":
            return "complete"
        if self.error is not None:
            return self.error
        return "missing " + ", ".join(self.missing)


@dataclass(frozen=True, slots=True)
class ModelResolution:
    """Every place one configured model path was looked for, and the tree chosen."""

    configured: str
    provider: ModelProvider
    attempts: tuple[ModelLookupAttempt, ...]
    lease: Lease | None = field(default=None, compare=False, repr=False)

    @property
    def selected(self) -> ModelLookupAttempt | None:
        for attempt in self.attempts:
            if attempt.result == "selected":
                return attempt
        return None

    @property
    def path(self) -> Path | None:
        selected = self.selected
        return None if selected is None else selected.path

    @property
    def available(self) -> bool:
        return self.selected is not None

    @property
    def missing_components(self) -> tuple[str, ...]:
        """Ordered union of what every rejected candidate lacked."""

        if self.available:
            return ()
        missing: dict[str, None] = {}
        for attempt in self.attempts:
            for component in attempt.missing or (() if attempt.error is None else ("access",)):
                missing.setdefault(component, None)
        return tuple(missing)

    def failure_detail(self) -> str:
        """Name each attempted absolute path with what was wrong there."""

        return "; ".join(f"{attempt.path}: {attempt.reason}" for attempt in self.attempts)

    def require(self) -> Path:
        path = self.path
        if path is None:
            raise FileNotFoundError(
                f"{self.provider} model {self.configured!r} is not installed; "
                f"looked in {self.failure_detail()}"
            )
        return path


def default_small(configured: str) -> bool:
    return Path(os.path.normpath(configured)) == Path(SMALL_DEFAULT)


def resolve_model(
    configured: str,
    provider: ModelProvider,
    roots: ModelSearchRoots | None = None,
    *,
    use: bool = False,
    managed: bool = True,
) -> ModelResolution:
    """Try each candidate tree in order and stop at the first complete one."""

    expanded = Path(configured).expanduser()
    if os.name == "nt" and not expanded.is_absolute() and (expanded.drive or expanded.root):
        # "C:models" and "\\models" depend on a per-drive or current-drive state.
        return ModelResolution(configured, provider, (ModelLookupAttempt(
            "absolute", expanded, "inaccessible",
            error="ambiguous drive-relative Windows path; use a relative or full absolute path",
        ),))
    if expanded.is_absolute():
        candidates: list[tuple[ModelOrigin, Path, Path | None]] = [
            ("absolute", Path(os.path.normpath(expanded)), None)
        ]
    elif roots is None:
        cwd = Path.cwd()
        candidates = [("working_directory", Path(os.path.normpath(cwd / expanded)), cwd)]
    else:
        candidates = [
            (origin, Path(os.path.normpath(root / expanded)), root)
            for origin, root in roots.ordered()
        ]
    attempts: list[ModelLookupAttempt] = []
    if (managed and provider == "whisper" and roots and roots.user
            and default_small(configured)):
        result = Store(roots.user, SMALL).inspect(use=use)
        attempts.append(ModelLookupAttempt(
            "user", result.path, result.result, result.missing, result.error
        ))
        if result.result in ("selected", "verification_pending"):
            return ModelResolution(configured, provider, tuple(attempts), result.lease)
    seen: set[str] = set()
    for origin, candidate, root in candidates:
        key = os.path.normcase(str(candidate))
        if key in seen:
            continue
        seen.add(key)
        attempt = _inspect_candidate(provider, origin, candidate, root)
        attempts.append(attempt)
        if attempt.result == "selected":
            break
    return ModelResolution(configured, provider, tuple(attempts))


def model_missing_components(provider: ModelProvider, path: Path) -> tuple[str, ...]:
    """What one tree lacks for its provider; raises OSError when it cannot be read."""

    try:
        info = path.stat()
    except FileNotFoundError:
        return (MODEL_DIRECTORY,)
    if not stat.S_ISDIR(info.st_mode):
        return (f"{MODEL_DIRECTORY} (not a directory)",)
    if provider == "whisper":
        return _whisper_missing(path)
    return _vosk_missing(path)


def _inspect_candidate(
    provider: ModelProvider,
    origin: ModelOrigin,
    candidate: Path,
    root: Path | None,
) -> ModelLookupAttempt:
    if root is not None:
        problem = _outside_root(candidate, root)
        if problem is not None:
            return ModelLookupAttempt(origin, candidate, "inaccessible", error=problem)
    try:
        # An explicit path cannot bypass marker selection or the reader lease.
        if any(".managed" in map(os.path.normcase, p.parts) for p in (candidate, candidate.resolve())):
            return ModelLookupAttempt(origin, candidate, "inaccessible",
                                      error="reserved managed storage")
        missing = model_missing_components(provider, candidate)
    except OSError as exc:
        return ModelLookupAttempt(
            origin, candidate, "inaccessible", error=f"{type(exc).__name__}: {exc}"
        )
    if missing == (MODEL_DIRECTORY,):
        return ModelLookupAttempt(origin, candidate, "missing", missing)
    if missing:
        return ModelLookupAttempt(origin, candidate, "incomplete", missing)
    return ModelLookupAttempt(origin, candidate, "selected")


def _outside_root(candidate: Path, root: Path) -> str | None:
    """A rooted lookup stays in its tree, also through existing redirected parents."""

    def contained(path: Path, base: Path) -> bool:
        return Path(os.path.normcase(str(path))).is_relative_to(Path(os.path.normcase(str(base))))

    if not contained(candidate, Path(os.path.normpath(root))):
        return f"relative model path escapes {root}; use an absolute path for an external location"
    try:
        resolved, resolved_root = candidate.resolve(), root.resolve()
    except OSError as exc:
        return f"{type(exc).__name__}: {exc}"
    if not contained(resolved, resolved_root):
        return f"redirected outside {root} to {resolved}; use an absolute path for an external location"
    return None


def _file_problem(path: Path) -> str | None:
    try:
        info = path.stat()
    except FileNotFoundError:
        return "missing"
    if not stat.S_ISREG(info.st_mode):
        return "not a file"
    if info.st_size == 0:
        return "empty"
    return None


def _component(name: str, problem: str) -> str:
    return name if problem == "missing" else f"{name} ({problem})"


def _whisper_missing(path: Path) -> tuple[str, ...]:
    missing = [
        _component(name, problem)
        for name in _WHISPER_FILES
        if (problem := _file_problem(path / name)) is not None
    ]
    vocabulary = sorted(path.glob(_WHISPER_VOCABULARY))
    if not any(_file_problem(candidate) is None for candidate in vocabulary):
        missing.append(_WHISPER_VOCABULARY)
    return tuple(missing)


def _vosk_missing(path: Path) -> tuple[str, ...]:
    missing = [
        _component(name, problem)
        for name in _VOSK_FILES
        if (problem := _file_problem(path / name)) is not None
    ]
    # Chosen by contents, so a directory shared by both roles works either way.
    if _file_problem(path / _VOSK_COMBINED_GRAPH) is not None:
        split = {name: _file_problem(path / name) for name in _VOSK_SPLIT_GRAPH}
        if all(problem == "missing" for problem in split.values()):
            missing.append(f"{_VOSK_COMBINED_GRAPH} or {' + '.join(_VOSK_SPLIT_GRAPH)}")
        else:
            missing.extend(
                _component(name, problem) for name, problem in split.items() if problem is not None
            )
    return tuple(missing)


__all__ = [
    "MODEL_DIRECTORY",
    "LookupResult",
    "ModelLookupAttempt",
    "ModelOrigin",
    "ModelProvider",
    "ModelResolution",
    "ModelSearchRoots",
    "model_missing_components",
    "resolve_model",
]
