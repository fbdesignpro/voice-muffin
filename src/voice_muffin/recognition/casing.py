# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from types import MappingProxyType

import yaml

from voice_muffin.recognition.model import (
    AdapterTiming,
    RecognitionCasingRepair,
    TimedWord,
    is_canonical_recognition_text,
)

DEFAULT_CASING_LEXICON_PATH = Path("config/recognition/casing.en-US.yaml")
CASING_LEXICON_MAX_ENTRIES = 4096
UNKNOWN_RECOGNITION_TOKEN = "[unk]"


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: _UniqueKeyLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[object, object]:
    loader.flatten_mapping(node)
    result: dict[object, object] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in result
        except TypeError as exc:
            raise ValueError("casing-lexicon mapping keys must be scalar") from exc
        if duplicate:
            raise ValueError(f"duplicate casing-lexicon mapping key: {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


@dataclass(frozen=True)
class CasingLexicon:
    """One locale's casefolded-token to display-form map.

    Every entry may only restore case: the display form must casefold back to
    its own key and keep the same character count. That keeps a repaired
    transcript token-for-token and character-for-character aligned with the
    caseless text the recognizer produced.
    """

    schema_version: int
    locale: str
    entries: Mapping[str, str]
    semantic_digest: str

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("casing-lexicon schema_version must be 1")
        if not isinstance(self.locale, str) or not self.locale.strip():
            raise ValueError("casing-lexicon locale must not be empty")
        if not isinstance(self.entries, Mapping):
            raise TypeError("casing-lexicon entries must be a mapping")
        if len(self.entries) > CASING_LEXICON_MAX_ENTRIES:
            raise ValueError(
                "casing lexicon exceeds the reviewed maximum of "
                f"{CASING_LEXICON_MAX_ENTRIES} entries"
            )
        validated: dict[str, str] = {}
        for key, value in self.entries.items():
            _validate_entry(key, value)
            validated[key] = value
        if not isinstance(self.semantic_digest, str) or not self.semantic_digest.strip():
            raise ValueError("casing-lexicon semantic_digest must not be empty")
        object.__setattr__(self, "locale", self.locale.strip())
        object.__setattr__(self, "entries", MappingProxyType(validated))

    def display_form(self, token: str) -> str | None:
        """Return the display form for one token, or None when unmapped."""

        if token == UNKNOWN_RECOGNITION_TOKEN:
            return None
        return self.entries.get(token.casefold())


def _validate_entry(key: object, value: object) -> None:
    if not isinstance(key, str) or not isinstance(value, str):
        raise TypeError("casing-lexicon entries must map strings to strings")
    if not key or not value:
        raise ValueError("casing-lexicon entries must not be empty")
    if key.split() != [key]:
        raise ValueError(
            f"casing-lexicon key must be one whitespace-free token: {key!r}"
        )
    if value.split() != [value]:
        raise ValueError(
            f"casing-lexicon value must be one whitespace-free token: {value!r}"
        )
    if key == UNKNOWN_RECOGNITION_TOKEN:
        raise ValueError("the unknown-word token must never be recased")
    if key.casefold() != key:
        raise ValueError(f"casing-lexicon key must equal its own casefold: {key!r}")
    if value.casefold() != key:
        raise ValueError(
            "casing-lexicon values may only change case; "
            f"{value!r} does not casefold to {key!r}"
        )
    if len(value) != len(key):
        raise ValueError(
            "casing-lexicon values must preserve character count; "
            f"{value!r} does not match the length of {key!r}"
        )


@dataclass(frozen=True)
class CasingRepairResult:
    """One published result's repaired text and alternatives."""

    text: str
    alternatives: tuple[str, ...]
    repaired_tokens: int
    repairs: tuple[RecognitionCasingRepair, ...] = ()


class CasingRepair:
    """Pure, one-to-one intrinsic casing repair for caseless recognizer text.

    The repair never splits, merges, inserts, or deletes tokens, so token
    counts, character offsets, and sample spans survive unchanged.
    """

    def __init__(self, lexicon: CasingLexicon) -> None:
        if not isinstance(lexicon, CasingLexicon):
            raise TypeError("casing repair requires a validated lexicon")
        self.lexicon = lexicon

    def repair_text(self, text: str) -> tuple[str, int]:
        repaired_text, repairs = self._repair_text_with_evidence(text)
        return repaired_text, len(repairs)

    def _repair_text_with_evidence(
        self,
        text: str,
    ) -> tuple[str, tuple[RecognitionCasingRepair, ...]]:
        if not is_canonical_recognition_text(text):
            raise ValueError("casing repair requires canonical recognition text")
        tokens = text.split(" ")
        repaired: list[str] = []
        repairs: list[RecognitionCasingRepair] = []
        for token_index, token in enumerate(tokens):
            display = self.lexicon.display_form(token)
            if display is None or display == token:
                repaired.append(token)
                continue
            repaired.append(display)
            repairs.append(RecognitionCasingRepair(token_index, token, display))
        if not repairs:
            return text, ()
        return " ".join(repaired), tuple(repairs)

    def repair(
        self,
        text: str,
        *,
        alternatives: tuple[str, ...] = (),
    ) -> CasingRepairResult:
        repaired_text, repairs = self._repair_text_with_evidence(text)
        repaired_alternatives = tuple(
            self.repair_text(alternative)[0] for alternative in alternatives
        )
        return CasingRepairResult(
            text=repaired_text,
            alternatives=repaired_alternatives,
            repaired_tokens=len(repairs),
            repairs=repairs,
        )

    def repair_timing(self, timing: object, repaired_text: str) -> object:
        """Rewrite display text on aligned word timing.

        Anything this cannot prove aligned is returned untouched, so the
        adapter-timing validator downstream still reports the original reason.
        """

        if not isinstance(timing, AdapterTiming) or not timing.complete:
            return timing
        tokens = repaired_text.split(" ")
        words = timing.words
        if len(words) != len(tokens):
            return timing
        repaired: list[TimedWord] = []
        for word, token in zip(words, tokens, strict=True):
            if not isinstance(word, TimedWord):
                return timing
            if word.normalized_token.casefold() != token.casefold():
                return timing
            repaired.append(
                TimedWord(
                    text=token,
                    normalized_token=word.normalized_token,
                    span=word.span,
                    confidence=word.confidence,
                )
            )
        return AdapterTiming(
            sample_rate=timing.sample_rate,
            words=tuple(repaired),
            complete=True,
        )


def build_casing_repair(
    lexicon: CasingLexicon | None,
    *,
    enabled: bool,
) -> CasingRepair | None:
    """Return the configured repair, or None when it must not run."""

    if not enabled or lexicon is None:
        return None
    return CasingRepair(lexicon)


def emits_caseless_text(source: object) -> bool:
    """Report whether a recognizer needs repair.

    A provider must positively declare `emits_cased_text` to opt out. Anything
    that cannot prove it restores case is treated as caseless, which matches
    every currently registered adapter.
    """

    declared = getattr(source, "emits_cased_text", None)
    return declared is not True


def casing_lexicon_from_data(raw: object) -> CasingLexicon:
    if not isinstance(raw, dict):
        raise TypeError("casing lexicon must be a mapping")
    unknown = sorted(set(raw) - {"schema_version", "locale", "entries"})
    if unknown:
        raise ValueError(
            f"unknown casing-lexicon key(s): {', '.join(str(key) for key in unknown)}"
        )
    missing = sorted({"schema_version", "locale", "entries"} - set(raw))
    if missing:
        raise ValueError(
            f"missing casing-lexicon key(s): {', '.join(missing)}"
        )
    entries = raw["entries"]
    if entries is None:
        entries = {}
    if not isinstance(entries, dict):
        raise TypeError("casing-lexicon entries must be a mapping")
    for key, value in entries.items():
        _validate_entry(key, value)
    return CasingLexicon(
        schema_version=raw["schema_version"],
        locale=raw["locale"],
        entries=dict(entries),
        semantic_digest=_semantic_digest(raw["locale"], entries),
    )


def load_casing_lexicon(path: str | Path) -> CasingLexicon:
    lexicon_path = Path(path)
    try:
        with lexicon_path.open("r", encoding="utf-8") as handle:
            raw = yaml.load(handle, Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid casing-lexicon YAML: {exc}") from exc
    return casing_lexicon_from_data(raw)


def load_default_casing_lexicon() -> CasingLexicon:
    return load_casing_lexicon(locate_default_casing_lexicon())


def locate_default_casing_lexicon() -> Path:
    if DEFAULT_CASING_LEXICON_PATH.is_file():
        return DEFAULT_CASING_LEXICON_PATH
    source_tree_path = (
        Path(__file__).resolve().parents[3] / DEFAULT_CASING_LEXICON_PATH
    )
    if source_tree_path.is_file():
        return source_tree_path
    installed = _locate_installed_lexicon()
    if installed is not None:
        return installed
    raise FileNotFoundError(
        "Default casing lexicon not found in source or installed data: "
        f"{DEFAULT_CASING_LEXICON_PATH}"
    )


def _locate_installed_lexicon() -> Path | None:
    try:
        installed_distribution = distribution("voice-muffin")
    except PackageNotFoundError:
        return None
    direct = Path(
        str(
            installed_distribution.locate_file(
                DEFAULT_CASING_LEXICON_PATH.as_posix()
            )
        )
    )
    if direct.is_file():
        return direct
    expected = DEFAULT_CASING_LEXICON_PATH.parts
    for installed_file in installed_distribution.files or ():
        if installed_file.parts[-len(expected) :] != expected:
            continue
        path = Path(str(installed_distribution.locate_file(installed_file)))
        if path.is_file():
            return path
    return None


def _semantic_digest(locale: object, entries: Mapping[object, object]) -> str:
    manifest = {
        "locale": locale,
        "entries": sorted(
            (str(key), str(value)) for key, value in entries.items()
        ),
    }
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()


__all__ = [
    "CASING_LEXICON_MAX_ENTRIES",
    "DEFAULT_CASING_LEXICON_PATH",
    "UNKNOWN_RECOGNITION_TOKEN",
    "CasingLexicon",
    "CasingRepair",
    "CasingRepairResult",
    "build_casing_repair",
    "casing_lexicon_from_data",
    "emits_caseless_text",
    "load_casing_lexicon",
    "load_default_casing_lexicon",
    "locate_default_casing_lexicon",
]
