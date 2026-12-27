# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Strict, reviewed homophone sets and spelling variants; loading never initializes phonetics.

One catalog per locale holds two lists. `sets` groups different words that
sound alike (right / write). `variants` groups spellings of one word (gray /
grey). The kind of a relationship belongs to the pair, not to the word: night
is a spelling variant of nite and a homophone of knight (M132B C62, C63).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from types import MappingProxyType
from typing import Literal, TypeAlias

import yaml

from voice_muffin.lexicon.common_words import fold_word
from voice_muffin.phonetics.matching import lexical_words

# Version-1 resource limits bound parsing and lookup work, not authored preferences.
HOMOPHONE_MAX_SETS = 4_096
HOMOPHONE_MAX_MEMBERS = 16
HOMOPHONE_MAX_WORD_CHARS = 64
HOMOPHONE_MAX_FILE_BYTES = 4 * 1024 * 1024

PairKind: TypeAlias = Literal["homophone", "variant"]

_LOCALE_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})+$")
_CATALOG_KEYS = frozenset({"schema_version", "locale", "sets", "variants"})


def homophone_catalog_path(locale: str) -> Path:
    """Where a locale's shipped catalog lives, relative to the repository or install root."""

    return Path(f"config/transcription/homophones.{locale}.yaml")


def _digest(value: object) -> str:
    return sha256(json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def _member_table(
    groups: object, *, plural: str, singular: str
) -> dict[str, tuple[str, ...]]:
    """Validate one list of groups and map each folded member to its group."""

    if not isinstance(groups, tuple) or len(groups) > HOMOPHONE_MAX_SETS:
        raise ValueError(f"homophone {plural} must be a bounded tuple")
    table: dict[str, tuple[str, ...]] = {}
    for group in groups:
        if not isinstance(group, tuple) or not 2 <= len(group) <= HOMOPHONE_MAX_MEMBERS:
            raise ValueError(f"homophone {singular} must have 2 through 16 members")
        for word in group:
            if not isinstance(word, str):
                raise TypeError("homophone members must be strings")
            words = lexical_words(word)
            if (not 1 <= len(word) <= HOMOPHONE_MAX_WORD_CHARS or len(words) != 1
                    or words[0].start != 0 or words[0].end != len(word)):
                raise ValueError("homophone member must be one bounded lexical word")
            # Folded, so a typographic apostrophe in the text ("they’re") finds
            # the member authored with an ASCII one.
            key = fold_word(word)
            if key in table:
                raise ValueError(f"duplicate or overlapping homophone member in {plural}")
            table[key] = group
    return table


@dataclass(frozen=True)
class HomophoneCatalog:
    sets: tuple[tuple[str, ...], ...] = ()
    variants: tuple[tuple[str, ...], ...] = ()
    locale: str = "en-US"
    schema_version: int = 1
    semantic_digest: str = field(init=False)
    lookup: Mapping[str, tuple[str, ...]] = field(init=False, repr=False, compare=False)
    variant_lookup: Mapping[str, tuple[str, ...]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("unsupported homophone schema_version")
        if not isinstance(self.locale, str) or _LOCALE_RE.fullmatch(self.locale) is None:
            raise ValueError("unsupported homophone locale")
        # Each list has its own member table: a word may be in one homophone
        # set and in one variant group, never twice in either.
        lookup = _member_table(self.sets, plural="sets", singular="set")
        variant_lookup = _member_table(
            self.variants, plural="variants", singular="variant group"
        )
        for group in self.variants:
            homes = {lookup.get(fold_word(word)) for word in group}
            # Outside every set is fine (gray/grey). Touching a set means lying
            # wholly inside it: otherwise "nite" could be a variant of "night"
            # without being a homophone of "knight".
            if homes != {None} and (len(homes) != 1 or None in homes):
                raise ValueError(
                    "homophone variant group must lie wholly inside one homophone set: "
                    + ", ".join(group)
                )
        object.__setattr__(self, "lookup", MappingProxyType(lookup))
        object.__setattr__(self, "variant_lookup", MappingProxyType(variant_lookup))
        # Keep authored spelling semantic, while ignoring member and group ordering.
        canonical = [sorted(sorted(group) for group in groups)
                     for groups in (self.sets, self.variants)]
        object.__setattr__(self, "semantic_digest", _digest((1, self.locale, *canonical)))

    def target_id(self, word: str) -> str:
        return self._target_id(word, self.lookup, "homophone_")

    def variant_target_id(self, word: str) -> str:
        return self._target_id(word, self.variant_lookup, "variant_")

    def _target_id(self, word: str, table: Mapping[str, tuple[str, ...]], prefix: str) -> str:
        key = fold_word(word)
        group = table[key]
        return prefix + _digest((self.locale, sorted(fold_word(value) for value in group), key))

    def authored(self, word: str) -> str | None:
        """The member's spelling as the catalog writes it ("I'll" for "i'll"), from either list."""

        key = fold_word(word)
        group = self.lookup.get(key) or self.variant_lookup.get(key) or ()
        return next((value for value in group if fold_word(value) == key), None)

    def pair_kind(self, heard: str, target: str) -> PairKind | None:
        """What the catalog says about this ordered pair of different words, if anything."""

        heard_key, target_key = fold_word(heard), fold_word(target)
        if heard_key == target_key:
            return None
        # The variant list is asked first: inside a mixed set the two spellings
        # of one word are a spelling preference, not a choice between words.
        if _holds(self.variant_lookup.get(heard_key), target_key):
            return "variant"
        if _holds(self.lookup.get(heard_key), target_key):
            return "homophone"
        return None


def _holds(group: tuple[str, ...] | None, key: str) -> bool:
    return group is not None and any(fold_word(word) == key for word in group)


class _UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader: _UniqueLoader, node: yaml.MappingNode) -> dict[object, object]:
    loader.flatten_mapping(node)
    result: dict[object, object] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if key in result:
            raise ValueError(f"duplicate homophone key: {key!r}")
        result[key] = loader.construct_object(value_node)
    return result


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def _groups(raw: object, name: str) -> tuple[tuple[str, ...], ...]:
    if not isinstance(raw, list) or not all(isinstance(group, list) for group in raw):
        raise ValueError(f"homophone {name} must be lists")
    return tuple(tuple(group) for group in raw)


def homophone_catalog_from_data(raw: object) -> HomophoneCatalog:
    if not isinstance(raw, dict) or set(raw) != _CATALOG_KEYS:
        raise ValueError(
            "homophone catalog requires exactly schema_version, locale, sets, variants"
        )
    return HomophoneCatalog(
        sets=_groups(raw["sets"], "sets"),
        variants=_groups(raw["variants"], "variants"),
        locale=raw["locale"],
        schema_version=raw["schema_version"],
    )


def load_homophone_catalog(path: str | Path) -> HomophoneCatalog:
    with Path(path).open("rb") as stream:
        contents = stream.read(HOMOPHONE_MAX_FILE_BYTES + 1)
    if len(contents) > HOMOPHONE_MAX_FILE_BYTES:
        raise ValueError("homophone catalog exceeds file byte bound")
    try:
        return homophone_catalog_from_data(yaml.load(contents.decode("utf-8"), Loader=_UniqueLoader))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid homophone YAML: {exc}") from exc


def locate_default_homophone_catalog(locale: str = "en-US") -> Path:
    relative = homophone_catalog_path(locale)
    for path in (relative, Path(__file__).resolve().parents[3] / relative):
        if path.is_file():
            return path
    try:
        installed = distribution("voice-muffin")
    except PackageNotFoundError:
        installed = None
    if installed is not None:
        direct = Path(str(installed.locate_file(relative.as_posix())))
        if direct.is_file():
            return direct
        for file in installed.files or ():
            if file.parts[-len(relative.parts):] == relative.parts:
                path = Path(str(installed.locate_file(file)))
                if path.is_file():
                    return path
    raise FileNotFoundError(f"Default homophone catalog not found: {relative}")


# A reviewed catalog holds thousands of sets and parses as YAML, far slower
# than the other shipped files, and every configuration load asks for it. The
# cached value is checked against the file's identity, so an edited catalog is
# still picked up within the same process.
_DEFAULT_CACHE: dict[str, tuple[int, int, HomophoneCatalog]] = {}


def load_default_homophone_catalog(locale: str = "en-US") -> HomophoneCatalog:
    path = locate_default_homophone_catalog(locale)
    stat = path.stat()
    key = str(path.resolve())
    cached = _DEFAULT_CACHE.get(key)
    if cached is None or cached[:2] != (stat.st_mtime_ns, stat.st_size):
        cached = (stat.st_mtime_ns, stat.st_size, load_homophone_catalog(path))
        _DEFAULT_CACHE[key] = cached
    return cached[2]
