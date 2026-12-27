# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""How close two phone sequences sound: one weighted model for M200's two sound-alike sources.

The shipped sound-alike generator and the close-vocabulary pass of `correct
that` both score with `weighted_similarity` under the same per-locale table,
so a similarity written into the shipped file and one computed at run time
mean the same thing. Pure: phones arrive as arguments and the table is a
validated, immutable value; nothing here calls a pronunciation provider.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

import yaml

from voice_muffin.lexicon.common_words import locate_shipped_word_list

PHONE_DISTANCES_SCHEMA_VERSION = 1
# Resource bounds on an authored table, not preferences.
PHONE_DISTANCES_MAX_FILE_BYTES = 256 * 1024
PHONE_DISTANCES_MAX_PAIRS = 4_096
PHONE_DISTANCES_MAX_PHONE_CHARS = 16
# Weighted similarity is computed only for pairs within this many unit edits;
# RapidFuzz finds them, since it has no per-phone operation weights.
SOUND_ALIKE_MAX_UNIT_EDITS = 2

_LOCALE_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})+$")
_TABLE_KEYS = frozenset({"schema_version", "locale", "substitution", "insertion"})
_SUBSTITUTION_KEYS = frozenset({"default", "groups"})
_GROUP_KEYS = frozenset({"cost", "pairs"})
_INSERTION_KEYS = frozenset({"default", "weak", "word_final"})
_CLASS_KEYS = frozenset({"cost", "phones"})


def phone_distances_path(locale: str) -> Path:
    """Where a locale's shipped table lives, relative to the repository or install root."""

    return Path(f"config/transcription/phone-distances.{locale}.yaml")


@dataclass(frozen=True)
class SubstitutionGroup:
    """Phone pairs that cost the same to replace one with the other."""

    cost: float
    pairs: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class InsertionClass:
    """Phones that cost less than the default when present on one side only."""

    cost: float
    phones: tuple[str, ...]


def _cost(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"phone distance {name} must be a number")
    if not math.isfinite(value) or not 0 < value <= 1:
        # Zero would make two different sounds identical; above one a single
        # operation could cost more than a whole phone of similarity.
        raise ValueError(f"phone distance {name} must lie in (0, 1]")
    return float(value)


def _phone(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("a phone must be a string")
    if (not value or len(value) > PHONE_DISTANCES_MAX_PHONE_CHARS
            or value.split() != [value]):
        raise ValueError(f"a phone must be one bounded whitespace-free token: {value!r}")
    return value


@dataclass(frozen=True)
class PhoneDistances:
    """A validated, immutable per-locale phone-distance table."""

    locale: str
    substitution_default: float = 1.0
    groups: tuple[SubstitutionGroup, ...] = ()
    insertion_default: float = 1.0
    weak: InsertionClass | None = None
    word_final: InsertionClass | None = None
    schema_version: int = PHONE_DISTANCES_SCHEMA_VERSION
    semantic_digest: str = field(init=False, default="")
    _substitution: Mapping[tuple[str, str], float] = field(
        init=False, repr=False, compare=False, default_factory=dict
    )
    _weak: Mapping[str, float] = field(init=False, repr=False, compare=False, default_factory=dict)
    _final: Mapping[str, float] = field(init=False, repr=False, compare=False, default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != PHONE_DISTANCES_SCHEMA_VERSION:
            raise ValueError("unsupported phone distance schema_version")
        if not isinstance(self.locale, str) or _LOCALE_RE.fullmatch(self.locale) is None:
            raise ValueError("phone distance locale is invalid")
        object.__setattr__(self, "substitution_default", _cost(self.substitution_default, "substitution default"))
        object.__setattr__(self, "insertion_default", _cost(self.insertion_default, "insertion default"))
        if not isinstance(self.groups, tuple):
            raise TypeError("phone distance groups must be a tuple")
        table: dict[tuple[str, str], float] = {}
        groups: list[SubstitutionGroup] = []
        for group in self.groups:
            if not isinstance(group, SubstitutionGroup) or not isinstance(group.pairs, tuple):
                raise TypeError("phone distance groups must be SubstitutionGroup values")
            cost = _cost(group.cost, "substitution cost")
            pairs: list[tuple[str, str]] = []
            for pair in group.pairs:
                if not isinstance(pair, tuple) or len(pair) != 2:
                    raise ValueError("a substitution pair names exactly two phones")
                first, second = _phone(pair[0]), _phone(pair[1])
                if first == second:
                    raise ValueError(f"a substitution pair needs two different phones: {first!r}")
                # Symmetric: listing a pair in either order, twice, is one
                # pair authored twice, and could disagree with itself.
                if (first, second) in table:
                    raise ValueError(f"duplicate substitution pair: {first!r}, {second!r}")
                table[(first, second)] = table[(second, first)] = cost
                pairs.append((first, second))
            groups.append(SubstitutionGroup(cost, tuple(pairs)))
        if len(table) // 2 > PHONE_DISTANCES_MAX_PAIRS:
            raise ValueError("phone distance table exceeds the pair bound")
        object.__setattr__(self, "groups", tuple(groups))
        object.__setattr__(self, "_substitution", MappingProxyType(table))
        for name, slot in (("weak", "_weak"), ("word_final", "_final")):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, InsertionClass) or not isinstance(value.phones, tuple):
                raise TypeError(f"phone distance {name} must be an InsertionClass")
            cost = _cost(value.cost, f"{name} cost")
            phones = tuple(_phone(phone) for phone in value.phones)
            if len(set(phones)) != len(phones):
                raise ValueError(f"phone distance {name} lists a phone twice")
            object.__setattr__(self, name, InsertionClass(cost, phones))
            object.__setattr__(self, slot, MappingProxyType(dict.fromkeys(phones, cost)))
        object.__setattr__(self, "semantic_digest", _digest(self))

    def substitution_cost(self, first: str, second: str) -> float:
        if first == second:
            return 0.0
        return self._substitution.get((first, second), self.substitution_default)

    def insertion_cost(self, phone: str, *, at_end: bool) -> float:
        """A phone present on one side only; `at_end` when it lies past the other sequence's end."""

        cost = min(self.insertion_default, self._weak.get(phone, 1.0))
        if at_end:
            cost = min(cost, self._final.get(phone, 1.0))
        return cost

    @property
    def cheapest_insertion(self) -> float:
        """The lowest cost any insertion can have, for length bounds."""

        return min(self.insertion_default, *self._weak.values(), *self._final.values())


def _digest(table: PhoneDistances) -> str:
    # Group order and pair order are authoring layout, not meaning.
    pairs = sorted(
        (sorted(pair), group.cost) for group in table.groups for pair in group.pairs
    )
    canonical = {
        "schema_version": table.schema_version,
        "locale": table.locale,
        "substitution": {"default": table.substitution_default, "pairs": pairs},
        "insertion": {
            "default": table.insertion_default,
            **{
                name: None if value is None else {"cost": value.cost, "phones": sorted(value.phones)}
                for name, value in (("weak", table.weak), ("word_final", table.word_final))
            },
        },
    }
    encoded = json.dumps(canonical, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return sha256(b"voice-muffin.phonetics.phone-distances.v1\0" + encoded.encode("utf-8")).hexdigest()


def weighted_cost(first: Sequence[str], second: Sequence[str], table: PhoneDistances) -> float:
    """The cheapest alignment of two phone sequences under the table (exact dynamic programme)."""

    n, m = len(first), len(second)
    previous = [0.0] * (m + 1)
    for j in range(1, m + 1):
        previous[j] = previous[j - 1] + table.insertion_cost(second[j - 1], at_end=n == 0)
    for i in range(1, n + 1):
        phone = first[i - 1]
        current = [previous[0] + table.insertion_cost(phone, at_end=m == 0)] + [0.0] * m
        for j in range(1, m + 1):
            current[j] = min(
                previous[j - 1] + table.substitution_cost(phone, second[j - 1]),
                # A phone of `first` with no partner; past the end once all of `second` is used.
                previous[j] + table.insertion_cost(phone, at_end=j == m),
                # A phone of `second` with no partner; past the end once all of `first` is used.
                current[j - 1] + table.insertion_cost(second[j - 1], at_end=i == n),
            )
        previous = current
    return previous[m]


def weighted_similarity(first: Sequence[str], second: Sequence[str], table: PhoneDistances) -> float:
    """1 - cost / the longer length, clipped to [0, 1]; two empty sequences are identical."""

    longest = max(len(first), len(second))
    if not longest:
        return 1.0
    return max(0.0, min(1.0, 1.0 - weighted_cost(first, second, table) / longest))


class _UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader: _UniqueLoader, node: yaml.MappingNode) -> dict[object, object]:
    loader.flatten_mapping(node)
    result: dict[object, object] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if key in result:
            raise ValueError(f"duplicate phone distance key: {key!r}")
        result[key] = loader.construct_object(value_node, deep=True)
    return result


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def _table(raw: object, keys: frozenset[str], required: frozenset[str], name: str) -> dict[str, object]:
    if not isinstance(raw, dict):
        raise TypeError(f"phone distance {name} must be a mapping")
    unknown = sorted(str(key) for key in set(raw) - keys)
    if unknown:
        raise ValueError(f"unknown phone distance {name} key(s): {', '.join(unknown)}")
    missing = sorted(required - set(raw))
    if missing:
        raise ValueError(f"missing phone distance {name} key(s): {', '.join(missing)}")
    return {str(key): value for key, value in raw.items()}


def _insertion_class(raw: object, name: str) -> InsertionClass | None:
    if raw is None:
        return None
    values = _table(raw, _CLASS_KEYS, _CLASS_KEYS, f"insertion.{name}")
    phones = values["phones"]
    if not isinstance(phones, list):
        raise TypeError(f"phone distance insertion.{name}.phones must be a list")
    return InsertionClass(values["cost"], tuple(phones))  # type: ignore[arg-type]


def phone_distances_from_data(raw: object) -> PhoneDistances:
    root = _table(raw, _TABLE_KEYS, _TABLE_KEYS, "table")
    substitution = _table(root["substitution"], _SUBSTITUTION_KEYS, _SUBSTITUTION_KEYS, "substitution")
    raw_groups = substitution["groups"]
    if not isinstance(raw_groups, list):
        raise TypeError("phone distance substitution.groups must be a list")
    groups: list[SubstitutionGroup] = []
    for raw_group in raw_groups:
        group = _table(raw_group, _GROUP_KEYS, _GROUP_KEYS, "substitution group")
        pairs = group["pairs"]
        if not isinstance(pairs, list) or not all(isinstance(pair, list) for pair in pairs):
            raise ValueError("phone distance substitution pairs must be lists of two phones")
        groups.append(SubstitutionGroup(
            group["cost"],  # type: ignore[arg-type]
            tuple(tuple(pair) for pair in pairs),  # type: ignore[misc]
        ))
    insertion = _table(root["insertion"], _INSERTION_KEYS, frozenset({"default"}), "insertion")
    return PhoneDistances(
        locale=root["locale"],  # type: ignore[arg-type]
        substitution_default=substitution["default"],  # type: ignore[arg-type]
        groups=tuple(groups),
        insertion_default=insertion["default"],  # type: ignore[arg-type]
        weak=_insertion_class(insertion.get("weak"), "weak"),
        word_final=_insertion_class(insertion.get("word_final"), "word_final"),
        schema_version=root["schema_version"],  # type: ignore[arg-type]
    )


def load_phone_distances(path: str | Path) -> PhoneDistances:
    with Path(path).open("rb") as stream:
        contents = stream.read(PHONE_DISTANCES_MAX_FILE_BYTES + 1)
    if len(contents) > PHONE_DISTANCES_MAX_FILE_BYTES:
        raise ValueError("phone distance table exceeds the file byte bound")
    if contents.startswith(b"\xef\xbb\xbf"):
        raise ValueError("phone distance table must be UTF-8 without a byte-order mark")
    try:
        return phone_distances_from_data(yaml.load(contents.decode("utf-8"), Loader=_UniqueLoader))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid phone distance YAML: {exc}") from exc


def locate_default_phone_distances(locale: str = "en-US") -> Path:
    return locate_shipped_word_list(phone_distances_path(locale))


_DEFAULT_CACHE: dict[str, tuple[int, int, PhoneDistances]] = {}


def load_default_phone_distances(locale: str = "en-US") -> PhoneDistances | None:
    """The locale's shipped table, or None when the locale has none (the file is optional)."""

    try:
        path = locate_default_phone_distances(locale)
    except FileNotFoundError:
        return None
    stat = path.stat()
    key = str(path.resolve())
    cached = _DEFAULT_CACHE.get(key)
    if cached is None or cached[:2] != (stat.st_mtime_ns, stat.st_size):
        cached = (stat.st_mtime_ns, stat.st_size, load_phone_distances(path))
        _DEFAULT_CACHE[key] = cached
    return cached[2]


__all__ = [
    "PHONE_DISTANCES_SCHEMA_VERSION",
    "SOUND_ALIKE_MAX_UNIT_EDITS",
    "InsertionClass",
    "PhoneDistances",
    "SubstitutionGroup",
    "load_default_phone_distances",
    "load_phone_distances",
    "locate_default_phone_distances",
    "phone_distances_from_data",
    "phone_distances_path",
    "weighted_cost",
    "weighted_similarity",
]
