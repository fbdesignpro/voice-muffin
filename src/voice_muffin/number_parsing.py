# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Literal, TypeAlias, cast

import yaml

NumberKind: TypeAlias = Literal["cardinal", "decimal", "year"]
MaximumNumberScale: TypeAlias = Literal["hundred", "thousand", "million"]
NumberCatalogSchemaVersion: TypeAlias = Literal[1]

DEFAULT_NUMBER_CATALOG_PATH = Path("config/transcription/numbers.en-US.yaml")
NUMBER_MAX_VALUE = 999_999_999
NUMBER_MAX_FRACTION_DIGITS = 12
NUMBER_MAX_PARSE_TOKENS = 64

_WORD_RE = re.compile(r"^[a-z]+$")
_LOCALE_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})+$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_UNSIGNED_DIGITS_RE = re.compile(r"^[0-9]+$")
_SIGNED_DIGITS_RE = re.compile(r"^-?[0-9]+$")
_SCALE_LIMITS: dict[MaximumNumberScale, int] = {
    "hundred": 999,
    "thousand": 999_999,
    "million": NUMBER_MAX_VALUE,
}
# These reviewed en-US substitutions require explicit numeric intent from an
# integer command slot or ``numeral``; automatic dictation must stay exact.
_INTEGER_HOMOPHONES = {
    "won": "one",
    # Constrained ASR can drop the final sound in "one" and publish "on".
    "on": "one",
    "to": "two",
    "too": "two",
    "tree": "three",
    "for": "four",
    "fore": "four",
    "ate": "eight",
    # ASR can spell the zero marker as "o"; use "oh" so a standalone letter
    # still cannot become an integer.
    "o": "oh",
}


def canonicalize_integer_homophone(token: str) -> str:
    """Return the reviewed canonical integer word for one normalized token."""

    if not isinstance(token, str):
        raise TypeError("integer homophone token must be a string")
    return _INTEGER_HOMOPHONES.get(token, token)


@dataclass(frozen=True)
class NumberCatalogIdentity:
    schema_version: NumberCatalogSchemaVersion
    locale: str
    semantic_digest: str

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("number catalog schema version must be 1")
        if not isinstance(self.locale, str) or not _LOCALE_RE.fullmatch(self.locale):
            raise ValueError("number catalog locale is invalid")
        if not isinstance(self.semantic_digest, str) or not _SHA256_RE.fullmatch(
            self.semantic_digest
        ):
            raise ValueError("number catalog digest must be a lowercase SHA-256")


@dataclass(frozen=True)
class NumberCatalog:
    identity: NumberCatalogIdentity
    units: tuple[tuple[str, int], ...]
    teens: tuple[tuple[str, int], ...]
    tens: tuple[tuple[str, int], ...]
    scales: tuple[tuple[str, int], ...]
    signs: tuple[str, ...]
    decimal_markers: tuple[str, ...]
    fraction_zero_words: tuple[str, ...]
    year_zero_words: tuple[str, ...]
    connector: str
    parser_only_words: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.identity, NumberCatalogIdentity):
            raise TypeError("number catalog identity is invalid")
        _validate_number_mapping(self.units, "units", set(range(10)))
        _validate_number_mapping(self.teens, "teens", set(range(10, 20)))
        _validate_number_mapping(
            self.tens,
            "tens",
            set(range(20, 100, 10)),
        )
        _validate_number_mapping(
            self.scales,
            "scales",
            {100, 1_000, 1_000_000},
        )
        if dict(self.scales) != {
            "hundred": 100,
            "thousand": 1_000,
            "million": 1_000_000,
        }:
            raise ValueError("number catalog scales must be hundred, thousand, million")
        for name in (
            "signs",
            "decimal_markers",
            "fraction_zero_words",
            "year_zero_words",
            "parser_only_words",
        ):
            values = getattr(self, name)
            if not isinstance(values, tuple) or not values:
                raise ValueError(f"number catalog {name} must be a nonempty tuple")
            if len(values) != len(set(values)) or not all(
                isinstance(value, str) and _WORD_RE.fullmatch(value)
                for value in values
            ):
                raise ValueError(f"number catalog {name} contains invalid words")
        if not isinstance(self.connector, str) or not _WORD_RE.fullmatch(self.connector):
            raise ValueError("number catalog connector is invalid")
        if set(self.fraction_zero_words) - self.vocabulary:
            raise ValueError("fraction zero words must belong to the catalog vocabulary")
        if set(self.year_zero_words) - self.vocabulary:
            raise ValueError("year zero words must belong to the catalog vocabulary")
        if set(self.parser_only_words) - self.vocabulary:
            raise ValueError("parser-only words must belong to the catalog vocabulary")
        expected = number_catalog_semantic_digest(
            schema_version=self.identity.schema_version,
            locale=self.identity.locale,
            units=self.units,
            teens=self.teens,
            tens=self.tens,
            scales=self.scales,
            signs=self.signs,
            decimal_markers=self.decimal_markers,
            fraction_zero_words=self.fraction_zero_words,
            year_zero_words=self.year_zero_words,
            connector=self.connector,
            parser_only_words=self.parser_only_words,
        )
        if expected != self.identity.semantic_digest:
            raise ValueError("number catalog digest differs from its declarations")

    @property
    def locale(self) -> str:
        return self.identity.locale

    @property
    def unit_values(self) -> dict[str, int]:
        return dict(self.units)

    @property
    def teen_values(self) -> dict[str, int]:
        return dict(self.teens)

    @property
    def tens_values(self) -> dict[str, int]:
        return dict(self.tens)

    @property
    def scale_values(self) -> dict[str, int]:
        return dict(self.scales)

    @property
    def vocabulary(self) -> frozenset[str]:
        return frozenset(
            {
                *(word for word, _ in self.units),
                *(word for word, _ in self.teens),
                *(word for word, _ in self.tens),
                *(word for word, _ in self.scales),
                *self.signs,
                *self.decimal_markers,
                *self.fraction_zero_words,
                *self.year_zero_words,
                self.connector,
            }
        )

    @property
    def hard_bias_vocabulary(self) -> tuple[str, ...]:
        return tuple(sorted(self.vocabulary - set(self.parser_only_words)))


@dataclass(frozen=True)
class NumberParse:
    kind: NumberKind
    tokens_consumed: int
    negative: bool
    integer_digits: str
    fraction_digits: str | None = None
    source_is_digits: bool = False
    whole_part_omitted: bool = False

    def __post_init__(self) -> None:
        if self.kind not in {"cardinal", "decimal", "year"}:
            raise ValueError(f"unsupported number kind: {self.kind!r}")
        if (
            not isinstance(self.tokens_consumed, int)
            or isinstance(self.tokens_consumed, bool)
            or self.tokens_consumed <= 0
        ):
            raise ValueError("number parse must consume at least one token")
        if (
            type(self.negative) is not bool
            or type(self.source_is_digits) is not bool
            or type(self.whole_part_omitted) is not bool
        ):
            raise TypeError("number parse flags must be booleans")
        if not isinstance(self.integer_digits, str) or not _UNSIGNED_DIGITS_RE.fullmatch(
            self.integer_digits
        ):
            raise ValueError("number parse integer digits are invalid")
        if len(self.integer_digits) > 1 and self.integer_digits.startswith("0"):
            raise ValueError("number parse integer digits must be normalized")
        if int(self.integer_digits) > NUMBER_MAX_VALUE:
            raise ValueError("number parse exceeds the reviewed maximum")
        if self.kind == "decimal":
            if (
                not isinstance(self.fraction_digits, str)
                or not self.fraction_digits
                or not _UNSIGNED_DIGITS_RE.fullmatch(self.fraction_digits)
                or len(self.fraction_digits) > NUMBER_MAX_FRACTION_DIGITS
            ):
                raise ValueError("decimal fraction digits are invalid")
        elif self.fraction_digits is not None:
            raise ValueError("non-decimal parses cannot carry fraction digits")
        if self.whole_part_omitted and (
            self.kind != "decimal" or self.integer_digits != "0"
        ):
            raise ValueError("only a zero-based decimal may omit its whole part")
        if self.kind == "year" and self.negative:
            raise ValueError("year parses cannot be negative")

    @property
    def integer_value(self) -> int:
        value = int(self.integer_digits)
        return -value if self.negative else value

    @property
    def numeric_value(self) -> int | Decimal:
        """Return the complete exact value, including a decimal fraction."""

        if self.fraction_digits is None:
            return self.integer_value
        value = Decimal(f"{self.integer_digits}.{self.fraction_digits}")
        return -value if self.negative else value


@dataclass(frozen=True)
class _Lexeme:
    text: str
    source_index: int


@dataclass(frozen=True)
class _IntegerCandidate:
    value: int
    end: int
    source_is_digits: bool = False


@dataclass(frozen=True)
class _ParseCandidate:
    kind: NumberKind
    end: int
    negative: bool
    integer_digits: str
    fraction_digits: str | None = None
    source_is_digits: bool = False
    whole_part_omitted: bool = False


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
            raise TypeError("number catalog YAML keys must be scalar") from exc
        if duplicate:
            raise ValueError(f"duplicate number catalog key: {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def load_number_catalog(path: str | Path) -> NumberCatalog:
    with Path(path).open("r", encoding="utf-8") as handle:
        try:
            raw = yaml.load(handle, Loader=_UniqueKeyLoader)
        except yaml.YAMLError as exc:
            raise ValueError(f"invalid number catalog YAML: {exc}") from exc
    return number_catalog_from_data(raw)


@lru_cache(maxsize=1)
def load_default_number_catalog() -> NumberCatalog:
    return load_number_catalog(locate_default_number_catalog())


def locate_default_number_catalog() -> Path:
    if DEFAULT_NUMBER_CATALOG_PATH.is_file():
        return DEFAULT_NUMBER_CATALOG_PATH
    source_path = Path(__file__).resolve().parents[2] / DEFAULT_NUMBER_CATALOG_PATH
    if source_path.is_file():
        return source_path
    installed = _locate_installed_catalog()
    if installed is not None:
        return installed
    raise FileNotFoundError(
        "Default number catalog not found in source or installed data: "
        f"{DEFAULT_NUMBER_CATALOG_PATH}"
    )


def number_catalog_from_data(raw: object) -> NumberCatalog:
    root = _require_mapping(raw, "number catalog")
    _require_exact_keys(
        root,
        required={"schema_version", "locale", "numbers"},
        context="number catalog",
    )
    if root["schema_version"] != 1 or type(root["schema_version"]) is not int:
        raise ValueError("number catalog schema version must be 1")
    locale = root["locale"]
    if not isinstance(locale, str) or not _LOCALE_RE.fullmatch(locale):
        raise ValueError("number catalog locale is invalid")
    numbers = _require_mapping(root["numbers"], "number catalog numbers")
    _require_exact_keys(
        numbers,
        required={
            "units",
            "teens",
            "tens",
            "scales",
            "signs",
            "decimal_markers",
            "fraction_zero_words",
            "year_zero_words",
            "connector",
            "parser_only_words",
        },
        context="number catalog numbers",
    )
    units = _load_word_values(numbers["units"], "number catalog units")
    teens = _load_word_values(numbers["teens"], "number catalog teens")
    tens = _load_word_values(numbers["tens"], "number catalog tens")
    scales = _load_word_values(numbers["scales"], "number catalog scales")
    signs = _load_word_list(numbers["signs"], "number catalog signs")
    decimal_markers = _load_word_list(
        numbers["decimal_markers"],
        "number catalog decimal_markers",
    )
    fraction_zero_words = _load_word_list(
        numbers["fraction_zero_words"],
        "number catalog fraction_zero_words",
    )
    year_zero_words = _load_word_list(
        numbers["year_zero_words"],
        "number catalog year_zero_words",
    )
    parser_only_words = _load_word_list(
        numbers["parser_only_words"],
        "number catalog parser_only_words",
    )
    connector = numbers["connector"]
    if not isinstance(connector, str):
        raise TypeError("number catalog connector must be a string")
    digest = number_catalog_semantic_digest(
        schema_version=1,
        locale=locale,
        units=units,
        teens=teens,
        tens=tens,
        scales=scales,
        signs=signs,
        decimal_markers=decimal_markers,
        fraction_zero_words=fraction_zero_words,
        year_zero_words=year_zero_words,
        connector=connector,
        parser_only_words=parser_only_words,
    )
    return NumberCatalog(
        identity=NumberCatalogIdentity(1, locale, digest),
        units=units,
        teens=teens,
        tens=tens,
        scales=scales,
        signs=signs,
        decimal_markers=decimal_markers,
        fraction_zero_words=fraction_zero_words,
        year_zero_words=year_zero_words,
        connector=connector,
        parser_only_words=parser_only_words,
    )


def number_catalog_semantic_digest(
    *,
    schema_version: NumberCatalogSchemaVersion,
    locale: str,
    units: tuple[tuple[str, int], ...],
    teens: tuple[tuple[str, int], ...],
    tens: tuple[tuple[str, int], ...],
    scales: tuple[tuple[str, int], ...],
    signs: tuple[str, ...],
    decimal_markers: tuple[str, ...],
    fraction_zero_words: tuple[str, ...],
    year_zero_words: tuple[str, ...],
    connector: str,
    parser_only_words: tuple[str, ...],
) -> str:
    canonical = {
        "schema_version": schema_version,
        "locale": locale,
        "numbers": {
            "units": dict(sorted(units)),
            "teens": dict(sorted(teens)),
            "tens": dict(sorted(tens)),
            "scales": dict(sorted(scales)),
            "signs": sorted(signs),
            "decimal_markers": sorted(decimal_markers),
            "fraction_zero_words": sorted(fraction_zero_words),
            "year_zero_words": sorted(year_zero_words),
            "connector": connector,
            "parser_only_words": sorted(parser_only_words),
        },
    }
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return sha256(b"voice-muffin.number-catalog.v1\0" + encoded).hexdigest()


def parse_number_candidates(
    tokens: Sequence[str],
    *,
    catalog: NumberCatalog | None = None,
    maximum_scale: MaximumNumberScale = "million",
    maximum_fraction_digits: int = NUMBER_MAX_FRACTION_DIGITS,
    year_minimum: int = 1900,
    year_maximum: int = 2100,
) -> tuple[NumberParse, ...]:
    selected = catalog or load_default_number_catalog()
    _validate_parse_options(
        maximum_scale,
        maximum_fraction_digits,
        year_minimum,
        year_maximum,
    )
    lexemes = _lexemes(tokens[:NUMBER_MAX_PARSE_TOKENS], selected)
    if not lexemes:
        return ()
    internal = _parse_candidates(
        lexemes,
        selected,
        maximum_scale=maximum_scale,
        maximum_fraction_digits=maximum_fraction_digits,
        year_minimum=year_minimum,
        year_maximum=year_maximum,
    )
    values: dict[
        tuple[NumberKind, int, bool, str, str | None, bool, bool],
        NumberParse,
    ] = {}
    for candidate in internal:
        if not _at_source_boundary(lexemes, candidate.end):
            continue
        consumed = lexemes[candidate.end - 1].source_index + 1
        value = NumberParse(
            kind=candidate.kind,
            tokens_consumed=consumed,
            negative=candidate.negative,
            integer_digits=candidate.integer_digits,
            fraction_digits=candidate.fraction_digits,
            source_is_digits=candidate.source_is_digits,
            whole_part_omitted=candidate.whole_part_omitted,
        )
        key = (
            value.kind,
            value.tokens_consumed,
            value.negative,
            value.integer_digits,
            value.fraction_digits,
            value.source_is_digits,
            value.whole_part_omitted,
        )
        values[key] = value
    priority = {"year": 2, "decimal": 1, "cardinal": 0}
    return tuple(
        sorted(
            values.values(),
            key=lambda value: (
                -value.tokens_consumed,
                -priority[value.kind],
                value.negative,
                value.integer_digits,
                value.fraction_digits or "",
                value.whole_part_omitted,
            ),
        )
    )


def parse_number_tokens(
    tokens: Sequence[str],
    *,
    catalog: NumberCatalog | None = None,
    maximum_scale: MaximumNumberScale = "million",
    maximum_fraction_digits: int = NUMBER_MAX_FRACTION_DIGITS,
    year_minimum: int = 1900,
    year_maximum: int = 2100,
) -> NumberParse | None:
    values = parse_number_candidates(
        tokens,
        catalog=catalog,
        maximum_scale=maximum_scale,
        maximum_fraction_digits=maximum_fraction_digits,
        year_minimum=year_minimum,
        year_maximum=year_maximum,
    )
    return values[0] if values else None


def cardinal_vocabulary(
    catalog: NumberCatalog | None = None,
) -> tuple[str, ...]:
    selected = catalog or load_default_number_catalog()
    words = {
        *(word for word, _ in selected.units),
        *(word for word, _ in selected.teens),
        *(word for word, _ in selected.tens),
        *(word for word, _ in selected.scales),
        *selected.signs,
        selected.connector,
        *selected.year_zero_words,
    }
    return tuple(sorted(words - set(selected.parser_only_words)))


def is_number_vocabulary_token(
    token: str,
    catalog: NumberCatalog | None = None,
) -> bool:
    selected = catalog or load_default_number_catalog()
    normalized = token.casefold()
    if _SIGNED_DIGITS_RE.fullmatch(normalized):
        return True
    if normalized in selected.vocabulary:
        return True
    parts = normalized.split("-")
    return len(parts) > 1 and all(part and part in selected.vocabulary for part in parts)


def is_hard_number_token(
    token: str,
    catalog: NumberCatalog | None = None,
) -> bool:
    selected = catalog or load_default_number_catalog()
    normalized = token.casefold()
    if _SIGNED_DIGITS_RE.fullmatch(normalized):
        return True
    hard = {
        *(word for word, _ in selected.units),
        *(word for word, _ in selected.teens),
        *(word for word, _ in selected.tens),
    }
    if normalized in hard:
        return True
    parts = normalized.split("-")
    return len(parts) > 1 and all(part and part in hard for part in parts)


def _parse_candidates(
    lexemes: tuple[_Lexeme, ...],
    catalog: NumberCatalog,
    *,
    maximum_scale: MaximumNumberScale,
    maximum_fraction_digits: int,
    year_minimum: int,
    year_maximum: int,
) -> tuple[_ParseCandidate, ...]:
    direct = lexemes[0].text
    if direct.startswith("-") and _SIGNED_DIGITS_RE.fullmatch(direct):
        # Fused signed tokens keep their frozen standalone behavior. The M116
        # compositions require an unsigned token, optionally after a spoken sign.
        numeric = int(direct)
        if abs(numeric) <= _SCALE_LIMITS[maximum_scale]:
            return (
                _ParseCandidate(
                    "cardinal",
                    1,
                    numeric < 0,
                    str(abs(numeric)),
                    source_is_digits=True,
                ),
            )
        return ()
    signs = set(catalog.signs)
    negative = lexemes[0].text in signs
    start = 1 if negative else 0
    if start >= len(lexemes):
        return ()
    values: list[_ParseCandidate] = []
    maximum_scale_value = {
        "hundred": 0,
        "thousand": 1_000,
        "million": 1_000_000,
    }[maximum_scale]
    if lexemes[start].text in catalog.decimal_markers:
        # A spoken decimal marker may omit its whole zero ("point five").
        for fraction_digits, end in _parse_fraction(
            lexemes,
            start + 1,
            catalog,
            maximum_fraction_digits,
        ):
            values.append(
                _ParseCandidate(
                    "decimal",
                    end,
                    negative,
                    "0",
                    fraction_digits=fraction_digits,
                    whole_part_omitted=True,
                )
            )
    cardinals = _parse_cardinal_level(
        lexemes,
        start,
        catalog,
        maximum_scale_value,
    )
    maximum_value = _SCALE_LIMITS[maximum_scale]
    for cardinal in cardinals:
        if cardinal.value <= maximum_value:
            values.append(
                _ParseCandidate(
                    "cardinal",
                    cardinal.end,
                    negative,
                    str(cardinal.value),
                    # A spoken sign still requires lexical rendering even
                    # when the magnitude arrived as a digit token.
                    source_is_digits=(cardinal.source_is_digits and not negative),
                )
            )
        digit_scale = _parse_digit_scale_candidate(
            lexemes,
            start,
            cardinal,
            catalog,
            maximum_scale=maximum_scale,
        )
        if digit_scale is not None and digit_scale.value <= maximum_value:
            values.append(
                _ParseCandidate(
                    "cardinal",
                    digit_scale.end,
                    negative,
                    str(digit_scale.value),
                    # A mixed digit-plus-word shape still needs rendering.
                    source_is_digits=False,
                )
            )
        if (
            cardinal.end < len(lexemes)
            and lexemes[cardinal.end].text in catalog.decimal_markers
        ):
            for fraction_digits, end in _parse_fraction(
                lexemes,
                cardinal.end + 1,
                catalog,
                maximum_fraction_digits,
            ):
                values.append(
                    _ParseCandidate(
                        "decimal",
                        end,
                        negative,
                        str(cardinal.value),
                        fraction_digits=fraction_digits,
                    )
                )
    if not negative:
        for value, end in _parse_years(
            lexemes,
            catalog,
            year_minimum,
            year_maximum,
        ):
            values.append(
                _ParseCandidate(
                    "year",
                    end,
                    False,
                    str(value),
                )
            )
    return tuple(values)


def _parse_digit_scale_candidate(
    lexemes: tuple[_Lexeme, ...],
    start: int,
    cardinal: _IntegerCandidate,
    catalog: NumberCatalog,
    *,
    maximum_scale: MaximumNumberScale,
) -> _IntegerCandidate | None:
    """Parse only one unsigned digit token followed by one scale word."""

    if (
        not cardinal.source_is_digits
        or cardinal.value <= 0
        or cardinal.end != start + 1
        or cardinal.end >= len(lexemes)
        or not _UNSIGNED_DIGITS_RE.fullmatch(lexemes[start].text)
    ):
        return None
    scale = catalog.scale_values.get(lexemes[cardinal.end].text)
    maximum_scale_value = catalog.scale_values[maximum_scale]
    if scale is None or scale > maximum_scale_value:
        return None
    scaled_value = cardinal.value * scale
    if scaled_value > NUMBER_MAX_VALUE:
        return None
    # Do not parse a remainder: `3 hundred and five` stays one malformed run.
    return _IntegerCandidate(scaled_value, cardinal.end + 1)


def _parse_cardinal_level(
    lexemes: tuple[_Lexeme, ...],
    start: int,
    catalog: NumberCatalog,
    maximum_scale_value: int,
) -> tuple[_IntegerCandidate, ...]:
    groups = _parse_group(lexemes, start, catalog)
    values: list[_IntegerCandidate] = list(groups)
    scales = catalog.scale_values
    for group in groups:
        if group.source_is_digits or group.value <= 0 or group.end >= len(lexemes):
            continue
        scale = scales.get(lexemes[group.end].text)
        if scale not in {1_000, 1_000_000} or scale > maximum_scale_value:
            continue
        scaled_end = group.end + 1
        scaled_value = group.value * scale
        if scaled_value > NUMBER_MAX_VALUE:
            continue
        values.append(_IntegerCandidate(scaled_value, scaled_end))
        lower_scale = 1_000 if scale == 1_000_000 else 0
        for remainder in _parse_cardinal_level(
            lexemes,
            scaled_end,
            catalog,
            lower_scale,
        ):
            if 0 < remainder.value < scale:
                values.append(
                    _IntegerCandidate(
                        scaled_value + remainder.value,
                        remainder.end,
                    )
                )
    return _dedupe_integer_candidates(values)


def _parse_group(
    lexemes: tuple[_Lexeme, ...],
    start: int,
    catalog: NumberCatalog,
) -> tuple[_IntegerCandidate, ...]:
    values: list[_IntegerCandidate] = list(
        _parse_sub_hundred(lexemes, start, catalog)
    )
    if start + 1 >= len(lexemes):
        return _dedupe_integer_candidates(values)
    units = catalog.unit_values
    leading = units.get(lexemes[start].text)
    if leading is None or not 1 <= leading <= 9:
        return _dedupe_integer_candidates(values)

    # Colloquial hundreds omit "hundred" ("one eighty" -> 180). Parse the
    # shape here so transcription, command slots, and Show share one rule.
    for remainder in _parse_sub_hundred(lexemes, start + 1, catalog):
        if 10 <= remainder.value <= 99 and not remainder.source_is_digits:
            values.append(
                _IntegerCandidate(
                    leading * 100 + remainder.value,
                    remainder.end,
                )
            )
    if (
        start + 2 < len(lexemes)
        and lexemes[start + 1].text in catalog.year_zero_words
        and 1 <= units.get(lexemes[start + 2].text, -1) <= 9
    ):
        values.append(
            _IntegerCandidate(
                leading * 100 + units[lexemes[start + 2].text],
                start + 3,
            )
        )

    if lexemes[start + 1].text != "hundred":
        return _dedupe_integer_candidates(values)
    hundred_value = leading * 100
    hundred_end = start + 2
    values.append(_IntegerCandidate(hundred_value, hundred_end))
    for remainder in _parse_sub_hundred(lexemes, hundred_end, catalog):
        if 0 < remainder.value < 100 and not remainder.source_is_digits:
            values.append(
                _IntegerCandidate(hundred_value + remainder.value, remainder.end)
            )
    if (
        hundred_end < len(lexemes)
        and lexemes[hundred_end].text == catalog.connector
    ):
        for remainder in _parse_sub_hundred(
            lexemes,
            hundred_end + 1,
            catalog,
        ):
            if 0 < remainder.value < 100 and not remainder.source_is_digits:
                values.append(
                    _IntegerCandidate(hundred_value + remainder.value, remainder.end)
                )
    return _dedupe_integer_candidates(values)


def _parse_sub_hundred(
    lexemes: tuple[_Lexeme, ...],
    start: int,
    catalog: NumberCatalog,
) -> tuple[_IntegerCandidate, ...]:
    if start >= len(lexemes):
        return ()
    token = lexemes[start].text
    if _UNSIGNED_DIGITS_RE.fullmatch(token):
        value = int(token)
        if value <= NUMBER_MAX_VALUE:
            return (_IntegerCandidate(value, start + 1, True),)
        return ()
    units = catalog.unit_values
    teens = catalog.teen_values
    tens = catalog.tens_values
    if token in units:
        return (_IntegerCandidate(units[token], start + 1),)
    if token in teens:
        return (_IntegerCandidate(teens[token], start + 1),)
    tens_value = tens.get(token)
    if tens_value is None:
        return ()
    values = [_IntegerCandidate(tens_value, start + 1)]
    if start + 1 < len(lexemes):
        unit = units.get(lexemes[start + 1].text)
        if unit is not None and 1 <= unit <= 9:
            values.append(_IntegerCandidate(tens_value + unit, start + 2))
    return tuple(values)


def _parse_fraction(
    lexemes: tuple[_Lexeme, ...],
    start: int,
    catalog: NumberCatalog,
    maximum_digits: int,
) -> tuple[tuple[str, int], ...]:
    if start >= len(lexemes):
        return ()
    token = lexemes[start].text
    if _UNSIGNED_DIGITS_RE.fullmatch(token):
        if 1 <= len(token) <= maximum_digits:
            return ((token, start + 1),)
        return ()
    digit_values = catalog.unit_values
    zero_words = set(catalog.fraction_zero_words)
    values: list[tuple[str, int]] = []
    digits: list[str] = []
    index = start
    while index < len(lexemes) and len(digits) < maximum_digits:
        word = lexemes[index].text
        if word in zero_words:
            digit = 0
        else:
            value = digit_values.get(word)
            if value is None or not 0 <= value <= 9:
                break
            digit = value
        digits.append(str(digit))
        index += 1
        values.append(("".join(digits), index))
    for candidate in _parse_sub_hundred(lexemes, start, catalog):
        if (
            10 <= candidate.value <= 99
            and not candidate.source_is_digits
            and maximum_digits >= 2
        ):
            values.append((f"{candidate.value:02d}", candidate.end))
    return tuple(dict.fromkeys(values))


def _parse_years(
    lexemes: tuple[_Lexeme, ...],
    catalog: NumberCatalog,
    minimum: int,
    maximum: int,
) -> tuple[tuple[int, int], ...]:
    if not lexemes:
        return ()
    units = catalog.unit_values
    centuries = {"nineteen": 19, "twenty": 20}
    values: list[tuple[int, int]] = []
    first = lexemes[0].text
    century = centuries.get(first)
    if century is not None:
        base = century * 100
        if len(lexemes) >= 2 and lexemes[1].text == "hundred":
            values.append((base, 2))
            values.extend(
                _year_remainder_candidates(
                    lexemes,
                    2,
                    base,
                    catalog,
                    allow_connector=True,
                )
            )
        for remainder in _parse_sub_hundred(lexemes, 1, catalog):
            if 10 <= remainder.value <= 99 and not remainder.source_is_digits:
                values.append((base + remainder.value, remainder.end))
        if (
            len(lexemes) >= 3
            and lexemes[1].text in catalog.year_zero_words
            and 1 <= units.get(lexemes[2].text, -1) <= 9
        ):
            values.append((base + units[lexemes[2].text], 3))
    if (
        len(lexemes) >= 3
        and lexemes[0].text == "twenty"
        and lexemes[1].text == "one"
        and lexemes[2].text == "hundred"
    ):
        values.append((2100, 3))
    if (
        len(lexemes) >= 2
        and lexemes[0].text == "two"
        and lexemes[1].text == "thousand"
    ):
        values.append((2000, 2))
        values.extend(
            _year_remainder_candidates(
                lexemes,
                2,
                2000,
                catalog,
                allow_connector=True,
            )
        )
        index = 2
        if index < len(lexemes) and lexemes[index].text == catalog.connector:
            index += 1
        if (
            index + 1 < len(lexemes)
            and lexemes[index].text == "one"
            and lexemes[index + 1].text == "hundred"
        ):
            values.append((2100, index + 2))
    return tuple(
        dict.fromkeys(
            (value, end)
            for value, end in values
            if minimum <= value <= maximum
        )
    )


def _year_remainder_candidates(
    lexemes: tuple[_Lexeme, ...],
    start: int,
    base: int,
    catalog: NumberCatalog,
    *,
    allow_connector: bool,
) -> tuple[tuple[int, int], ...]:
    positions = [start]
    if (
        allow_connector
        and start < len(lexemes)
        and lexemes[start].text == catalog.connector
    ):
        positions.append(start + 1)
    values: list[tuple[int, int]] = []
    units = catalog.unit_values
    for position in positions:
        for remainder in _parse_sub_hundred(lexemes, position, catalog):
            if 1 <= remainder.value <= 99 and not remainder.source_is_digits:
                values.append((base + remainder.value, remainder.end))
        if (
            position + 1 < len(lexemes)
            and lexemes[position].text in catalog.year_zero_words
            and 1 <= units.get(lexemes[position + 1].text, -1) <= 9
        ):
            values.append(
                (base + units[lexemes[position + 1].text], position + 2)
            )
    return tuple(dict.fromkeys(values))


def _lexemes(tokens: Sequence[str], catalog: NumberCatalog) -> tuple[_Lexeme, ...]:
    values: list[_Lexeme] = []
    tens = catalog.tens_values
    units = catalog.unit_values
    for source_index, raw in enumerate(tokens):
        if not isinstance(raw, str):
            raise TypeError("number parser tokens must be strings")
        normalized = raw.casefold()
        parts = normalized.split("-")
        if (
            len(parts) == 2
            and parts[0] in tens
            and 1 <= units.get(parts[1], -1) <= 9
        ):
            values.extend(_Lexeme(part, source_index) for part in parts)
        else:
            values.append(_Lexeme(normalized, source_index))
    return tuple(values)


def _at_source_boundary(lexemes: tuple[_Lexeme, ...], end: int) -> bool:
    return end == len(lexemes) or lexemes[end - 1].source_index != lexemes[end].source_index


def _dedupe_integer_candidates(
    values: Sequence[_IntegerCandidate],
) -> tuple[_IntegerCandidate, ...]:
    return tuple(
        {
            (value.value, value.end, value.source_is_digits): value
            for value in values
        }.values()
    )


def _validate_parse_options(
    maximum_scale: MaximumNumberScale,
    maximum_fraction_digits: int,
    year_minimum: int,
    year_maximum: int,
) -> None:
    if maximum_scale not in _SCALE_LIMITS:
        raise ValueError("maximum number scale must be hundred, thousand, or million")
    if (
        not isinstance(maximum_fraction_digits, int)
        or isinstance(maximum_fraction_digits, bool)
        or not 1 <= maximum_fraction_digits <= NUMBER_MAX_FRACTION_DIGITS
    ):
        raise ValueError("maximum fraction digits must be between 1 and 12")
    if any(
        not isinstance(value, int) or isinstance(value, bool)
        for value in (year_minimum, year_maximum)
    ):
        raise TypeError("year bounds must be integers")
    if not 0 <= year_minimum <= year_maximum <= NUMBER_MAX_VALUE:
        raise ValueError("year bounds are invalid")


def _validate_number_mapping(
    values: tuple[tuple[str, int], ...],
    name: str,
    expected_values: set[int],
) -> None:
    if not isinstance(values, tuple) or not values:
        raise ValueError(f"number catalog {name} must be a nonempty tuple")
    words = tuple(word for word, _ in values)
    numbers = tuple(value for _, value in values)
    if len(words) != len(set(words)) or not all(
        isinstance(word, str) and _WORD_RE.fullmatch(word) for word in words
    ):
        raise ValueError(f"number catalog {name} contains invalid words")
    if any(not isinstance(value, int) or isinstance(value, bool) for value in numbers):
        raise TypeError(f"number catalog {name} values must be integers")
    if set(numbers) != expected_values or len(numbers) != len(expected_values):
        raise ValueError(f"number catalog {name} values are incomplete or duplicated")


def _load_word_values(raw: object, context: str) -> tuple[tuple[str, int], ...]:
    mapping = _require_mapping(raw, context)
    values: list[tuple[str, int]] = []
    for word, value in mapping.items():
        if not isinstance(word, str):
            raise TypeError(f"{context} words must be strings")
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{context} values must be integers")
        values.append((word, value))
    return tuple(values)


def _load_word_list(raw: object, context: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or not raw or not all(
        isinstance(value, str) for value in raw
    ):
        raise TypeError(f"{context} must be a nonempty string list")
    return tuple(raw)


def _require_mapping(raw: object, context: str) -> Mapping[object, object]:
    if not isinstance(raw, Mapping):
        raise TypeError(f"{context} must be a mapping")
    return raw


def _require_exact_keys(
    raw: Mapping[object, object],
    *,
    required: set[str],
    context: str,
) -> None:
    if not all(isinstance(key, str) for key in raw):
        raise TypeError(f"{context} keys must be strings")
    actual = cast(set[str], set(raw))
    missing = required - actual
    unknown = actual - required
    if missing:
        raise ValueError(f"{context} is missing key(s): {', '.join(sorted(missing))}")
    if unknown:
        raise ValueError(f"{context} has unknown key(s): {', '.join(sorted(unknown))}")


def _locate_installed_catalog() -> Path | None:
    try:
        installed_distribution = distribution("voice-muffin")
    except PackageNotFoundError:
        return None
    direct = Path(
        str(
            installed_distribution.locate_file(
                DEFAULT_NUMBER_CATALOG_PATH.as_posix()
            )
        )
    )
    if direct.is_file():
        return direct
    expected = DEFAULT_NUMBER_CATALOG_PATH.parts
    for installed_file in installed_distribution.files or ():
        if installed_file.parts[-len(expected) :] != expected:
            continue
        path = Path(str(installed_distribution.locate_file(installed_file)))
        if path.is_file():
            return path
    return None


__all__ = [
    "DEFAULT_NUMBER_CATALOG_PATH",
    "NUMBER_MAX_FRACTION_DIGITS",
    "NUMBER_MAX_PARSE_TOKENS",
    "NUMBER_MAX_VALUE",
    "MaximumNumberScale",
    "NumberCatalog",
    "NumberCatalogIdentity",
    "NumberCatalogSchemaVersion",
    "NumberKind",
    "NumberParse",
    "canonicalize_integer_homophone",
    "cardinal_vocabulary",
    "is_hard_number_token",
    "is_number_vocabulary_token",
    "load_default_number_catalog",
    "load_number_catalog",
    "locate_default_number_catalog",
    "number_catalog_from_data",
    "number_catalog_semantic_digest",
    "parse_number_candidates",
    "parse_number_tokens",
]
