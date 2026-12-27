# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from voice_muffin.number_parsing import (
    NUMBER_MAX_PARSE_TOKENS,
    NUMBER_MAX_VALUE,
    NumberCatalog,
    canonicalize_integer_homophone,
    cardinal_vocabulary,
    load_default_number_catalog,
    parse_number_candidates,
    parse_number_tokens,
)


@dataclass(frozen=True)
class IntegerTokenRepair:
    """One reviewed token substitution inside an integer reading."""

    token_offset: int
    observed_token: str
    canonical_token: str


@dataclass(frozen=True)
class IntegerReading:
    """One semantic cardinal/year reading of the leading integer tokens."""

    value: int
    tokens_consumed: int
    repairs: tuple[IntegerTokenRepair, ...] = ()


def parse_int_tokens(
    tokens: Sequence[str],
    *,
    catalog: NumberCatalog | None = None,
) -> tuple[int, int] | None:
    """Parse a leading signed en-US cardinal or year through 999,999,999."""

    parsed = parse_number_tokens(
        tokens,
        catalog=catalog or load_default_number_catalog(),
    )
    if parsed is None or parsed.kind == "decimal":
        return None
    return parsed.integer_value, parsed.tokens_consumed


def integer_readings(
    tokens: Sequence[str],
    *,
    allow_homophones: bool,
    catalog: NumberCatalog | None = None,
) -> tuple[IntegerReading, ...]:
    """Return canonical and reviewed homophone integer readings.

    This command-slot surface shares its reviewed repairs with an explicitly
    requested ``numeral`` target; automatic transcription remains exact.
    """

    selected = catalog or load_default_number_catalog()
    normalized = tuple(
        tokens[index].casefold()
        for index in range(min(len(tokens), NUMBER_MAX_PARSE_TOKENS))
    )
    if not normalized:
        return ()

    readings: dict[tuple[int, int], IntegerReading] = {}
    for value, consumed in _integer_candidates(normalized, selected):
        readings[(value, consumed)] = IntegerReading(value, consumed)

    if allow_homophones:
        canonicalized = tuple(
            canonicalize_integer_homophone(token)
            for token in normalized
        )
        for value, consumed in _integer_candidates(canonicalized, selected):
            token_repairs = tuple(
                IntegerTokenRepair(
                    token_offset=index,
                    observed_token=normalized[index],
                    canonical_token=canonicalized[index],
                )
                for index in range(consumed)
                if normalized[index] != canonicalized[index]
            )
            if token_repairs:
                reading = IntegerReading(value, consumed, token_repairs)
                key = (value, consumed)
                existing = readings.get(key)
                if existing is None or len(reading.repairs) < len(existing.repairs):
                    readings[key] = reading

    return tuple(
        sorted(
            readings.values(),
            key=lambda reading: (
                len(reading.repairs),
                reading.tokens_consumed,
                reading.value,
                tuple(
                    (
                        repair.token_offset,
                        repair.observed_token,
                        repair.canonical_token,
                    )
                    for repair in reading.repairs
                ),
            ),
        )
    )


def _integer_candidates(
    tokens: tuple[str, ...],
    catalog: NumberCatalog,
) -> tuple[tuple[int, int], ...]:
    parsed = parse_number_candidates(tokens, catalog=catalog)
    # A complete decimal is one semantic phrase, not an integer prefix followed
    # by unrelated words. Command slots therefore reject the whole reading.
    if parsed and parsed[0].kind == "decimal":
        return ()
    return tuple(
        dict.fromkeys(
            (value.integer_value, value.tokens_consumed)
            for value in parsed
            if value.kind != "decimal"
        )
    )


def spoken_integer_vocabulary(
    catalog: NumberCatalog | None = None,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> tuple[str, ...]:
    selected = catalog or load_default_number_catalog()
    if minimum is not None and (
        not isinstance(minimum, int) or isinstance(minimum, bool)
    ):
        raise TypeError("integer vocabulary minimum must be an integer")
    if maximum is not None and (
        not isinstance(maximum, int) or isinstance(maximum, bool)
    ):
        raise TypeError("integer vocabulary maximum must be an integer")
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError("integer vocabulary bounds are reversed")
    words = set(cardinal_vocabulary(selected))
    scale_by_word = selected.scale_values
    largest_magnitude = max(
        abs(minimum if minimum is not None else -NUMBER_MAX_VALUE),
        abs(maximum if maximum is not None else NUMBER_MAX_VALUE),
    )
    for word, scale in scale_by_word.items():
        if largest_magnitude < scale:
            words.discard(word)
    if largest_magnitude < 100:
        words.discard(selected.connector)
    if minimum is not None and minimum >= 0:
        words.difference_update(selected.signs)
    return tuple(sorted(words))


def render_int_tokens(
    value: int,
    *,
    catalog: NumberCatalog | None = None,
) -> tuple[str, ...]:
    """Render one ordinary en-US cardinal integer in the supported range."""

    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("spoken integer value must be an integer")
    if not -NUMBER_MAX_VALUE <= value <= NUMBER_MAX_VALUE:
        raise ValueError(
            "spoken integer value must be between -999999999 and 999999999"
        )
    selected = catalog or load_default_number_catalog()
    prefix = (selected.signs[0],) if value < 0 else ()
    return (*prefix, *_render_unsigned(abs(value), selected))


def _render_unsigned(value: int, catalog: NumberCatalog) -> tuple[str, ...]:
    units = {number: word for word, number in catalog.units}
    teens = {number: word for word, number in catalog.teens}
    tens = {number: word for word, number in catalog.tens}
    if value < 10:
        return (units[value],)
    if value < 20:
        return (teens[value],)
    if value < 100:
        tens_value = value - value % 10
        remainder = value % 10
        return (tens[tens_value],) if not remainder else (tens[tens_value], units[remainder])
    if value < 1_000:
        hundreds, remainder = divmod(value, 100)
        rendered: tuple[str, ...] = (units[hundreds], "hundred")
        return rendered if not remainder else (*rendered, *_render_unsigned(remainder, catalog))
    if value < 1_000_000:
        thousands, remainder = divmod(value, 1_000)
        thousands_rendered = (*_render_unsigned(thousands, catalog), "thousand")
        return (
            thousands_rendered
            if not remainder
            else (*thousands_rendered, *_render_unsigned(remainder, catalog))
        )
    millions, remainder = divmod(value, 1_000_000)
    millions_rendered = (*_render_unsigned(millions, catalog), "million")
    return (
        millions_rendered
        if not remainder
        else (*millions_rendered, *_render_unsigned(remainder, catalog))
    )


__all__ = [
    "IntegerReading",
    "IntegerTokenRepair",
    "integer_readings",
    "parse_int_tokens",
    "render_int_tokens",
    "spoken_integer_vocabulary",
]
