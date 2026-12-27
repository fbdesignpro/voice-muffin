# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Literal, TypeAlias

from voice_muffin.number_parsing import (
    NUMBER_MAX_FRACTION_DIGITS,
    NUMBER_MAX_VALUE,
    MaximumNumberScale,
    NumberCatalog,
    NumberKind,
    NumberParse,
    canonicalize_integer_homophone,
    is_hard_number_token,
    is_number_vocabulary_token,
    load_default_number_catalog,
    parse_number_candidates,
)
from voice_muffin.transcription.punctuation import SpokenToken, tokenize_spoken_text

MalformedNumberCode: TypeAlias = Literal[
    "mixed_words_digits",
    "number_like_tail",
    "ambiguous",
    "out_of_range",
    "unsupported_form",
    "invalid_arrangement",
    "fraction_too_long",
]
NumberDecisionSource: TypeAlias = Literal["automatic", "numeral"]
NumberDecisionOutcome: TypeAlias = Literal[
    "converted",
    "preserved",
    "skipped",
    "rejected",
]

_UNSUPPORTED_NUMBER_WORDS = frozenset(
    {
        "plus",
        "half",
        "halves",
        "quarter",
        "quarters",
        "percent",
        "percentage",
        "billion",
    }
)
_UNSUPPORTED_SCALE_WORDS = frozenset({"billion"})


@dataclass(frozen=True)
class NotNumberPhrase:
    kind: Literal["not_number"] = "not_number"


@dataclass(frozen=True)
class NumberTokenRepair:
    """One reviewed observed-to-canonical token repair in a numeric phrase."""

    token_index: int
    observed_token: str
    canonical_token: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.token_index, int)
            or isinstance(self.token_index, bool)
            or self.token_index < 0
        ):
            raise ValueError("number repair token index must be nonnegative")
        if not isinstance(self.observed_token, str) or not self.observed_token:
            raise ValueError("number repair observed token must be nonempty")
        if not isinstance(self.canonical_token, str) or not self.canonical_token:
            raise ValueError("number repair canonical token must be nonempty")
        if self.observed_token == self.canonical_token:
            raise ValueError("number repair must change its observed token")


@dataclass(frozen=True)
class CanonicalNumberPhrase:
    parse: NumberParse
    token_start: int
    token_end: int
    character_start: int
    character_end: int
    repairs: tuple[NumberTokenRepair, ...] = ()
    kind: Literal["canonical"] = "canonical"

    def __post_init__(self) -> None:
        if not isinstance(self.parse, NumberParse):
            raise TypeError("canonical number phrase parse is invalid")
        _validate_span(self)
        _validate_repairs(self.repairs, self.token_start, self.token_end)

    @property
    def value(self) -> int | Decimal:
        return self.parse.numeric_value

    @property
    def number_kind(self) -> NumberKind:
        return self.parse.kind


@dataclass(frozen=True)
class MalformedNumberPhrase:
    code: MalformedNumberCode
    token_start: int
    token_end: int
    character_start: int
    character_end: int
    repairs: tuple[NumberTokenRepair, ...] = ()
    kind: Literal["malformed"] = "malformed"

    def __post_init__(self) -> None:
        if self.code not in {
            "mixed_words_digits",
            "number_like_tail",
            "ambiguous",
            "out_of_range",
            "unsupported_form",
            "invalid_arrangement",
            "fraction_too_long",
        }:
            raise ValueError(f"unsupported malformed-number code: {self.code!r}")
        _validate_span(self)
        _validate_repairs(self.repairs, self.token_start, self.token_end)


@dataclass(frozen=True)
class NumberRenderDecision:
    source: NumberDecisionSource
    kind: NumberKind | Literal["malformed"]
    outcome: NumberDecisionOutcome
    reason: str | None
    text: str
    rendered: str | None
    token_start: int
    token_end: int
    character_start: int
    character_end: int
    repairs: tuple[NumberTokenRepair, ...] = ()
    # Token and character spans stay in recognition source coordinates; the
    # rendered span locates the same decision in the final intrinsic text, and
    # is absent only when a rejected render produced no output at all.
    rendered_character_start: int | None = None
    rendered_character_end: int | None = None

    def __post_init__(self) -> None:
        if self.source not in {"automatic", "numeral"}:
            raise ValueError(f"unsupported number decision source: {self.source!r}")
        if self.kind not in {"cardinal", "decimal", "year", "malformed"}:
            raise ValueError(f"unsupported number decision kind: {self.kind!r}")
        if self.outcome not in {"converted", "preserved", "skipped", "rejected"}:
            raise ValueError(f"unsupported number decision outcome: {self.outcome!r}")
        if self.reason is not None and (
            not isinstance(self.reason, str) or not self.reason
        ):
            raise ValueError("number decision reason must be nonempty when present")
        if not isinstance(self.text, str) or not self.text:
            raise ValueError("number decision text must be nonempty")
        if self.rendered is not None and not isinstance(self.rendered, str):
            raise TypeError("number decision rendered text must be a string")
        _validate_span(self)
        _validate_repairs(self.repairs, self.token_start, self.token_end)
        if self.repairs and self.source != "numeral":
            raise ValueError("only numeral decisions may carry homophone repairs")
        _validate_rendered_span(self)


NumberPhraseResult: TypeAlias = (
    NotNumberPhrase | CanonicalNumberPhrase | MalformedNumberPhrase
)
ScannedNumberPhrase: TypeAlias = CanonicalNumberPhrase | MalformedNumberPhrase


def find_first_number_phrase(
    text: str,
    *,
    catalog: NumberCatalog | None = None,
    maximum_scale: MaximumNumberScale = "million",
    maximum_fraction_digits: int = NUMBER_MAX_FRACTION_DIGITS,
    year_minimum: int = 1900,
    year_maximum: int = 2100,
    allow_homophones: bool = False,
) -> NumberPhraseResult:
    values = scan_number_phrases(
        text,
        catalog=catalog,
        maximum_scale=maximum_scale,
        maximum_fraction_digits=maximum_fraction_digits,
        year_minimum=year_minimum,
        year_maximum=year_maximum,
        allow_homophones=allow_homophones,
    )
    return values[0] if values else NotNumberPhrase()


def find_canonical_number_phrases(
    text: str,
    *,
    catalog: NumberCatalog | None = None,
    maximum_scale: MaximumNumberScale = "million",
    maximum_fraction_digits: int = NUMBER_MAX_FRACTION_DIGITS,
    year_minimum: int = 1900,
    year_maximum: int = 2100,
    allow_homophones: bool = False,
) -> tuple[CanonicalNumberPhrase, ...]:
    return tuple(
        value
        for value in scan_number_phrases(
            text,
            catalog=catalog,
            maximum_scale=maximum_scale,
            maximum_fraction_digits=maximum_fraction_digits,
            year_minimum=year_minimum,
            year_maximum=year_maximum,
            allow_homophones=allow_homophones,
        )
        if isinstance(value, CanonicalNumberPhrase)
    )


def scan_number_phrases(
    text: str,
    *,
    catalog: NumberCatalog | None = None,
    maximum_scale: MaximumNumberScale = "million",
    maximum_fraction_digits: int = NUMBER_MAX_FRACTION_DIGITS,
    year_minimum: int = 1900,
    year_maximum: int = 2100,
    allow_homophones: bool = False,
) -> tuple[ScannedNumberPhrase, ...]:
    selected = catalog or load_default_number_catalog()
    tokens = tokenize_spoken_text(text)
    observed = tuple(token.normalized for token in tokens)
    normalized = tuple(
        canonicalize_integer_homophone(token) if allow_homophones else token
        for token in observed
    )
    repairs = tuple(
        NumberTokenRepair(index, observed_token, canonical_token)
        for index, (observed_token, canonical_token) in enumerate(
            zip(observed, normalized, strict=True)
        )
        if observed_token != canonical_token
    )
    values: list[ScannedNumberPhrase] = []
    index = 0
    while index < len(tokens):
        if not _is_candidate_start(normalized, index, selected):
            index += 1
            continue
        classified = _classify_at(
            tokens,
            normalized,
            index,
            selected,
            maximum_scale=maximum_scale,
            maximum_fraction_digits=maximum_fraction_digits,
            year_minimum=year_minimum,
            year_maximum=year_maximum,
        )
        classified_repairs = tuple(
            repair
            for repair in repairs
            if classified.token_start <= repair.token_index < classified.token_end
        )
        values.append(
            replace(classified, repairs=classified_repairs)
            if classified_repairs
            else classified
        )
        index = max(index + 1, classified.token_end)
    return tuple(values)


def format_number_parse(
    value: NumberParse,
    *,
    decimal_separator: str,
    grouping_enabled: bool,
    grouping_separator: str,
    grouping_sizes: tuple[int, ...],
    grouping_minimum_integer_digits: int,
    group_years: bool,
) -> str:
    integer_digits = value.integer_digits
    should_group = grouping_enabled and (
        value.kind != "year" or group_years
    )
    if should_group and len(integer_digits) >= grouping_minimum_integer_digits:
        integer_digits = _group_digits(
            integer_digits,
            separator=grouping_separator,
            sizes=grouping_sizes,
        )
    rendered = "" if value.whole_part_omitted else integer_digits
    if value.fraction_digits is not None:
        rendered = f"{rendered}{decimal_separator}{value.fraction_digits}"
    return f"-{rendered}" if value.negative else rendered


def _classify_at(
    tokens: tuple[SpokenToken, ...],
    normalized: tuple[str, ...],
    index: int,
    catalog: NumberCatalog,
    *,
    maximum_scale: MaximumNumberScale,
    maximum_fraction_digits: int,
    year_minimum: int,
    year_maximum: int,
) -> CanonicalNumberPhrase | MalformedNumberPhrase:
    candidates = parse_number_candidates(
        normalized[index:],
        catalog=catalog,
        maximum_scale=maximum_scale,
        maximum_fraction_digits=maximum_fraction_digits,
        year_minimum=year_minimum,
        year_maximum=year_maximum,
    )
    if not candidates:
        end = _malformed_run_end(normalized, index, catalog)
        return _malformed(
            tokens,
            index,
            end,
            _malformed_code(normalized[index:end], catalog, maximum_fraction_digits),
        )
    selected = candidates[0]
    end = index + selected.tokens_consumed
    if _has_invalid_numeric_tail(normalized, end, catalog):
        malformed_end = _malformed_run_end(
            normalized,
            index,
            catalog,
            committed_end=end,
        )
        return _malformed(
            tokens,
            index,
            malformed_end,
            _malformed_code(
                normalized[index:malformed_end],
                catalog,
                maximum_fraction_digits,
            ),
        )
    return CanonicalNumberPhrase(
        parse=selected,
        token_start=index,
        token_end=end,
        character_start=tokens[index].start,
        character_end=tokens[end - 1].end,
    )


def _is_candidate_start(
    tokens: tuple[str, ...],
    index: int,
    catalog: NumberCatalog,
) -> bool:
    token = tokens[index]
    if is_hard_number_token(token, catalog):
        return True
    scales = set(catalog.scale_values)
    conditional = (
        set(catalog.signs)
        | set(catalog.decimal_markers)
        | set(catalog.year_zero_words)
        | scales
        | {"plus"}
        | _UNSUPPORTED_SCALE_WORDS
    )
    if token not in conditional:
        return False
    return index + 1 < len(tokens) and _is_numeric_role(tokens[index + 1], catalog)


def _has_invalid_numeric_tail(
    tokens: tuple[str, ...],
    index: int,
    catalog: NumberCatalog,
) -> bool:
    if index >= len(tokens):
        return False
    token = tokens[index]
    if token == catalog.connector:
        # `and` is transactional: an unconsumed connector is ordinary text and
        # forms a boundary before any later independent number. A promoted
        # digit-scale prefix is deliberately exact, so its numeric continuation
        # remains one malformed envelope instead of committing the prefix.
        return _continues_digit_scale_after_connector(tokens, index, catalog)
    if is_hard_number_token(token, catalog):
        return True
    if token in catalog.scale_values or token in _UNSUPPORTED_NUMBER_WORDS:
        return True
    conditional = (
        set(catalog.signs)
        | set(catalog.decimal_markers)
        | (set(catalog.year_zero_words) - {"zero"})
        | {"plus"}
    )
    return (
        token in conditional
        and index + 1 < len(tokens)
        and _is_numeric_role(tokens[index + 1], catalog)
    )


def _malformed_run_end(
    tokens: tuple[str, ...],
    start: int,
    catalog: NumberCatalog,
    *,
    committed_end: int | None = None,
) -> int:
    end = start
    required_end = max(start + 1, committed_end or start + 1)
    while end < len(tokens):
        token = tokens[end]
        # A connector consumed by the selected valid prefix remains part of an
        # atomic malformed envelope when harder numeric vocabulary follows.
        if (
            token == catalog.connector
            and end >= required_end
            and not _continues_digit_scale_after_connector(tokens, end, catalog)
        ):
            break
        if not _is_numeric_role(token, catalog):
            break
        if (
            token
            in (
                set(catalog.signs)
                | set(catalog.decimal_markers)
                | (set(catalog.year_zero_words) - {"zero"})
                | set(catalog.scale_values)
                | {"plus"}
            )
            and end + 1 < len(tokens)
            and not _is_numeric_role(tokens[end + 1], catalog)
            and end == start
        ):
            break
        end += 1
    return max(required_end, end)


def _is_numeric_role(token: str, catalog: NumberCatalog) -> bool:
    return (
        is_number_vocabulary_token(token, catalog)
        or token in _UNSUPPORTED_NUMBER_WORDS
        or token == "plus"
    )


def _malformed_code(
    tokens: tuple[str, ...],
    catalog: NumberCatalog,
    maximum_fraction_digits: int,
) -> MalformedNumberCode:
    markers = set(catalog.decimal_markers)
    marker_indices = [index for index, token in enumerate(tokens) if token in markers]
    if marker_indices:
        tail = tokens[marker_indices[0] + 1 :]
        digit_words = set(catalog.unit_values) | set(catalog.fraction_zero_words)
        spoken_too_long = len(tail) > maximum_fraction_digits and all(
            token in digit_words for token in tail
        )
        digit_token_too_long = (
            len(tail) == 1
            and tail[0].isdecimal()
            and len(tail[0]) > maximum_fraction_digits
        )
        if spoken_too_long or digit_token_too_long:
            return "fraction_too_long"
    # The digit-plus-scale form is structurally valid but cannot be represented
    # beyond the reviewed ceiling, so report its bound rather than generic mixing.
    if _digit_scale_product_is_out_of_range(tokens, catalog):
        return "out_of_range"
    digit_values = tuple(_digit_token_value(token) for token in tokens)
    if any(value is not None for value in digit_values) and any(
        token in catalog.vocabulary for token in tokens
    ):
        return "mixed_words_digits"
    if any(token in _UNSUPPORTED_NUMBER_WORDS or token == "plus" for token in tokens):
        return "unsupported_form"
    if any(
        value is not None and abs(value) > 999_999_999
        for value in digit_values
    ):
        return "out_of_range"
    if len(tokens) > 1 and all(value is not None for value in digit_values):
        return "ambiguous"
    if len(tokens) > 1 and all(
        is_hard_number_token(token, catalog) for token in tokens
    ):
        return "number_like_tail"
    return "invalid_arrangement"


def _continues_digit_scale_after_connector(
    tokens: tuple[str, ...],
    connector_index: int,
    catalog: NumberCatalog,
) -> bool:
    """Keep a numeric tail attached to an exact digit-plus-scale prefix."""

    return (
        connector_index >= 2
        and connector_index + 1 < len(tokens)
        and _is_unsigned_digit_token(tokens[connector_index - 2])
        and tokens[connector_index - 1] in catalog.scale_values
        and _is_numeric_role(tokens[connector_index + 1], catalog)
    )


def _digit_scale_product_is_out_of_range(
    tokens: tuple[str, ...],
    catalog: NumberCatalog,
) -> bool:
    """Detect an otherwise promotable digit-scale product above the hard cap."""

    start = 1 if tokens and tokens[0] in catalog.signs else 0
    if start + 1 >= len(tokens) or not _is_unsigned_digit_token(tokens[start]):
        return False
    scale = catalog.scale_values.get(tokens[start + 1])
    return scale is not None and int(tokens[start]) * scale > NUMBER_MAX_VALUE


def _is_unsigned_digit_token(token: str) -> bool:
    return token.isascii() and token.isdecimal()


def _digit_token_value(token: str) -> int | None:
    digits = token.removeprefix("-")
    if not digits or not digits.isdecimal():
        return None
    return int(token)


def _malformed(
    tokens: tuple[SpokenToken, ...],
    start: int,
    end: int,
    code: MalformedNumberCode,
) -> MalformedNumberPhrase:
    bounded_end = max(start + 1, min(end, len(tokens)))
    return MalformedNumberPhrase(
        code=code,
        token_start=start,
        token_end=bounded_end,
        character_start=tokens[start].start,
        character_end=tokens[bounded_end - 1].end,
    )


def _group_digits(
    digits: str,
    *,
    separator: str,
    sizes: tuple[int, ...],
) -> str:
    groups: list[str] = []
    remaining = digits
    size_index = 0
    while remaining:
        size = sizes[min(size_index, len(sizes) - 1)]
        groups.append(remaining[-size:])
        remaining = remaining[:-size]
        size_index += 1
    return separator.join(reversed(groups))


def _validate_span(
    value: CanonicalNumberPhrase | MalformedNumberPhrase | NumberRenderDecision,
) -> None:
    if value.token_start < 0 or value.token_end <= value.token_start:
        raise ValueError("number phrase token span is invalid")
    if value.character_start < 0 or value.character_end <= value.character_start:
        raise ValueError("number phrase character span is invalid")


def _validate_rendered_span(value: NumberRenderDecision) -> None:
    start = value.rendered_character_start
    end = value.rendered_character_end
    if (start is None) != (end is None):
        raise ValueError("number decision rendered span must be supplied as a pair")
    if start is None or end is None:
        return
    if any(
        not isinstance(bound, int) or isinstance(bound, bool) for bound in (start, end)
    ):
        raise TypeError("number decision rendered span must be integers")
    if start < 0 or end <= start:
        raise ValueError("number decision rendered span is invalid")


def _validate_repairs(
    repairs: tuple[NumberTokenRepair, ...],
    token_start: int,
    token_end: int,
) -> None:
    if not isinstance(repairs, tuple) or not all(
        isinstance(repair, NumberTokenRepair) for repair in repairs
    ):
        raise TypeError("number repairs must be an immutable token-repair tuple")
    indices = tuple(repair.token_index for repair in repairs)
    if indices != tuple(sorted(set(indices))):
        raise ValueError("number repairs must have unique increasing token indexes")
    if any(index < token_start or index >= token_end for index in indices):
        raise ValueError("number repair lies outside its numeric phrase")


__all__ = [
    "CanonicalNumberPhrase",
    "MalformedNumberCode",
    "MalformedNumberPhrase",
    "NotNumberPhrase",
    "NumberDecisionOutcome",
    "NumberDecisionSource",
    "NumberPhraseResult",
    "NumberRenderDecision",
    "NumberTokenRepair",
    "ScannedNumberPhrase",
    "find_canonical_number_phrases",
    "find_first_number_phrase",
    "format_number_parse",
    "scan_number_phrases",
]
