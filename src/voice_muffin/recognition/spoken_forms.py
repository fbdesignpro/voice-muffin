# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, TypeAlias

from voice_muffin.commands.numbers import render_int_tokens

SpokenFormProvenance: TypeAlias = Literal[
    "literal",
    "digit_word",
    "cardinal_0_99",
    "digit_sequence",
    "alphanumeric_split",
]

SPOKEN_FORM_PROVENANCE_ORDER: tuple[SpokenFormProvenance, ...] = (
    "literal",
    "digit_word",
    "cardinal_0_99",
    "digit_sequence",
    "alphanumeric_split",
)
MAX_GENERATED_FORMS_PER_TOKEN = 2
MAX_SPOKEN_FORM_TOKENS = 6


@dataclass(frozen=True)
class SpokenForm:
    tokens: tuple[str, ...]
    provenance: SpokenFormProvenance

    def __post_init__(self) -> None:
        if not self.tokens:
            raise ValueError("a spoken form must contain at least one token")
        if len(self.tokens) > MAX_SPOKEN_FORM_TOKENS:
            raise ValueError(
                f"a spoken form may contain at most {MAX_SPOKEN_FORM_TOKENS} tokens"
            )
        if self.provenance not in SPOKEN_FORM_PROVENANCE_ORDER:
            raise ValueError(f"unsupported spoken-form provenance: {self.provenance!r}")
        if any(tokenize_context_text(token) != (token,) for token in self.tokens):
            raise ValueError("spoken-form tokens must be normalized context tokens")


class ContextSpokenFormProvider(Protocol):
    locale: str

    def forms_for_token(self, token: str) -> tuple[SpokenForm, ...]: ...


class EnUsSpokenFormProvider:
    """Deterministic bounded spoken forms for en-US decimal identifiers."""

    locale = "en-US"

    def forms_for_token(self, token: str) -> tuple[SpokenForm, ...]:
        forms: list[SpokenForm] = []
        seen: set[tuple[str, ...]] = set()
        for normalized_token in tokenize_context_text(token):
            for form in _forms_for_normalized_token(normalized_token):
                if form.tokens in seen:
                    continue
                seen.add(form.tokens)
                forms.append(form)
        return tuple(forms)


DEFAULT_CONTEXT_SPOKEN_FORM_PROVIDER: ContextSpokenFormProvider = (
    EnUsSpokenFormProvider()
)


def tokenize_context_text(value: str | Sequence[str]) -> tuple[str, ...]:
    """Apply shared NFKC/casefold normalization and context token boundaries."""

    text = value if isinstance(value, str) else " ".join(value)
    normalized = unicodedata.normalize("NFKC", text).casefold()
    tokens: list[str] = []
    current: list[str] = []

    for char in normalized:
        if unicodedata.category(char)[0] in {"L", "M", "N"}:
            current.append(char)
            continue
        if current:
            tokens.append("".join(current))
            current.clear()

    if current:
        tokens.append("".join(current))
    return tuple(tokens)


def _forms_for_normalized_token(token: str) -> tuple[SpokenForm, ...]:
    forms = [SpokenForm((token,), "literal")]
    components = _letter_digit_components(token)
    if not components or not any(kind == "digit" for kind, _ in components):
        return tuple(forms)

    if len(components) == 1 and components[0][0] == "digit":
        digits = _ascii_digits(components[0][1])
        forms.extend(_numeric_forms(digits))
        return tuple(forms)

    if not any(kind == "letter" for kind, _ in components):
        return tuple(forms)

    primary: list[str] = []
    digit_by_digit: list[str] = []
    for kind, component in components:
        if kind == "letter":
            primary.append(component)
            digit_by_digit.append(component)
            continue

        digits = _ascii_digits(component)
        if len(digits) > MAX_SPOKEN_FORM_TOKENS:
            return tuple(forms)
        digit_tokens = _digit_tokens(digits)
        if len(digits) == 2 and not digits.startswith("0"):
            primary.extend(render_int_tokens(int(digits)))
        else:
            primary.extend(digit_tokens)
        digit_by_digit.extend(digit_tokens)

    generated = (tuple(primary), tuple(digit_by_digit))
    retained = 0
    for tokens in generated:
        if tokens in {form.tokens for form in forms}:
            continue
        if len(tokens) > MAX_SPOKEN_FORM_TOKENS:
            continue
        forms.append(SpokenForm(tokens, "alphanumeric_split"))
        retained += 1
        if retained == MAX_GENERATED_FORMS_PER_TOKEN:
            break
    return tuple(forms)


def _numeric_forms(digits: str) -> tuple[SpokenForm, ...]:
    if len(digits) > MAX_SPOKEN_FORM_TOKENS:
        return ()
    if len(digits) == 1:
        return (SpokenForm(_digit_tokens(digits), "digit_word"),)
    if len(digits) == 2 and not digits.startswith("0"):
        return (
            SpokenForm(render_int_tokens(int(digits)), "cardinal_0_99"),
            SpokenForm(_digit_tokens(digits), "digit_sequence"),
        )
    return (SpokenForm(_digit_tokens(digits), "digit_sequence"),)


def _letter_digit_components(token: str) -> tuple[tuple[str, str], ...]:
    components: list[tuple[str, str]] = []
    current_kind: str | None = None
    current: list[str] = []
    for char in token:
        category = unicodedata.category(char)[0]
        if char.isdecimal():
            kind = "digit"
        elif category in {"L", "M"}:
            kind = "letter"
        else:
            return ()
        if current_kind is not None and kind != current_kind:
            components.append((current_kind, "".join(current)))
            current.clear()
        current_kind = kind
        current.append(char)
    if current_kind is not None:
        components.append((current_kind, "".join(current)))
    return tuple(components)


def _ascii_digits(value: str) -> str:
    return "".join(str(unicodedata.decimal(char)) for char in value)


def _digit_tokens(digits: str) -> tuple[str, ...]:
    return tuple(render_int_tokens(int(digit))[0] for digit in digits)


__all__ = [
    "DEFAULT_CONTEXT_SPOKEN_FORM_PROVIDER",
    "MAX_GENERATED_FORMS_PER_TOKEN",
    "MAX_SPOKEN_FORM_TOKENS",
    "SPOKEN_FORM_PROVENANCE_ORDER",
    "ContextSpokenFormProvider",
    "EnUsSpokenFormProvider",
    "SpokenForm",
    "SpokenFormProvenance",
    "tokenize_context_text",
]
