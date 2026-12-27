# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Sequence

from voice_muffin.commands.model import IdentifierStyle


def render_plain(tokens: Sequence[str] | str) -> str:
    return " ".join(_normalize_tokens(tokens))


def render_identifier(tokens: Sequence[str] | str, style: IdentifierStyle) -> str:
    words = _normalize_tokens(tokens)
    join = _join_for_style(style)

    if style.case == "lower":
        body = join.join(word.lower() for word in words)
    elif style.case == "upper":
        body = join.join(word.upper() for word in words)
    elif style.case == "camel":
        body = _render_camel(words, join)
    elif style.case == "pascal":
        body = join.join(_capitalize_word(word) for word in words)
    elif style.case == "capitalize_first":
        body = _render_capitalize_first(words, join)
    elif style.case == "title":
        body = join.join(_capitalize_word(word) for word in words)
    else:
        raise ValueError(f"Unsupported identifier case: {style.case!r}")

    return f"{style.prefix}{body}{style.suffix}"


def _normalize_tokens(tokens: Sequence[str] | str) -> tuple[str, ...]:
    if isinstance(tokens, str):
        return tuple(part for part in tokens.split() if part)
    return tuple(str(token) for token in tokens if str(token))


def _join_for_style(style: IdentifierStyle) -> str:
    if style.join is not None:
        return style.join
    if style.case in {"camel", "pascal"}:
        return ""
    return " "


def _render_camel(words: tuple[str, ...], join: str) -> str:
    if not words:
        return ""
    converted = (words[0].lower(), *(_capitalize_word(word) for word in words[1:]))
    return join.join(converted)


def _render_capitalize_first(words: tuple[str, ...], join: str) -> str:
    if not words:
        return ""
    converted = (_capitalize_word(words[0]), *(word.lower() for word in words[1:]))
    return join.join(converted)


def _capitalize_word(word: str) -> str:
    if not word:
        return ""
    return f"{word[:1].upper()}{word[1:].lower()}"
