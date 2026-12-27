# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from voice_muffin.commands.model import IdentifierStyle
from voice_muffin.commands.render import render_identifier, render_plain


def test_render_plain_joins_tokens_with_spaces() -> None:
    assert render_plain(("continue", "processing")) == "continue processing"
    assert render_plain("  continue   processing ") == "continue processing"


def test_render_identifier_lower_and_upper_cases() -> None:
    assert render_identifier(("player", "count"), IdentifierStyle(case="lower")) == "player count"
    assert (
        render_identifier(("player", "count"), IdentifierStyle(case="upper", join="_"))
        == "PLAYER_COUNT"
    )


def test_render_identifier_camel_and_pascal_cases() -> None:
    assert render_identifier(("player", "count"), IdentifierStyle(case="camel")) == "playerCount"
    assert render_identifier(("player", "count"), IdentifierStyle(case="pascal")) == "PlayerCount"


def test_render_identifier_capitalize_first_and_title_cases() -> None:
    assert (
        render_identifier(("player", "count"), IdentifierStyle(case="capitalize_first"))
        == "Player count"
    )
    assert render_identifier(("player", "count"), IdentifierStyle(case="title")) == "Player Count"


def test_render_identifier_applies_prefix_suffix_and_join() -> None:
    assert (
        render_identifier(
            ("test", "value"),
            IdentifierStyle(case="pascal", prefix="mp_s", suffix="Id"),
        )
        == "mp_sTestValueId"
    )
    assert (
        render_identifier(("player", "count"), IdentifierStyle(case="lower", join="_"))
        == "player_count"
    )
