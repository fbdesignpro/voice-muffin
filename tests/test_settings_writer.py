# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""One-key, style-preserving edits of the personal settings document (M138 L5)."""

from __future__ import annotations

import copy
import tomllib
from typing import Any

import pytest

from voice_muffin.core.settings_writer import UnsupportedSettingsEdit, set_setting

_KEY = ("models", "quality_model")


def _expected(document: bytes | None, value: str) -> dict[str, Any]:
    original = tomllib.loads("" if document is None else document.decode("utf-8"))
    expected = copy.deepcopy(original)
    expected.setdefault("models", {})["quality_model"] = value
    return expected


def test_first_save_writes_just_the_one_table_and_key() -> None:
    result = set_setting(None, _KEY, "vosk-big")

    assert tomllib.loads(result.decode("utf-8")) == {"models": {"quality_model": "vosk-big"}}
    assert not result.startswith(b"\xef\xbb\xbf")


@pytest.mark.parametrize(
    "document",
    (
        b"",
        b"# only a comment\n",
        b"[whisper]\nbeam_size = 2 # tuned\n",
        b"[models]\nvosk_big_path = 'D:/models/big'\n",
        b"[models]\nquality_model = 'whisper-base'  # chosen by hand\n",
        b"[whisper]\nbeam_size = 2",
        "# café\n[lexicon]\ndata_dir = \"C:/Users/Zoë/lexique\"\n".encode(),
        b"[models.extra]\nvalue = 1\n",
    ),
    ids=(
        "empty",
        "comment-only",
        "other-table",
        "absent-key",
        "existing-key",
        "no-final-newline",
        "unicode",
        "subtable-only",
    ),
)
def test_edit_changes_one_value_and_keeps_every_other_line(document: bytes) -> None:
    result = set_setting(document, _KEY, "vosk-big")

    assert tomllib.loads(result.decode("utf-8")) == _expected(document, "vosk-big")
    kept = [
        line
        for line in document.decode("utf-8").splitlines()
        if "quality_model" not in line
    ]
    text = result.decode("utf-8")
    assert all(line in text for line in kept)


def test_existing_assignment_keeps_its_comment_and_quote_style() -> None:
    document = b"[models]\nquality_model = 'whisper-base'  # chosen by hand\n"

    assert set_setting(document, _KEY, "vosk-big") == (
        b"[models]\nquality_model = 'vosk-big'  # chosen by hand\n"
    )


def test_consistent_crlf_stays_crlf() -> None:
    document = b"# mine\r\n[whisper]\r\nbeam_size = 2\r\n"

    result = set_setting(document, _KEY, "vosk-big")

    assert b"\n" not in result.replace(b"\r\n", b"")
    assert result.startswith(document)
    assert tomllib.loads(result.decode("utf-8")) == _expected(document, "vosk-big")


@pytest.mark.parametrize(
    "document",
    (
        b'models.quality_model = "whisper-base"\nmodels.vosk_big_path = "x"\n',
        b'models = { quality_model = "whisper-base", vosk_big_path = "x" }\n',
    ),
    ids=("dotted", "inline"),
)
def test_dotted_and_inline_forms_are_edited_in_place(document: bytes) -> None:
    result = set_setting(document, _KEY, "vosk-big")

    assert tomllib.loads(result.decode("utf-8")) == _expected(document, "vosk-big")
    assert b"[models]" not in result


def test_misleading_text_inside_a_multiline_string_is_untouched() -> None:
    document = (
        b'[debug]\nnote = """\n[models]\nquality_model = "fake"\n"""\n'
        b'[models]\nquality_model = "whisper-base"\n'
    )

    result = set_setting(document, _KEY, "vosk-big")

    parsed = tomllib.loads(result.decode("utf-8"))
    assert parsed["debug"]["note"] == '[models]\nquality_model = "fake"\n'
    assert parsed["models"]["quality_model"] == "vosk-big"


def test_byte_order_mark_is_refused() -> None:
    with pytest.raises(UnsupportedSettingsEdit, match="byte-order mark"):
        set_setting(b'\xef\xbb\xbf[models]\nquality_model = "a"\n', _KEY, "vosk-big")


def test_a_non_table_parent_is_refused() -> None:
    with pytest.raises(UnsupportedSettingsEdit, match="not a table"):
        set_setting(b'models = "whisper-base"\n', _KEY, "vosk-big")


def test_invalid_documents_are_never_edited() -> None:
    with pytest.raises(tomllib.TOMLDecodeError):
        set_setting(b"[models\n", _KEY, "vosk-big")
