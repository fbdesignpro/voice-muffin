# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The developer tools use the runtime's loaders and validators (V133-10)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from tests.m133_helpers import LetterProvider, homophone, learn, linked, service_at
from voice_muffin.devtools import lexicon as lexicon_tool
from voice_muffin.devtools.lexicon import app as lexicon_app
from voice_muffin.devtools.punctuation import app as punctuation_app
from voice_muffin.phonetics.config import PhoneticsConfig
from voice_muffin.phonetics.pronunciation import PronunciationService


@pytest.fixture(autouse=True)
def _no_native_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    def service(_config: object) -> PronunciationService:
        return PronunciationService(PhoneticsConfig(), provider=LetterProvider())

    monkeypatch.setattr(lexicon_tool, "PronunciationService", service)
    monkeypatch.setattr("voice_muffin.authoring.service.PronunciationService", service)
    # Tables must not wrap exact evidence in the captured output.
    monkeypatch.setenv("COLUMNS", "200")


def lexicon(tmp_path: Path, *args: str, code: int = 0) -> str:
    result = CliRunner().invoke(lexicon_app, [*args, "--data-dir", str(tmp_path / "lexicon")])
    assert result.exit_code == code, result.output
    return result.output


def punctuation(tmp_path: Path, *args: str, code: int = 0) -> str:
    result = CliRunner().invoke(
        punctuation_app, [*args, "--data-dir", str(tmp_path / "transcription")]
    )
    assert result.exit_code == code, result.output
    return result.output


def document(tmp_path: Path, name: str = "vocabulary.json") -> Any:
    return json.loads((tmp_path / "lexicon" / name).read_text(encoding="utf-8"))


def add_word(tmp_path: Path, *extra: str) -> str:
    return lexicon(
        tmp_path, "add", "--id", "v_pytorch", "--written", "PyTorch", "--sounds-like",
        "pie torch", "--capitalization", "literal", "--no-pronounce", *extra,
    )


def test_the_documented_category_workflow(tmp_path: Path) -> None:
    lexicon(tmp_path, "categories", "create", "--id", "programming", "--label", "Programming")
    add_word(tmp_path, "--category", "programming")
    assert document(tmp_path)["entries"]["v_pytorch"]["category"] == "programming"
    listed = lexicon(tmp_path, "list", "--category", "programming", "--phones")
    assert "v_pytorch" in listed and "programming" in listed
    lexicon(tmp_path, "categories", "rename", "--id", "programming", "--label", "Code")
    assert "Code" in lexicon(tmp_path, "categories", "list")


def test_a_new_entry_defaults_to_general_and_an_edit_keeps_its_category(tmp_path: Path) -> None:
    add_word(tmp_path)
    assert document(tmp_path)["entries"]["v_pytorch"]["category"] == "general"
    lexicon(tmp_path, "categories", "create", "--id", "code", "--label", "Code")
    add_word(tmp_path, "--category", "code")
    add_word(tmp_path)
    assert document(tmp_path)["entries"]["v_pytorch"]["category"] == "code"


def test_an_unknown_category_is_rejected_and_nothing_is_written(tmp_path: Path) -> None:
    result = CliRunner().invoke(lexicon_app, [
        "add", "--id", "v_x", "--written", "X", "--category", "gone", "--no-pronounce",
        "--data-dir", str(tmp_path / "lexicon"),
    ])
    assert result.exit_code == 1
    assert "unknown category: 'gone'" in result.output
    assert not (tmp_path / "lexicon" / "vocabulary.json").exists()
    assert "unknown category" in lexicon(tmp_path, "list", "--category", "gone", code=1)


def test_a_move_preserves_every_field_and_the_generation(tmp_path: Path) -> None:
    add_word(tmp_path)
    before = document(tmp_path)["entries"]["v_pytorch"]
    lexicon(tmp_path, "categories", "create", "--id", "code", "--label", "Code")
    output = lexicon(tmp_path, "categories", "move", "--entry", "v_pytorch", "--to", "code")
    assert "(unchanged)" in output
    after = document(tmp_path)["entries"]["v_pytorch"]
    assert after.pop("category") == "code"
    before.pop("category")
    assert after == before


def test_a_category_is_removed_only_when_empty_or_with_an_explicit_target(
    tmp_path: Path,
) -> None:
    lexicon(tmp_path, "categories", "create", "--id", "code", "--label", "Code")
    add_word(tmp_path, "--category", "code")
    assert "still has 1 entries" in lexicon(
        tmp_path, "categories", "remove", "--id", "code", code=1
    )
    lexicon(tmp_path, "categories", "remove", "--id", "code", "--move-to", "general")
    assert document(tmp_path)["entries"]["v_pytorch"]["category"] == "general"
    assert "read-only" in lexicon(tmp_path, "categories", "remove", "--id", "general", code=1)


def test_replacements_list_by_source_with_per_form_shadowing(tmp_path: Path) -> None:
    lexicon(
        tmp_path, "add", "--store", "replacements", "--id", "ur_etc", "--written", "and so on",
        "--form", "et cetera", "--category", "abbreviations",
    )
    user = lexicon(tmp_path, "list", "--store", "replacements")
    assert "ur_etc" in user and "three_d" not in user
    shipped = lexicon(tmp_path, "list", "--store", "replacements", "--source", "shipped")
    assert "et_cetera" in shipped and "three_d" in shipped
    effective = lexicon(tmp_path, "list", "--store", "replacements", "--source", "effective")
    # Only the claimed form is taken over; the rest of the entry still matches.
    assert "ur_etc" in effective and "etcetera" in effective
    assert "Shadowed Shipped Forms" in effective


def test_validate_reports_categories_and_fails_on_a_bad_reference(tmp_path: Path) -> None:
    add_word(tmp_path)
    output = lexicon(tmp_path, "validate")
    assert "Vocabulary Categories" in output and "Replacement Categories" in output
    path = tmp_path / "lexicon" / "vocabulary.json"
    data = document(tmp_path)
    data["entries"]["v_pytorch"]["category"] = "gone"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert "gone" in lexicon(tmp_path, "validate", code=1)


def test_the_preview_is_the_real_renderer_and_writes_nothing(tmp_path: Path) -> None:
    assert "rendered='3D.'" in lexicon(tmp_path, "preview", "three d period")
    assert not (tmp_path / "lexicon").exists()


# -- learned corrections ------------------------------------------------------------


def seeded(tmp_path: Path) -> tuple[str, str]:
    service = service_at(tmp_path)
    lexicon(tmp_path, "add", "--id", "v_x", "--written", "PyTorch", "--no-pronounce")
    service.store.reload()
    first = learn(service, homophone("write", "right"))
    second = learn(service, linked("pie torch", "v_x", "PyTorch"))
    assert service.store.close(5)
    return first, second


def test_corrections_show_their_derived_category(tmp_path: Path) -> None:
    pair, word = seeded(tmp_path)
    lexicon(tmp_path, "categories", "create", "--id", "code", "--label", "Code")
    lexicon(tmp_path, "categories", "move", "--entry", "v_x", "--to", "code")
    listed = lexicon(tmp_path, "corrections", "list")
    lines = {line.split()[0]: line for line in listed.splitlines() if line.startswith("lc_")}
    assert "category=homophones" in lines[pair]
    assert "category=vocabulary:code" in lines[word]
    assert "Vocabulary: Code" in lexicon(tmp_path, "corrections", "show", word)


def test_promote_saves_then_disables(tmp_path: Path) -> None:
    pair, _word = seeded(tmp_path)
    lexicon(
        tmp_path, "corrections", "promote", pair, "--id", "ur_right", "--category", "programming"
    )
    saved = document(tmp_path, "replacements.json")["replacements"]["ur_right"]
    assert (saved["forms"], saved["written"], saved["category"]) == (
        ["write"], "right", "programming",
    )
    assert document(tmp_path, "corrections.json")["entries"][pair]["override"]["disabled"]


def test_a_rejected_promotion_disables_nothing(tmp_path: Path) -> None:
    pair, _word = seeded(tmp_path)
    output = lexicon(
        tmp_path, "corrections", "promote", pair, "--id", "Bad Id", code=1
    )
    assert "must be stable" in output
    assert not document(tmp_path, "corrections.json")["entries"][pair]["override"]["disabled"]


def test_sounds_like_uses_the_linked_entry_or_an_explicit_one(tmp_path: Path) -> None:
    pair, word = seeded(tmp_path)
    assert "pie torch" in lexicon(tmp_path, "corrections", "sounds-like", word)
    assert "choose one" in lexicon(tmp_path, "corrections", "sounds-like", pair, code=1)
    lexicon(tmp_path, "corrections", "sounds-like", pair, "--vocabulary-id", "v_x")
    spellings = [
        value["spelling"] for value in document(tmp_path)["entries"]["v_x"]["pronunciations"]
    ]
    assert spellings == ["PyTorch", "pie torch", "write"]


# -- punctuation ---------------------------------------------------------------------


def test_punctuation_save_show_preview_and_restore(tmp_path: Path) -> None:
    output = punctuation(
        tmp_path, "save", "--id", "comma", "--spoken", "comma", "--spoken", "come mark"
    )
    assert "apply or restart" in output
    shown = punctuation(tmp_path, "show", "comma")
    assert "status=overridden" in shown and "shipped default" in shown
    # Fields that were not given keep their shipped value.
    assert "output=','" in shown and "joins=join/policy" in shown
    assert "rendered='Hello, world'" in punctuation(
        tmp_path, "preview", "hello come mark world"
    )
    punctuation(tmp_path, "restore", "comma")
    assert "status=base" in punctuation(tmp_path, "show", "comma")


def test_punctuation_filters_by_source_and_category(tmp_path: Path) -> None:
    punctuation(tmp_path, "categories", "create", "--id", "mine", "--label", "Mine")
    punctuation(
        tmp_path, "save", "--id", "arrow", "--spoken", "right arrow", "--output", "->",
        "--join-left", "preserve", "--category", "mine",
    )
    punctuation(tmp_path, "suppress", "tilde")
    listed = punctuation(tmp_path, "list", "--category", "mine")
    assert [line.split()[0] for line in listed.splitlines()] == ["arrow"]
    # The exact alias, output, and join evidence is on the line.
    assert "joins=preserve/policy spoken=['right arrow']" in listed
    assert "tilde" in punctuation(tmp_path, "list", "--source", "suppressed")
    assert "tilde" not in punctuation(tmp_path, "list", "--source", "effective")
    punctuation(tmp_path, "categories", "move", "--entry", "arrow", "--to", "general")
    assert "(unchanged)" in punctuation(tmp_path, "categories", "remove", "--id", "mine")


def test_punctuation_whitespace_outputs_have_shell_safe_spellings(tmp_path: Path) -> None:
    punctuation(tmp_path, "save", "--id", "gap", "--spoken", "wide gap", "--output", r"\s")
    assert "output=' '" in punctuation(tmp_path, "show", "gap")


@pytest.mark.parametrize(
    ("args", "match"),
    [
        (("save", "--id", "comma", "--spoken", "period"), "ambiguous"),
        (("save", "--id", "fresh", "--spoken", "fresh"), "needs --spoken and --output"),
        (("save", "--id", "comma", "--join-left", "force"), "join_left is invalid"),
        (("remove", "comma"), "unknown user punctuation entry"),
        (("suppress", "gone"), "unknown base punctuation entry"),
        (("show", "gone"), "unknown punctuation entry"),
        (("categories", "move", "--entry", "comma", "--to", "quotes"), "until it is customized"),
    ],
)
def test_punctuation_rejections_have_a_reason_and_write_nothing(
    tmp_path: Path, args: tuple[str, ...], match: str
) -> None:
    assert match in punctuation(tmp_path, *args, code=1)
    assert not (tmp_path / "transcription" / "punctuation.json").exists()


def test_a_broken_punctuation_document_is_reported_with_its_path(tmp_path: Path) -> None:
    path = tmp_path / "transcription" / "punctuation.json"
    path.parent.mkdir()
    path.write_text("{", encoding="utf-8")
    for command in ("validate", "list"):
        output = punctuation(tmp_path, command, code=1)
        assert "invalid" in output and "punctuation.json" in output.replace("\n", "")


def test_rendering_inspection_reads_the_punctuation_override(tmp_path: Path) -> None:
    from voice_muffin.devtools import inspect_rendering

    punctuation(
        tmp_path, "save", "--id", "arrow", "--spoken", "right arrow", "--output", "->"
    )
    fixture = tmp_path / "context.json"
    fixture.write_text("{}", encoding="utf-8")
    import typer

    tool = typer.Typer()
    tool.command()(inspect_rendering.main)
    result = CliRunner().invoke(tool, [
        "--context-json", str(fixture), "--payload", "go right arrow", "--show-text",
        "--lexicon-data-dir", str(tmp_path / "lexicon"),
        "--punctuation-data-dir", str(tmp_path / "transcription"),
    ])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["render"]["rendered_text"].endswith("->")
