# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.model_fakes import VOSK_TREE_FILES, WHISPER_TREE_FILES, complete_model_tree
from voice_muffin.core.config import ModelsConfig
from voice_muffin.core.model_paths import (
    ModelProvider,
    ModelSearchRoots,
    model_missing_components,
    resolve_model,
)
from voice_muffin.core.quality_models import (
    QUALITY_MODELS,
    inspect_quality_model,
)

_PROVIDERS: tuple[ModelProvider, ...] = ("vosk", "whisper")
_RELATIVE = "models/test-tree"


def test_availability_catalog_is_ordered_and_reports_complete_models(
    tmp_path: Path,
) -> None:
    vosk = complete_model_tree(tmp_path / "vosk-big", "vosk")
    whisper_base = complete_model_tree(tmp_path / "base.en", "whisper")
    whisper_small = complete_model_tree(tmp_path / "small.en", "whisper")
    config = ModelsConfig(
        vosk_big_path=str(vosk),
        whisper_base_path=str(whisper_base),
        whisper_small_path=str(whisper_small),
    )

    records = config.availability()

    assert tuple(record.model_id for record in records) == (
        "vosk-big",
        "whisper-base",
        "whisper-small",
    )
    assert all(record.available for record in records)
    assert tuple(record.menu_label for record in records) == (
        "Vosk Big — English",
        "Whisper Base — English",
        "Whisper Small — English",
    )
    assert records[1].selected_path == str(whisper_base)


def test_absent_model_reports_only_the_missing_root(tmp_path: Path) -> None:
    definition = QUALITY_MODELS[0]

    record = inspect_quality_model(definition, str(tmp_path / "absent"))

    assert not record.available
    assert record.menu_label == f"{definition.display_name} — English (not installed)"
    assert record.missing_components == ("model directory",)
    assert str(tmp_path / "absent") in record.detail


def test_partial_model_trees_report_exact_components_in_stable_order(
    tmp_path: Path,
) -> None:
    vosk = tmp_path / "vosk"
    (vosk / "am").mkdir(parents=True)
    (vosk / "am" / "final.mdl").write_bytes(b"test")
    (vosk / "graph").mkdir()
    whisper = tmp_path / "whisper"
    whisper.mkdir()
    (whisper / "config.json").write_bytes(b"test")
    (whisper / "vocabulary.txt").write_bytes(b"test")

    vosk_record = inspect_quality_model(QUALITY_MODELS[0], str(vosk))
    whisper_record = inspect_quality_model(QUALITY_MODELS[1], str(whisper))

    # Directories alone no longer count: the files the loaders open are named.
    assert vosk_record.missing_components == (
        "conf/mfcc.conf",
        "conf/model.conf",
        "graph/phones/word_boundary.int",
        "ivector/final.dubm",
        "ivector/final.ie",
        "ivector/final.mat",
        "ivector/global_cmvn.stats",
        "ivector/online_cmvn.conf",
        "ivector/splice.conf",
        "graph/HCLG.fst or graph/HCLr.fst + graph/Gr.fst + graph/disambig_tid.int",
    )
    assert whisper_record.missing_components == ("model.bin", "tokenizer.json")


def test_vosk_split_graph_counts_as_complete(tmp_path: Path) -> None:
    tree = complete_model_tree(tmp_path / "vosk", "vosk")
    (tree / "graph" / "HCLG.fst").unlink()
    for name in ("HCLr.fst", "Gr.fst"):
        (tree / "graph" / name).write_bytes(b"test")

    assert model_missing_components("vosk", tree) == ("graph/disambig_tid.int",)

    (tree / "graph" / "disambig_tid.int").write_bytes(b"test")

    assert model_missing_components("vosk", tree) == ()


@pytest.mark.parametrize("provider", _PROVIDERS)
def test_empty_and_wrongly_typed_files_are_reported(
    tmp_path: Path,
    provider: ModelProvider,
) -> None:
    tree = complete_model_tree(tmp_path / "tree", provider)
    files = VOSK_TREE_FILES if provider == "vosk" else WHISPER_TREE_FILES
    (tree / files[0]).write_bytes(b"")
    (tree / files[1]).unlink()
    (tree / files[1]).mkdir()

    assert model_missing_components(provider, tree)[:2] == (
        f"{files[0]} (empty)",
        f"{files[1]} (not a file)",
    )


@pytest.mark.parametrize("provider", _PROVIDERS)
@pytest.mark.parametrize("winner", ("user", "application"))
def test_each_root_alone_is_found(
    tmp_path: Path,
    provider: ModelProvider,
    winner: str,
) -> None:
    roots = _roots(tmp_path)
    root = roots.user if winner == "user" else roots.application
    assert root is not None
    complete_model_tree(root / _RELATIVE, provider)

    resolution = resolve_model(_RELATIVE, provider, roots)

    assert resolution.available
    assert resolution.path == root / _RELATIVE
    assert resolution.selected is not None
    assert resolution.selected.origin == winner
    expected_results = ["selected"] if winner == "user" else ["missing", "selected"]
    assert [attempt.result for attempt in resolution.attempts] == expected_results


@pytest.mark.parametrize("provider", _PROVIDERS)
def test_personal_tree_wins_when_both_are_complete(
    tmp_path: Path,
    provider: ModelProvider,
) -> None:
    roots = _roots(tmp_path)
    assert roots.user is not None
    complete_model_tree(roots.user / _RELATIVE, provider)
    complete_model_tree(roots.application / _RELATIVE, provider)

    resolution = resolve_model(_RELATIVE, provider, roots)

    assert resolution.path == roots.user / _RELATIVE
    # The application tree is never inspected once the personal one is complete.
    assert len(resolution.attempts) == 1


@pytest.mark.parametrize("provider", _PROVIDERS)
def test_both_missing_names_every_attempted_path(
    tmp_path: Path,
    provider: ModelProvider,
) -> None:
    roots = _roots(tmp_path)
    assert roots.user is not None

    resolution = resolve_model(_RELATIVE, provider, roots)

    assert not resolution.available
    assert [attempt.origin for attempt in resolution.attempts] == ["user", "application"]
    assert resolution.missing_components == ("model directory",)
    with pytest.raises(FileNotFoundError) as exc_info:
        resolution.require()
    assert str(roots.user / _RELATIVE) in str(exc_info.value)
    assert str(roots.application / _RELATIVE) in str(exc_info.value)


@pytest.mark.parametrize("provider", _PROVIDERS)
def test_complementary_partial_copies_are_never_merged(
    tmp_path: Path,
    provider: ModelProvider,
) -> None:
    roots = _roots(tmp_path)
    assert roots.user is not None
    files = VOSK_TREE_FILES if provider == "vosk" else WHISPER_TREE_FILES
    user_tree = complete_model_tree(roots.user / _RELATIVE, provider)
    application_tree = complete_model_tree(roots.application / _RELATIVE, provider)
    (user_tree / files[0]).unlink()
    (application_tree / files[1]).unlink()

    resolution = resolve_model(_RELATIVE, provider, roots)

    assert not resolution.available
    assert [attempt.result for attempt in resolution.attempts] == ["incomplete", "incomplete"]
    assert resolution.missing_components == (files[0], files[1])


@pytest.mark.parametrize("provider", _PROVIDERS)
def test_absolute_path_is_the_only_candidate(
    tmp_path: Path,
    provider: ModelProvider,
) -> None:
    roots = _roots(tmp_path)
    assert roots.user is not None
    complete_model_tree(roots.user / "elsewhere", provider)
    external = tmp_path / "external"

    missing = resolve_model(str(external), provider, roots)
    complete_model_tree(external, provider)
    found = resolve_model(str(external), provider, roots)

    assert [(attempt.origin, attempt.result) for attempt in missing.attempts] == [
        ("absolute", "missing")
    ]
    assert found.path == external
    assert [attempt.origin for attempt in found.attempts] == ["absolute"]


def test_unrooted_lookup_uses_the_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    complete_model_tree(tmp_path / _RELATIVE, "whisper")
    monkeypatch.chdir(tmp_path)

    resolution = resolve_model(_RELATIVE, "whisper")

    assert resolution.selected is not None
    assert resolution.selected.origin == "working_directory"
    assert resolution.path == tmp_path / _RELATIVE


def test_rooted_lookup_ignores_a_changed_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    roots = _roots(tmp_path)
    decoy = tmp_path / "cwd"
    complete_model_tree(decoy / _RELATIVE, "whisper")
    monkeypatch.chdir(decoy)

    resolution = resolve_model(_RELATIVE, "whisper", roots)

    assert not resolution.available
    assert all(decoy not in attempt.path.parents for attempt in resolution.attempts)


def test_relative_path_cannot_escape_its_root(tmp_path: Path) -> None:
    roots = _roots(tmp_path)
    complete_model_tree(tmp_path / "outside", "whisper")

    resolution = resolve_model("../outside", "whisper", roots)

    assert not resolution.available
    assert {attempt.result for attempt in resolution.attempts} == {"inaccessible"}
    assert "escapes" in resolution.failure_detail()


@pytest.mark.skipif(os.name != "nt", reason="drive-relative paths exist only on Windows")
def test_drive_relative_windows_path_is_refused(tmp_path: Path) -> None:
    resolution = resolve_model("C:models", "whisper", _roots(tmp_path))

    assert not resolution.available
    assert "drive-relative" in resolution.failure_detail()


def test_inaccessible_component_is_reported_without_raising(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    roots = _roots(tmp_path)
    assert roots.user is not None
    blocked = complete_model_tree(roots.user / _RELATIVE, "whisper")
    complete_model_tree(roots.application / _RELATIVE, "whisper")
    real_stat = Path.stat

    def stat(self: Path, *args: object, **kwargs: object) -> os.stat_result:
        if self == blocked / "model.bin":
            raise PermissionError(13, "Access is denied", str(self))
        return real_stat(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "stat", stat)

    resolution = resolve_model(_RELATIVE, "whisper", roots)

    # An unreadable personal copy is skipped, so the application copy still loads.
    assert [attempt.result for attempt in resolution.attempts] == ["inaccessible", "selected"]
    assert "PermissionError" in resolution.failure_detail()
    assert resolution.path == roots.application / _RELATIVE


def test_availability_reports_where_the_model_was_found(tmp_path: Path) -> None:
    roots = _roots(tmp_path)
    assert roots.user is not None
    complete_model_tree(roots.application / _RELATIVE, "whisper")
    config = ModelsConfig(whisper_base_path=_RELATIVE)

    record = next(
        record for record in config.availability(roots) if record.model_id == "whisper-base"
    )

    assert record.available
    assert record.selected_path == str(roots.application / _RELATIVE)
    assert [attempt.origin for attempt in record.attempts] == ["user", "application"]
    assert str(roots.application / _RELATIVE) in record.detail


def _roots(tmp_path: Path) -> ModelSearchRoots:
    return ModelSearchRoots(
        application=tmp_path / "application",
        user=tmp_path / "data",
    )
