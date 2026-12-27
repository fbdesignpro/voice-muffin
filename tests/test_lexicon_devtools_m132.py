# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M132 developer CLI: `lexicon corrections list|show|log|boost|disable|enable|delete|reset`."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from voice_muffin.core.config import DEFAULT_CONFIG_PATH, load_config
from voice_muffin.devtools.lexicon import app
from voice_muffin.lexicon.learning import (
    LearningIdentity,
    OfferRow,
    ResolvedOffer,
    correction_key,
)
from voice_muffin.lexicon.model import VocabularyEntry
from voice_muffin.lexicon.scoring import ContextBuckets
from voice_muffin.lexicon.store import LexiconStore

WRITE = correction_key("homophone", "write", "right")
RITE = correction_key("homophone", "write", "rite")


def _identity(written: str, *, near: tuple[str, ...] = ()) -> LearningIdentity:
    return LearningIdentity("write", (), "", "homophone", written, written, (2, 7), ContextBuckets(near=near), 0)


def _teach(directory: Path, times: int = 1) -> None:
    # The same basis the CLI opens with, so nothing resets on open.
    store = LexiconStore.from_app_config(load_config(DEFAULT_CONFIG_PATH), data_dir=directory)
    for index in range(times):
        store.apply_correction(ResolvedOffer(
            f"o{index}", "u",
            (
                OfferRow("homophone", (2, 7), (_identity("right", near=("note",)),)),
                OfferRow("homophone", (2, 7), (_identity("rite"),)),
            ),
            "chosen", chosen_indices=(0,), mutation_success=True, text="I write a note",
        ))
    assert store.close(5)


def _invoke(*args: str) -> tuple[int, str]:
    result = CliRunner().invoke(app, list(args), catch_exceptions=False)
    return result.exit_code, result.output


def test_removing_vocabulary_names_the_linked_corrections_it_cascaded(tmp_path: Path) -> None:
    store = LexiconStore.from_app_config(load_config(DEFAULT_CONFIG_PATH), data_dir=tmp_path)
    store.save_vocabulary_entry(VocabularyEntry(id="v_kube", written="Kubernetes"))
    linked = LearningIdentity("Cooper Netis", (), "", "vocabulary", "v_kube", "Kubernetes",
                              (0, 12), ContextBuckets(), 0)
    store.apply_correction(ResolvedOffer(
        "o0", "u", (OfferRow("vocabulary", (0, 12), (linked,)),),
        "chosen", chosen_indices=(0,), mutation_success=True, text="Cooper Netis",
    ))
    (key,) = (entry.key for entry in store.corrections())
    assert store.close(5)

    code, output = _invoke("remove", "v_kube", "--data-dir", str(tmp_path))
    assert code == 0
    assert "also removed 1 linked learned correction(s)" in output and key in output
    code, output = _invoke("corrections", "list", "--data-dir", str(tmp_path))
    assert key not in output


def test_list_shows_counters_and_matching_role(tmp_path: Path) -> None:
    _teach(tmp_path)
    code, output = _invoke("corrections", "list", "--data-dir", str(tmp_path))
    assert code == 0
    assert "heard=write" in output and "replacement=right" in output and "selected=1" in output
    assert "route" in output and "evidence" in output


def test_show_prints_llr_support_and_a_score_breakdown(tmp_path: Path) -> None:
    _teach(tmp_path, times=2)
    code, output = _invoke(
        "corrections", "show", WRITE, "--data-dir", str(tmp_path), "--after", "a note",
    )
    assert code == 0
    assert "note" in output and "llr" in output.lower()
    assert "Score for" in output
    code, output = _invoke("corrections", "show", RITE, "--data-dir", str(tmp_path))
    assert code == 0 and "catalog_offer" in output


def test_log_prints_exact_records(tmp_path: Path) -> None:
    _teach(tmp_path)
    code, output = _invoke("corrections", "log", "--data-dir", str(tmp_path), "-n", "10")
    assert code == 0
    record = json.loads(output.strip().splitlines()[-1])
    assert record["mutation_success"] is True and record["learning"] == "updated"
    assert record["text"] == "I write a note"


def test_controls_persist_across_invocations(tmp_path: Path) -> None:
    _teach(tmp_path)
    assert _invoke("corrections", "boost", WRITE, "--value", "1.5", "--data-dir", str(tmp_path))[0] == 0
    assert _invoke("corrections", "disable", WRITE, "--data-dir", str(tmp_path))[0] == 0
    store = LexiconStore.from_app_config(load_config(DEFAULT_CONFIG_PATH), data_dir=tmp_path)
    entry = store.correction(WRITE)
    assert (entry.override_boost, entry.override_disabled) == (1.5, True)
    assert _invoke("corrections", "enable", WRITE, "--data-dir", str(tmp_path))[0] == 0
    code, output = _invoke("corrections", "boost", WRITE, "--value", "9", "--data-dir", str(tmp_path))
    assert code == 1 and "rejected" in output
    assert _invoke("corrections", "delete", WRITE, "--data-dir", str(tmp_path))[0] == 0
    code, output = _invoke("corrections", "disable", WRITE, "--data-dir", str(tmp_path))
    assert code == 1 and "not found" in output
    assert _invoke("corrections", "reset", "--data-dir", str(tmp_path))[0] == 0
    assert (tmp_path / "corrections.json.bak").is_file()
    store = LexiconStore.from_app_config(load_config(DEFAULT_CONFIG_PATH), data_dir=tmp_path)
    assert store.corrections() == ()
