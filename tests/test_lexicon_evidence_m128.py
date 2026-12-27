# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M128: lexicon evidence in events, the explanation log, and developer tools."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.model_fakes import assume_models_present
from tests.test_explanation_m24 import _explanation_from_events, _outcome
from tests.test_inspect_rendering import run_inspection
from tests.test_lexicon_consumers_m128 import PRINCIPAL, harness
from tests.test_lexicon_matcher_m127 import entry
from tests.test_lexicon_rendering_m128 import kubernetes
from voice_muffin.core.config import load_config_text
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.runtime import bootstrap
from voice_muffin.runtime.bootstrap import EnvironmentOptions, compose_runtime_environment
from voice_muffin.runtime.dictation_context import DictationContextResolution
from voice_muffin.runtime.events import MixedTextConsumed, RuntimeEvent
from voice_muffin.runtime.explanation import project_runtime_event

FIXTURE_LEXICON = Path(__file__).resolve().parent / "fixtures" / "m128-lexicon"


def consumed(events: list[RuntimeEvent]) -> MixedTextConsumed:
    (event,) = (value for value in events if isinstance(value, MixedTextConsumed))
    return event


def formatting_fields(event: MixedTextConsumed) -> dict[str, str]:
    (entry_value,) = (
        value
        for value in project_runtime_event(event)
        if value.code == "formatting.mixed_text"
    )
    return dict(entry_value.fields)


def test_the_event_and_projection_carry_the_inserted_decisions(tmp_path: Path) -> None:
    run = harness(tmp_path, vocabulary=(kubernetes(),))

    event = consumed(run.dictate("dictation", "deploy to cooper netties"))

    assert event.lexicon_status == "ok"
    assert event.lexicon_context_source == "none"
    assert event.lexicon_generation == run.store.snapshot().generation.value
    assert event.lexicon_elapsed_ms is not None and event.lexicon_elapsed_ms >= 0
    (decision,) = (
        value for value in event.lexicon_decisions if value.disposition == "applied"
    )
    fields = formatting_fields(event)
    index = event.lexicon_decisions.index(decision)
    assert fields["lexicon_status"] == "ok"
    assert fields[f"lexicon_{index}_heard"] == "cooper netties"
    assert fields[f"lexicon_{index}_written"] == "Kubernetes"
    assert fields[f"lexicon_{index}_source"] == "vocabulary"
    assert fields[f"lexicon_{index}_entry"] == "v_kubernetes"
    assert fields[f"lexicon_{index}_disposition"] == "applied"
    assert fields[f"lexicon_{index}_vetoed_by"] == "none"
    assert fields[f"lexicon_{index}_similarity"] == "1.000"
    assert fields[f"lexicon_{index}_matched_spelling"] == "cooper netties"
    assert fields[f"lexicon_{index}_matched_source"] == "sounds_like"
    assert "cooper netties>Kubernetes:applied" in fields["lexicon_joined"]


def test_an_empty_lexicon_leaves_the_explanation_as_it_was(tmp_path: Path) -> None:
    run = harness(tmp_path)

    event = consumed(run.dictate("dictation", "deploy to cooper netties"))

    assert event.lexicon_status == "empty"
    # Nothing to explain, so no lexicon field is projected at all.
    assert not any(name.startswith("lexicon") for name in formatting_fields(event))


def test_hard_replacements_are_projected_beside_lexicon_decisions(tmp_path: Path) -> None:
    run = harness(tmp_path, vocabulary=(kubernetes(),))

    event = consumed(run.dictate("dictation", "cooper netties et cetera"))

    fields = formatting_fields(event)
    assert fields["replacement_0_form"] == "et cetera"
    assert fields["replacement_0_matched"] == "et cetera"
    assert fields["replacement_0_written"] == "etc."
    assert fields["replacement_0_layer"] == "shipped"
    assert fields["replacement_0_outcome"] == "substituted"
    assert fields["replacement_joined"] == "et cetera>etc.:substituted"
    assert any(
        value.endswith("_written") and fields[value] == "Kubernetes"
        for value in fields
        if value.startswith("lexicon_")
    )


def test_the_detailed_view_shows_the_exact_winning_pronunciation(tmp_path: Path) -> None:
    # Two respellings with different phones: only the one that matched may
    # appear, which the id and written form alone could not tell apart.
    two_ways = entry(
        "v_kubernetes",
        "Kubernetes",
        ("cooper netties", "coopernetties"),
        ("coober nettys", "coobernettys"),
        written_phones="kubernetes",
    )
    run = harness(tmp_path, vocabulary=(two_ways,))
    event = consumed(run.dictate("dictation", "coober nettys"))

    detailed = _explanation_from_events(event, _outcome("dictation")).render_detailed()

    lines = detailed.splitlines()
    table = lines[lines.index("Lexicon comparison") :]
    (row,) = (line for line in table if '"coober nettys" |' in line and "v_kubernetes" in line)
    assert 'sounds_like: "coober nettys"' in row
    assert "c o o b e r n e t t y s" in row
    assert "c o o p e r" not in row
    assert "applied" in row
    # The raw JSON rows are rendered as the table, not repeated as a field.
    assert not any(line.startswith("  lexicon_comparisons=") for line in lines)


def test_run_commands_prints_the_lexicon_fields(tmp_path: Path) -> None:
    run = harness(tmp_path, vocabulary=(kubernetes(),))

    output = _format_event(consumed(run.dictate("dictation", "deploy to cooper netties")))

    assert "lexicon_status=ok " in output
    assert "lexicon_context_source=none " in output
    assert "lexicon_decisions=[{'entry_source': 'vocabulary', 'entry_id': 'v_kubernetes'" in output
    assert "'disposition': 'applied'" in output
    assert "'matched_spelling': 'cooper netties'" in output
    assert output.index("replacement_decisions=") < output.index("lexicon_status=")


# ---------------------------------------------------------------------------
# The continuity fallback swaps the evidence with the text
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lease_expires", [False, True])
def test_the_event_describes_the_variant_that_was_inserted(
    tmp_path: Path,
    lease_expires: bool,
) -> None:
    run = harness(tmp_path, learned=(PRINCIPAL,), continuity=True)
    run.dictate("first", "the school")
    store = run.session.state_store
    store.change_after_next_prepare = lease_expires  # type: ignore[attr-defined]

    event = consumed(run.dictate("second", "principle is strict"))

    fields = formatting_fields(event)
    if lease_expires:
        assert (event.lexicon_context_source, fields["lexicon_0_disposition"]) == (
            "none",
            "offer_only_entry",
        )
        assert run.inserted[-1].strip() == "principle is strict"
    else:
        assert (event.lexicon_context_source, fields["lexicon_0_disposition"]) == (
            "continuity",
            "applied",
        )
        assert run.inserted[-1].strip() == "principal is strict"
    assert fields["lexicon_0_heard"] == "principle"
    assert fields["lexicon_0_source"] == "learned"
    resolution = run.last.dictation_context_resolution
    assert isinstance(resolution, DictationContextResolution)


# ---------------------------------------------------------------------------
# Developer tools
# ---------------------------------------------------------------------------


def test_catalog_sources_survive_diagnostic_projection(tmp_path: Path) -> None:
    from dataclasses import replace

    from voice_muffin.devtools.render_evidence import lexicon_decision_evidence
    from voice_muffin.transcription.homophones import HomophoneCatalog

    run = harness(tmp_path, vocabulary=(kubernetes(),))
    event = consumed(run.dictate("dictation", "cooper netties"))
    decision = next(value for value in event.lexicon_decisions if value.is_applied)
    target_id = HomophoneCatalog((("right", "write"),)).target_id("right")
    decision = replace(decision, candidate=replace(decision.candidate, entry_source="homophone", entry_id=target_id))
    event = replace(event, lexicon_decisions=(decision,))
    data = lexicon_decision_evidence((decision,))[0]
    assert data["entry_source"] == "homophone"
    assert data["entry_id"] == target_id
    fields = formatting_fields(event)
    assert fields["lexicon_0_source"] == "homophone"
    assert fields["lexicon_0_entry"] == target_id
    assert "homophone" in _format_event(event)


def test_inspect_rendering_proposes_synchronously_and_prints_decisions() -> None:
    result = json.loads(
        run_inspection(
            "m18-smart-context.json",
            "--payload",
            "deploy it to kubernetes",
            "--lexicon-data-dir",
            str(FIXTURE_LEXICON),
            "--show-text",
        ).stdout
    )

    assert result["lexicon"]["status"] == "ok"
    assert result["lexicon"]["context_source"] == "captured"
    (decision,) = result["render"]["lexicon_decisions"]
    assert decision["disposition"] == "applied"
    assert (decision["heard"], decision["written"]) == ("kubernetes", "Kubernetes")
    assert decision["expected_visible"] == "Kubernetes"
    assert "Kubernetes" in result["render"]["rendered_text"]


def test_the_environment_option_overrides_only_the_store_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_config_text("")
    assume_models_present(monkeypatch)

    environment = compose_runtime_environment(
        config,
        EnvironmentOptions(lexicon_data_dir=FIXTURE_LEXICON),
    )

    assert environment.lexicon_store is not None
    assert environment.lexicon_store.data_dir == FIXTURE_LEXICON
    assert environment.lexicon_store.snapshot().vocabulary_entry("v_kubernetes") is not None
    # The configured folder, and so the configuration identity, is untouched.
    assert environment.config is config
    bootstrap.close_runtime_environment(environment)
