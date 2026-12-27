# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Renderer-owned probes, attempted-addition failures, and bounded replay effects."""

from dataclasses import replace

import pytest

from tests.m18_helpers import render_case
from tests.test_correction_candidates_m129 import choices, evidence_of
from tests.test_lexicon_matcher_m127 import entry, lexicon_config
from tests.test_lexicon_rendering_m128 import case_of, hard, kubernetes, lexicon_of, offer_only
from tests.test_render_replay_m128 import basis_of
from voice_muffin.lexicon import correction_candidates as engine
from voice_muffin.lexicon.correction_replay import changed_effect, extract_edit, intrinsic_text
from voice_muffin.lexicon.model import LearnedMatchEntry
from voice_muffin.transcription.model import AddedLexiconDecision, RawRangeProbe
from voice_muffin.transcription.renderer import replay_render


def test_probes_track_unicode_expansion_segments_and_lexical_rewrites():
    basis = basis_of(case_of("straße cooper netties cap principle", kubernetes(), directive_ids=("all_caps_on",)))
    probes = (RawRangeProbe(0, (0, 6)), RawRangeProbe(0, (7, 20)), RawRangeProbe(1, (0, 9)))
    replay = replay_render(basis, probes=probes)
    assert replay.proposal == basis.proposal
    assert [(p.final_span, p.rebasable) for p in replay.mapped_probes] == [((0, 7), True), ((8, 18), False), ((19, 28), True)]
    with pytest.raises(ValueError, match="outside"):
        replay_render(basis, probes=(RawRangeProbe(1, (0, 100)),))


def test_probe_moves_through_sentence_initial_sharp_s_and_one_shot():
    for directives in ((), ("all_caps_next",)):
        basis = basis_of(render_case("ß write", directive_ids=directives))
        replay = replay_render(basis, probes=(RawRangeProbe(0, (2, 7)),))
        assert replay.mapped_probes[0].final_span == (3, 8)
        candidate = choices(case=render_case("ß write", directive_ids=directives)).candidates[0]
        assert candidate.final_span == (3, 8)
        assert candidate.learning[0].source_span == (2, 7)
        assert candidate.learning[0].heard == "write"


def test_escaped_addition_failure_consumes_budget_and_never_falls_back(monkeypatch):
    case = render_case("write principle", directive_ids=("literal_next",))
    config = lexicon_config()
    calls = []

    def counted(*args, **kwargs):
        calls.append((args, kwargs))
        return replay_render(*args, **kwargs)

    monkeypatch.setattr(engine, "replay_render", counted)
    result = choices(case=case, config=replace(config, chooser=replace(config.chooser, max_choices=1)))
    assert result.replay_count == len(calls) == 2
    assert any(e.reason == "candidate_not_renderable" for e in result.exclusions)
    assert len(result.candidates) == 1
    assert result.candidates[0].learning[0].heard == "principle"
    assert result.candidates[0].applied_text_source == "case_pattern"


def test_catalog_addition_does_not_discover_new_hard_matches():
    case = case_of("principle", replacements=(hard("principal", "principal", "HEADMASTER"),))
    result = choices(case=case)
    assert result.candidates[0].resulting_text == "Principal"


def test_boundary_changed_addition_drops_and_learned_maps_raw_heard():
    target = offer_only(replace(kubernetes(), join_right="join"))
    case = case_of("cooper netties", target, right_text=" next", right_edge="contiguous")
    result = choices(case=case, snapshot=lexicon_of(target))
    assert not result.candidates
    assert "candidate_boundary_changed" in {e.reason for e in result.exclusions}
    pair = LearnedMatchEntry("pair", "straße", "street")
    result = choices(case=render_case("straße", directive_ids=("all_caps_on",)), learned=(pair,))
    (candidate,) = result.candidates
    assert (candidate.resulting_text, candidate.learning[0].heard, candidate.learning[0].source_span) == ("STREET", "straße", (0, 6))
    assert candidate.applied_text_source == "replay"


def test_check_compares_nontext_fields_and_addition_falls_back():
    case = case_of("write", offer_only(entry("target", "right", ("write", "write"))))
    evidence = evidence_of(case)
    proposal = replace(evidence.render_basis.proposal, consumed_origins=frozenset())
    # A stable non-text field is intentionally mismatched even when text is identical.
    proposal = replace(proposal, proposal_id="text-proposal:different-generated-id")
    evidence = replace(evidence, render_basis=replace(evidence.render_basis, proposal=proposal))
    result = choices(evidence.final_intrinsic_text, evidence=evidence,
                     snapshot=lexicon_of(offer_only(entry("target", "right", ("write", "write")))))
    assert result.replay_count == 1
    assert all(c.applied_text_source == "case_pattern" for c in result.candidates)


@pytest.mark.parametrize(("old", "new", "required", "span", "replacement"), [
    (":-) Is here", "Smiley face is here", ((0, 3),), (0, 6), "Smiley face is"),
    ("STRASSE x end", "STRASSE longer end", ((8, 9),), (8, 9), "longer"),
    ("alpha-beta", "alpha connector beta", ((5, 6),), (0, 10), "alpha connector beta"),
    ("word old end", "word X end", ((5, 8),), (5, 8), "X"),
])
def test_contiguous_edit_endpoints(old, new, required, span, replacement):
    edit = extract_edit(old, new, required)
    assert edit is not None
    assert edit.final_span == span
    assert edit.applied_text == replacement
    assert new == old[:span[0]] + replacement + old[span[1]:]


def test_counterfactual_consumed_origins_are_an_effect():
    proposal = basis_of(render_case("hello", directive_ids=("initial_cap_next",))).proposal
    assert proposal.consumed_origins
    assert changed_effect(proposal, replace(proposal, consumed_origins=frozenset())) == "directive_effect_changed"


def test_unsuppressed_literal_overlap_still_fails_renderer():
    winner = replace(entry("winner", "write"), capitalization="literal")
    loser = offer_only(entry("loser", "right", ("write", "write")))
    case = case_of("write", winner, loser)
    evidence = evidence_of(case)
    near = next(p.candidate for p in evidence.near_misses if p.entry_id == "loser")
    replay = replay_render(evidence.render_basis, added=(AddedLexiconDecision(0, near),))
    assert replay.proposal is None
    assert intrinsic_text(evidence.render_basis.proposal) == "write"


def test_mapping_probe_limit_degrades_without_extra_replays(monkeypatch):
    monkeypatch.setattr(engine, "REPLAY_MAX_PROBES", 1)
    result = choices(case=render_case("write principle"))
    assert "probe_limit" in {value.reason for value in result.exclusions}
    assert result.replay_count == 2
    assert {candidate.applied_text_source for candidate in result.candidates} == {"replay", "case_pattern"}
