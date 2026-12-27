# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Independently stated undo text/ranges, not merely equality with renderer replay."""

from dataclasses import replace

import pytest

from tests.m18_helpers import render_case
from tests.test_correction_candidates_m129 import choices, evidence_of
from tests.test_lexicon_matcher_m127 import entry, lexicon_config
from tests.test_lexicon_rendering_m128 import case_of, hard, kubernetes, literal
from tests.test_render_replay_m128 import NEW_YORK, NEWARK, SWEEP, basis_of
from voice_muffin.lexicon.correction_replay import intrinsic_text, overlapping_suppression
from voice_muffin.transcription.homophones import HomophoneCatalog
from voice_muffin.transcription.renderer import replay_render


@pytest.mark.parametrize(("case", "recorded", "expected"), [
    (lambda: case_of("new york city", NEW_YORK, replacements=(hard("city", "ny city", "NYC"),)),
     "NYC", {("NY city", (0, 3)), ("New york city", (0, 3))}),
    (lambda: case_of("new york city period", NEW_YORK, replacements=(hard("city", "ny city", "NYC"),)),
     "NYC.", {("NY city.", (0, 4)), ("New york city.", (0, 4))}),
    (lambda: case_of("newark", NEWARK, replacements=(hard("new", "new", "NY"),)),
     "NY York", {("New York", (0, 2)), ("Newark", (0, 7))}),
    (lambda: case_of("newark", NEWARK, replacements=(hard("new", "new", "NY"), hard("york", "york", "YK"))),
     "NY YK", {("New YK", (0, 2)), ("NY York", (3, 5)), ("Newark", (0, 5))}),
    (lambda: render_case("three d printing is fun"), "3D printing is fun", {("Three d printing is fun", (0, 2))}),
    (lambda: render_case("et cetera and more"), "Etc. and more", {("Et cetera and more", (0, 4))}),
    (lambda: render_case("et cetera", directive_ids=("all_caps_on",)), "ETC.", {("ET CETERA", (0, 4))}),
    (lambda: render_case("three d", directive_ids=("all_caps_on",)), "3D", {("THREE D", (0, 2))}),
    (lambda: render_case("et cetera", directive_ids=("initial_caps_on",)), "Etc.", {("Et Cetera", (0, 4))}),
    (lambda: render_case("three d", directive_ids=("initial_cap_next",)), "3D", {("Three d", (0, 2))}),
    (lambda: case_of("smiley face is here", replacements=(hard("smile", "smiley face", ":-)"),)),
     ":-) Is here", {("Smiley face is here", (0, 6))}),
    (lambda: case_of("straße cooper netties", literal(kubernetes()), directive_ids=("all_caps_on",)),
     "STRASSE Kubernetes", {("STRASSE COOPER NETTIES", (8, 18))}),
])
def test_exact_undo_examples(case, recorded, expected):
    case = case()
    basis = basis_of(case)
    assert intrinsic_text(basis.proposal) == recorded
    result = choices(case=case, homophones=HomophoneCatalog())
    undo = [candidate for candidate in result.candidates if candidate.kind == "undo"]
    assert {(candidate.resulting_text, candidate.final_span) for candidate in undo} == expected
    for candidate in undo:
        a, b = candidate.final_span
        replayed = replay_render(basis, frozenset(candidate.suppressed)).proposal
        assert replayed is not None
        assert recorded[:a] + candidate.applied_text + recorded[b:] == intrinsic_text(replayed)
        c, d = candidate.resulting_span
        assert candidate.resulting_text[c:d] == candidate.applied_text


@pytest.mark.parametrize(("left", "right", "recorded"), [
    ("join", "policy", "Alpha- beta"), ("policy", "join", "Alpha -beta"), ("join", "join", "Alpha-beta"),
])
def test_internal_joins_restore_whitespace(left, right, recorded):
    case = case_of("alpha connector beta", replacements=(hard("connector", "connector", "-", join_left=left, join_right=right),))
    assert evidence_of(case).final_intrinsic_text == recorded
    (candidate,) = choices(case=case, homophones=HomophoneCatalog()).candidates
    assert candidate.resulting_text == "Alpha connector beta"
    assert candidate.final_span == ((0 if left == "join" else 6), (len(recorded) if right == "join" else 6))


def test_shared_join_and_joining_chain():
    left = entry("left", "A", ("alpha", "alpha"))
    right = entry("right", "B", ("beta", "beta"))
    case = case_of("alpha beta", replace(left, join_right="join"), replace(right, join_left="join"))
    assert evidence_of(case).final_intrinsic_text == "AB"
    result = choices(case=case, homophones=HomophoneCatalog())
    assert {(c.resulting_text, c.final_span) for c in result.candidates} == {("AlphaB", (0, 2)), ("Abeta", (0, 2))}
    chain = case_of("alpha connector beta", entry("connector", "link", ("connector", "connector")),
                    replacements=(hard("joiner", "link", "-", join_left="join", join_right="join"),))
    result = choices(case=chain, homophones=HomophoneCatalog())
    assert {c.resulting_text for c in result.candidates} == {"Alpha link beta", "Alpha connector beta"}


def test_boundary_and_directive_effects_are_excluded():
    edge = case_of("connector", replacements=(hard("joiner", "connector", "-", join_left="join"),),
                   left_text="before ", left_edge="contiguous")
    result = choices(case=edge, homophones=HomophoneCatalog())
    assert not result.candidates
    assert "undo_boundary_changed" in {e.reason for e in result.exclusions}
    pending = case_of("smiley face", replacements=(hard("smile", "smiley face", ":-)"),), directive_ids=("initial_cap_next",))
    result = choices(case=pending, homophones=HomophoneCatalog())
    assert not result.candidates
    assert "undo_directive_effect_changed" in {e.reason for e in result.exclusions}
    moved = case_of("smiley face is here", replacements=(hard("smile", "smiley face", ":-)"),), directive_ids=("initial_cap_next",))
    assert choices(case=moved, homophones=HomophoneCatalog()).candidates[0].resulting_text == "Smiley face is here"


def test_independent_decisions_learning_and_budget():
    case = case_of("cooper netties and et cetera", kubernetes())
    result = choices(case=case, homophones=HomophoneCatalog())
    assert {c.resulting_text for c in result.candidates} == {"Cooper netties and etc.", "Kubernetes and et cetera"}
    lexical = next(c for c in result.candidates if c.learning)
    assert lexical.learning[0].heard == "cooper netties"
    assert lexical.learning[0].target_id == "v_kubernetes"
    assert next(c for c in result.candidates if c is not lexical).learning == ()
    config = lexicon_config()
    result = choices(case=case, config=replace(config, chooser=replace(config.chooser, max_choices=1)))
    assert result.replay_count == 2
    assert "undo_not_built" in {e.reason for e in result.exclusions}


def test_no_change_and_failed_check_full_equality():
    same = case_of("same", replacements=(replace(hard("same", "same", "same"), capitalization="normal"),))
    result = choices(case=same)
    assert "undo_no_change" in {e.reason for e in result.exclusions}
    evidence = evidence_of(render_case("three d write", directive_ids=("initial_cap_next",)))
    altered = replace(evidence.render_basis.proposal, consumed_origins=frozenset())
    evidence = replace(evidence, render_basis=replace(evidence.render_basis, proposal=altered))
    result = choices(evidence.final_intrinsic_text, evidence=evidence)
    assert "undo_replay_mismatch" in {e.reason for e in result.exclusions}
    assert all(c.applied_text_source == "case_pattern" for c in result.candidates)
    assert result.replay_count == 1


def test_overlap_closes_branching_consumers_and_preserves_unrelated():
    case = case_of("newark et cetera", NEWARK,
                   replacements=(hard("new", "new", "NY"), hard("york", "york", "YK")))
    evidence = evidence_of(case)
    suppressed = overlapping_suppression(0, (0, 6), evidence.provenance)
    assert {p.entry_id for p in evidence.provenance if p.decision_id in suppressed} == {NEWARK.id, "new", "york"}


@pytest.mark.parametrize("name", sorted(SWEEP))
def test_all_retained_fixture_undo_edits_equal_their_replay(name):
    case = SWEEP[name]()
    evidence = evidence_of(case)
    result = choices(case=case)
    assert result.replay_count <= 1 + lexicon_config().chooser.max_choices
    for candidate in result.candidates:
        if candidate.kind != "undo":
            continue
        replayed = replay_render(evidence.render_basis, frozenset(candidate.suppressed)).proposal
        assert replayed is not None
        assert candidate.resulting_text == intrinsic_text(replayed)


def test_numbers_remain_rendered_inside_and_outside_undo_chains():
    from voice_muffin.transcription.model import TextInsertionProposal

    for chained in (False, True):
        vocabulary = (entry("word", "d", ("dee", "dee")),) if chained else ()
        case = case_of("three dee" if chained else "three d", *vocabulary,
                       replacements=(hard("number_d", "3 d", "3D"),),
                       left_text="before ", left_edge="contiguous")
        request = case.request
        numbers = request.guidelines.values.numbers
        guidelines = replace(request.guidelines, values=replace(request.guidelines.values,
                             numbers=replace(numbers, cardinal=replace(numbers.cardinal, style="digits"))))
        request = replace(request, guidelines=guidelines)
        proposal = case.renderer.render(request)
        assert isinstance(proposal, TextInsertionProposal)
        assert intrinsic_text(proposal) == "3D"
        basis = case.renderer.render_basis(request, proposal)
        from voice_muffin.runtime.last_dictation import LastDictationLexiconEvidence
        evidence = LastDictationLexiconEvidence.from_render_basis(basis, source_utterance_id="number", raw_tokens=("three", "d"))
        result = choices("3D", evidence=evidence, homophones=HomophoneCatalog())
        assert {c.resulting_text for c in result.candidates} == ({"3 d", "3 dee"} if chained else {"3 d"})
        assert all(c.final_span == (0, 2) for c in result.candidates)


def test_whole_chain_keeps_each_undone_lexicon_learning_identity():
    city = entry("city", "C", ("city", "city"))
    case = case_of("new york city", NEW_YORK, city, replacements=(hard("nyc", "ny c", "NYC"),))
    candidates = choices(case=case, homophones=HomophoneCatalog()).candidates
    chain = next(c for c in candidates if c.undo_unit_kind == "component")
    assert chain.resulting_text == "New york city"
    assert chain.final_span == (0, 3)
    assert {identity.heard for identity in chain.learning} == {"new york", "city"}
    assert {identity.target_id for identity in chain.learning} == {NEW_YORK.id, city.id}
