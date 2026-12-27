# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M128: the render basis and counterfactual replay (M128 details 5-6)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from tests.m18_helpers import M18Case, render_case
from tests.test_hard_replacements_m114 import CARRIED_LITERAL
from tests.test_lexicon_matcher_m127 import common, entry
from tests.test_lexicon_rendering_m128 import (
    IPHONE,
    WRIGHT,
    case_of,
    hard,
    kubernetes,
    literal,
    offer_only,
    proposer_for,
)
from voice_muffin.lexicon.storage import vocabulary_to_data, write_json_document
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.number_parsing import load_default_number_catalog
from voice_muffin.recognition.model import RecognitionPositionalCaseCandidate
from voice_muffin.transcription.model import (
    AddedLexiconDecision,
    DecisionProvenance,
    RenderBasis,
    TextInsertionProposal,
    TextRenderFailure,
)
from voice_muffin.transcription.punctuation import load_default_spoken_punctuation_catalog
from voice_muffin.transcription.renderer import (
    _apply_lexical_operations,
    _LexicalNumberFailure,
    _LexicalResult,
    _replay_hard_replacements,
    _ReplayControl,
    _StateTransitionView,
    replay_render,
)
from voice_muffin.transcription.replacements import (
    effective_replacement_catalog,
    load_default_replacement_catalog,
)


def basis_of(case: M18Case) -> RenderBasis:
    assert isinstance(case.result, TextInsertionProposal), case.result
    assert case.renderer is not None and case.request is not None
    return case.renderer.render_basis(case.request, case.result)


def replayed(
    basis: RenderBasis,
    suppressed: frozenset[str] = frozenset(),
    added: tuple[AddedLexiconDecision, ...] = (),
) -> TextInsertionProposal:
    result = replay_render(basis, suppressed, added).result
    assert isinstance(result, TextInsertionProposal), result
    return result


def failure_of(
    basis: RenderBasis,
    suppressed: frozenset[str] = frozenset(),
    added: tuple[AddedLexiconDecision, ...] = (),
) -> str | None:
    result = replay_render(basis, suppressed, added).result
    assert isinstance(result, TextRenderFailure), result
    assert result.code == "internal_transform_error"
    return result.details_code


def occurrence(proposal: TextInsertionProposal, entry_id: str) -> DecisionProvenance:
    (found,) = (
        value for value in proposal.decision_provenance if value.entry_id == entry_id
    )
    return found


NEW_YORK = entry("v_ny", "NY", ("new york", "newyork"))
NEWARK = entry("v_new_york", "New York", ("newark", "newark"))
HASH = replace(entry("v_hash", "#", ("hash", "hash")), join_right="join")
WILLOW = literal(entry("v_willow", "Willow", written_phones="willow"))

# Representative fixtures from the existing render suites plus every lexicon
# shape above. A replay with nothing suppressed must reproduce each exactly.
SWEEP: dict[str, Callable[[], M18Case]] = {
    "plain": lambda: render_case("hello"),
    "contiguous_both_sides": lambda: render_case(
        "hello world",
        left_text="left",
        right_text="right",
        left_edge="contiguous",
        right_edge="contiguous",
    ),
    "after_terminal": lambda: render_case(
        "world",
        left_text="Hello.",
        right_text="again",
        left_edge="contiguous",
        right_edge="contiguous",
    ),
    "literal_digits": lambda: render_case("version 2.0!"),
    "mixed_case": lambda: render_case("123 hello WORLD"),
    "caps_on_off": lambda: render_case(
        "mixed Case",
        directive_ids=("all_caps_on", "caps_off"),
        left_edge="unknown",
        right_edge="unknown",
    ),
    "leading_no_space": lambda: render_case(
        "middle",
        left_text="left",
        right_text="right",
        left_edge="contiguous",
        right_edge="contiguous",
        directive_ids=("no_space",),
    ),
    "outer_no_space_smart": lambda: render_case(
        "alpha",
        directive_ids=("no_space",),
        insertion_policy_default="smart",
        left_text="x",
        left_edge="contiguous",
    ),
    "exact_code": lambda: render_case(
        "hello world",
        app="code",
        insertion_policy_default="exact",
        document_language="python",
        left_text="left",
        right_text="right",
        left_edge="contiguous",
        right_edge="contiguous",
    ),
    "sharp_s_upper": lambda: render_case("straße", directive_ids=("all_caps_on",)),
    "numbers": lambda: render_case("twenty five apples in nineteen ninety nine"),
    "numeral": lambda: render_case("won", directive_ids=("numeral_next",)),
    "punctuation": lambda: render_case("hello comma world period how are you question mark"),
    "quotes": lambda: render_case("open quote hello close quote"),
    "shipped_replacements": lambda: render_case("et cetera and three d"),
    "literal_three_d": lambda: render_case("three d", directive_ids=("literal_next",)),
    "literal_elsewhere": lambda: render_case("hello three d", directive_ids=("literal_next",)),
    "literal_before_comma": lambda: render_case(
        "hello comma three d", directive_ids=("literal_next",)
    ),
    "carried_literal": lambda: render_case("period alpha", before_state=CARRIED_LITERAL),
    "inline_cap": lambda: render_case("alpha cap beta"),
    "inline_no_space": lambda: render_case("alpha no space beta"),
    "inline_literal": lambda: render_case("say literal comma now"),
    "one_shot_exact": lambda: render_case(
        "eBay nASA",
        app="code",
        insertion_policy_default="exact",
        directive_ids=("initial_cap_next",),
    ),
    "positional_case": lambda: render_case(
        "What's next",
        positional_case_candidate=RecognitionPositionalCaseCandidate(0, "What's", "what's"),
        left_text="ordinary text",
        left_edge="contiguous",
    ),
    "replacing_selection": lambda: render_case(
        "hello", replacing_selection=True, selected_text="old"
    ),
    "lexicon_applied": lambda: case_of("deploy it to cooper netties", kubernetes()),
    "lexicon_cascade": lambda: case_of(
        "new york city period", NEW_YORK, replacements=(hard("ur_nyc", "ny city", "NYC"),)
    ),
    "lexicon_branching": lambda: case_of(
        "newark",
        NEWARK,
        replacements=(hard("ur_ny", "new", "NY"), hard("ur_yk", "york", "YK")),
    ),
    "lexicon_fused_join": lambda: case_of(
        "hash tag please", HASH, replacements=(hard("ur_hashtag", "#tag", "Hashtag"),)
    ),
    "lexicon_near_miss": lambda: case_of(
        "write it down",
        WRIGHT,
        common_words=common("write"),
        insertion_policy_default="smart",
    ),
    "lexicon_sharp_s": lambda: case_of(
        "straße cooper netties write",
        literal(kubernetes()),
        WRIGHT,
        common_words=common("write"),
        directive_ids=("all_caps_on",),
    ),
    "lexicon_literal_casing": lambda: case_of(
        "done period eye phone rocks", IPHONE, insertion_policy_default="smart"
    ),
    "lexicon_segment_join": lambda: case_of(
        "deploy Kubernetes cap cluster", kubernetes(join_right="join")
    ),
    "lexicon_edge_join": lambda: case_of(
        "deploy Kubernetes",
        kubernetes(join_right="join"),
        app="code",
        insertion_policy_default="smart",
        right_text=" y",
        right_edge="contiguous",
    ),
    "lexicon_positional": lambda: case_of(
        "Willow grows",
        WILLOW,
        positional_case_candidate=RecognitionPositionalCaseCandidate(0, "Willow", "willow"),
        left_text="ordinary text",
        left_edge="contiguous",
        insertion_policy_default="smart",
    ),
    "lexicon_vetoed_by_literal": lambda: case_of(
        "cooper netties", kubernetes(), directive_ids=("literal_next",)
    ),
    "lexicon_not_rebasable": lambda: case_of(
        "and et cetera",
        offer_only(entry("v_etc", "Etcetera", ("et cetera", "etcetera"))),
    ),
}


@pytest.mark.parametrize("name", sorted(SWEEP))
def test_a_replay_with_nothing_suppressed_reproduces_the_recording(name: str) -> None:
    case = SWEEP[name]()
    basis = basis_of(case)

    replay = replay_render(basis)

    # Whole-proposal equality: transforms, every decision tuple, provenance,
    # implicit changes, boundary decisions, and consumed directive origins.
    assert replay.result == case.result
    assert replay.invalidated_vetoes == ()


def test_the_basis_retains_the_render_inputs_by_reference() -> None:
    case = case_of("deploy it to cooper netties", kubernetes())
    basis = basis_of(case)

    assert case.request is not None
    assert basis.request is case.request
    assert basis.lexicon_proposal is case.request.lexicon_proposal
    assert basis.proposal is case.result
    with pytest.raises(ValueError, match="differs from its request"):
        replace(basis, proposal=render_case("hello").result)


# ---------------------------------------------------------------------------
# Suppression
# ---------------------------------------------------------------------------


def test_a_suppressed_hard_occurrence_falls_back_to_nothing() -> None:
    # A shorter overlapping form is configured; leftmost-longest chose the
    # longer one, and suppressing it must not select the shorter in its place.
    case = case_of(
        "new york city",
        replacements=(
            hard("ur_nyc", "new york city", "NYC"),
            hard("ur_ny", "new york", "NY"),
        ),
    )
    basis = basis_of(case)
    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == "NYC"

    result = replayed(basis, frozenset({occurrence(case.result, "ur_nyc").decision_id}))

    assert result.rendered_text == "New york city"
    assert result.replacement_decisions == ()


def test_restored_words_that_equal_a_hard_form_stay_unreplaced() -> None:
    # "et cetera" is a shipped hard form. In the recording the lexicon rewrote
    # it first, so the hard stage never saw it; the replay matches nothing.
    so_on = entry("v_so_on", "and so on", ("et cetera", "etcetera"))
    case = case_of("we saw et cetera", so_on)
    basis = basis_of(case)
    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == "We saw and so on"

    result = replayed(basis, frozenset({occurrence(case.result, "v_so_on").decision_id}))

    assert result.rendered_text == "We saw et cetera"


def test_kept_occurrences_move_and_keep_their_recorded_ids() -> None:
    case = case_of("cooper netties said et cetera", kubernetes())
    basis = basis_of(case)
    assert isinstance(case.result, TextInsertionProposal)
    recorded = occurrence(case.result, "et_cetera")
    assert recorded.stage_span == (16, 25)

    result = replayed(
        basis, frozenset({occurrence(case.result, "v_kubernetes").decision_id})
    )

    assert result.rendered_text == "Cooper netties said etc."
    moved = occurrence(result, "et_cetera")
    assert moved.decision_id == recorded.decision_id
    assert moved.stage_span == (20, 29)
    assert moved.stage_input_text == recorded.stage_input_text == "et cetera"


def test_a_suppressed_chain_restores_the_heard_words() -> None:
    case = case_of(
        "new york city period", NEW_YORK, replacements=(hard("ur_nyc", "ny city", "NYC"),)
    )
    basis = basis_of(case)
    assert isinstance(case.result, TextInsertionProposal)
    chain = frozenset(value.decision_id for value in case.result.decision_provenance)

    result = replayed(basis, chain)

    assert result.rendered_text == "New york city."


def test_suppressing_a_consumed_decision_alone_fails_instead_of_guessing() -> None:
    # M129 never does this: a kept consumer's recorded input no longer exists.
    case = case_of(
        "new york city period", NEW_YORK, replacements=(hard("ur_nyc", "ny city", "NYC"),)
    )
    basis = basis_of(case)
    assert isinstance(case.result, TextInsertionProposal)

    assert (
        failure_of(basis, frozenset({occurrence(case.result, "v_ny").decision_id}))
        == "replay_stage_input_mismatch"
    )


# ---------------------------------------------------------------------------
# Diagnostic literal vetoes
# ---------------------------------------------------------------------------


def test_a_veto_over_a_suppressed_decision_is_invalidated_not_asserted() -> None:
    # Escaped "alpha", lexicon "betta -> beta", hard "alpha beta -> AB": the
    # recorded veto spans lexicon output. Suppressing the decision restores
    # "alpha betta", so that match no longer exists. A second literal veto in
    # a later segment is unrelated and must survive intact.
    beta = entry("v_beta", "beta", ("betta", "betta"))
    case = case_of(
        "alpha betta then literal three d",
        beta,
        replacements=(hard("ur_ab", "alpha beta", "AB"),),
        directive_ids=("literal_next",),
    )
    basis = basis_of(case)
    recorded = case.result
    assert isinstance(recorded, TextInsertionProposal)
    veto = occurrence(recorded, "ur_ab")
    assert veto.outcome == "vetoed_by_literal"
    unrelated = occurrence(recorded, "three_d")
    assert unrelated.outcome == "vetoed_by_literal"

    replay = replay_render(basis, frozenset({occurrence(recorded, "v_beta").decision_id}))

    result = replay.result
    assert isinstance(result, TextInsertionProposal)
    assert result.rendered_text.lower().startswith("alpha betta")
    assert replay.invalidated_vetoes == (veto.decision_id,)
    assert veto.decision_id not in {value.decision_id for value in result.decision_provenance}
    assert "ur_ab" not in {value.entry_id for value in result.replacement_decisions}
    assert [
        value.target_kind
        for value in result.applied_transforms
        if value.transform == "literal_veto"
    ] == ["number", "hard_replacement"]
    # The unrelated veto keeps its identity and its own stage coordinates; only
    # its final position moves, by the one character "betta" adds before it.
    kept = occurrence(result, "three_d")
    assert (kept.decision_id, kept.outcome, kept.stage_span, kept.stage_input_text) == (
        unrelated.decision_id,
        unrelated.outcome,
        unrelated.stage_span,
        unrelated.stage_input_text,
    )
    assert kept.final_span == (unrelated.final_span[0] + 1, unrelated.final_span[1] + 1)
    assert kept.final_text == unrelated.final_text
    # The same basis with nothing suppressed still reproduces the recording.
    assert replay_render(basis).result == recorded


def test_a_moved_veto_is_reemitted_at_its_shifted_span() -> None:
    # The escape is always its segment's first token, so no lexicon decision
    # can precede a veto in its segment through the grammar; the shared shift
    # path is exercised here directly with a recorded veto after one.
    case = case_of("cooper netties alpha beta", kubernetes())
    recorded = case.result
    assert isinstance(recorded, TextInsertionProposal) and case.request is not None
    lexicon_id = occurrence(recorded, "v_kubernetes").decision_id
    veto = DecisionProvenance(
        decision_id="decision:recorded-veto",
        stage="hard_replacement",
        entry_source="user",
        entry_id="ur_ab",
        segment_index=0,
        outcome="vetoed_by_literal",
        stage_span=(11, 21),
        source_span=(15, 25),
        stage_input_text="alpha beta",
        stage_output_text="alpha beta",
        final_span=(11, 21),
        final_text="alpha beta",
        form="alpha beta",
    )
    catalog = effective_replacement_catalog(
        load_default_replacement_catalog(), (hard("ur_ab", "alpha beta", "AB"),)
    )
    control = _ReplayControl(
        suppressed=frozenset({lexicon_id}),
        added={},
        recorded=(*recorded.decision_provenance, veto),
        catalog=catalog,
    )
    assert case.request.lexicon_proposal is not None
    candidates = case.request.lexicon_proposal.segments[0].candidates
    state = _StateTransitionView(case.transition.effective_for_segments[0].effective)

    def lexical(suppressed: frozenset[str]) -> _LexicalResult:
        value = _apply_lexical_operations(
            case.plan.intrinsic_text,
            state,
            case.guidelines,
            load_default_spoken_punctuation_catalog(),
            load_default_number_catalog(),
            lexicon_candidates=candidates,
            suppressed=suppressed,
        )
        assert not isinstance(value, _LexicalNumberFailure)
        return value

    stage = _replay_hard_replacements(
        lexical(control.suppressed),
        lexical(frozenset()).span_map,
        control,
        segment_index=0,
        literal_origin_id="next_literal",
    )

    (record,) = stage.records
    assert (record.stage_start, record.stage_end) == (15, 25)
    assert record.decision_id == veto.decision_id
    assert [(value.transform, value.character_index) for value in stage.transforms] == [
        ("literal_veto", 15)
    ]
    assert control.invalidated == []


# ---------------------------------------------------------------------------
# Added decisions
# ---------------------------------------------------------------------------


def test_an_added_decision_renders_with_every_casing_stage() -> None:
    case = case_of(
        "they write it down",
        WRIGHT,
        common_words=common("write"),
        directive_ids=("all_caps_on",),
    )
    basis = basis_of(case)
    assert basis.lexicon_proposal is not None
    (near,) = (
        value
        for value in basis.lexicon_proposal.segments[0].candidates
        if value.disposition == "common_word_guard"
    )

    result = replayed(basis, added=(AddedLexiconDecision(0, near),))

    # A normal entry takes persistent casing like any other text.
    assert result.rendered_text == "THEY WRIGHT IT DOWN"


def test_catalog_homophone_addition_has_truthful_stable_provenance() -> None:
    from voice_muffin.transcription.homophones import HomophoneCatalog

    catalog = HomophoneCatalog((("right", "write", "wright"),))
    case = case_of("write", offer_only(WRIGHT), directive_ids=("all_caps_on",))
    basis = basis_of(case)
    near = next(value.candidate for value in basis.proposal.lexicon_decisions if value.is_offered)
    identities = []
    for written in ("right", "wright"):
        candidate = replace(near, written=written, entry_source="homophone", entry_id=catalog.target_id(written))
        result = replayed(basis, added=(AddedLexiconDecision(0, candidate),))
        assert result.rendered_text == written.upper()
        (provenance,) = result.decision_provenance
        assert provenance.entry_source == "homophone"
        assert provenance.entry_id == catalog.target_id(written)
        identities.append(provenance.decision_id)
    assert len(set(identities)) == 2


def test_a_vetoed_or_overlapping_addition_fails_the_replay() -> None:
    number = case_of(
        "take twenty five",
        offer_only(entry("v_xxv", "XXV", ("twenty five", "twentyfive"))),
    )
    basis = basis_of(number)
    assert basis.lexicon_proposal is not None
    (xxv,) = (
        value
        for value in basis.lexicon_proposal.segments[0].candidates
        if value.entry_id == "v_xxv" and value.heard == "twenty five"
    )
    assert failure_of(basis, added=(AddedLexiconDecision(0, xxv),)) == (
        "replay_added_decision_vetoed"
    )

    overlap = case_of(
        "deploy cooper netties",
        kubernetes(),
        offer_only(entry("v_cooper", "Kuper", ("cooper", "cooper"))),
    )
    basis = basis_of(overlap)
    assert basis.lexicon_proposal is not None
    (cooper,) = (
        value
        for value in basis.lexicon_proposal.segments[0].candidates
        if value.entry_id == "v_cooper"
    )
    assert failure_of(basis, added=(AddedLexiconDecision(0, cooper),)) == (
        "replay_added_decision_overlaps"
    )


def test_unknown_and_vetoed_decisions_cannot_be_suppressed() -> None:
    case = case_of("three d", directive_ids=("literal_next",))
    basis = basis_of(case)
    assert isinstance(case.result, TextInsertionProposal)

    assert failure_of(basis, frozenset({"decision:unknown"})) == "replay_unknown_decision"
    assert (
        failure_of(basis, frozenset({occurrence(case.result, "three_d").decision_id}))
        == "replay_vetoed_decision_not_suppressible"
    )


# ---------------------------------------------------------------------------
# Purity
# ---------------------------------------------------------------------------


def test_a_replay_reads_only_its_basis(tmp_path: Path) -> None:
    store = LexiconStore(data_dir=tmp_path)
    write_json_document(
        store.vocabulary_path,
        vocabulary_to_data(locale="en-US", entries=(kubernetes(),)),
    )
    snapshot = store.reload()
    case = render_case(
        "deploy it to cooper netties",
        lexicon=snapshot,
        lexicon_proposal=proposer_for(snapshot),
    )
    basis = basis_of(case)
    before = basis

    # A later store edit changes the live snapshot and its generation, never
    # the retained basis.
    changed = store.save_vocabulary_entry(entry("v_helm", "Helm", written_phones="helm"))
    assert changed.generation != snapshot.generation

    first = replay_render(basis)
    second = replay_render(basis)

    assert first.result == second.result == case.result
    assert basis == before
    assert basis.request.lexicon is snapshot


def test_failures_keep_the_ordinary_render_failure_shape() -> None:
    case = case_of("hello")
    replay = replay_render(basis_of(case), frozenset({"decision:missing"}))

    assert isinstance(replay.result, TextRenderFailure)
    assert replay.proposal is None
